"""
@file: rrt_star_uav3d_wind_multi.py
@author: Claude Code
@update: 2026.5.24

Multi-Goal 3D Wind-Aware UAV RRT* — visits a set of goal points using
nearest-neighbour greedy: from the current position, evaluate all
remaining goals via ``RRTStarUAV3DWindEnhanced``, pick the one with the
lowest wind-aware energy cost, move there, and repeat.
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from python_motion_planning.common import Grid
from python_motion_planning.path_planner.sample_search.rrt_star_uav3d_wind_enhanced import (
    RRTStarUAV3DWindEnhanced,
)


class RRTStarUAV3DWindMulti:
    """Multi-goal 3D wind-aware UAV RRT* with nearest-neighbour greedy ordering."""

    def __init__(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goals: List[Tuple[float, ...]],
        # --- RRT* params -------------------------------------------------
        max_sample_step: int = 5000,
        max_dist: float = 4.0,
        goal_sample_rate: float = 0.05,
        rewire_radius: float = 10.0,
        # --- UAV cost weights --------------------------------------------
        climb_weight: float = 1.25,
        altitude_weight: float = 0.35,
        z_variation_weight: float = 0.85,
        reference_altitude: Optional[float] = None,
        altitude_band: float = 8.0,
        # --- Wind cost weights -------------------------------------------
        length_weight: float = 1.0,
        descent_weight: float = 0.40,
        headwind_weight: float = 1.40,
        crosswind_weight: float = 0.95,
        vertical_wind_weight: float = 1.05,
        turn_weight: float = 0.30,
        cruise_speed: float = 10.0,
        min_ground_speed: float = 2.5,
        headwind_speed_penalty: float = 0.70,
        wind_sample_step: float = 1.0,
        # --- Innovation #1 — sampling bias --------------------------------
        use_wind_aware_sample: bool = True,
        wind_aware_sample_rate: float = 0.35,
        favorability_stride: Tuple[int, int, int] = (8, 8, 6),
        # --- Innovation #3 — adaptive wind sampling -----------------------
        use_adaptive_wind_sampling: bool = True,
        wind_base_step: float = 2.0,
        wind_gradient_threshold: float = 0.40,
        wind_max_refine_depth: int = 4,
        # --- Innovation #6 — wind-aware post-processing -------------------
        post_optimize: bool = True,
        wind_post_optimize: bool = True,
        lateral_adjust_radius: float = 3.0,
        lateral_adjust_samples: int = 12,
        # --- UAV sampling -------------------------------------------------
        low_altitude_sample_rate: float = 0.45,
        corridor_sample_rate: float = 0.25,
        optimize_after_first_success_factor: float = 3.0,
        min_optimize_steps: int = 1000,
    ) -> None:
        if map_.dim != 3:
            raise ValueError("RRTStarUAV3DWindMulti requires a 3D Grid map.")
        if len(goals) < 1:
            raise ValueError("At least one goal is required.")

        self._map = map_
        self._start = start
        self._goals = list(goals)

        self._pairwise_kwargs = {
            "max_sample_step": max_sample_step, "max_dist": max_dist,
            "goal_sample_rate": goal_sample_rate, "rewire_radius": rewire_radius,
            "climb_weight": climb_weight, "altitude_weight": altitude_weight,
            "z_variation_weight": z_variation_weight,
            "reference_altitude": reference_altitude, "altitude_band": altitude_band,
            "length_weight": length_weight, "descent_weight": descent_weight,
            "headwind_weight": headwind_weight, "crosswind_weight": crosswind_weight,
            "vertical_wind_weight": vertical_wind_weight, "turn_weight": turn_weight,
            "cruise_speed": cruise_speed, "min_ground_speed": min_ground_speed,
            "headwind_speed_penalty": headwind_speed_penalty,
            "wind_sample_step": wind_sample_step,
            "use_wind_aware_sample": use_wind_aware_sample,
            "wind_aware_sample_rate": wind_aware_sample_rate,
            "favorability_stride": favorability_stride,
            "use_adaptive_wind_sampling": use_adaptive_wind_sampling,
            "wind_base_step": wind_base_step,
            "wind_gradient_threshold": wind_gradient_threshold,
            "wind_max_refine_depth": wind_max_refine_depth,
            "post_optimize": post_optimize,
            "wind_post_optimize": wind_post_optimize,
            "lateral_adjust_radius": lateral_adjust_radius,
            "lateral_adjust_samples": lateral_adjust_samples,
            "low_altitude_sample_rate": low_altitude_sample_rate,
            "corridor_sample_rate": corridor_sample_rate,
            "optimize_after_first_success_factor": optimize_after_first_success_factor,
            "min_optimize_steps": min_optimize_steps,
        }

        self._pair_cache: Dict[Tuple[Tuple[float, ...], Tuple[float, ...]], Tuple[List, dict]] = {}

    def __str__(self) -> str:
        return f"Wind-Aware UAV RRT* 3D Multi-Goal Greedy ({len(self._goals)} goals)"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(self) -> Tuple[List[Tuple[float, ...]], dict]:
        t0 = time.perf_counter()
        order: List[int] = [0]
        current = self._start
        remaining = list(range(len(self._goals)))
        segment_paths: List[List[Tuple[float, ...]]] = []
        segment_infos: List[dict] = []

        while remaining:
            best_idx = -1
            best_cost = float("inf")
            best_path: List[Tuple[float, ...]] = []
            best_info: dict = {}

            for gi in remaining:
                goal_pt = self._goals[gi]
                path, info = self._plan_pair(current, goal_pt)
                if info.get("success"):
                    c = float(info.get("energy_like_cost", float("inf")))
                    if c < best_cost:
                        best_cost = c
                        best_idx = gi
                        best_path = path
                        best_info = info

            if best_idx < 0:
                info = self._failed_info(order, segment_infos, time.perf_counter() - t0)
                return [], info

            order.append(best_idx + 1)
            remaining.remove(best_idx)
            segment_paths.append(best_path)
            segment_infos.append(best_info)
            current = self._goals[best_idx]

        full_path, _ = self._concat(segment_paths)
        info = self._build_info(order, segment_infos, time.perf_counter() - t0)
        return full_path, info

    # ------------------------------------------------------------------
    # Pairwise
    # ------------------------------------------------------------------

    def _plan_pair(
        self, from_pt: Tuple[float, ...], to_pt: Tuple[float, ...]
    ) -> Tuple[List[Tuple[float, ...]], dict]:
        key = (from_pt, to_pt)
        cached = self._pair_cache.get(key)
        if cached is not None:
            return cached
        planner = RRTStarUAV3DWindEnhanced(self._map, from_pt, to_pt, **self._pairwise_kwargs)
        path, info = planner.plan()
        info_dict = dict(info)
        self._pair_cache[key] = (path, info_dict)
        return path, info_dict

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _concat(self, segment_paths):
        full: List[Tuple[float, ...]] = []
        for k, seg in enumerate(segment_paths):
            if k == 0:
                full.extend(seg)
            elif seg:
                full.extend(seg[1:])
        return full, len(full)

    def _build_info(self, order, segment_infos, total_time):
        totals = {k: 0.0 for k in self._zero_metrics()}
        for s in segment_infos:
            for k in totals:
                totals[k] += float(s.get(k, 0.0))
        return {
            "success": True, "start": self._start,
            "goal": self._goals[order[-1] - 1] if len(order) > 1 else self._start,
            "goals": self._goals, "tsp_order": order,
            "tsp_total_cost": totals.get("energy_like_cost", 0.0),
            "segment_infos": segment_infos,
            "length": totals.get("length", 0.0), "cost": totals.get("cost", 0.0),
            "energy_like_cost": totals.get("energy_like_cost", 0.0),
            "headwind_cost": totals.get("headwind_cost", 0.0),
            "crosswind_cost": totals.get("crosswind_cost", 0.0),
            "vertical_wind_cost": totals.get("vertical_wind_cost", 0.0),
            "wind_cost": totals.get("wind_cost", 0.0),
            "climb_cost": totals.get("climb_cost", 0.0),
            "altitude_cost": totals.get("altitude_cost", 0.0),
            "turn_cost": totals.get("turn_cost", 0.0),
            "flight_time": totals.get("flight_time", 0.0),
            "pairwise_plan_count": len(self._pair_cache),
            "cached_pair_count": 0, "total_time": total_time,
        }

    def _failed_info(self, order, segment_infos, total_time):
        return {
            "success": False, "start": self._start, "goal": self._start,
            "goals": self._goals, "tsp_order": order, "tsp_total_cost": 0.0,
            "segment_infos": segment_infos,
            "length": 0.0, "cost": 0.0, "energy_like_cost": 0.0,
            "headwind_cost": 0.0, "crosswind_cost": 0.0, "vertical_wind_cost": 0.0,
            "wind_cost": 0.0, "climb_cost": 0.0, "altitude_cost": 0.0,
            "turn_cost": 0.0, "flight_time": 0.0,
            "pairwise_plan_count": len(self._pair_cache),
            "cached_pair_count": 0, "total_time": total_time,
        }

    def _zero_metrics(self):
        return {
            "length": 0.0, "cost": 0.0, "energy_like_cost": 0.0,
            "headwind_cost": 0.0, "crosswind_cost": 0.0, "vertical_wind_cost": 0.0,
            "wind_cost": 0.0, "climb_cost": 0.0, "altitude_cost": 0.0,
            "turn_cost": 0.0, "flight_time": 0.0,
        }

"""
@file: rrt_star_2d_wind_multi.py
@author: Claude Code
@update: 2026.5.24

Multi-Goal 2D Wind-Aware RRT* — visits a set of goal points using
nearest-neighbour greedy: from the current position, evaluate all
remaining goals via ``WindAwareRRTStar2D``, pick the one with the
lowest wind-aware energy cost, move there, and repeat.
"""

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from python_motion_planning.common import Grid
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import (
    WindAwareRRTStar2D,
)


class WindAwareRRTStar2DMulti:
    """Multi-goal 2D wind-aware RRT* with nearest-neighbour greedy ordering.

    Starting from *start*, the planner evaluates all remaining goal points
    via ``WindAwareRRTStar2D``, picks the one with the lowest wind-aware
    energy cost, and repeats from the newly reached goal until all goals
    are visited.  Paths are cached so no pair is planned twice.
    """

    def __init__(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goals: List[Tuple[float, ...]],
        # --- RRT* params -------------------------------------------------
        max_sample_step: int = 5000,
        max_dist: float = 5.0,
        goal_sample_rate: float = 0.05,
        rewire_radius: float = 10.0,
        # --- Wind cost weights -------------------------------------------
        length_weight: float = 1.0,
        headwind_weight: float = 1.35,
        crosswind_weight: float = 0.85,
        tailwind_credit_weight: float = 0.30,
        turn_weight: float = 0.25,
        # --- Flight dynamics ---------------------------------------------
        cruise_speed: float = 7.0,
        min_ground_speed: float = 1.8,
        tailwind_speed_bonus: float = 0.45,
        headwind_speed_penalty: float = 0.75,
        # --- Wind-aware sampling bias ------------------------------------
        use_wind_aware_sample: bool = True,
        wind_aware_sample_rate: float = 0.35,
        favorability_stride: int = 12,
        # --- Adaptive wind sampling --------------------------------------
        use_adaptive_wind_sampling: bool = True,
        wind_base_step: float = 2.0,
        wind_gradient_threshold: float = 0.40,
        wind_max_refine_depth: int = 4,
        # --- Wind-aware post-processing ----------------------------------
        post_optimize: bool = True,
        lateral_adjust_radius: float = 2.5,
        lateral_adjust_samples: int = 9,
        # --- Optimization budget -----------------------------------------
        optimize_after_first_success_factor: float = 3.0,
        min_optimize_steps: int = 1200,
        # --- Patch CNN ---------------------------------------------------
        use_nn_patch_sample: bool = False,
        nn_patch_sample_rate: float = 0.35,
        nn_patch_model_path: Optional[str] = None,
        nn_patch_device: str = "cpu",
        nn_patch_num_candidates: int = 20,
    ) -> None:
        if map_.dim != 2:
            raise ValueError("WindAwareRRTStar2DMulti requires a 2D Grid map.")
        if len(goals) < 1:
            raise ValueError("At least one goal is required.")

        self._map = map_
        self._start = start
        self._goals = list(goals)

        self._pairwise_kwargs = {
            "max_sample_step": max_sample_step, "max_dist": max_dist,
            "goal_sample_rate": goal_sample_rate, "rewire_radius": rewire_radius,
            "length_weight": length_weight, "headwind_weight": headwind_weight,
            "crosswind_weight": crosswind_weight,
            "tailwind_credit_weight": tailwind_credit_weight,
            "turn_weight": turn_weight,
            "cruise_speed": cruise_speed, "min_ground_speed": min_ground_speed,
            "tailwind_speed_bonus": tailwind_speed_bonus,
            "headwind_speed_penalty": headwind_speed_penalty,
            "use_wind_aware_sample": use_wind_aware_sample,
            "wind_aware_sample_rate": wind_aware_sample_rate,
            "favorability_stride": favorability_stride,
            "use_adaptive_wind_sampling": use_adaptive_wind_sampling,
            "wind_base_step": wind_base_step,
            "wind_gradient_threshold": wind_gradient_threshold,
            "wind_max_refine_depth": wind_max_refine_depth,
            "post_optimize": post_optimize,
            "lateral_adjust_radius": lateral_adjust_radius,
            "lateral_adjust_samples": lateral_adjust_samples,
            "optimize_after_first_success_factor": optimize_after_first_success_factor,
            "min_optimize_steps": min_optimize_steps,
            "use_nn_patch_sample": use_nn_patch_sample,
            "nn_patch_sample_rate": nn_patch_sample_rate,
            "nn_patch_model_path": nn_patch_model_path,
            "nn_patch_device": nn_patch_device,
            "nn_patch_num_candidates": nn_patch_num_candidates,
        }

        # Cache: (from_tuple, to_tuple) -> (path, info_dict)
        self._pair_cache: Dict[Tuple[Tuple[float, ...], Tuple[float, ...]], Tuple[List, dict]] = {}

    def __str__(self) -> str:
        return f"Wind-Aware RRT* 2D Multi-Goal Greedy ({len(self._goals)} goals)"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(self) -> Tuple[List[Tuple[float, ...]], dict]:
        """Run greedy nearest-neighbour multi-goal planning.

        Returns:
            (concatenated_path, info_dict)
        """
        t0 = time.perf_counter()
        order: List[int] = [0]  # index 0 = start
        current = self._start
        remaining = list(range(len(self._goals)))  # indices into self._goals

        segment_paths: List[List[Tuple[float, ...]]] = []
        segment_infos: List[dict] = []

        while remaining:
            # Evaluate all remaining goals from current position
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
                # No remaining goal is reachable
                info = self._failed_info(order, segment_infos, time.perf_counter() - t0)
                return [], info

            order.append(best_idx + 1)  # +1 because index 0 = start in old convention
            remaining.remove(best_idx)
            segment_paths.append(best_path)
            segment_infos.append(best_info)
            current = self._goals[best_idx]

        # Concatenate paths
        full_path, _ = self._concat_paths(segment_paths)
        info = self._build_info(order, segment_infos, time.perf_counter() - t0)
        return full_path, info

    # ------------------------------------------------------------------
    # Pairwise planning
    # ------------------------------------------------------------------

    def _plan_pair(
        self, from_pt: Tuple[float, ...], to_pt: Tuple[float, ...]
    ) -> Tuple[List[Tuple[float, ...]], dict]:
        key = (from_pt, to_pt)
        cached = self._pair_cache.get(key)
        if cached is not None:
            return cached

        planner = WindAwareRRTStar2D(self._map, from_pt, to_pt, **self._pairwise_kwargs)
        path, info = planner.plan()
        info_dict = dict(info)
        self._pair_cache[key] = (path, info_dict)
        return path, info_dict

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _concat_paths(
        self, segment_paths: List[List[Tuple[float, ...]]]
    ) -> Tuple[List[Tuple[float, ...]], int]:
        full: List[Tuple[float, ...]] = []
        for k, seg in enumerate(segment_paths):
            if k == 0:
                full.extend(seg)
            else:
                if seg:
                    full.extend(seg[1:])
        return full, len(full)

    def _build_info(self, order, segment_infos, total_time):
        totals = self._zero_metrics()
        for s in segment_infos:
            for key in totals:
                totals[key] += float(s.get(key, 0.0))
        return {
            "success": True,
            "start": self._start,
            "goal": self._goals[order[-1] - 1] if len(order) > 1 else self._start,
            "goals": self._goals,
            "tsp_order": order,
            "tsp_total_cost": totals["energy_like_cost"],
            "segment_infos": segment_infos,
            "length": totals["length"], "cost": totals["cost"],
            "energy_like_cost": totals["energy_like_cost"],
            "headwind_cost": totals["headwind_cost"],
            "crosswind_cost": totals["crosswind_cost"],
            "tailwind_credit": totals["tailwind_credit"],
            "wind_cost": totals["wind_cost"],
            "turn_cost": totals["turn_cost"],
            "flight_time": totals["flight_time"],
            "length_cost": totals["length_cost"],
            "pairwise_plan_count": len(self._pair_cache),
            "cached_pair_count": 0,
            "total_time": total_time,
        }

    def _failed_info(self, order, segment_infos, total_time):
        return {
            "success": False, "start": self._start, "goal": self._start,
            "goals": self._goals, "tsp_order": order, "tsp_total_cost": 0.0,
            "segment_infos": segment_infos,
            "length": 0.0, "cost": 0.0, "energy_like_cost": 0.0,
            "headwind_cost": 0.0, "crosswind_cost": 0.0, "tailwind_credit": 0.0,
            "wind_cost": 0.0, "turn_cost": 0.0, "flight_time": 0.0,
            "length_cost": 0.0,
            "pairwise_plan_count": len(self._pair_cache),
            "cached_pair_count": 0, "total_time": total_time,
        }

    def _zero_metrics(self) -> Dict[str, float]:
        return {
            "length": 0.0, "cost": 0.0, "energy_like_cost": 0.0,
            "headwind_cost": 0.0, "crosswind_cost": 0.0, "tailwind_credit": 0.0,
            "wind_cost": 0.0, "turn_cost": 0.0, "flight_time": 0.0,
            "length_cost": 0.0,
        }

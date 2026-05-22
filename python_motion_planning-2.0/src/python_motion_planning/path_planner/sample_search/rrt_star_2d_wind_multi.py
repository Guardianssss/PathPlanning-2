"""
@file: rrt_star_2d_wind_multi.py
@author: Claude Code
@update: 2026.5.22

Multi-Goal 2D Wind-Aware RRT* — visits a set of goal points in the order
that minimises total wind-aware composite cost.

The planner reuses ``WindAwareRRTStar2D`` internally for each directed
pair of waypoints, caches the results, solves an asymmetric open TSP
(Held-Karp DP) over the cost matrix, and concatenates the per-segment
paths into a single continuous route.
"""

import math
import time
from typing import Dict, List, Optional, Tuple, cast

import numpy as np

from python_motion_planning.common import Grid
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import (
    WindAwareRRTStar2D,
    WindAwareRRTStar2DPathInfoType,
)

# Cost for unreachable pairs in the TSP matrix.
_UNREACHABLE_COST = 1e12


class WindAwareMultiPathInfoType(WindAwareRRTStar2DPathInfoType, total=False):
    """Extended path-info dict for multi-goal planning results."""

    goals: List[Tuple[float, ...]]
    tsp_order: List[int]  # indices into goals list (1-based = self._points)
    tsp_total_cost: float
    segment_infos: List[dict]
    pairwise_plan_count: int
    cached_pair_count: int
    tsp_time: float
    pairwise_time: float


class WindAwareRRTStar2DMulti:
    """Multi-goal wind-aware 2D RRT* planner.

    Given a start location and a list of goal points, this planner:

    1. Computes directed pairwise wind-aware path costs between every
       relevant point pair by reusing ``WindAwareRRTStar2D``.
    2. Solves the asymmetric open TSP (fixed start, no return) via
       Held-Karp DP to find the optimal visiting order.
    3. Concatenates the cached per-segment paths and aggregates metrics.

    For a single goal the TSP layer is skipped entirely and the result
    of one ``WindAwareRRTStar2D`` is returned directly.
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
        # --- TSP control -------------------------------------------------
        max_tsp_size_for_brute_force: int = 8,
    ) -> None:
        if map_.dim != 2:
            raise ValueError("WindAwareRRTStar2DMulti requires a 2D Grid map.")
        if len(goals) < 1:
            raise ValueError("At least one goal is required.")

        self._map = map_

        # Index 0 = start, indices 1..n = goals
        self._points: List[Tuple[float, ...]] = [start] + list(goals)

        # Cache: (from_idx, to_idx) -> (path, info_dict)
        self._pair_cache: Dict[Tuple[int, int], Tuple[List[Tuple[float, ...]], dict]] = {}

        # Bundle all forwarding kwargs for WindAwareRRTStar2D
        self._pairwise_kwargs = {
            "max_sample_step": max_sample_step,
            "max_dist": max_dist,
            "goal_sample_rate": goal_sample_rate,
            "rewire_radius": rewire_radius,
            "length_weight": length_weight,
            "headwind_weight": headwind_weight,
            "crosswind_weight": crosswind_weight,
            "tailwind_credit_weight": tailwind_credit_weight,
            "turn_weight": turn_weight,
            "cruise_speed": cruise_speed,
            "min_ground_speed": min_ground_speed,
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
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __str__(self) -> str:
        return f"Wind-Aware RRT* 2D Multi-Goal ({len(self._points) - 1} goals)"

    def plan(self) -> Tuple[List[Tuple[float, ...]], WindAwareMultiPathInfoType]:
        """Run multi-goal planning.

        Returns:
            (concatenated_path, multi_info) — the path visits goals in the
            TSP-optimal order, and *multi_info* carries per-segment and
            aggregated wind-cost breakdowns.
        """
        n_goals = len(self._points) - 1
        t0 = time.perf_counter()

        # --- single-goal fast path ---
        if n_goals == 1:
            path, seg_info = self._plan_pair(0, 1)
            info = self._build_multi_info(
                [0, 1], [seg_info], time.perf_counter() - t0, 0.0, 1, 0
            )
            if seg_info.get("success"):
                info["success"] = True
            return path, info

        # --- compute directed cost matrix ---
        cost_matrix, pair_count, cache_hits = self._compute_cost_matrix()
        pairwise_time = time.perf_counter() - t0

        # --- solve asymmetric open TSP ---
        tsp_t0 = time.perf_counter()
        order, tsp_total_cost = self._solve_asymmetric_tsp(cost_matrix)
        tsp_time = time.perf_counter() - tsp_t0

        if not order:
            # No feasible tour — return failure info
            info = self._failed_info()
            info["pairwise_plan_count"] = pair_count
            info["cached_pair_count"] = cache_hits
            info["pairwise_time"] = pairwise_time
            info["tsp_time"] = tsp_time
            info["total_time"] = time.perf_counter() - t0
            return [], info

        # --- concatenate paths in TSP order ---
        full_path, segment_infos = self._concatenate_paths(order)

        info = self._build_multi_info(
            order, segment_infos,
            time.perf_counter() - t0, tsp_time, pair_count, cache_hits
        )
        info["success"] = True
        info["tsp_total_cost"] = tsp_total_cost
        return full_path, info

    # ------------------------------------------------------------------
    # Pairwise planning & caching
    # ------------------------------------------------------------------

    def _plan_pair(
        self, from_idx: int, to_idx: int
    ) -> Tuple[List[Tuple[float, ...]], dict]:
        """Return the wind-aware path and info dict for a directed pair.

        Results are cached in ``self._pair_cache`` keyed by (from, to).
        """
        key = (from_idx, to_idx)
        cached = self._pair_cache.get(key)
        if cached is not None:
            return cached

        planner = WindAwareRRTStar2D(
            self._map,
            self._points[from_idx],
            self._points[to_idx],
            **self._pairwise_kwargs,
        )
        path, info = planner.plan()
        info_dict = dict(info)
        self._pair_cache[key] = (path, info_dict)
        return path, info_dict

    def _compute_cost_matrix(self) -> Tuple[np.ndarray, int, int]:
        """Build the directed wind-cost matrix.

        Returns:
            cost_matrix:  shape (N, N) where N = 1 + len(goals).
                          cost[i][j] = energy_like_cost from point i to j,
                          or _UNREACHABLE_COST if infeasible.
            pair_count:  number of pairwise plans actually executed
                         (cache misses).
            cache_hits:  number served from cache.
        """
        N = len(self._points)
        matrix = np.full((N, N), _UNREACHABLE_COST, dtype=float)
        pair_count = 0
        cache_hits = 0

        for i in range(N):
            for j in range(N):
                if i == j:
                    matrix[i][j] = 0.0
                    continue
                # We only need i=0→j and i≥1→j≥1; skip j=0 (no return to start)
                if j == 0:
                    continue

                key = (i, j)
                if key in self._pair_cache:
                    cache_hits += 1
                    _, info = self._pair_cache[key]
                else:
                    pair_count += 1
                    _, info = self._plan_pair(i, j)

                if info.get("success"):
                    matrix[i][j] = float(info.get("energy_like_cost", _UNREACHABLE_COST))

        return matrix, pair_count, cache_hits

    # ------------------------------------------------------------------
    # Asymmetric open TSP (Held-Karp DP)
    # ------------------------------------------------------------------

    def _solve_asymmetric_tsp(
        self, cost_matrix: np.ndarray
    ) -> Tuple[List[int], float]:
        """Solve the asymmetric open TSP via Held-Karp DP.

        Open tour: fixed start at node 0, visit every other node exactly
        once, do NOT return to start.

        Returns:
            order: list of node indices starting with 0, e.g. [0, 3, 1, 2].
            total_cost: sum of directed edge costs along the tour.
            If no feasible tour exists, returns ([], inf).
        """
        N = cost_matrix.shape[0]
        if N <= 1:
            return [0], 0.0

        size = 1 << N
        dp = np.full((size, N), np.inf, dtype=float)
        parent = np.full((size, N), -1, dtype=np.int32)

        dp[1][0] = 0.0  # mask=0001, at node 0

        for mask in range(size):
            if not (mask & 1):  # start node must always be visited
                continue
            for last in range(N):
                cur = dp[mask][last]
                if cur >= _UNREACHABLE_COST * 0.5:
                    continue
                if not (mask & (1 << last)):
                    continue
                for nxt in range(N):
                    if mask & (1 << nxt):
                        continue
                    edge_cost = cost_matrix[last][nxt]
                    if edge_cost >= _UNREACHABLE_COST * 0.5:
                        continue
                    new_mask = mask | (1 << nxt)
                    cand = cur + edge_cost
                    if cand < dp[new_mask][nxt]:
                        dp[new_mask][nxt] = cand
                        parent[new_mask][nxt] = last

        full_mask = size - 1
        best_last = int(np.argmin(dp[full_mask]))
        best_cost = float(dp[full_mask][best_last])

        if best_cost >= _UNREACHABLE_COST * 0.5:
            return [], float("inf")

        # Reconstruct order
        order: List[int] = []
        mask = full_mask
        last = best_last
        while last != -1:
            order.append(last)
            prev = int(parent[mask][last])
            mask ^= (1 << last)
            last = prev
        order.reverse()
        return order, best_cost

    # ------------------------------------------------------------------
    # Path concatenation
    # ------------------------------------------------------------------

    def _concatenate_paths(
        self, order: List[int]
    ) -> Tuple[List[Tuple[float, ...]], List[dict]]:
        """Stitch cached per-segment paths into one continuous path.

        Returns:
            full_path: all points in visit order (junction points appear once).
            segment_infos: per-segment info dicts from the pairwise planners.
        """
        full_path: List[Tuple[float, ...]] = []
        segment_infos: List[dict] = []

        for k in range(len(order) - 1):
            from_idx = order[k]
            to_idx = order[k + 1]
            seg_path, seg_info = self._pair_cache[(from_idx, to_idx)]

            if k == 0:
                full_path.extend(seg_path)
            else:
                # Skip duplicate junction point
                if seg_path:
                    full_path.extend(seg_path[1:])

            segment_infos.append(seg_info)

        return full_path, segment_infos

    # ------------------------------------------------------------------
    # Info builders
    # ------------------------------------------------------------------

    def _build_multi_info(
        self,
        order: List[int],
        segment_infos: List[dict],
        total_time: float,
        tsp_time: float,
        pair_count: int,
        cache_hits: int,
    ) -> WindAwareMultiPathInfoType:
        """Aggregate per-segment metrics into the multi-goal info dict."""
        totals = self._zero_metrics()
        for s in segment_infos:
            for key in totals:
                totals[key] += float(s.get(key, 0.0))

        info = cast(WindAwareMultiPathInfoType, {
            "success": True,
            "start": self._points[0],
            "goal": self._points[order[-1]] if len(order) > 1 else self._points[0],
            "goals": self._points[1:],
            "tsp_order": order,
            "tsp_total_cost": 0.0,
            "segment_infos": segment_infos,
            "length": totals["length"],
            "cost": totals["cost"],
            "headwind_cost": totals["headwind_cost"],
            "crosswind_cost": totals["crosswind_cost"],
            "tailwind_credit": totals["tailwind_credit"],
            "wind_cost": totals["wind_cost"],
            "turn_cost": totals["turn_cost"],
            "flight_time": totals["flight_time"],
            "length_cost": totals["length_cost"],
            "energy_like_cost": totals["energy_like_cost"],
            "post_optimized": False,
            "pairwise_plan_count": pair_count,
            "cached_pair_count": cache_hits,
            "tsp_time": tsp_time,
            "pairwise_time": total_time - tsp_time,
            "total_time": total_time,
        })
        return info

    def _failed_info(self) -> WindAwareMultiPathInfoType:
        return cast(WindAwareMultiPathInfoType, {
            "success": False,
            "start": self._points[0],
            "goal": self._points[0],
            "goals": self._points[1:],
            "tsp_order": [],
            "tsp_total_cost": 0.0,
            "segment_infos": [],
            "length": 0.0,
            "cost": 0.0,
            "headwind_cost": 0.0,
            "crosswind_cost": 0.0,
            "tailwind_credit": 0.0,
            "wind_cost": 0.0,
            "turn_cost": 0.0,
            "flight_time": 0.0,
            "length_cost": 0.0,
            "energy_like_cost": 0.0,
            "post_optimized": False,
            "pairwise_plan_count": 0,
            "cached_pair_count": 0,
            "tsp_time": 0.0,
            "pairwise_time": 0.0,
            "total_time": 0.0,
        })

    def _zero_metrics(self) -> Dict[str, float]:
        return {
            "length": 0.0,
            "cost": 0.0,
            "headwind_cost": 0.0,
            "crosswind_cost": 0.0,
            "tailwind_credit": 0.0,
            "wind_cost": 0.0,
            "turn_cost": 0.0,
            "flight_time": 0.0,
            "length_cost": 0.0,
            "energy_like_cost": 0.0,
        }

"""
@file: rrt_star_uav3d_wind_enhanced.py
@author: Claude Code
@update: 2026.5.22

Enhanced 3D Wind-Aware UAV RRT* — ports the three innovations from the
2D ``WindAwareRRTStar2D`` to 3D:

  1. Wind-aware sampling bias — 3D favorability grid biases samples toward
     regions where wind aligns with the start->goal direction.
  2. Gradient-adaptive wind sampling — fine queries near wind boundaries,
     coarse in uniform flow.
  3. Wind-aware lateral adjustment — after shortcut + flatten, perturb each
     waypoint within a sphere to reduce wind cost locally.
"""

import math
import random
from typing import Dict, List, Optional, Tuple, cast

import numpy as np

from python_motion_planning.common import Grid, Node
from python_motion_planning.path_planner.sample_search.rrt_star_uav3d_wind import (
    RRTStarUAV3DWind,
    WindUAVRRTStar3DPathInfoType,
)

# ---------------------------------------------------------------------------
# 3D adaptive wind sampling helpers
# ---------------------------------------------------------------------------


def _wind_at_point_3d(map_: Grid, point: Tuple[float, ...], map_frame: bool = True) -> np.ndarray:
    if not map_.has_wind_field():
        return np.zeros(3, dtype=float)
    return np.asarray(map_.wind_at_point(point, map_frame=map_frame), dtype=float)


def _wind_along_segment_adaptive_3d(
    map_: Grid,
    p1: Tuple[float, ...],
    p2: Tuple[float, ...],
    base_step: float = 2.0,
    gradient_threshold: float = 0.40,
    max_depth: int = 4,
    map_frame: bool = True,
    counter: Optional[List[int]] = None,
) -> np.ndarray:
    """Gradient-adaptive average wind along a 3D segment (trapezoidal weighting)."""
    start = np.asarray(p1 if map_frame else map_.world_to_map(p1, discrete=False), dtype=float)
    end = np.asarray(p2 if map_frame else map_.world_to_map(p2, discrete=False), dtype=float)
    seg_length = float(np.linalg.norm(end - start))
    if seg_length <= 1e-9:
        if counter is not None:
            counter[0] += 1
        return _wind_at_point_3d(map_, tuple(start.tolist()), map_frame=True)

    return _adaptive_sample_3d_recursive(
        map_, start, end, 0, max_depth, seg_length, base_step, gradient_threshold, counter
    )


def _adaptive_sample_3d_recursive(
    map_: Grid,
    a: np.ndarray,
    b: np.ndarray,
    depth: int,
    max_depth: int,
    seg_length: float,
    base_step: float,
    gradient_threshold: float,
    counter: Optional[List[int]],
) -> np.ndarray:
    w_a = _wind_at_point_3d(map_, tuple(a.tolist()), map_frame=True)
    w_b = _wind_at_point_3d(map_, tuple(b.tolist()), map_frame=True)
    if counter is not None:
        counter[0] += 2

    half_len = seg_length * 0.5
    if seg_length <= base_step or depth >= max_depth or float(np.linalg.norm(w_b - w_a)) <= gradient_threshold:
        return (w_a + w_b) * 0.5

    mid = (a + b) * 0.5
    w_left = _adaptive_sample_3d_recursive(map_, a, mid, depth + 1, max_depth, half_len, base_step, gradient_threshold, counter)
    w_right = _adaptive_sample_3d_recursive(map_, mid, b, depth + 1, max_depth, half_len, base_step, gradient_threshold, counter)
    return (w_left + w_right) * 0.5


def _wind_along_segment_uniform_3d(
    map_: Grid,
    p1: Tuple[float, ...],
    p2: Tuple[float, ...],
    sample_step: float = 2.0,
    map_frame: bool = True,
    counter: Optional[List[int]] = None,
) -> np.ndarray:
    """Uniform-step average wind along a 3D segment (fallback)."""
    start = np.asarray(p1 if map_frame else map_.world_to_map(p1, discrete=False), dtype=float)
    end = np.asarray(p2 if map_frame else map_.world_to_map(p2, discrete=False), dtype=float)
    length = float(np.linalg.norm(end - start))
    if length <= 1e-9:
        if counter is not None:
            counter[0] += 1
        return _wind_at_point_3d(map_, tuple(start.tolist()), map_frame=True)
    steps = max(2, int(math.ceil(length / max(sample_step, 1e-6))))
    winds = []
    for i in range(steps + 1):
        pt = start + (end - start) * (i / steps)
        winds.append(_wind_at_point_3d(map_, tuple(pt.tolist()), map_frame=True))
    if counter is not None:
        counter[0] += len(winds)
    return np.mean(np.asarray(winds, dtype=float), axis=0)


# ---------------------------------------------------------------------------
# Enhanced 3D Wind-Aware UAV RRT*
# ---------------------------------------------------------------------------


class RRTStarUAV3DWindEnhanced(RRTStarUAV3DWind):
    """3D wind-aware UAV RRT* with sampling bias, adaptive queries, and
    wind-aware lateral post-processing.

    Extends ``RRTStarUAV3DWind`` (which already provides wind-cost edge
    metrics and inherits shortcut + flatten post-processing from
    ``UAVRRTStar3D``).  The three innovations added here are:

    1. **Wind-aware sampling bias** — a low-resolution 3D favorability map
       biases random samples toward tailwind regions.
    2. **Gradient-adaptive wind sampling** — edge wind is estimated by
       adaptively subdividing the segment; finer near wind boundaries.
    3. **Wind-aware lateral adjustment** — after shortcut + flatten,
       each interior waypoint is perturbed within a small sphere to
       further reduce local wind cost.
    """

    def __init__(
        self,
        *args,
        # Innovation #1 — sampling bias
        use_wind_aware_sample: bool = True,
        wind_aware_sample_rate: float = 0.35,
        favorability_stride: Tuple[int, int, int] = (8, 8, 6),
        # Innovation #3 — adaptive wind sampling
        use_adaptive_wind_sampling: bool = True,
        wind_base_step: float = 2.0,
        wind_gradient_threshold: float = 0.40,
        wind_max_refine_depth: int = 4,
        # Innovation #6 — wind-aware post-processing additions
        wind_post_optimize: bool = True,
        lateral_adjust_radius: float = 3.0,
        lateral_adjust_samples: int = 12,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        # Innovation #1
        self.use_wind_aware_sample = use_wind_aware_sample
        self.wind_aware_sample_rate = wind_aware_sample_rate
        self.favorability_stride = favorability_stride
        self._favorability_grid: Optional[np.ndarray] = None

        # Innovation #3
        self.use_adaptive_wind_sampling = use_adaptive_wind_sampling
        self.wind_base_step = wind_base_step
        self.wind_gradient_threshold = wind_gradient_threshold
        self.wind_max_refine_depth = wind_max_refine_depth

        # Innovation #6
        self.wind_post_optimize = wind_post_optimize
        self.lateral_adjust_radius = lateral_adjust_radius
        self.lateral_adjust_samples = lateral_adjust_samples

        # Internal counters
        self._total_wind_queries: int = 0
        self._total_wind_samples: int = 0

    def __str__(self) -> str:
        return "Enhanced Wind-Aware UAV RRT* 3D"

    # ------------------------------------------------------------------
    # Plan (override to build favorability grid + run wind post-process)
    # ------------------------------------------------------------------

    def plan(self):
        self._build_favorability_grid()
        self._total_wind_queries = 0
        self._total_wind_samples = 0
        return super().plan()

    # ------------------------------------------------------------------
    # Innovation #1: 3D wind-aware sampling bias
    # ------------------------------------------------------------------

    def _build_favorability_grid(self) -> None:
        """Pre-compute a low-resolution 3D favorability heatmap over free space.

        favorability = dot(wind_vector, direction_start_to_goal) / (|wind| + eps)

        Positive = tailwind region, negative = headwind region.
        """
        if not self.use_wind_aware_sample or not self.map_.has_wind_field():
            self._favorability_grid = None
            return

        start = np.asarray(self.start, dtype=float)
        goal = np.asarray(self.goal, dtype=float)
        goal_dir = goal - start
        goal_dir_norm = float(np.linalg.norm(goal_dir))
        if goal_dir_norm < 1e-9:
            self._favorability_grid = None
            return
        goal_unit = goal_dir / goal_dir_norm

        sx, sy, sz = self.favorability_stride
        x_bounds = self.map_.bounds[0]
        y_bounds = self.map_.bounds[1]
        z_bounds = self.map_.bounds[2]
        nx = max(2, int((x_bounds[1] - x_bounds[0]) / sx))
        ny = max(2, int((y_bounds[1] - y_bounds[0]) / sy))
        nz = max(2, int((z_bounds[1] - z_bounds[0]) / sz))

        self._favorability_cells: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], float]] = []

        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    cx = x_bounds[0] + (ix + 0.5) * sx
                    cy = y_bounds[0] + (iy + 0.5) * sy
                    cz = z_bounds[0] + (iz + 0.5) * sz
                    pm = self.map_.world_to_map((cx, cy, cz), discrete=True)
                    if not self.map_.within_bounds(pm) or self.map_.type_map[pm] != 0:
                        continue
                    w = self.map_.wind_at_point((cx, cy, cz), map_frame=False)
                    w_norm = float(np.linalg.norm(w))
                    if w_norm < 0.05:
                        favorability = 0.0
                    else:
                        favorability = float(np.dot(w, goal_unit)) / (w_norm + 0.01)
                    x0 = x_bounds[0] + ix * sx
                    x1 = x0 + sx
                    y0 = y_bounds[0] + iy * sy
                    y1 = y0 + sy
                    z0 = z_bounds[0] + iz * sz
                    z1 = z0 + sz
                    self._favorability_cells.append(((x0, x1), (y0, y1), (z0, z1), favorability))

    def _sample_from_favorability(self) -> Tuple[float, float, float]:
        """Sample a 3D point from favorability-weighted cells."""
        if not self._favorability_cells:
            return self._sample_uniform_point()

        weights = np.asarray([max(0.05, f + 1.0) for _, _, _, f in self._favorability_cells], dtype=float)
        total = float(weights.sum())
        if total <= 1e-9:
            return self._sample_uniform_point()

        probs = weights / total
        idx = int(np.random.choice(len(self._favorability_cells), p=probs))
        (x0, x1), (y0, y1), (z0, z1), _ = self._favorability_cells[idx]
        x = random.uniform(x0, x1)
        y = random.uniform(y0, y1)
        z = random.uniform(z0, z1)
        return (x, y, z)

    def _generate_random_node(self) -> Node:
        if random.random() < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)

        selector = random.random()
        if selector < self.low_altitude_sample_rate:
            point = self._sample_low_altitude_point()
        elif selector < self.low_altitude_sample_rate + self.corridor_sample_rate:
            point = self._sample_corridor_point()
        elif (
            self.use_wind_aware_sample
            and selector < self.low_altitude_sample_rate + self.corridor_sample_rate + self.wind_aware_sample_rate
            and self.map_.has_wind_field()
            and self._favorability_cells
        ):
            point = self._sample_from_favorability()
        else:
            point = self._sample_uniform_point()

        if self.discrete:
            point = self.map_.point_float_to_int(point)
        return Node(point, None, 0, 0)

    # ------------------------------------------------------------------
    # Innovation #3: gradient-adaptive wind sampling in edge metrics
    # ------------------------------------------------------------------

    def _average_wind_for_segment(self, p1: Tuple[float, ...], p2: Tuple[float, ...]) -> np.ndarray:
        """Override: use adaptive (or uniform-fallback) winding sampling."""
        if not self.map_.has_wind_field():
            return np.zeros(3, dtype=float)

        qcount: List[int] = [0]
        if self.use_adaptive_wind_sampling:
            avg = _wind_along_segment_adaptive_3d(
                self.map_, p1, p2,
                base_step=self.wind_base_step,
                gradient_threshold=self.wind_gradient_threshold,
                max_depth=self.wind_max_refine_depth,
                counter=qcount,
            )
        else:
            avg = _wind_along_segment_uniform_3d(
                self.map_, p1, p2,
                sample_step=self.wind_base_step,
                counter=qcount,
            )
        self._total_wind_queries += qcount[0]
        self._total_wind_samples += 1
        return avg

    # ------------------------------------------------------------------
    # Innovation #6: wind-aware lateral adjustment
    # ------------------------------------------------------------------

    def _finalize_path(
        self,
        raw_path: List[Tuple[float, ...]],
        raw_info: WindUAVRRTStar3DPathInfoType,
    ) -> Tuple[List[Tuple[float, ...]], WindUAVRRTStar3DPathInfoType]:
        path = list(raw_path)
        if self.post_optimize:
            path = self._optimize_low_altitude_path(path)
        if self.wind_post_optimize and self.map_.has_wind_field() and len(path) > 2:
            path = self._wind_lateral_adjust_3d(path)
            path = self._deduplicate_path(path)
        info = self._recompute_metrics(path, raw_path, raw_info)
        return path, info

    def _wind_lateral_adjust_3d(self, path: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
        """For each interior point, try small XYZ perturbations.

        Perturbation is accepted if it stays in free space, connects to
        neighbors without collision, and reduces the local 3-point
        wind-aware cost.
        """
        if len(path) <= 2:
            return path

        adjusted = [path[0]]
        for idx in range(1, len(path) - 1):
            prev_point = adjusted[-1]
            current = np.asarray(path[idx], dtype=float)
            next_point = np.asarray(path[idx + 1], dtype=float)
            best_point = tuple(current.tolist())
            best_cost = self._path_cost([prev_point, best_point, tuple(next_point.tolist())])

            # Fibonacci-sphere samples
            n = self.lateral_adjust_samples
            for s in range(n):
                phi = math.acos(1.0 - 2.0 * (s + 0.5) / n)
                theta = math.pi * (1.0 + math.sqrt(5.0)) * s
                for r_factor in (0.5, 1.0):
                    r = self.lateral_adjust_radius * r_factor
                    dx = r * math.sin(phi) * math.cos(theta)
                    dy = r * math.sin(phi) * math.sin(theta)
                    dz = r * math.cos(phi)
                    cx, cy, cz = float(current[0] + dx), float(current[1] + dy), float(current[2] + dz)
                    candidate = (cx, cy, cz)
                    pm = self.map_.point_float_to_int(candidate)
                    if not self.map_.within_bounds(pm) or not self.map_.is_expandable(pm):
                        continue
                    if not self._segment_is_free(prev_point, candidate):
                        continue
                    if not self._segment_is_free(candidate, tuple(next_point.tolist())):
                        continue
                    cand_cost = self._path_cost([prev_point, candidate, tuple(next_point.tolist())])
                    if cand_cost + 1e-6 < best_cost:
                        best_cost = cand_cost
                        best_point = candidate

            adjusted.append(best_point)
        adjusted.append(path[-1])
        return adjusted

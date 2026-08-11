"""Published sampling-guidance baselines for controlled two-dimensional tests."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from python_motion_planning.common import Node
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar


class InformedRRTStar2D(RRTStar):
    """Euclidean Informed RRT* with direct ellipse sampling after first solution.

    Before a solution exists, sampling is exactly the inherited RRT* policy.
    Afterwards, samples are drawn uniformly from the admissible ellipse whose
    foci are the start and goal.  This is a path-length baseline; it must not be
    presented as an informed-energy optimum in a direction-dependent wind field.
    """

    def __init__(self, *args: Any, informed_attempts: int = 100, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.map_.dim != 2:
            raise ValueError("InformedRRTStar2D requires a 2D Grid map.")
        if informed_attempts < 1:
            raise ValueError("informed_attempts must be positive.")
        self.informed_attempts = int(informed_attempts)
        self.informed_sample_count = 0
        start = np.asarray(self.start, dtype=float)
        goal = np.asarray(self.goal, dtype=float)
        axis = goal - start
        self._c_min = float(np.linalg.norm(axis))
        self._centre = 0.5 * (start + goal)
        if self._c_min <= 1e-12:
            self._rotation = np.eye(2)
        else:
            cosine, sine = axis / self._c_min
            self._rotation = np.asarray(((cosine, -sine), (sine, cosine)))

    def __str__(self) -> str:
        return "Informed RRT* 2D"

    @staticmethod
    def _unit_disk_sample() -> np.ndarray:
        angle = 2.0 * math.pi * float(np.random.random())
        radius = math.sqrt(float(np.random.random()))
        return radius * np.asarray((math.cos(angle), math.sin(angle)))

    def _informed_candidate(self, c_best: float) -> tuple[float, float] | None:
        if not math.isfinite(c_best) or c_best + 1e-9 < self._c_min:
            return None
        transverse = 0.5 * math.sqrt(max(c_best * c_best - self._c_min**2, 0.0))
        scale = np.diag((0.5 * c_best, transverse))
        upper = np.asarray(self.map_.shape, dtype=float) - 0.5
        for _ in range(self.informed_attempts):
            point = self._rotation @ scale @ self._unit_disk_sample() + self._centre
            if np.all(point >= -0.5) and np.all(point < upper):
                return float(point[0]), float(point[1])
        return None

    def _generate_random_node(self) -> Node:
        # The pre-solution branch deliberately consumes exactly the same random
        # draws as RRT*, making first-solution comparisons a strict no-op control.
        if self._tree is None or self.goal not in self._tree:
            return super()._generate_random_node()
        if random.random() < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)
        point = self._informed_candidate(float(self._tree[self.goal].g))
        if point is not None:
            self.informed_sample_count += 1
            return Node(point, None, 0, 0)
        return super()._generate_random_node()

    def plan(self):
        path, info = super().plan()
        info["informed_sample_count"] = self.informed_sample_count
        return path, info


__all__ = ["InformedRRTStar2D"]

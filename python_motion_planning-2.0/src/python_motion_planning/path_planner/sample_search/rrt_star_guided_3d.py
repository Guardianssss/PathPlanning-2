"""Published RRT* guidance baselines adapted to three-dimensional grids.

The implementations deliberately share :class:`RRTStar`'s steering, collision
checking, rewiring, stopping rule, and nearest-neighbour backend.  Only the
sampling policy changes, which makes them suitable as controlled baselines.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from python_motion_planning.common import Node
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.rrt_star_cnn_3d import (
    CNNRRTStar3D,
)


class InformedRRTStar3D(RRTStar):
    """RRT* with direct prolate-hyperspheroid sampling after first solution.

    This is the Euclidean path-length formulation of Gammell et al.  Before a
    solution exists it is exactly ordinary RRT* sampling; afterwards samples
    are drawn uniformly from the admissible 3D informed set.
    """

    def __init__(self, *args: Any, informed_attempts: int = 100, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.map_.dim != 3:
            raise ValueError("InformedRRTStar3D requires a 3D Grid map.")
        if informed_attempts < 1:
            raise ValueError("informed_attempts must be positive.")
        self.informed_attempts = int(informed_attempts)
        start = np.asarray(self.start, dtype=float)
        goal = np.asarray(self.goal, dtype=float)
        axis = goal - start
        self._c_min = float(np.linalg.norm(axis))
        self._centre = 0.5 * (start + goal)
        self._rotation = self._rotation_from_x(axis)

    def __str__(self) -> str:
        return "Informed RRT* 3D"

    @staticmethod
    def _rotation_from_x(direction: np.ndarray) -> np.ndarray:
        """Return a proper rotation mapping the x-axis onto ``direction``."""
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            return np.eye(3)
        a = np.asarray([1.0, 0.0, 0.0])
        b = direction / norm
        v = np.cross(a, b)
        cosine = float(np.dot(a, b))
        if cosine < -1.0 + 1e-12:
            return np.diag([-1.0, -1.0, 1.0])
        skew = np.asarray(
            [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
        )
        return np.eye(3) + skew + skew @ skew / (1.0 + cosine)

    @staticmethod
    def _unit_ball_sample() -> np.ndarray:
        direction = np.random.normal(size=3)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            return np.zeros(3)
        return direction / norm * float(np.random.random() ** (1.0 / 3.0))

    def _informed_candidate(self, c_best: float) -> tuple[float, ...] | None:
        if not math.isfinite(c_best) or c_best + 1e-9 < self._c_min:
            return None
        transverse = 0.5 * math.sqrt(max(c_best * c_best - self._c_min**2, 0.0))
        scale = np.diag([0.5 * c_best, transverse, transverse])
        for _ in range(self.informed_attempts):
            point = self._rotation @ scale @ self._unit_ball_sample() + self._centre
            if np.all(point >= -0.5) and np.all(
                point < np.asarray(self.map_.shape, dtype=float) - 0.5
            ):
                return tuple(float(value) for value in point)
        return None

    def _generate_random_node(self) -> Node:
        if random.random() < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)
        if self._tree is not None and self.goal in self._tree:
            point = self._informed_candidate(float(self._tree[self.goal].g))
            if point is not None:
                return Node(point, None, 0, 0)
        # Do not call RRT._generate_random_node() here: it would perform a
        # second independent goal-bias draw.  This single-draw fallback is
        # exactly ordinary RRT* sampling before the first solution.
        return self._generate_uniform_node()


class NeuralRRTStar3D(CNNRRTStar3D):
    """Neural RRT* baseline using learned global candidate ranking only.

    Unlike the complete CNN-RRT* method, this control has no handcrafted
    frontier sampler and no stagnation adaptation.  Candidate locations are
    global uniform samples scored by the same trained PatchCNN checkpoint.
    Rewiring optimizes Euclidean path length, matching the standard Neural
    RRT* baseline definition; wind/energy is evaluated externally by the
    benchmark's common metric implementation.
    """

    def __str__(self) -> str:
        return "Neural RRT* 3D"

    def _wind_cost(self, p1, p2) -> float:
        return self._euclidean(p1, p2)

    def _build_candidate_pool(self) -> list[tuple[float, ...]]:
        return [self._uniform_candidate() for _ in range(self.n_candidates)]


class APFRRTStar3D(RRTStar):
    """RRT* with probabilistic artificial-potential-field sample guidance.

    A raw global sample is displaced by goal attraction and an ESDF-gradient
    obstacle repulsion.  A non-zero raw-uniform branch is retained to avoid the
    local-minimum failure mode of a purely deterministic potential field.
    """

    def __init__(
        self,
        *args: Any,
        apf_rate: float = 0.80,
        apf_step: float = 5.0,
        attraction_gain: float = 1.0,
        repulsion_gain: float = 2.0,
        influence_radius: float = 8.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.map_.dim != 3:
            raise ValueError("APFRRTStar3D requires a 3D Grid map.")
        if not 0.0 <= apf_rate <= 1.0:
            raise ValueError("apf_rate must be in [0, 1].")
        if min(apf_step, attraction_gain, repulsion_gain, influence_radius) < 0:
            raise ValueError("APF magnitudes must be non-negative.")
        self.apf_rate = float(apf_rate)
        self.apf_step = float(apf_step)
        self.attraction_gain = float(attraction_gain)
        self.repulsion_gain = float(repulsion_gain)
        self.influence_radius = float(influence_radius)

    def __str__(self) -> str:
        return "APF-RRT* 3D"

    def _esdf_gradient(self, point: np.ndarray) -> tuple[float, np.ndarray]:
        index = np.asarray(self.map_.point_float_to_int(tuple(point)), dtype=int)
        index = np.clip(index, 0, np.asarray(self.map_.shape) - 1)
        clearance = float(self.map_.esdf[tuple(index)])
        gradient = np.zeros(3, dtype=float)
        for axis in range(3):
            lower = index.copy()
            upper = index.copy()
            lower[axis] = max(0, lower[axis] - 1)
            upper[axis] = min(self.map_.shape[axis] - 1, upper[axis] + 1)
            span = int(upper[axis] - lower[axis])
            if span:
                gradient[axis] = (
                    float(self.map_.esdf[tuple(upper)])
                    - float(self.map_.esdf[tuple(lower)])
                ) / span
        return clearance, gradient

    def _apf_candidate(self, point: np.ndarray) -> tuple[float, ...]:
        goal_delta = np.asarray(self.goal, dtype=float) - point
        goal_norm = float(np.linalg.norm(goal_delta))
        force = (
            self.attraction_gain * goal_delta / goal_norm
            if goal_norm > 1e-12
            else np.zeros(3)
        )
        clearance, gradient = self._esdf_gradient(point)
        gradient_norm = float(np.linalg.norm(gradient))
        if 1e-6 < clearance < self.influence_radius and gradient_norm > 1e-12:
            magnitude = self.repulsion_gain * (
                1.0 / clearance - 1.0 / self.influence_radius
            ) / (clearance * clearance)
            force += magnitude * gradient / gradient_norm
        force_norm = float(np.linalg.norm(force))
        if force_norm > 1e-12:
            point = point + self.apf_step * force / force_norm
        point = np.clip(point, -0.49, np.asarray(self.map_.shape, dtype=float) - 0.51)
        return tuple(float(value) for value in point)

    def _generate_random_node(self) -> Node:
        if random.random() < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)
        point = np.asarray(
            [random.uniform(-0.5, size - 0.5) for size in self.map_.shape],
            dtype=float,
        )
        if random.random() < self.apf_rate:
            return Node(self._apf_candidate(point), None, 0, 0)
        return Node(tuple(float(value) for value in point), None, 0, 0)


__all__ = ["InformedRRTStar3D", "NeuralRRTStar3D", "APFRRTStar3D"]

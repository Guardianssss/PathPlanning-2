"""Analytical wind-cone guidance for energy-aware three-dimensional RRT*.

This baseline is a controlled 3D wind-field adaptation inspired by the local
directional-cone idea used in OCRRT*.  It is intentionally not presented as an
exact reproduction: the target direction, local tail-wind direction, and ESDF
clearance gradient define a proposal cone around a tree frontier.  Expansion,
collision checking, rewiring, stopping, and the energy objective remain those
of the repository's RRT* implementation.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from python_motion_planning.common import Node
from python_motion_planning.common.wind.uav_energy_3d import (
    DEFAULT_UAV_ENERGY_MODEL_3D,
    UAV3DEnergyModel,
)
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar


class WindConeRRTStar3D(RRTStar):
    """Energy-RRT* with an analytical local wind/goal/clearance cone."""

    def __init__(
        self,
        *args: Any,
        energy_model: UAV3DEnergyModel | None = None,
        cone_rate: float = 0.80,
        cone_half_angle_deg: float = 35.0,
        cone_min_distance: float | None = None,
        cone_max_distance: float | None = None,
        goal_weight: float = 1.0,
        wind_weight: float = 0.75,
        clearance_weight: float = 0.50,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.map_.dim != 3:
            raise ValueError("WindConeRRTStar3D requires a 3D Grid map.")
        if not 0.0 <= cone_rate <= 1.0 - self.goal_sample_rate:
            raise ValueError("cone_rate and goal_sample_rate must sum to at most 1.")
        if not 0.0 < cone_half_angle_deg < 90.0:
            raise ValueError("cone_half_angle_deg must be in (0, 90).")
        if min(goal_weight, wind_weight, clearance_weight) < 0.0:
            raise ValueError("direction weights must be non-negative.")
        if goal_weight + wind_weight + clearance_weight <= 0.0:
            raise ValueError("at least one direction weight must be positive.")

        self.energy_model = energy_model or DEFAULT_UAV_ENERGY_MODEL_3D
        self.cone_rate = float(cone_rate)
        self.cone_half_angle = math.radians(float(cone_half_angle_deg))
        self.cone_min_distance = float(
            cone_min_distance if cone_min_distance is not None else self.max_dist
        )
        self.cone_max_distance = float(
            cone_max_distance if cone_max_distance is not None else 4.0 * self.max_dist
        )
        if not 0.0 < self.cone_min_distance <= self.cone_max_distance:
            raise ValueError("cone distances must satisfy 0 < min <= max.")
        self.goal_weight = float(goal_weight)
        self.wind_weight = float(wind_weight)
        self.clearance_weight = float(clearance_weight)

    def __str__(self) -> str:
        return "Wind-Cone-RRT* 3D"

    def _edge_cost(self, p1, p2) -> float:
        return self.energy_model.edge_energy(p1, p2, self.map_)

    @staticmethod
    def _unit(vector: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-12 else np.zeros(3, dtype=float)

    def _frontier_points(self) -> list[tuple[float, ...]]:
        if not self._tree:
            return [self.start]
        parents = {
            node.parent for node in self._tree.values() if node.parent is not None
        }
        leaves = [
            point for point in self._tree if point not in parents and point != self.goal
        ]
        return leaves or list(self._tree)

    def _select_frontier(self) -> np.ndarray:
        frontiers = self._frontier_points()
        distances = np.asarray(
            [np.linalg.norm(np.asarray(point) - np.asarray(self.goal)) for point in frontiers],
            dtype=float,
        )
        scale = max(4.0 * self.max_dist, 1.0)
        weights = np.exp(-(distances - distances.min()) / scale) + 0.05
        weights /= weights.sum()
        index = int(np.random.choice(len(frontiers), p=weights))
        return np.asarray(frontiers[index], dtype=float)

    def _clearance_gradient(self, point: np.ndarray) -> np.ndarray:
        index = np.asarray(self.map_.point_float_to_int(tuple(point)), dtype=int)
        index = np.clip(index, 0, np.asarray(self.map_.shape) - 1)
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
        return self._unit(gradient)

    def _cone_axis(self, anchor: np.ndarray) -> np.ndarray:
        goal_direction = self._unit(np.asarray(self.goal, dtype=float) - anchor)
        wind_direction = self._unit(
            np.asarray(self.map_.wind_at_point(tuple(anchor)), dtype=float)
        )
        clearance_direction = self._clearance_gradient(anchor)
        combined = (
            self.goal_weight * goal_direction
            + self.wind_weight * wind_direction
            + self.clearance_weight * clearance_direction
        )
        axis = self._unit(combined)
        return axis if np.any(axis) else goal_direction

    @staticmethod
    def _orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        reference = np.asarray([0.0, 0.0, 1.0])
        if abs(float(np.dot(axis, reference))) > 0.9:
            reference = np.asarray([0.0, 1.0, 0.0])
        first = np.cross(axis, reference)
        first /= max(float(np.linalg.norm(first)), 1e-12)
        second = np.cross(first, axis)
        return first, second

    def _sample_cone_direction(self, axis: np.ndarray) -> np.ndarray:
        first, second = self._orthonormal_basis(axis)
        cosine = random.uniform(math.cos(self.cone_half_angle), 1.0)
        sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
        azimuth = random.uniform(0.0, 2.0 * math.pi)
        return (
            cosine * axis
            + sine * math.cos(azimuth) * first
            + sine * math.sin(azimuth) * second
        )

    def _cone_candidate(self) -> tuple[float, ...]:
        anchor = self._select_frontier()
        axis = self._cone_axis(anchor)
        if not np.any(axis):
            return self._global_candidate()
        distance = random.uniform(self.cone_min_distance, self.cone_max_distance)
        point = anchor + distance * self._sample_cone_direction(axis)
        upper = np.asarray(self.map_.shape, dtype=float) - 0.51
        return tuple(float(value) for value in np.clip(point, -0.49, upper))

    def _global_candidate(self) -> tuple[float, ...]:
        return tuple(
            random.uniform(-0.5, self.map_.shape[dimension] - 0.5)
            for dimension in range(self.dim)
        )

    def _generate_random_node(self) -> Node:
        draw = random.random()
        if draw < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)
        if draw < self.goal_sample_rate + self.cone_rate:
            return Node(self._cone_candidate(), None, 0, 0)
        return Node(self._global_candidate(), None, 0, 0)


__all__ = ["WindConeRRTStar3D"]

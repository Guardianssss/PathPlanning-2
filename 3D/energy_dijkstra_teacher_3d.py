"""Minimum-energy teacher on a finite directed 26-neighbour 3D grid."""

from __future__ import annotations

import heapq
from itertools import combinations

import numpy as np

from python_motion_planning.common import Node
from python_motion_planning.common.wind.uav_energy_3d import (
    DEFAULT_UAV_ENERGY_MODEL_3D, UAV3DEnergyModel,
)
from python_motion_planning.path_planner.graph_search.dijkstra import Dijkstra


class EnergyDijkstraTeacher3D(Dijkstra):
    def __init__(self, *args, energy_model: UAV3DEnergyModel | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.map_.dim != 3:
            raise ValueError("EnergyDijkstraTeacher3D requires a 3D Grid.")
        self.energy_model = energy_model or DEFAULT_UAV_ENERGY_MODEL_3D

    def __str__(self) -> str:
        return "Energy Dijkstra Teacher 3D"

    def get_cost(self, p1, p2) -> float:
        return self.energy_model.edge_energy(p1, p2, self.map_)

    def _neighbors(self, node):
        offsets = self.map_._diagonal_offsets if self.diagonal else self.map_._orthogonal_offsets
        source = node.current
        for offset in offsets:
            neighbor = node + offset
            target = neighbor.current
            if not self.map_.is_expandable(target, source):
                continue
            differences = [target[d] - source[d] for d in range(3)]
            moved = [(dimension, step) for dimension, step in enumerate(differences) if step]
            if self.diagonal and len(moved) > 1:
                intermediates_clear = True
                for subset_size in range(1, len(moved)):
                    for subset in combinations(moved, subset_size):
                        intermediate = list(source)
                        for dimension, step in subset:
                            intermediate[dimension] += step
                        if not self.map_.is_expandable(tuple(intermediate)):
                            intermediates_clear = False
                            break
                    if not intermediates_clear:
                        break
                if not intermediates_clear:
                    continue
            yield neighbor

    def plan(self):
        queue = [Node(self.start, None, 0.0, 0.0)]
        closed = {}
        while queue:
            node = heapq.heappop(queue)
            if node.current in closed:
                continue
            if node.current == self.goal:
                closed[node.current] = node
                path, length, _ = self.extract_path(closed)
                cost = self.energy_model.path_energy(path, self.map_)
                if abs(cost - node.g) > 1e-8 * max(1.0, cost):
                    raise RuntimeError("Teacher g-cost and reconstructed energy disagree.")
                return path, {
                    "success": True, "start": self.start, "goal": self.goal,
                    "length": length, "cost": cost, "expand": closed,
                    "optimality_scope": "finite_directed_26_neighbor_grid_graph",
                }
            for neighbor in self._neighbors(node):
                if neighbor.current in closed:
                    continue
                neighbor.g = node.g + self.get_cost(node.current, neighbor.current)
                neighbor.h = 0.0
                heapq.heappush(queue, neighbor)
            closed[node.current] = node
        self.failed_info[1]["expand"] = closed
        return self.failed_info


class EnergyAStarTeacher3D(EnergyDijkstraTeacher3D):
    """Exact energy teacher accelerated by a conservative admissible bound."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        dense_wind = getattr(self.map_, "_dense_wind_3d", None)
        max_wind = (
            float(np.linalg.norm(np.asarray(dense_wind), axis=-1).max())
            if dense_wind is not None else 0.0
        )
        model = self.energy_model
        maximum_possible_ground_speed = max(
            model.min_ground_speed_m_s,
            model.cruise_speed_m_s + max_wind,
        )
        self._minimum_aero_energy_per_meter = (
            model.drag_factor * model.cruise_speed_m_s**3
            / maximum_possible_ground_speed
        )

    def __str__(self) -> str:
        return "Energy A* Teacher 3D"

    def _heuristic(self, point) -> float:
        point_array = np.asarray(point, dtype=float)
        goal = np.asarray(self.goal, dtype=float)
        distance_bound = (
            self._minimum_aero_energy_per_meter
            * float(np.linalg.norm(goal - point_array))
        )
        climb_bound = self.energy_model.climb_energy_per_meter * max(
            0.0, float(goal[2] - point_array[2])
        )
        return distance_bound + climb_bound

    def plan(self):
        queue = [Node(self.start, None, 0.0, self._heuristic(self.start))]
        closed = {}
        while queue:
            node = heapq.heappop(queue)
            if node.current in closed:
                continue
            if node.current == self.goal:
                closed[node.current] = node
                path, length, _ = self.extract_path(closed)
                cost = self.energy_model.path_energy(path, self.map_)
                if abs(cost - node.g) > 1e-8 * max(1.0, cost):
                    raise RuntimeError("Teacher g-cost and reconstructed energy disagree.")
                return path, {
                    "success": True,
                    "start": self.start,
                    "goal": self.goal,
                    "length": length,
                    "cost": cost,
                    "expand": closed,
                    "optimality_scope": "finite_directed_26_neighbor_grid_graph",
                }
            for neighbor in self._neighbors(node):
                if neighbor.current in closed:
                    continue
                neighbor.g = node.g + self.get_cost(node.current, neighbor.current)
                neighbor.h = self._heuristic(neighbor.current)
                heapq.heappush(queue, neighbor)
            closed[node.current] = node
        self.failed_info[1]["expand"] = closed
        return self.failed_info


class DistanceAStarTeacher3D(EnergyDijkstraTeacher3D):
    """Shortest collision-free path with the same 26-neighbour graph rules.

    This is the geometry-only baseline for dataset quality auditing.  Reusing
    ``_neighbors`` is important: otherwise diagonal corner cutting could make
    the baseline graph different from the energy teacher graph.
    """

    def __str__(self) -> str:
        return "Distance A* Teacher 3D"

    @staticmethod
    def get_cost(p1, p2) -> float:
        return float(np.linalg.norm(np.asarray(p2, dtype=float) - p1))

    def _heuristic(self, point) -> float:
        return float(np.linalg.norm(np.asarray(self.goal, dtype=float) - point))

    def plan(self):
        queue = [Node(self.start, None, 0.0, self._heuristic(self.start))]
        closed = {}
        while queue:
            node = heapq.heappop(queue)
            if node.current in closed:
                continue
            if node.current == self.goal:
                closed[node.current] = node
                path, length, _ = self.extract_path(closed)
                return path, {
                    "success": True,
                    "start": self.start,
                    "goal": self.goal,
                    "length": length,
                    "cost": length,
                    "expand": closed,
                    "optimality_scope": "finite_26_neighbor_grid_graph",
                }
            for neighbor in self._neighbors(node):
                if neighbor.current in closed:
                    continue
                neighbor.g = node.g + self.get_cost(node.current, neighbor.current)
                neighbor.h = self._heuristic(neighbor.current)
                heapq.heappush(queue, neighbor)
            closed[node.current] = node
        self.failed_info[1]["expand"] = closed
        return self.failed_info


__all__ = [
    "DistanceAStarTeacher3D",
    "EnergyAStarTeacher3D",
    "EnergyDijkstraTeacher3D",
]

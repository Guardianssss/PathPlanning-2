"""Minimum-energy teacher on a finite directed 26-neighbour 3D grid."""

from __future__ import annotations

import heapq
from itertools import combinations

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


__all__ = ["EnergyDijkstraTeacher3D"]

"""Global minimum-energy teacher on a finite directed 3D grid graph."""

from __future__ import annotations

import heapq
from typing import Optional

from python_motion_planning.common import Node
from python_motion_planning.common.wind.uav_energy_3d import (
    DEFAULT_UAV_ENERGY_MODEL_3D,
    UAV3DEnergyModel,
)
from python_motion_planning.path_planner.graph_search.dijkstra import Dijkstra


class EnergyDijkstraTeacher3D(Dijkstra):
    """Dijkstra teacher with directed UAV-energy edges and safe 26-neighbours.

    Because every edge energy is non-negative, this returns the global
    minimum-energy path on the finite directed grid graph defined by the map,
    its 26-neighbour connectivity, and the corner-cutting rule.
    """

    def __init__(
        self,
        *args,
        energy_model: Optional[UAV3DEnergyModel] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.map_.dim != 3:
            raise ValueError("EnergyDijkstraTeacher3D requires a 3D Grid map.")
        self.energy_model = energy_model or DEFAULT_UAV_ENERGY_MODEL_3D

    def __str__(self) -> str:
        return "Energy Dijkstra Teacher 3D"

    def get_cost(self, p1, p2) -> float:
        return self.energy_model.edge_energy(p1, p2, self.map_)

    def get_neighbors(self, node):
        offsets = (
            self.map_._diagonal_offsets if self.diagonal
            else self.map_._orthogonal_offsets
        )
        neighbors = []
        source = node.current
        for offset in offsets:
            neighbor = node + offset
            target = neighbor.current
            if not self.map_.is_expandable(target, source):
                continue
            differences = [target[axis] - source[axis] for axis in range(3)]
            if self.diagonal and sum(value != 0 for value in differences) > 1:
                faces_clear = all(
                    self.map_.is_expandable(tuple(
                        source[axis] + (differences[axis] if axis == dimension else 0)
                        for axis in range(3)
                    ))
                    for dimension in range(3)
                    if differences[dimension] != 0
                )
                if not faces_clear:
                    continue
            neighbors.append(neighbor)
        return neighbors

    def plan(self):
        open_nodes = [Node(self.start, None, 0.0, 0.0)]
        closed = {}
        while open_nodes:
            node = heapq.heappop(open_nodes)
            if node.current in closed:
                continue
            if node.current == self.goal:
                closed[node.current] = node
                path, length, cost = self.extract_path(closed)
                return path, {
                    "success": True, "start": self.start, "goal": self.goal,
                    "length": length, "cost": cost, "expand": closed,
                    "optimality_scope": "finite_directed_26_neighbor_grid_graph",
                }
            for neighbor in self.get_neighbors(node):
                if neighbor.current in closed:
                    continue
                neighbor.g = node.g + self.get_cost(node.current, neighbor.current)
                neighbor.h = 0.0
                heapq.heappush(open_nodes, neighbor)
            closed[node.current] = node
        self.failed_info[1]["expand"] = closed
        return self.failed_info


__all__ = ["EnergyDijkstraTeacher3D"]

"""Distance and minimum-energy teachers on a collision-safe 8-neighbour grid."""

from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import numpy as np

from planning_common_2d import build_grid_from_slice, compute_energy_2d

from python_motion_planning.common import Node
from python_motion_planning.common.wind.uav_energy_2d import (
    DEFAULT_UAV_ENERGY_MODEL_2D,
    UAV2DEnergyModel,
)
from python_motion_planning.path_planner import BasePathPlanner


class EnergyDijkstraTeacher2D(BasePathPlanner):
    def __init__(self, *args, energy_model: UAV2DEnergyModel | None = None, diagonal=True, **kwargs):
        super().__init__(*args, **kwargs)
        if self.map_.dim != 2:
            raise ValueError("EnergyDijkstraTeacher2D requires a 2D Grid.")
        self.energy_model = energy_model or DEFAULT_UAV_ENERGY_MODEL_2D
        self.diagonal = bool(diagonal)

    def get_cost(self, p1, p2) -> float:
        return self.energy_model.edge_energy(p1, p2, self.map_)

    def _path_edge_cost(self, p1, p2) -> float:
        return self.get_cost(p1, p2)

    def _heuristic(self, point) -> float:
        return 0.0

    def _neighbors(self, node: Node):
        offsets = self.map_._diagonal_offsets if self.diagonal else self.map_._orthogonal_offsets
        for offset in offsets:
            neighbor = node + offset
            if not self.map_.within_bounds(neighbor.current):
                continue
            if self.map_.in_collision(node.current, neighbor.current):
                continue
            yield neighbor

    def plan(self):
        queue = [Node(self.start, None, 0.0, self._heuristic(self.start))]
        best_g = {self.start: 0.0}
        closed = {}
        while queue:
            node = heapq.heappop(queue)
            if node.current in closed:
                continue
            if node.g > best_g.get(node.current, float("inf")) + 1e-12:
                continue
            closed[node.current] = node
            if node.current == self.goal:
                path, length, _ = self.extract_path(closed)
                length *= self.map_.resolution
                cost = float(sum(
                    self.get_cost(path[index], path[index + 1])
                    for index in range(len(path) - 1)
                ))
                if not np.isclose(cost, node.g, rtol=1e-10, atol=1e-10):
                    raise RuntimeError("Teacher and independent path energy disagree.")
                return path, {
                    "success": True,
                    "start": self.start,
                    "goal": self.goal,
                    "length": length,
                    "cost": cost,
                    "expand": closed,
                    "optimality_scope": "finite_directed_8_neighbor_grid_graph",
                }
            for neighbor in self._neighbors(node):
                if neighbor.current in closed:
                    continue
                candidate_g = node.g + self.get_cost(node.current, neighbor.current)
                if candidate_g >= best_g.get(neighbor.current, float("inf")) - 1e-12:
                    continue
                best_g[neighbor.current] = candidate_g
                neighbor.g = candidate_g
                neighbor.h = self._heuristic(neighbor.current)
                heapq.heappush(queue, neighbor)
        self.failed_info[1]["expand"] = closed
        return self.failed_info


class EnergyAStarTeacher2D(EnergyDijkstraTeacher2D):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        wind_x = getattr(self.map_, "_dense_wind_x", None)
        wind_y = getattr(self.map_, "_dense_wind_y", None)
        maximum_wind = 0.0
        if wind_x is not None and wind_y is not None:
            maximum_wind = float(np.hypot(wind_x, wind_y).max())
        maximum_ground_speed = max(
            self.energy_model.min_ground_speed_m_s,
            self.energy_model.cruise_speed_m_s + maximum_wind,
        )
        self._minimum_energy_per_meter = (
            self.energy_model.drag_factor
            * self.energy_model.cruise_speed_m_s**3
            / maximum_ground_speed
        )

    def _heuristic(self, point) -> float:
        distance = float(np.linalg.norm(np.asarray(self.goal, dtype=float) - point))
        return self._minimum_energy_per_meter * distance * self.map_.resolution


class DistanceAStarTeacher2D(EnergyDijkstraTeacher2D):
    @staticmethod
    def get_cost(p1, p2) -> float:
        return float(np.linalg.norm(np.asarray(p2, dtype=float) - p1))

    def _path_edge_cost(self, p1, p2) -> float:
        return self.get_cost(p1, p2)

    def _heuristic(self, point) -> float:
        return float(np.linalg.norm(np.asarray(self.goal, dtype=float) - point))

    def plan(self):
        path, info = super().plan()
        if info["success"]:
            info["cost"] = info["length"]
        return path, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", required=True)
    parser.add_argument("--start", nargs=2, type=int, required=True)
    parser.add_argument("--goal", nargs=2, type=int, required=True)
    parser.add_argument("--mode", choices=("distance", "energy", "dijkstra"), default="energy")
    parser.add_argument("--output")
    args = parser.parse_args()
    map_ = build_grid_from_slice(args.slice)
    classes = {
        "distance": DistanceAStarTeacher2D,
        "energy": EnergyAStarTeacher2D,
        "dijkstra": EnergyDijkstraTeacher2D,
    }
    planner = classes[args.mode](map_=map_, start=tuple(args.start), goal=tuple(args.goal))
    path, info = planner.plan()
    payload = {
        "path": [list(point) for point in path],
        "success": bool(info["success"]),
        "length": float(info.get("length", float("inf"))),
        "cost": float(info.get("cost", float("inf"))),
        "independent_energy": compute_energy_2d(path, map_) if info["success"] else None,
    }
    text = json.dumps(payload, indent=2)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()


__all__ = ["DistanceAStarTeacher2D", "EnergyAStarTeacher2D", "EnergyDijkstraTeacher2D"]

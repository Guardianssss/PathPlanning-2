"""Correctness tests for the minimum-energy 3D dataset teacher."""

import heapq
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "3D"))
sys.path.insert(0, str(ROOT / "python_motion_planning-2.0" / "src"))

from energy_dijkstra_teacher_3d import (  # noqa: E402
    EnergyAStarTeacher3D,
    EnergyDijkstraTeacher3D,
)
from python_motion_planning.common import Grid  # noqa: E402
from python_motion_planning.common.wind.uav_energy_3d import (  # noqa: E402
    DEFAULT_UAV_ENERGY_MODEL_3D,
)


class EnergyDijkstraTeacher3DTests(unittest.TestCase):
    def make_map(self, wind, size=6):
        map_ = Grid(bounds=[[0, size], [0, size], [0, size]])
        field = np.zeros((*map_.shape, 3), dtype=float)
        field[...] = wind
        map_.set_dense_wind_3d(field)
        return map_

    def test_reported_cost_is_forward_path_energy(self):
        map_ = self.make_map((6, 1, 0))
        teacher = EnergyDijkstraTeacher3D(
            map_=map_, start=(0, 0, 0), goal=(5, 5, 3), diagonal=True,
        )
        path, info = teacher.plan()
        self.assertTrue(info["success"])
        self.assertAlmostEqual(
            info["cost"], DEFAULT_UAV_ENERGY_MODEL_3D.path_energy(path, map_), places=10
        )
        self.assertEqual(
            info["optimality_scope"], "finite_directed_26_neighbor_grid_graph"
        )

    def test_teacher_matches_independent_dijkstra_reference(self):
        map_ = self.make_map((-4, 2, 1), size=4)
        start, goal = (0, 0, 0), (3, 3, 2)
        teacher = EnergyDijkstraTeacher3D(
            map_=map_, start=start, goal=goal, diagonal=True,
        )
        _, info = teacher.plan()

        queue = [(0.0, start)]
        best = {start: 0.0}
        while queue:
            cost, point = heapq.heappop(queue)
            if cost != best[point]:
                continue
            if point == goal:
                break
            # Independent reference enumerates grid offsets directly.
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if (dx, dy, dz) == (0, 0, 0):
                            continue
                        target = (point[0] + dx, point[1] + dy, point[2] + dz)
                        if not map_.is_expandable(target, point):
                            continue
                        candidate = cost + DEFAULT_UAV_ENERGY_MODEL_3D.edge_energy(
                            point, target, map_
                        )
                        if candidate < best.get(target, float("inf")):
                            best[target] = candidate
                            heapq.heappush(queue, (candidate, target))
        self.assertAlmostEqual(info["cost"], best[goal], places=10)

    def test_climb_uses_gravitational_potential_energy(self):
        map_ = self.make_map((0, 0, 0))
        model = DEFAULT_UAV_ENERGY_MODEL_3D
        climb = model.edge_components((1, 1, 1), (1, 1, 2), map_)
        descent = model.edge_components((1, 1, 2), (1, 1, 1), map_)
        expected = model.mass_kg * model.gravity_m_s2 / model.climb_efficiency
        self.assertAlmostEqual(climb["climb_energy"], expected, places=12)
        self.assertEqual(descent["climb_energy"], 0.0)

    def test_admissible_astar_matches_exact_dijkstra(self):
        map_ = self.make_map((5, -2, 1), size=6)
        args = dict(map_=map_, start=(0, 1, 0), goal=(5, 4, 3), diagonal=True)
        dijkstra_path, dijkstra_info = EnergyDijkstraTeacher3D(**args).plan()
        astar_path, astar_info = EnergyAStarTeacher3D(**args).plan()
        self.assertAlmostEqual(astar_info["cost"], dijkstra_info["cost"], places=10)
        self.assertAlmostEqual(
            DEFAULT_UAV_ENERGY_MODEL_3D.path_energy(astar_path, map_),
            DEFAULT_UAV_ENERGY_MODEL_3D.path_energy(dijkstra_path, map_),
            places=10,
        )
        self.assertLessEqual(
            len(astar_info["expand"]), len(dijkstra_info["expand"])
        )


if __name__ == "__main__":
    unittest.main()

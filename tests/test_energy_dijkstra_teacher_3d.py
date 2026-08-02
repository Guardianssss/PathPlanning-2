"""Correctness tests for the minimum-energy 3D dataset teacher."""

import heapq
import math
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "3D"))
sys.path.insert(0, str(ROOT / "python_motion_planning-2.0" / "src"))

from energy_dijkstra_teacher_3d import EnergyDijkstraTeacher3D
from python_motion_planning.common import Grid
from python_motion_planning.common.wind.uav_energy_3d import DEFAULT_UAV_ENERGY_MODEL_3D
from python_motion_planning.path_planner.sample_search.rrt_star_energy_3d import EnergyRRTStar3D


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

    def test_energy_aware_planners_share_edge_model(self):
        map_ = self.make_map((3, -2, 1))
        p1, p2 = (1, 1, 1), (4, 3, 2)
        teacher = EnergyDijkstraTeacher3D(map_=map_, start=p1, goal=p2)
        rrt = EnergyRRTStar3D(map_=map_, start=p1, goal=p2)
        expected = DEFAULT_UAV_ENERGY_MODEL_3D.edge_energy(p1, p2, map_)
        self.assertAlmostEqual(teacher.get_cost(p1, p2), expected, places=12)
        self.assertAlmostEqual(rrt._edge_cost(p1, p2), expected, places=12)
        self.assertAlmostEqual(rrt._spatial_distance(p1, p2), math.dist(p1, p2), places=12)

    def test_climb_uses_gravitational_potential_energy(self):
        map_ = self.make_map((0, 0, 0))
        model = DEFAULT_UAV_ENERGY_MODEL_3D
        climb = model.edge_components((1, 1, 1), (1, 1, 2), map_)
        descent = model.edge_components((1, 1, 2), (1, 1, 1), map_)
        expected = model.mass_kg * model.gravity_m_s2 / model.climb_efficiency
        self.assertAlmostEqual(climb["vertical_energy"], expected, places=12)
        self.assertEqual(descent["vertical_energy"], 0.0)


if __name__ == "__main__":
    unittest.main()

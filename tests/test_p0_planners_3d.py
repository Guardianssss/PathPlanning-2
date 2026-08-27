from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(ROOT / "3D"))

SPEC = importlib.util.spec_from_file_location(
    "benchmark_planner_suite_3d_p0",
    ROOT / "3D" / "benchmark_planner_suite_3d.py",
)
SUITE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SUITE
SPEC.loader.exec_module(SUITE)

from python_motion_planning.common import Grid, Node  # noqa: E402
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar  # noqa: E402


P0_NAMES = (
    "bidirectional_rrt_star",
    "heuristic_bidirectional_rrt_star",
    "rrt_star_smart",
    "rrt_sharp",
    "sorrt_star",
    "bit_star",
    "vfrrt",
    "trrt",
)


def make_map(size: int = 10) -> Grid:
    map_ = Grid(bounds=[[0, size], [0, size], [0, size]], resolution=1)
    wind = np.zeros((*map_.shape, 3), dtype=np.float64)
    wind[..., 0] = 1.0
    map_.set_dense_wind_3d(wind)
    map_.update_esdf()
    return map_


def test_informed_pre_solution_samples_exactly_match_rrt_star():
    map_ = make_map(20)
    kwargs = dict(
        map_=map_, start=(1, 2, 3), goal=(17, 16, 15),
        goal_sample_rate=0.05, use_faiss=False,
    )
    baseline = RRTStar(**kwargs)
    informed = SUITE.InformedRRTStar3D(**kwargs)
    baseline._tree = {baseline.start: Node(baseline.start, None, 0, 0)}
    informed._tree = {informed.start: Node(informed.start, None, 0, 0)}

    random.seed(20260822)
    baseline_samples = [baseline._generate_random_node().current for _ in range(200)]
    random.seed(20260822)
    informed_samples = [informed._generate_random_node().current for _ in range(200)]
    assert informed_samples == baseline_samples


def test_p0_registry_and_factory_are_complete():
    args = SUITE.parse_args([])
    args.no_faiss = True
    for name in P0_NAMES:
        assert name in SUITE.PLANNERS
        planner = SUITE.make_planner(
            name, make_map(), (1, 1, 1), (8, 8, 8), args, run_seed=42
        )
        assert planner is not None


def test_redesigned_vfrrt_field_preserves_goal_progress():
    args = SUITE.parse_args([])
    args.no_faiss = True
    map_ = make_map(20)
    planner = SUITE.make_planner(
        "vfrrt", map_, (2, 2, 2), (2, 17, 2), args, run_seed=42
    )
    point = (5, 5, 5)
    field = planner._navigation_field(point)
    goal = np.asarray(planner.goal, dtype=float) - np.asarray(point, dtype=float)
    goal /= np.linalg.norm(goal)
    assert np.dot(field, goal) >= args.vfrrt_min_progress_cos - 1e-12


def test_legacy_and_redesigned_vfrrt_are_distinct():
    args = SUITE.parse_args([])
    args.no_faiss = True
    legacy = SUITE.make_planner(
        "vfrrt_legacy", make_map(), (1, 1, 1), (8, 8, 8), args
    )
    redesigned = SUITE.make_planner(
        "vfrrt", make_map(), (1, 1, 1), (8, 8, 8), args
    )
    assert type(legacy) is not type(redesigned)


@pytest.mark.parametrize("name", P0_NAMES)
def test_p0_planner_finds_path_on_open_3d_map(name):
    args = SUITE.parse_args([])
    args.no_faiss = True
    args.sample_steps = 240
    args.max_dist = 5.0
    args.goal_rate = 0.35
    args.stop_policy = "first"
    random.seed(37)
    np.random.seed(37)
    planner = SUITE.make_planner(
        name, make_map(), (1, 1, 1), (8, 8, 8), args, run_seed=37
    )
    path, info = planner.plan()
    assert info["success"], name
    assert path[0] == (1, 1, 1)
    assert path[-1] == (8, 8, 8)
    assert info["length"] > 0

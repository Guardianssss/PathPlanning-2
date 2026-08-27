"""Dependency-free regression and interface checks for the P0 planners."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "3D"))

SPEC = importlib.util.spec_from_file_location(
    "benchmark_planner_suite_3d_p0_check",
    PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
)
SUITE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SUITE
SPEC.loader.exec_module(SUITE)

from python_motion_planning.common import Grid, Node  # noqa: E402
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar  # noqa: E402


P0_PLANNERS = [
    "bidirectional_rrt_star",
    "heuristic_bidirectional_rrt_star",
    "rrt_star_smart",
    "rrt_sharp",
    "sorrt_star",
    "bit_star",
    "vfrrt",
    "trrt",
]


def make_map(size: int = 15) -> Grid:
    map_ = Grid(bounds=[[0, size], [0, size], [0, size]], resolution=1)
    wind = np.zeros((*map_.shape, 3), dtype=np.float64)
    wind[..., 0] = 1.0
    map_.set_dense_wind_3d(wind)
    map_.update_esdf()
    return map_


def check_informed_sampling() -> None:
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
    expected = [baseline._generate_random_node().current for _ in range(200)]
    random.seed(20260822)
    actual = [informed._generate_random_node().current for _ in range(200)]
    if actual != expected:
        raise AssertionError(
            "Informed RRT* pre-solution sampling differs from ordinary RRT*."
        )
    print("[OK] Informed RRT* uses one goal-bias draw and matches RRT* pre-solution.")


def check_planners() -> None:
    args = SUITE.parse_args([])
    args.sample_steps = 300
    args.max_dist = 5.0
    args.goal_rate = 0.20
    args.stop_policy = "first"
    args.no_faiss = True
    for name in P0_PLANNERS:
        random.seed(37)
        np.random.seed(37)
        planner = SUITE.make_planner(
            name, make_map(), (1, 1, 1), (13, 13, 13), args, run_seed=37
        )
        path, info = planner.plan()
        if not info.get("success"):
            raise AssertionError(f"{name} failed the open-grid interface check.")
        if path[0] != (1, 1, 1) or path[-1] != (13, 13, 13):
            raise AssertionError(f"{name} returned invalid path endpoints.")
        print(f"[OK] {name:<35} points={len(path)}")


def main() -> int:
    check_informed_sampling()
    check_planners()
    print("P0 dependency-free self-check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

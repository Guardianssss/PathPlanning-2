from __future__ import annotations

import importlib.util
import csv
from pathlib import Path
import random
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TWO_D = ROOT / "2D"
SRC = ROOT / "python_motion_planning-2.0" / "src"
sys.path.insert(0, str(TWO_D))
sys.path.insert(0, str(SRC))
SPEC = importlib.util.spec_from_file_location(
    "benchmark_planner_suite_2d",
    TWO_D / "benchmark_planner_suite_2d.py",
)
BENCHMARK = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = BENCHMARK
SPEC.loader.exec_module(BENCHMARK)

from python_motion_planning.common import Grid  # noqa: E402
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar  # noqa: E402
from python_motion_planning.path_planner.sample_search.rrt_star_cnn_2d_fluent import (  # noqa: E402
    first_solution_stop,
    fixed_budget_stop,
)
from python_motion_planning.path_planner.sample_search.rrt_star_guided_2d import (  # noqa: E402
    InformedRRTStar2D,
)


def make_open_map(size: int = 40) -> Grid:
    map_ = Grid(bounds=((0, size), (0, size)), resolution=1.0)
    map_.set_dense_wind_2d(np.zeros(map_.shape), np.zeros(map_.shape))
    map_.update_esdf()
    return map_


def test_informed_rrt_is_exact_rrt_control_until_first_solution():
    common = {
        "map_": make_open_map(),
        "start": (2, 2),
        "goal": (35, 35),
        "max_dist": 7.0,
        "max_sample_step": 500,
        "goal_sample_rate": 0.10,
        "stop_func": first_solution_stop,
        "use_faiss": False,
    }
    random.seed(19)
    np.random.seed(19)
    rrt_path, rrt_info = RRTStar(**common).plan()
    random.seed(19)
    np.random.seed(19)
    informed_path, informed_info = InformedRRTStar2D(**common).plan()
    assert rrt_info["success"] and informed_info["success"]
    assert informed_path == rrt_path
    assert informed_info["first_success_step"] == rrt_info["first_success_step"]
    assert informed_info["informed_sample_count"] == 0


def test_informed_rrt_uses_ellipse_after_solution_with_fixed_budget():
    random.seed(7)
    np.random.seed(7)
    planner = InformedRRTStar2D(
        map_=make_open_map(),
        start=(2, 2),
        goal=(35, 35),
        max_dist=8.0,
        max_sample_step=250,
        goal_sample_rate=0.15,
        stop_func=fixed_budget_stop,
        use_faiss=False,
    )
    _, info = planner.plan()
    assert info["success"]
    assert info["total_step"] == 250
    assert info["informed_sample_count"] > 0


def test_benchmark_runs_distance_and_energy_astar_baselines(tmp_path):
    case = tmp_path / "open_slice.npz"
    shape = (24, 24)
    np.savez_compressed(
        case,
        obstacle_map=np.zeros(shape, dtype=np.uint8),
        valid_mask=np.ones(shape, dtype=np.uint8),
        wind_x=np.ones(shape, dtype=np.float32),
        wind_y=np.zeros(shape, dtype=np.float32),
        resolution_m=np.asarray(1.0),
        bounds=np.asarray(((0.0, 24.0), (0.0, 24.0))),
        geometry_id=np.asarray("open"),
    )
    base = {
        "case": str(case),
        "start": (2, 2),
        "goal": (20, 20),
        "pair_index": 0,
        "run": 0,
        "seed": 3,
        "stop_policy": "first_solution",
        "budget": 100,
        "max_dist": 5.0,
        "checkpoint": None,
    }
    distance = BENCHMARK._run_one({**base, "planner": "distance_astar"})
    energy = BENCHMARK._run_one({**base, "planner": "energy_astar"})
    assert distance["success"] == energy["success"] == 1
    assert distance["expanded_nodes"] > 0
    assert energy["expanded_nodes"] > 0
    assert distance["cnn_inference_calls"] == energy["cnn_inference_calls"] == 0


def test_comparison_registry_separates_external_baselines_and_ablations():
    assert "informed_rrt_star" in BENCHMARK.PLANNER_CHOICES
    assert "global_neural_rrt_star" in BENCHMARK.PLANNER_CHOICES
    assert "cnn_rrt_star_no_queue" in BENCHMARK.PLANNER_CHOICES
    assert BENCHMARK.PLANNER_METADATA["informed_rrt_star"][1] == "external convergence baseline"
    assert BENCHMARK.PLANNER_METADATA["cnn_rrt_star_no_queue"][1] == "candidate-queue ablation"
    assert "legacy alias" in BENCHMARK.PLANNER_METADATA["neural_rrt_star"][0]


def test_main_writes_outputs_and_resume_skips_completed_tasks(tmp_path, monkeypatch):
    case = tmp_path / "scenario.npz"
    shape = (16, 16)
    np.savez_compressed(
        case,
        obstacle_map=np.zeros(shape, dtype=np.uint8),
        valid_mask=np.ones(shape, dtype=np.uint8),
        wind_x=np.zeros(shape, dtype=np.float32),
        wind_y=np.zeros(shape, dtype=np.float32),
        resolution_m=np.asarray(1.0),
        bounds=np.asarray(((0.0, 16.0), (0.0, 16.0))),
        geometry_id=np.asarray("open"),
        start=np.asarray((2, 2)),
        goal=np.asarray((13, 13)),
    )
    output = tmp_path / "results"
    arguments = [
        "benchmark_planner_suite_2d.py",
        "--cases",
        str(case),
        "--planners",
        "distance_astar",
        "energy_astar",
        "--workers",
        "1",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    BENCHMARK.main()
    with (output / "runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    assert (output / "summary.json").is_file()
    assert not (output / "runs.partial.csv").exists()

    monkeypatch.setattr(sys, "argv", [*arguments, "--resume"])
    monkeypatch.setattr(
        BENCHMARK,
        "_run_one",
        lambda task: (_ for _ in ()).throw(AssertionError(f"reran {task}")),
    )
    BENCHMARK.main()
    with (output / "runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2

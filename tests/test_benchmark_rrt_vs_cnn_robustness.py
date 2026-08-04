"""Regression tests for robust 3D planner benchmarking."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


MODULE_PATH = Path(__file__).parents[1] / "3D" / "benchmark_rrt_vs_cnn.py"
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location("benchmark_rrt_vs_cnn", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


def _building() -> dict:
    return {
        "x": 156.0,
        "z": 156.0,
        "width": 2.0,
        "depth": 2.0,
        "height": 2.0,
    }


def test_benchmark_map_cleans_nan_values_inside_exact_building_mask(
    tmp_path: Path,
) -> None:
    wind = np.ones((100, 100, 100, 3), dtype=np.float32)
    wind[0:3, 0:3, 0:3] = np.nan
    wind_path = tmp_path / "building_sparse_0000__u5.npy"
    np.save(wind_path, wind)

    grid = benchmark.build_map([_building()], wind_path)

    assert np.isfinite(grid._dense_wind_3d).all()
    assert np.count_nonzero(grid.type_map.data == benchmark.TYPES.OBSTACLE) == 27


def test_benchmark_map_rejects_nan_values_outside_buildings(
    tmp_path: Path,
) -> None:
    wind = np.ones((100, 100, 100, 3), dtype=np.float32)
    wind[50, 50, 50] = np.nan
    wind_path = tmp_path / "building_sparse_0000__u5.npy"
    np.save(wind_path, wind)

    with pytest.raises(ValueError, match="outside the building mask"):
        benchmark.build_map([_building()], wind_path)


def _comparison_row(map_name: str, rrt_energy: float, cnn_energy: float) -> dict:
    row = {"map": map_name}
    values = {
        "energy": (rrt_energy, cnn_energy),
        "length": (120.0, 110.0),
        "search_time": (2.0, 3.0),
        "first_solution_time": (2.0, 3.0),
        "expanded_nodes": (300.0, 150.0),
        "min_clearance": (2.0, 1.5),
    }
    for planner, index in (("rrt", 0), ("cnn", 1)):
        row[f"{planner}_ok"] = True
        row[f"{planner}_success_rate"] = 1.0
        for metric, pair in values.items():
            row[f"{planner}_{metric}"] = pair[index]
    return row


def test_statistics_exclude_success_rows_with_missing_energy() -> None:
    incomplete = _comparison_row("map-a", 500.0, 200.0)
    incomplete.pop("rrt_energy")
    complete = _comparison_row("map-b", 400.0, 180.0)

    summary, tests = benchmark.build_statistics(
        [incomplete, complete], ["rrt", "cnn"], seed=42
    )

    assert [entry["n_scenarios"] for entry in summary] == [1, 1]
    assert summary[0]["energy_mean"] == 400.0
    assert summary[1]["energy_mean"] == 180.0
    assert all(entry["n_scenarios"] == 1 for entry in tests)


def test_raw_checkpoint_is_updated_atomically(tmp_path: Path) -> None:
    output = tmp_path / "benchmark.csv"
    rows = [{"scenario": "first", "rrt_ok": True}]
    runs = [{"scenario": "first", "planner": "rrt"}]
    benchmark._save_raw_checkpoint(output, rows, runs)
    rows.append({"scenario": "second", "rrt_ok": False})
    runs.append({"scenario": "second", "planner": "rrt"})

    _, runs_path = benchmark._save_raw_checkpoint(output, rows, runs)

    with output.open(encoding="utf-8-sig", newline="") as file:
        saved_rows = list(csv.DictReader(file))
    with runs_path.open(encoding="utf-8-sig", newline="") as file:
        saved_runs = list(csv.DictReader(file))
    assert [row["scenario"] for row in saved_rows] == ["first", "second"]
    assert [row["scenario"] for row in saved_runs] == ["first", "second"]
    assert not list(tmp_path.glob("*.tmp"))

"""Tests for V0-V4 orchestration and common-success aggregation."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "3D" / "run_patch_cnn_architecture_ablation_3d.py"
SPEC = importlib.util.spec_from_file_location("patchcnn_ablation_runner", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_planner_aggregation_uses_intersection_of_successful_runs(tmp_path):
    summary_fields = (
        "n_scenarios", "success_rate", "energy_mean", "energy_median",
        "first_success_step_mean", "expanded_nodes_mean", "total_time_mean",
        "cnn_inference_time_mean",
    )
    run_fields = (
        "map", "scenario", "run", "seed", "start", "goal", "success",
        "energy", "first_success_step",
    )
    for index, architecture in enumerate(runner.ARCHITECTURES):
        write_csv(
            tmp_path / "planner" / f"{architecture}_summary.csv",
            summary_fields,
            [{
                "n_scenarios": 2, "success_rate": 1.0 if index < 4 else 0.5,
                "energy_mean": 150 + index, "energy_median": 150 + index,
                "first_success_step_mean": 100, "expanded_nodes_mean": 120,
                "total_time_mean": 1.0, "cnn_inference_time_mean": 0.1,
            }],
        )
        write_csv(
            tmp_path / "planner" / f"{architecture}_runs.csv",
            run_fields,
            [
                {
                    "map": "m0", "scenario": "s0", "run": 0, "seed": 42,
                    "start": "(0,0,0)", "goal": "(1,1,1)", "success": True,
                    "energy": 100 + index, "first_success_step": 50 + index,
                },
                {
                    "map": "m0", "scenario": "s1", "run": 0, "seed": 43,
                    "start": "(0,0,0)", "goal": "(2,2,2)",
                    "success": index < 4, "energy": 200 + index,
                    "first_success_step": 80 + index,
                },
            ],
        )

    runner.aggregate_planner_results(tmp_path)
    with (tmp_path / "planner_comparison.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5
    assert all(int(row["common_success_n"]) == 1 for row in rows)
    assert float(rows[0]["common_success_energy_mean"]) == 100.0
    assert float(rows[0]["common_energy_change_vs_v0_percent"]) == 0.0
    assert float(rows[1]["common_energy_change_vs_v0_percent"]) == 1.0

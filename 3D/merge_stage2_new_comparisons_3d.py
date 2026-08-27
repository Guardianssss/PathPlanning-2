"""Merge frozen main-table controls with stage-2 planners and the rerun CNN.

Existing algorithms are never rerun or overwritten. The old CNN columns are
replaced by the current rerun, new planner columns are appended, and all
summaries/pairwise tests are recomputed against the current CNN-RRT*.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "3D"))

SPEC = importlib.util.spec_from_file_location(
    "benchmark_planner_suite_3d_stage2_merge",
    PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
)
SUITE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SUITE
SPEC.loader.exec_module(SUITE)

FROZEN_PLANNERS = [
    "distance_astar", "rrt", "rrt_connect", "rrt_star",
    "energy_rrt_star", "energy_frontier_rrt_star",
]
RERUN_PLANNERS = [
    "heuristic_bidirectional_rrt_star", "rrt_sharp", "vfrrt", "cnn_rrt_star",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", default="3D/benchmark_results/planner_suite.csv")
    parser.add_argument(
        "--frozen-runs", default="3D/benchmark_results/planner_suite_runs.csv"
    )
    parser.add_argument(
        "--rerun",
        default="3D/benchmark_results/stage2_new_comparisons/stage2_main_rerun.csv",
    )
    parser.add_argument(
        "--output",
        default="3D/benchmark_results/stage2_new_comparisons/stage2_combined_main.csv",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def scenario_key(row: dict) -> tuple[str, str, str]:
    return row["map"], row["wind"], row["scenario"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def planner_columns(row: dict, planner: str) -> dict:
    prefix = f"{planner}_"
    return {key: value for key, value in row.items() if key.startswith(prefix)}


def main(argv=None) -> int:
    args = parse_args(argv)
    frozen_path = (PROJECT_ROOT / args.frozen).resolve()
    rerun_path = (PROJECT_ROOT / args.rerun).resolve()
    output = (PROJECT_ROOT / args.output).resolve()
    frozen_rows = read_csv(frozen_path)
    rerun_rows = read_csv(rerun_path)
    if len(frozen_rows) != 270 or len(rerun_rows) != 270:
        raise ValueError(
            f"Expected 270 scenario rows, got frozen={len(frozen_rows)}, "
            f"rerun={len(rerun_rows)}"
        )
    frozen_by_key = {scenario_key(row): row for row in frozen_rows}
    rerun_by_key = {scenario_key(row): row for row in rerun_rows}
    if set(frozen_by_key) != set(rerun_by_key):
        missing = sorted(set(frozen_by_key) - set(rerun_by_key))[:3]
        extra = sorted(set(rerun_by_key) - set(frozen_by_key))[:3]
        raise ValueError(f"Scenario mismatch; missing={missing}, extra={extra}")

    rerun_metadata_path = rerun_path.with_name(f"{rerun_path.stem}_metadata.json")
    rerun_metadata = json.loads(rerun_metadata_path.read_text(encoding="utf-8"))
    rerun_arguments = rerun_metadata.get("arguments", {})
    expected_protocol = {
        "num_maps": 30,
        "pairs_per_map": 3,
        "runs": 3,
        "sample_steps": 3000,
        "stop_policy": "first",
        "seed": args.seed,
    }
    mismatches = {
        key: (rerun_arguments.get(key), expected)
        for key, expected in expected_protocol.items()
        if rerun_arguments.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Stage-2 rerun protocol mismatch: {mismatches}")

    merged_rows = []
    for key in sorted(frozen_by_key):
        old, new = frozen_by_key[key], rerun_by_key[key]
        merged = {
            column: value
            for column, value in old.items()
            if not column.startswith("cnn_rrt_star_")
        }
        for planner in RERUN_PLANNERS:
            columns = planner_columns(new, planner)
            if not columns:
                raise ValueError(f"Missing {planner} columns for {key}")
            merged.update(columns)
        merged_rows.append(merged)

    planners = FROZEN_PLANNERS + RERUN_PLANNERS
    output.parent.mkdir(parents=True, exist_ok=True)
    SUITE._write_csv_records(output, merged_rows)
    SUITE._write_csv_records(
        output.with_name(f"{output.stem}_summary.csv"),
        SUITE.build_summary(merged_rows, planners),
    )
    SUITE._write_csv_records(
        output.with_name(f"{output.stem}_paired.csv"),
        SUITE.build_pairwise_table(
            merged_rows, planners, "cnn_rrt_star",
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.seed,
        ),
    )
    SUITE._write_csv_records(
        output.with_name(f"{output.stem}_tests.csv"),
        SUITE.build_paired_tests(merged_rows, planners, "cnn_rrt_star"),
    )

    frozen_runs_path = (PROJECT_ROOT / args.frozen_runs).resolve()
    rerun_runs_path = rerun_path.with_name(f"{rerun_path.stem}_runs.csv")
    frozen_runs = [
        row for row in read_csv(frozen_runs_path)
        if row.get("planner") != "cnn_rrt_star"
    ]
    rerun_runs = [
        row for row in read_csv(rerun_runs_path)
        if row.get("planner") in RERUN_PLANNERS
    ]
    rerun_counts = Counter(row.get("planner") for row in rerun_runs)
    if any(rerun_counts[planner] != 810 for planner in RERUN_PLANNERS):
        raise ValueError(f"Incomplete stage-2 run records: {rerun_counts}")
    errors = [row for row in rerun_runs if row.get("error", "").strip()]
    if errors:
        raise ValueError(
            f"Stage-2 run records contain {len(errors)} execution errors; "
            f"first={errors[0].get('error')}"
        )
    SUITE._write_csv_records(
        output.with_name(f"{output.stem}_runs.csv"), frozen_runs + rerun_runs
    )
    metadata = {
        "note": (
            "Frozen main-table controls were reused without rerunning. Old CNN "
            "records were replaced by the current CNN rerun. Timing across the "
            "frozen and rerun batches is descriptive because execution dates differ."
        ),
        "reference": "cnn_rrt_star",
        "frozen_planners": FROZEN_PLANNERS,
        "rerun_planners": RERUN_PLANNERS,
        "scenario_rows": len(merged_rows),
        "expected_attempts_per_stochastic_planner": 810,
        "sources": {
            str(frozen_path): sha256(frozen_path),
            str(rerun_path): sha256(rerun_path),
            str(frozen_runs_path): sha256(frozen_runs_path),
            str(rerun_runs_path): sha256(rerun_runs_path),
            str(rerun_metadata_path): sha256(rerun_metadata_path),
        },
    }
    output.with_name(f"{output.stem}_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Merged {len(merged_rows)} matched scenarios to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

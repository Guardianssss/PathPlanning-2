"""Merge frozen main-table controls with stage-2 planners and the rerun CNN.

Existing algorithms are never rerun or overwritten. Completed stage-2
comparator columns are reused, the old CNN columns are replaced by the final
rerun, and all summaries/pairwise tests are recomputed against CNN-RRT*.
"""

from __future__ import annotations

import argparse
import ast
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

from final_cnn_rrt_star_config import assert_final_metadata  # noqa: E402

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
COMPARATOR_PLANNERS = ["heuristic_bidirectional_rrt_star", "rrt_sharp", "vfrrt"]
RERUN_PLANNERS = ["cnn_rrt_star"]
LEARNING_PLANNERS = ["nrrt_star_3d", "rrtformer_3d"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", default="3D/benchmark_results/planner_suite.csv")
    parser.add_argument(
        "--frozen-runs", default="3D/benchmark_results/planner_suite_runs.csv"
    )
    parser.add_argument(
        "--comparators",
        default="3D/benchmark_results/stage2_new_comparisons/stage2_main_rerun.csv",
    )
    parser.add_argument(
        "--comparator-runs",
        default="3D/benchmark_results/stage2_new_comparisons/stage2_main_rerun_runs.csv",
    )
    parser.add_argument(
        "--rerun",
        default="3D/benchmark_results/stage2_new_comparisons/stage2_final_cnn_rerun.csv",
    )
    parser.add_argument(
        "--learning-rerun",
        default="",
        help="Optional completed NRRT*-3D/RRT*former-3D selective rerun.",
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


def endpoints(row: dict) -> tuple[tuple, tuple]:
    return tuple(ast.literal_eval(row["start"])), tuple(ast.literal_eval(row["goal"]))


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
    comparators_path = (PROJECT_ROOT / args.comparators).resolve()
    rerun_path = (PROJECT_ROOT / args.rerun).resolve()
    learning_path = (
        (PROJECT_ROOT / args.learning_rerun).resolve()
        if args.learning_rerun else None
    )
    output = (PROJECT_ROOT / args.output).resolve()
    frozen_rows = read_csv(frozen_path)
    comparator_rows = read_csv(comparators_path)
    rerun_rows = read_csv(rerun_path)
    learning_rows = read_csv(learning_path) if learning_path else []
    if len(frozen_rows) != 270 or len(comparator_rows) != 270 or len(rerun_rows) != 270:
        raise ValueError(
            f"Expected 270 scenario rows, got frozen={len(frozen_rows)}, "
            f"comparators={len(comparator_rows)}, rerun={len(rerun_rows)}"
        )
    if learning_path and len(learning_rows) != 270:
        raise ValueError(
            f"Expected 270 learning-baseline scenario rows, got {len(learning_rows)}"
        )
    frozen_by_key = {scenario_key(row): row for row in frozen_rows}
    comparators_by_key = {scenario_key(row): row for row in comparator_rows}
    rerun_by_key = {scenario_key(row): row for row in rerun_rows}
    learning_by_key = (
        {scenario_key(row): row for row in learning_rows}
        if learning_path else {}
    )
    expected_keys = set(frozen_by_key)
    for label, keys in (
        ("comparators", set(comparators_by_key)), ("rerun", set(rerun_by_key)),
        *((("learning rerun", set(learning_by_key)),) if learning_path else ()),
    ):
        if expected_keys != keys:
            missing = sorted(expected_keys - keys)[:3]
            extra = sorted(keys - expected_keys)[:3]
            raise ValueError(
                f"{label} scenario mismatch; missing={missing}, extra={extra}"
            )
    for label, source in (
        ("comparators", comparators_by_key), ("rerun", rerun_by_key),
        *((('learning rerun', learning_by_key),) if learning_path else ()),
    ):
        mismatched_endpoints = [
            key for key in expected_keys
            if endpoints(source[key]) != endpoints(frozen_by_key[key])
        ]
        if mismatched_endpoints:
            key = mismatched_endpoints[0]
            raise ValueError(
                f"{label} endpoint mismatch for {key}: "
                f"frozen={endpoints(frozen_by_key[key])}, "
                f"source={endpoints(source[key])}"
            )

    rerun_metadata_path = rerun_path.with_name(f"{rerun_path.stem}_metadata.json")
    comparator_metadata_path = comparators_path.with_name(
        f"{comparators_path.stem}_metadata.json"
    )
    rerun_metadata = json.loads(rerun_metadata_path.read_text(encoding="utf-8"))
    cnn_algorithm = assert_final_metadata(rerun_metadata)
    comparator_metadata = json.loads(
        comparator_metadata_path.read_text(encoding="utf-8")
    )
    rerun_arguments = rerun_metadata.get("arguments", {})
    comparator_arguments = comparator_metadata.get("arguments", {})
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
    comparator_mismatches = {
        key: (comparator_arguments.get(key), expected)
        for key, expected in expected_protocol.items()
        if comparator_arguments.get(key) != expected
    }
    if comparator_mismatches:
        raise ValueError(
            f"Stage-2 comparator protocol mismatch: {comparator_mismatches}"
        )
    if learning_path:
        learning_metadata_path = learning_path.with_name(
            f"{learning_path.stem}_metadata.json"
        )
        learning_metadata = json.loads(
            learning_metadata_path.read_text(encoding="utf-8")
        )
        learning_arguments = learning_metadata.get("arguments", {})
        if set(learning_arguments.get("planners", ())) != set(LEARNING_PLANNERS):
            raise ValueError(
                "Learning-baseline source must contain exactly "
                f"{LEARNING_PLANNERS}; got {learning_arguments.get('planners')}"
            )
        learning_mismatches = {
            key: (learning_arguments.get(key), expected)
            for key, expected in expected_protocol.items()
            if learning_arguments.get(key) != expected
        }
        if learning_mismatches:
            raise ValueError(
                f"Learning-baseline protocol mismatch: {learning_mismatches}"
            )

    merged_rows = []
    for key in sorted(frozen_by_key):
        old, comparison, new = (
            frozen_by_key[key], comparators_by_key[key], rerun_by_key[key]
        )
        merged = {
            column: value
            for column, value in old.items()
            if not column.startswith("cnn_rrt_star_")
        }
        for planner in (*COMPARATOR_PLANNERS, *RERUN_PLANNERS):
            source = new if planner in RERUN_PLANNERS else comparison
            columns = planner_columns(source, planner)
            if not columns:
                raise ValueError(f"Missing {planner} columns for {key}")
            merged.update(columns)
        if learning_path:
            for planner in LEARNING_PLANNERS:
                columns = planner_columns(learning_by_key[key], planner)
                if not columns:
                    raise ValueError(f"Missing {planner} columns for {key}")
                merged.update(columns)
        merged_rows.append(merged)

    planners = FROZEN_PLANNERS + COMPARATOR_PLANNERS + RERUN_PLANNERS
    if learning_path:
        planners += LEARNING_PLANNERS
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
    comparator_runs_path = (PROJECT_ROOT / args.comparator_runs).resolve()
    rerun_runs_path = rerun_path.with_name(f"{rerun_path.stem}_runs.csv")
    frozen_runs = [
        row for row in read_csv(frozen_runs_path)
        if row.get("planner") != "cnn_rrt_star"
    ]
    comparator_runs = [
        row for row in read_csv(comparator_runs_path)
        if row.get("planner") in COMPARATOR_PLANNERS
    ]
    rerun_runs = [row for row in read_csv(rerun_runs_path) if row.get("planner") == "cnn_rrt_star"]
    learning_runs_path = (
        learning_path.with_name(f"{learning_path.stem}_runs.csv")
        if learning_path else None
    )
    learning_runs = (
        [
            row for row in read_csv(learning_runs_path)
            if row.get("planner") in LEARNING_PLANNERS
        ]
        if learning_runs_path else []
    )
    replacement_runs = comparator_runs + rerun_runs + learning_runs
    replacement_counts = Counter(row.get("planner") for row in replacement_runs)
    expected_replacements = COMPARATOR_PLANNERS + RERUN_PLANNERS
    if learning_path:
        expected_replacements += LEARNING_PLANNERS
    if any(replacement_counts[planner] != 810 for planner in expected_replacements):
        raise ValueError(f"Incomplete stage-2 run records: {replacement_counts}")
    errors = [row for row in replacement_runs if row.get("error", "").strip()]
    if errors:
        raise ValueError(
            f"Stage-2 run records contain {len(errors)} execution errors; "
            f"first={errors[0].get('error')}"
        )
    SUITE._write_csv_records(
        output.with_name(f"{output.stem}_runs.csv"), frozen_runs + replacement_runs
    )
    metadata = {
        "note": (
            "Frozen main-table controls and completed stage-2 comparators were "
            "reused without rerunning. Old CNN records were replaced by the final "
            "CNN rerun. Timing across batches is descriptive because execution "
            "dates differ."
        ),
        "reference": "cnn_rrt_star",
        "cnn_algorithm": cnn_algorithm,
        "frozen_planners": FROZEN_PLANNERS,
        "reused_comparator_planners": COMPARATOR_PLANNERS,
        "rerun_planners": RERUN_PLANNERS + (LEARNING_PLANNERS if learning_path else []),
        "scenario_rows": len(merged_rows),
        "expected_attempts_per_stochastic_planner": 810,
        "sources": {
            str(frozen_path): sha256(frozen_path),
            str(comparators_path): sha256(comparators_path),
            str(rerun_path): sha256(rerun_path),
            str(frozen_runs_path): sha256(frozen_runs_path),
            str(comparator_runs_path): sha256(comparator_runs_path),
            str(rerun_runs_path): sha256(rerun_runs_path),
            str(comparator_metadata_path): sha256(comparator_metadata_path),
            str(rerun_metadata_path): sha256(rerun_metadata_path),
            **(
                {
                    str(learning_path): sha256(learning_path),
                    str(learning_runs_path): sha256(learning_runs_path),
                    str(learning_metadata_path): sha256(learning_metadata_path),
                }
                if learning_path else {}
            ),
        },
    }
    output.with_name(f"{output.stem}_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Merged {len(merged_rows)} matched scenarios to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

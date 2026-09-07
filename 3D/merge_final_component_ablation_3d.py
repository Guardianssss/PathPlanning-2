#!/usr/bin/env python3
"""Merge final CNN component reruns with unchanged non-learning controls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "3D"))
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))
from final_cnn_rrt_star_config import assert_final_metadata  # noqa: E402
from run_final_paper_component_ablation_3d import CNN_PLANNERS  # noqa: E402


SPEC = importlib.util.spec_from_file_location(
    "benchmark_planner_suite_3d_component_merge",
    PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
)
SUITE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SUITE
SPEC.loader.exec_module(SUITE)

CONTROL_PLANNERS = ("energy_rrt_star", "energy_frontier_rrt_star")
ALL_PLANNERS = (
    "cnn_rrt_star",
    *CONTROL_PLANNERS,
    *CNN_PLANNERS[1:],
)
SCENARIO_KEY = ("map", "wind", "scenario")
PROTOCOL_FIELDS = (
    "map_list", "one_wind_per_map", "num_maps", "pairs_per_map", "runs",
    "sample_steps", "stop_policy", "seed",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-dir", type=Path,
        default=PROJECT_ROOT / "3D/benchmark_results/final_component_ablation_8015",
    )
    parser.add_argument("--sample-steps", type=int, default=600)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metadata_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_metadata.json")


def runs_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_runs.csv")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def key(row: dict) -> tuple[str, str, str]:
    return tuple(row[name] for name in SCENARIO_KEY)


def planner_column(name: str, planners: tuple[str, ...]) -> bool:
    return any(name.startswith(f"{planner}_") for planner in planners)


def validate_protocol(legacy: dict, final: dict, label: str) -> None:
    old_args = legacy.get("arguments", {})
    new_args = final.get("arguments", {})
    mismatches = {
        field: (old_args.get(field), new_args.get(field))
        for field in PROTOCOL_FIELDS
        if str(old_args.get(field)) != str(new_args.get(field))
    }
    if mismatches:
        raise ValueError(f"{label} protocol mismatch: {mismatches}")


def merge_snapshot(
    legacy_path: Path,
    final_path: Path,
    *,
    bootstrap_samples: int,
    seed: int,
) -> None:
    required = (
        legacy_path, runs_path(legacy_path), metadata_path(legacy_path),
        final_path, runs_path(final_path), metadata_path(final_path),
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing component merge inputs: " + ", ".join(missing))

    legacy_metadata = json.loads(metadata_path(legacy_path).read_text(encoding="utf-8"))
    final_metadata = json.loads(metadata_path(final_path).read_text(encoding="utf-8"))
    contract = assert_final_metadata(final_metadata)
    validate_protocol(legacy_metadata, final_metadata, legacy_path.stem)
    legacy_source_hash = sha256(legacy_path)

    legacy_rows = read_csv(legacy_path)
    final_rows = read_csv(final_path)
    legacy_by_key = {key(row): row for row in legacy_rows}
    final_by_key = {key(row): row for row in final_rows}
    if len(legacy_by_key) != len(legacy_rows) or len(final_by_key) != len(final_rows):
        raise ValueError("Duplicate component scenario keys")
    if set(legacy_by_key) != set(final_by_key):
        raise ValueError("Legacy controls and final CNN variants use different scenarios")

    merged_rows = []
    for scenario in sorted(legacy_by_key):
        old = legacy_by_key[scenario]
        new = final_by_key[scenario]
        merged = {
            name: value for name, value in old.items()
            if not planner_column(name, CNN_PLANNERS)
        }
        merged.update({
            name: value for name, value in new.items()
            if planner_column(name, CNN_PLANNERS)
        })
        merged_rows.append(merged)

    control_runs = [
        row for row in read_csv(runs_path(legacy_path))
        if row.get("planner") in CONTROL_PLANNERS
    ]
    final_runs = [
        row for row in read_csv(runs_path(final_path))
        if row.get("planner") in CNN_PLANNERS
    ]
    final_args = final_metadata["arguments"]
    expected_per_planner = (
        int(final_args["num_maps"])
        * int(final_args["pairs_per_map"])
        * int(final_args["runs"])
    )
    for planner in CNN_PLANNERS:
        count = sum(row.get("planner") == planner for row in final_runs)
        if count != expected_per_planner:
            raise ValueError(
                f"{final_path.stem}: {planner} has {count} runs; "
                f"expected {expected_per_planner}"
            )
    for planner in CONTROL_PLANNERS:
        count = sum(row.get("planner") == planner for row in control_runs)
        if count != expected_per_planner:
            raise ValueError(
                f"{legacy_path.stem}: reusable {planner} has {count} runs; "
                f"expected {expected_per_planner}"
            )

    SUITE._write_csv_records(legacy_path, merged_rows)
    SUITE._write_csv_records(runs_path(legacy_path), control_runs + final_runs)
    SUITE._write_csv_records(
        legacy_path.with_name(f"{legacy_path.stem}_summary.csv"),
        SUITE.build_summary(merged_rows, ALL_PLANNERS),
    )
    SUITE._write_csv_records(
        legacy_path.with_name(f"{legacy_path.stem}_paired.csv"),
        SUITE.build_pairwise_table(
            merged_rows, ALL_PLANNERS, "cnn_rrt_star",
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=seed,
        ),
    )
    SUITE._write_csv_records(
        legacy_path.with_name(f"{legacy_path.stem}_tests.csv"),
        SUITE.build_paired_tests(merged_rows, ALL_PLANNERS, "cnn_rrt_star"),
    )

    arguments = dict(final_args)
    arguments["planners"] = list(ALL_PLANNERS)
    arguments["reference"] = "cnn_rrt_star"
    metadata = {
        "arguments": arguments,
        "planners": {name: SUITE.PLANNERS[name].__dict__ for name in ALL_PLANNERS},
        "cnn_algorithm": contract,
        "reproducibility": final_metadata.get("reproducibility", {}),
        "merge": {
            "policy": "reuse unchanged energy controls; replace all retained CNN variants",
            "reused_planners": list(CONTROL_PLANNERS),
            "rerun_planners": list(CNN_PLANNERS),
            "legacy_source_sha256_before_merge": legacy_source_hash,
            "final_cnn_source": str(final_path.resolve()),
            "final_cnn_source_sha256": sha256(final_path),
        },
    }
    metadata_path(legacy_path).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Merged final CNN component variants into {legacy_path}")


def main(argv=None) -> int:
    args = parse_args(argv)
    result_dir = args.result_dir.resolve()
    budget = args.sample_steps
    merge_snapshot(
        result_dir / f"complete_components_budget_b{budget}.csv",
        result_dir / f"final_cnn_components_budget_b{budget}.csv",
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    merge_snapshot(
        result_dir / f"complete_components_first_b{budget}cap.csv",
        result_dir / f"final_cnn_components_first_b{budget}cap.csv",
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

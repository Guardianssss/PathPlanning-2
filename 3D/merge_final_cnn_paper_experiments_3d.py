#!/usr/bin/env python3
"""Merge unchanged controls only for the representative-path archive."""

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


SPEC = importlib.util.spec_from_file_location(
    "benchmark_planner_suite_3d_paper_merge",
    PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
)
SUITE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SUITE
SPEC.loader.exec_module(SUITE)

LEGACY_DIR = PROJECT_ROOT / "3D" / "benchmark_results" / "paper_rerun_2026"
FINAL_DIR = PROJECT_ROOT / "3D" / "benchmark_results" / "paper_final_2026"
PATH_PLANNERS = (
    "energy_astar", "energy_rrt_star", "energy_frontier_rrt_star",
    "wind_cone_rrt_star", "cnn_rrt_star",
)
PROTOCOL_FIELDS = (
    "map_list", "one_wind_per_map", "num_maps", "pairs_per_map", "runs",
    "sample_steps", "stop_policy", "seed",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--families", nargs="+", choices=("representative_paths",),
        default=("representative_paths",),
    )
    parser.add_argument("--legacy-dir", type=Path, default=LEGACY_DIR)
    parser.add_argument("--final-dir", type=Path, default=FINAL_DIR)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scenario_key(row: dict) -> tuple[str, str, str]:
    return row["map"], row["wind"], row["scenario"]


def metadata_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_metadata.json")


def runs_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_runs.csv")


def _validate_protocol(legacy: dict, final: dict, label: str) -> None:
    old_args = legacy.get("arguments", {})
    new_args = final.get("arguments", {})
    mismatches = {
        field: (old_args.get(field), new_args.get(field))
        for field in PROTOCOL_FIELDS
        if old_args.get(field) != new_args.get(field)
    }
    if mismatches:
        raise ValueError(f"{label} protocol mismatch: {mismatches}")


def merge_bundle(
    legacy_path: Path,
    final_cnn_path: Path,
    output: Path,
    planners: tuple[str, ...],
    *,
    bootstrap_samples: int,
    seed: int,
) -> None:
    required = (
        legacy_path, runs_path(legacy_path), metadata_path(legacy_path),
        final_cnn_path, runs_path(final_cnn_path), metadata_path(final_cnn_path),
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing merge inputs: " + ", ".join(missing))

    legacy_metadata = json.loads(metadata_path(legacy_path).read_text(encoding="utf-8"))
    final_metadata = json.loads(metadata_path(final_cnn_path).read_text(encoding="utf-8"))
    contract = assert_final_metadata(final_metadata)
    _validate_protocol(legacy_metadata, final_metadata, output.stem)

    legacy_rows = read_csv(legacy_path)
    final_rows = read_csv(final_cnn_path)
    legacy_by_key = {scenario_key(row): row for row in legacy_rows}
    final_by_key = {scenario_key(row): row for row in final_rows}
    if len(legacy_by_key) != len(legacy_rows) or len(final_by_key) != len(final_rows):
        raise ValueError(f"{output.stem} contains duplicate scenario keys")
    if set(legacy_by_key) != set(final_by_key):
        raise ValueError(f"{output.stem} legacy/final scenario keys do not match")

    merged_rows = []
    for key in sorted(legacy_by_key):
        old = legacy_by_key[key]
        new = final_by_key[key]
        cnn_columns = {
            name: value for name, value in new.items()
            if name.startswith("cnn_rrt_star_")
        }
        if not cnn_columns:
            raise ValueError(f"Final rerun has no CNN columns for {key}")
        merged = {
            name: value for name, value in old.items()
            if not name.startswith("cnn_rrt_star_")
        }
        merged.update(cnn_columns)
        merged_rows.append(merged)

    legacy_runs = [
        row for row in read_csv(runs_path(legacy_path))
        if row.get("planner") != "cnn_rrt_star"
    ]
    final_runs = [
        row for row in read_csv(runs_path(final_cnn_path))
        if row.get("planner") == "cnn_rrt_star"
    ]
    expected_cnn_runs = (
        int(final_metadata["arguments"]["num_maps"])
        * int(final_metadata["arguments"]["pairs_per_map"])
        * int(final_metadata["arguments"]["runs"])
    )
    if len(final_runs) != expected_cnn_runs:
        raise ValueError(
            f"{output.stem} has {len(final_runs)} final CNN runs; "
            f"expected {expected_cnn_runs}"
        )
    errors = [row for row in final_runs if row.get("error", "").strip()]
    if errors:
        raise ValueError(f"{output.stem} final CNN rerun contains execution errors")

    output.parent.mkdir(parents=True, exist_ok=True)
    SUITE._write_csv_records(output, merged_rows)
    SUITE._write_csv_records(
        output.with_name(f"{output.stem}_runs.csv"), legacy_runs + final_runs,
    )
    SUITE._write_csv_records(
        output.with_name(f"{output.stem}_summary.csv"),
        SUITE.build_summary(merged_rows, planners),
    )
    SUITE._write_csv_records(
        output.with_name(f"{output.stem}_paired.csv"),
        SUITE.build_pairwise_table(
            merged_rows, planners, "cnn_rrt_star",
            bootstrap_samples=bootstrap_samples, bootstrap_seed=seed,
        ),
    )
    SUITE._write_csv_records(
        output.with_name(f"{output.stem}_tests.csv"),
        SUITE.build_paired_tests(merged_rows, planners, "cnn_rrt_star"),
    )

    arguments = dict(final_metadata.get("arguments", {}))
    arguments["planners"] = list(planners)
    arguments["reference"] = "cnn_rrt_star"
    metadata = {
        "arguments": arguments,
        "planners": {name: SUITE.PLANNERS[name].__dict__ for name in planners},
        "cnn_algorithm": contract,
        "reproducibility": final_metadata.get("reproducibility", {}),
        "merge": {
            "policy": "reuse unchanged planners; replace only matched CNN columns/runs",
            "legacy_source": str(legacy_path.resolve()),
            "legacy_sha256": sha256(legacy_path),
            "final_cnn_source": str(final_cnn_path.resolve()),
            "final_cnn_sha256": sha256(final_cnn_path),
        },
    }
    metadata_path(output).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Merged Final CNN-RRT* into {output}")


def main(argv=None) -> int:
    args = parse_args(argv)
    legacy_dir = args.legacy_dir.resolve()
    final_dir = args.final_dir.resolve()
    if "representative_paths" in args.families:
        merge_bundle(
            legacy_dir / "representative_paths__path_archive.csv",
            final_dir / "final_cnn__fixed_budget__b1000.csv",
            final_dir / "representative_paths__path_archive.csv",
            PATH_PLANNERS,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

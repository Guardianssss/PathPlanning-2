#!/usr/bin/env python3
"""Run the C/F/E module ablation plus queue control on the frozen 270-scene protocol."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from final_cnn_rrt_star_config import (
    cli_args as final_cnn_cli_args,
    validate_checkpoint,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Full model, minus C, minus F, minus E, and efficiency-only queue control.
PLANNERS = (
    "cnn_rrt_star",
    "cnn_rrt_star_random_rank",
    "cnn_rrt_star_global_pool",
    "cnn_rrt_star_length_tree",
    "cnn_rrt_star_no_queue",
)
PAPER_WIND_SPEEDS = (2, 5, 8)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+", choices=("test", "run"),
        default=("test", "run"),
    )
    parser.add_argument("--map-list", default="3D/benchmark_results/test_maps_30.txt")
    parser.add_argument("--num-maps", type=int, default=30)
    parser.add_argument("--pairs-per-map", type=int, default=3)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--sample-steps", type=int, default=600)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument(
        "--output-dir",
        default="3D/benchmark_results/wing_module_ablation_cfe",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def absolute(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()


def run(command: list[object], execute: bool) -> None:
    text = subprocess.list2cmdline([str(item) for item in command])
    print(f"> {text}", flush=True)
    if execute:
        subprocess.run([str(item) for item in command], cwd=PROJECT_ROOT, check=True)


def validate_bundle(path: Path, args) -> None:
    summary_path = path.with_name(f"{path.stem}_summary.csv")
    metadata_path = path.with_name(f"{path.stem}_metadata.json")
    if not summary_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Incomplete component bundle for {path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    arguments = metadata.get("arguments", {})
    if (
        bool(arguments.get("one_wind_per_map"))
        or tuple(arguments.get("wind_speeds") or ()) != PAPER_WIND_SPEEDS
        or int(arguments.get("num_maps", -1)) != args.num_maps
        or int(arguments.get("pairs_per_map", -1)) != args.pairs_per_map
        or int(arguments.get("runs", -1)) != args.runs
        or int(arguments.get("sample_steps", -1)) != args.sample_steps
        or int(arguments.get("seed", -1)) != args.seed
        or arguments.get("stop_policy") != "first"
        or tuple(arguments.get("planners", ())) != PLANNERS
    ):
        raise ValueError(f"Component metadata protocol mismatch: {metadata_path}")
    runs_path = path.with_name(f"{path.stem}_runs.csv")
    with runs_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    errors = [row for row in rows if row.get("error")]
    if errors:
        raise ValueError(f"{len(errors)} runtime errors in {runs_path}; inspect before analysis")
    # Every condition must use the same geometry/wind/endpoints and run seeds.
    keys = {}
    for planner in PLANNERS:
        selected = [row for row in rows if row["planner"] == planner]
        keys[planner] = [tuple(row.get(k, "") for k in
                               ("map", "wind", "scenario", "run", "seed"))
                         for row in selected]
        if len(set(keys[planner])) != len(keys[planner]):
            raise ValueError(f"Duplicate run keys for {planner}")
    reference = set(keys[PLANNERS[0]])
    if any(set(value) != reference for value in keys.values()):
        raise ValueError("Unpaired scenario/seed sets across module conditions")
    with summary_path.open(encoding="utf-8-sig", newline="") as stream:
        summary = {row["planner"]: row for row in csv.DictReader(stream)}
    expected = args.num_maps * len(PAPER_WIND_SPEEDS) * args.pairs_per_map * args.runs
    for planner in PLANNERS:
        attempts = int(float(summary.get(planner, {}).get("attempts", -1)))
        if attempts != expected or len(keys[planner]) != expected:
            raise ValueError(
                f"{summary_path}: {planner} has {attempts} attempts; "
                f"expected {expected}"
            )


def benchmark_command(args, *, audit_only: bool = False) -> list[object]:
    output_dir = absolute(args.output_dir)
    first = output_dir / f"wing_cfe_first_b{args.sample_steps}cap.csv"
    command: list[object] = [
        sys.executable,
        PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
        "--planners", *PLANNERS,
        "--reference", "cnn_rrt_star",
        *final_cnn_cli_args(PROJECT_ROOT),
        "--device", args.device,
    ]
    if audit_only:
        return [*command, "--torch-threads", args.torch_threads, "--audit-only"]
    return [
        *command,
        "--map-list", absolute(args.map_list),
        "--wind-speeds", *PAPER_WIND_SPEEDS,
        "--num-maps", args.num_maps,
        "--pairs-per-map", args.pairs_per_map,
        "--runs", args.runs,
        "--sample-steps", args.sample_steps,
        "--stop-policy", "first",
        "--workers", args.workers,
        "--torch-threads", args.torch_threads,
        "--seed", args.seed,
        "--bootstrap-samples", args.bootstrap_samples,
        "--output", first,
    ]


def main(argv=None) -> int:
    args = parse_args(argv)
    validate_checkpoint(PROJECT_ROOT)
    if min(
        args.num_maps, args.pairs_per_map, args.runs, args.sample_steps,
        args.workers, args.torch_threads, args.bootstrap_samples,
    ) < 1:
        raise ValueError("All counts and budgets must be positive")
    output_dir = absolute(args.output_dir)
    raw_first = output_dir / f"wing_cfe_first_b{args.sample_steps}cap.csv"
    expected_attempts = (
        args.num_maps * len(PAPER_WIND_SPEEDS)
        * args.pairs_per_map * args.runs
    )
    print(
        "Protocol: "
        f"{args.num_maps} geometries x {len(PAPER_WIND_SPEEDS)} wind speeds x "
        f"{args.pairs_per_map} endpoint pairs = "
        f"{args.num_maps * len(PAPER_WIND_SPEEDS) * args.pairs_per_map} scenes; "
        f"{args.runs} seeds = {expected_attempts} runs per planner."
    )

    if "test" in args.stages:
        run(benchmark_command(args, audit_only=True), args.execute)
    if "run" in args.stages:
        if args.execute:
            output_dir.mkdir(parents=True, exist_ok=True)
        if (
            args.execute and not args.overwrite
            and list(output_dir.glob(f"{raw_first.stem}*"))
        ):
            raise FileExistsError(
                f"Raw final-CNN component output exists under {output_dir}; "
                "pass --overwrite to replace it"
            )
        run(benchmark_command(args), args.execute)
        if args.execute:
            validate_bundle(raw_first, args)
    if not args.execute:
        print("Dry run only; add --execute to run the commands.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

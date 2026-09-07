#!/usr/bin/env python3
"""Run the final 2x2 tree-mechanism ablation for CNN-RRT*.

The four conditions share V5A-0 candidate ranking, the Top-6 queue, the
5/80/15 sampling mixture, maps, endpoints and random seeds. Planning stops at
the first feasible solution; 600 iterations are only the failure cap.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from final_cnn_rrt_star_config import (
    cli_args as final_cnn_cli_args,
    validate_checkpoint,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLANNERS = (
    "cnn_rrt_star",
    "cnn_rrt_star_no_energy_parent",
    "cnn_rrt_star_no_rewire",
    "cnn_rrt_star_no_parent_no_rewire",
)
SIDECAR_SUFFIXES = ("", "_runs", "_summary", "_paired", "_tests", "_metadata")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+", choices=("test", "run"), default=("test", "run"),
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
        "--output-dir", default="3D/benchmark_results/final_component_ablation_8015",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def absolute(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()


def output_path(args) -> Path:
    output_dir = absolute(args.output_dir)
    return output_dir / f"final_components_first_b{args.sample_steps}cap.csv"


def bundle_paths(path: Path) -> list[Path]:
    return [
        path if not suffix else path.with_name(f"{path.stem}{suffix}{path.suffix}")
        for suffix in SIDECAR_SUFFIXES
    ]


def run(command: list[object], execute: bool) -> None:
    print("> " + subprocess.list2cmdline([str(item) for item in command]), flush=True)
    if execute:
        subprocess.run([str(item) for item in command], cwd=PROJECT_ROOT, check=True)


def benchmark_command(args, *, audit_only: bool) -> list[object]:
    command: list[object] = [
        sys.executable,
        PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
        "--planners", *PLANNERS,
        "--reference", "cnn_rrt_star",
        *final_cnn_cli_args(PROJECT_ROOT),
        "--device", args.device,
    ]
    if audit_only:
        return [*command, "--audit-only"]
    first_output = output_path(args)
    return [
        *command,
        "--map-list", absolute(args.map_list),
        "--wind-speeds", "2", "5", "8",
        "--num-maps", args.num_maps,
        "--pairs-per-map", args.pairs_per_map,
        "--runs", args.runs,
        "--sample-steps", args.sample_steps,
        "--stop-policy", "first",
        "--workers", args.workers,
        "--torch-threads", args.torch_threads,
        "--seed", args.seed,
        "--bootstrap-samples", args.bootstrap_samples,
        "--output", first_output,
    ]


def main(argv=None) -> int:
    args = parse_args(argv)
    counts = (
        args.num_maps, args.pairs_per_map, args.runs, args.sample_steps,
        args.workers, args.torch_threads, args.bootstrap_samples,
    )
    if min(counts) < 1:
        raise ValueError("Counts, budget, workers and bootstrap samples must be positive")

    validate_checkpoint(PROJECT_ROOT)

    first_output = output_path(args)
    first_output.parent.mkdir(parents=True, exist_ok=True)
    if "run" in args.stages and args.execute and not args.overwrite:
        existing = [path for path in bundle_paths(first_output) if path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite an existing result bundle: "
                + ", ".join(str(path) for path in existing)
                + "; pass --overwrite to replace it."
            )

    if "test" in args.stages:
        run(benchmark_command(args, audit_only=True), args.execute)
    if "run" in args.stages:
        run(benchmark_command(args, audit_only=False), args.execute)
    if not args.execute:
        print("Dry run only; add --execute to run the displayed stages.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run first-solution P0 parent-selection/rewiring ablations (600-step cap)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLANNERS = (
    "cnn_rrt_star",
    "cnn_rrt_star_no_energy_parent",
    "cnn_rrt_star_no_rewire",
    "cnn_rrt_star_no_parent_no_rewire",
)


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
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument(
        "--output",
        default=(
            "3D/benchmark_results/p0_tree_ablation/"
            "p0_tree_first_b600cap.csv"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def run(command: list[object], execute: bool) -> None:
    printable = subprocess.list2cmdline([str(item) for item in command])
    print(f"> {printable}", flush=True)
    if execute:
        subprocess.run([str(item) for item in command], cwd=PROJECT_ROOT, check=True)


def benchmark_command(args, audit_only=False):
    model_dir = PROJECT_ROOT / "3D" / "models" / "optimized_v73"
    command: list[object] = [
        sys.executable,
        PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
        "--planners", *PLANNERS,
        "--reference", "cnn_rrt_star",
        "--model", model_dir / "ranker_v73.pt",
        "--cnn-prefilter-model", model_dir / "prefilter_v5a0.pt",
        "--cnn-two-stage-top-k", "8",
        "--cnn-score-location", "steered",
        "--cnn-candidate-execution", "requested",
        "--cnn-rate", "0.80",
        "--cnn-direct-frontier-rate", "0.0",
        "--global-rate", "0.15",
        "--stagnation-steps", "100",
        "--stagnation-global-rate", "0.30",
        "--candidates", "30",
        "--queue-size", "6",
        "--device", args.device,
    ]
    if audit_only:
        return [*command, "--audit-only"]
    return [
        *command,
        "--map-list", args.map_list,
        "--one-wind-per-map",
        "--num-maps", args.num_maps,
        "--pairs-per-map", args.pairs_per_map,
        "--runs", args.runs,
        "--sample-steps", args.sample_steps,
        "--stop-policy", "first",
        "--workers", args.workers,
        "--torch-threads", args.torch_threads,
        "--seed", args.seed,
        "--bootstrap-samples", args.bootstrap_samples,
        "--output", (PROJECT_ROOT / args.output).resolve(),
    ]


def main(argv=None):
    args = parse_args(argv)
    counts = (
        args.num_maps, args.pairs_per_map, args.runs, args.sample_steps,
        args.workers, args.torch_threads, args.bootstrap_samples,
    )
    if min(counts) < 1:
        raise ValueError("Counts, cap, workers and bootstrap samples must be positive")
    model_dir = PROJECT_ROOT / "3D" / "models" / "optimized_v73"
    for name in ("ranker_v73.pt", "prefilter_v5a0.pt"):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)
    if "test" in args.stages:
        run(benchmark_command(args, audit_only=True), args.execute)
    if "run" in args.stages:
        output = (PROJECT_ROOT / args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        if args.execute and output.exists() and not args.overwrite:
            raise FileExistsError(
                f"Refusing to overwrite {output}; pass --overwrite to replace it."
            )
        run(benchmark_command(args), args.execute)
    if not args.execute:
        print("Dry run only; add --execute to run the experiment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run one 600-step search and save first/final 5/80/15 ablation snapshots."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLANNERS = (
    "energy_rrt_star",
    "energy_frontier_rrt_star",
    "cnn_rrt_star",
    "cnn_rrt_star_random_rank",
    "cnn_rrt_star_global_pool",
    "cnn_rrt_star_no_stagnation",
    "cnn_rrt_star_no_queue",
    "cnn_rrt_star_mask_local_wind",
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
            "3D/benchmark_results/component_ablation_8015/"
            "component_ablation_b600.csv"
        ),
    )
    parser.add_argument(
        "--first-output",
        default=(
            "3D/benchmark_results/component_ablation_8015/"
            "component_ablation_first.csv"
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


def benchmark_command(args, *, audit_only: bool) -> list[object]:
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
        "--frontier-rate", "0.20",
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
        "--num-maps", str(args.num_maps),
        "--pairs-per-map", str(args.pairs_per_map),
        "--runs", str(args.runs),
        "--sample-steps", str(args.sample_steps),
        "--stop-policy", "budget",
        "--workers", str(args.workers),
        "--torch-threads", str(args.torch_threads),
        "--seed", str(args.seed),
        "--bootstrap-samples", str(args.bootstrap_samples),
        "--first-snapshot-output", str((PROJECT_ROOT / args.first_output).resolve()),
        "--output", str((PROJECT_ROOT / args.output).resolve()),
    ]


def main(argv=None) -> int:
    args = parse_args(argv)
    if min(
        args.num_maps, args.pairs_per_map, args.runs, args.sample_steps,
        args.workers, args.torch_threads, args.bootstrap_samples,
    ) < 1:
        raise ValueError("Counts, budgets, workers and bootstrap samples must be positive")
    model_dir = PROJECT_ROOT / "3D" / "models" / "optimized_v73"
    for name in ("ranker_v73.pt", "prefilter_v5a0.pt"):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)

    if "test" in args.stages:
        run(benchmark_command(args, audit_only=True), args.execute)
    if "run" in args.stages:
        output = (PROJECT_ROOT / args.output).resolve()
        first_output = (PROJECT_ROOT / args.first_output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        existing = [path for path in (output, first_output) if path.exists()]
        if args.execute and existing and not args.overwrite:
            raise FileExistsError(
                "Refusing to overwrite existing output(s): "
                + ", ".join(str(path) for path in existing)
                + "; pass --overwrite to replace them."
            )
        run(benchmark_command(args, audit_only=False), args.execute)
    if not args.execute:
        print("Dry run only; add --execute to execute the displayed commands.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

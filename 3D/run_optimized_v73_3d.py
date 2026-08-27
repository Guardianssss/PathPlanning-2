#!/usr/bin/env python3
"""Run CNN-RRT* with V5A-0 prefilter and lightweight physical ranking."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-list", default="3D/benchmark_results/test_maps_30.txt")
    parser.add_argument("--num-maps", type=int, default=30)
    parser.add_argument("--pairs-per-map", type=int, default=3)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--sample-steps", type=int, default=600)
    parser.add_argument("--stop-policy", choices=("first", "budget"), default="first")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-paths", action="store_true")
    parser.add_argument(
        "--output", default="3D/benchmark_results/optimized_v73/baseline.csv",
    )
    parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args()
    return args, extra


def main():
    args, extra = parse_args()
    model_dir = PROJECT_ROOT / "3D" / "models" / "optimized_v73"
    ranker = model_dir / "ranker_v73.pt"
    prefilter = model_dir / "prefilter_v5a0.pt"
    for path in (ranker, prefilter):
        if not path.is_file():
            raise FileNotFoundError(path)
    command = [
        sys.executable, PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
        "--map-list", PROJECT_ROOT / args.map_list, "--one-wind-per-map",
        "--planners", "cnn_rrt_star", "--reference", "cnn_rrt_star",
        "--model", ranker, "--cnn-prefilter-model", prefilter,
        "--cnn-two-stage-top-k", "8", "--cnn-score-location", "steered",
        "--cnn-candidate-execution", "requested", "--candidates", "30",
        "--queue-size", "6", "--cnn-rate", "0.80",
        "--cnn-direct-frontier-rate", "0.0", "--global-rate", "0.15",
        "--num-maps", str(args.num_maps),
        "--pairs-per-map", str(args.pairs_per_map), "--runs", str(args.runs),
        "--sample-steps", str(args.sample_steps), "--stop-policy", args.stop_policy,
        "--workers", str(args.workers), "--torch-threads", str(args.torch_threads),
        "--device", args.device, "--seed", str(args.seed),
        "--output", PROJECT_ROOT / args.output,
    ]
    if args.save_paths:
        command.append("--save-paths")
    command.extend(extra)
    printable = subprocess.list2cmdline([str(item) for item in command])
    print(f"> {printable}", flush=True)
    if not args.dry_run:
        subprocess.run([str(item) for item in command], cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()

"""Paired evaluation of legacy and redesigned energy-goal VFRRT."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=("test", "screen"),
                        default=("test", "screen"))
    parser.add_argument("--map-list", default="3D/benchmark_results/test_maps_30.txt")
    parser.add_argument("--num-maps", type=int, default=30)
    parser.add_argument("--pairs-per-map", type=int, default=3)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--sample-steps", type=int, default=600)
    parser.add_argument("--stop-policy", choices=("first", "budget"), default="first")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="3D/benchmark_results/vfrrt_redesign/vfrrt_first_b600.csv",
    )
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def run(command: list[str], execute: bool) -> None:
    print("> " + subprocess.list2cmdline(command), flush=True)
    if execute:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    if "test" in args.stages:
        if importlib.util.find_spec("pytest") is not None:
            command = [
                sys.executable, "-m", "pytest", "-q",
                "tests/test_p0_planners_3d.py",
            ]
        else:
            command = [sys.executable, "3D/check_p0_planners_3d.py"]
        run(command, args.execute)
    if "screen" in args.stages:
        output = PROJECT_ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        run(
            [
                sys.executable, "3D/benchmark_planner_suite_3d.py",
                "--map-list", args.map_list,
                "--one-wind-per-map",
                "--planners", "rrt_star", "vfrrt_legacy", "vfrrt",
                "--reference", "rrt_star",
                "--num-maps", str(args.num_maps),
                "--pairs-per-map", str(args.pairs_per_map),
                "--runs", str(args.runs),
                "--sample-steps", str(args.sample_steps),
                "--stop-policy", args.stop_policy,
                "--workers", str(args.workers),
                "--torch-threads", "1",
                "--seed", str(args.seed),
                "--output", str(output),
            ],
            args.execute,
        )
    if not args.execute:
        print("Dry run only; add --execute to run the commands.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

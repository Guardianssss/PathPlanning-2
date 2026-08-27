"""Run P0 planner regression tests and the paired first-stage screen.

The default is a dry run.  Add ``--execute`` to run the selected stages.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
P0_PLANNERS = [
    "rrt_star",
    "informed_rrt_star",
    "bidirectional_rrt_star",
    "heuristic_bidirectional_rrt_star",
    "rrt_star_smart",
    "rrt_sharp",
    "sorrt_star",
    "bit_star",
    "vfrrt",
    "trrt",
]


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
    parser.add_argument("--reference", default="rrt_star")
    parser.add_argument("--planners", nargs="+", default=P0_PLANNERS)
    parser.add_argument(
        "--output",
        default="3D/benchmark_results/p0_stage1_screening/p0_first_b600.csv",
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
            test_command = [
                sys.executable, "-m", "pytest", "-q",
                "tests/test_p0_planners_3d.py",
            ]
        else:
            print(
                "pytest is not installed; using the dependency-free P0 self-check.",
                flush=True,
            )
            test_command = [sys.executable, "3D/check_p0_planners_3d.py"]
        run(test_command, args.execute)
    if "screen" in args.stages:
        output = PROJECT_ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "3D/benchmark_planner_suite_3d.py",
            "--map-list", args.map_list,
            "--one-wind-per-map",
            "--planners", *args.planners,
            "--reference", args.reference,
            "--num-maps", str(args.num_maps),
            "--pairs-per-map", str(args.pairs_per_map),
            "--runs", str(args.runs),
            "--sample-steps", str(args.sample_steps),
            "--stop-policy", args.stop_policy,
            "--workers", str(args.workers),
            "--torch-threads", "1",
            "--seed", str(args.seed),
            "--output", str(output),
        ]
        run(command, args.execute)
    if not args.execute:
        print("Dry run only; add --execute to run the commands.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run only stage-2 new comparators and the modified CNN-RRT*, then merge."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RERUN_PLANNERS = [
    "heuristic_bidirectional_rrt_star", "rrt_sharp", "vfrrt", "cnn_rrt_star",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+", choices=("test", "run", "merge"),
        default=("test", "run", "merge"),
    )
    parser.add_argument("--map-list", default="3D/benchmark_results/test_maps_30.txt")
    parser.add_argument("--num-maps", type=int, default=30)
    parser.add_argument("--pairs-per-map", type=int, default=3)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--sample-steps", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="3D/benchmark_results/stage2_new_comparisons/stage2_main_rerun.csv",
    )
    parser.add_argument(
        "--combined-output",
        default="3D/benchmark_results/stage2_new_comparisons/stage2_combined_main.csv",
    )
    parser.add_argument(
        "--frozen", default="3D/benchmark_results/planner_suite.csv",
        help="Frozen wide main-table source; existing planners are read from here.",
    )
    parser.add_argument(
        "--frozen-runs", default="3D/benchmark_results/planner_suite_runs.csv",
    )
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def run(command: list[str], execute: bool) -> None:
    print("> " + subprocess.list2cmdline(command), flush=True)
    if execute:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    model_dir = PROJECT_ROOT / "3D" / "models" / "optimized_v73"
    ranker = model_dir / "ranker_v73.pt"
    prefilter = model_dir / "prefilter_v5a0.pt"
    for path in (ranker, prefilter):
        if not path.is_file():
            raise FileNotFoundError(path)
    if "test" in args.stages:
        run([sys.executable, "3D/check_stage2_new_comparisons_3d.py"], args.execute)
        run(
            [
                sys.executable, "3D/benchmark_planner_suite_3d.py",
                "--planners", *RERUN_PLANNERS,
                "--reference", "cnn_rrt_star",
                "--model", str(ranker),
                "--cnn-prefilter-model", str(prefilter),
                "--cnn-two-stage-top-k", "8",
                "--cnn-score-location", "steered",
                "--cnn-candidate-execution", "requested",
                "--cnn-rate", "0.80",
                "--cnn-direct-frontier-rate", "0.0",
                "--global-rate", "0.15",
                "--device", args.device,
                "--audit-only",
            ],
            args.execute,
        )
    if "run" in args.stages:
        output = (PROJECT_ROOT / args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        run(
            [
                sys.executable, "3D/benchmark_planner_suite_3d.py",
                "--map-list", args.map_list,
                "--planners", *RERUN_PLANNERS,
                "--reference", "cnn_rrt_star",
                "--model", str(ranker),
                "--cnn-prefilter-model", str(prefilter),
                "--cnn-two-stage-top-k", "8",
                "--cnn-score-location", "steered",
                "--cnn-candidate-execution", "requested",
                "--cnn-rate", "0.80",
                "--cnn-direct-frontier-rate", "0.0",
                "--global-rate", "0.15",
                "--num-maps", str(args.num_maps),
                "--pairs-per-map", str(args.pairs_per_map),
                "--runs", str(args.runs),
                "--sample-steps", str(args.sample_steps),
                "--stop-policy", "first",
                "--workers", str(args.workers),
                "--torch-threads", str(args.torch_threads),
                "--device", args.device,
                "--seed", str(args.seed),
                "--output", str(output),
            ],
            args.execute,
        )
    if "merge" in args.stages:
        run(
            [
                sys.executable, "3D/merge_stage2_new_comparisons_3d.py",
                "--frozen", args.frozen,
                "--frozen-runs", args.frozen_runs,
                "--rerun", args.output,
                "--output", args.combined_output,
                "--seed", str(args.seed),
            ],
            args.execute,
        )
    if not args.execute:
        print("Dry run only; add --execute to run the commands.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

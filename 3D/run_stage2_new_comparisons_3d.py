"""Selectively rerun main-table planners and merge with unchanged records."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from final_cnn_rrt_star_config import (
    cli_args as final_cnn_cli_args,
    validate_checkpoint,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RERUN_PLANNERS = ["cnn_rrt_star"]
LEARNING_PLANNERS = ["nrrt_star_3d", "rrtformer_3d"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+", choices=("test", "run", "merge"),
        default=("test", "run", "merge"),
    )
    parser.add_argument(
        "--planners", nargs="+", default=RERUN_PLANNERS,
        help="Only these main-table planners are executed in the run stage.",
    )
    parser.add_argument(
        "--reference",
        help="Reference used only for this batch's interim paired files.",
    )
    parser.add_argument("--map-list", default="3D/benchmark_results/test_maps_30.txt")
    parser.add_argument(
        "--endpoint-source",
        default=(
            "3D/benchmark_results/stage2_new_comparisons/"
            "stage2_final_cnn_rerun.csv"
        ),
        help="Canonical current main-table scenarios used for identical endpoints.",
    )
    parser.add_argument("--num-maps", type=int, default=30)
    parser.add_argument("--pairs-per-map", type=int, default=3)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--sample-steps", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    parser.add_argument(
        "--cnn-rerun",
        default="3D/benchmark_results/stage2_new_comparisons/stage2_final_cnn_rerun.csv",
        help="Completed final CNN batch reused when merging learning baselines.",
    )
    parser.add_argument(
        "--nrrt-model",
        default="3D/models/learning_baselines/nrrt_star_3d.pt",
    )
    parser.add_argument(
        "--rrtformer-model",
        default="3D/models/learning_baselines/rrtformer_3d.pt",
    )
    parser.add_argument(
        "--comparator-source",
        default="3D/benchmark_results/stage2_new_comparisons/stage2_main_rerun.csv",
        help="Completed unchanged Heuristic Bi-RRT*/RRT#/VFRRT source.",
    )
    parser.add_argument(
        "--comparator-source-runs",
        default="3D/benchmark_results/stage2_new_comparisons/stage2_main_rerun_runs.csv",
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
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def run(command: list[str], execute: bool) -> None:
    print("> " + subprocess.list2cmdline(command), flush=True)
    if execute:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    planners = list(dict.fromkeys(args.planners))
    if not planners:
        raise ValueError("--planners cannot be empty")
    unsupported = sorted(set(planners) - set(RERUN_PLANNERS + LEARNING_PLANNERS))
    if unsupported:
        raise ValueError(f"Unsupported selective rerun planners: {unsupported}")
    reference = args.reference or (
        "cnn_rrt_star" if "cnn_rrt_star" in planners else planners[0]
    )
    if reference not in planners:
        raise ValueError("--reference must also be included in --planners")
    if "cnn_rrt_star" in planners:
        validate_checkpoint(PROJECT_ROOT)
    if args.output is None:
        args.output = (
            "3D/benchmark_results/learning_baselines/learning_guided_main_first_matched.csv"
            if set(planners) == set(LEARNING_PLANNERS)
            else "3D/benchmark_results/stage2_new_comparisons/stage2_final_cnn_rerun.csv"
        )

    # PyTorch and the Windows FAISS wheel load different OpenMP runtimes.
    # These inherited settings prevent worker crashes and thread oversubscription.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    model_args = [
        "--nrrt-model", args.nrrt_model,
        "--rrtformer-model", args.rrtformer_model,
    ]
    if "cnn_rrt_star" in planners:
        model_args.extend(final_cnn_cli_args(PROJECT_ROOT))
    if "test" in args.stages:
        if "merge" in args.stages:
            run([sys.executable, "3D/check_stage2_new_comparisons_3d.py"], args.execute)
        run(
            [
                sys.executable, "3D/benchmark_planner_suite_3d.py",
                "--planners", *planners,
                "--reference", reference,
                *model_args,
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
                "--endpoint-source", args.endpoint_source,
                "--wind-speeds", "2", "5", "8",
                "--planners", *planners,
                "--reference", reference,
                *model_args,
                "--num-maps", str(args.num_maps),
                "--pairs-per-map", str(args.pairs_per_map),
                "--runs", str(args.runs),
                "--sample-steps", str(args.sample_steps),
                "--stop-policy", "first",
                "--workers", str(args.workers),
                "--torch-threads", str(args.torch_threads),
                "--device", args.device,
                "--seed", str(args.seed),
                "--bootstrap-samples", str(args.bootstrap_samples),
                "--output", str(output),
                *(["--resume"] if args.resume else []),
            ],
            args.execute,
        )
    if "merge" in args.stages:
        run(
            [
                sys.executable, "3D/merge_stage2_new_comparisons_3d.py",
                "--frozen", args.frozen,
                "--frozen-runs", args.frozen_runs,
                "--comparators", args.comparator_source,
                "--comparator-runs", args.comparator_source_runs,
                "--rerun", args.cnn_rerun,
                *(
                    ["--learning-rerun", args.output]
                    if any(planner in LEARNING_PLANNERS for planner in planners)
                    else []
                ),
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

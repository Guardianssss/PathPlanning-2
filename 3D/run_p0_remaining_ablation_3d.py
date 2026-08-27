#!/usr/bin/env python3
"""Run the remaining P0 ablations in a fixed, paired protocol.

Stages run sequentially:
1. ``tree_budget`` repeats the parent-selection/rewiring factorial ablation at
   the complete 600-step budget while preserving the first-solution snapshot.
2. ``score_wind`` evaluates the archived learned-residual baseline, the new
   lightweight explicit-physics production scorer, matched neural-only, and
   strictly no-wind legacy-residual V7-3 under first-solution stopping with a
   600-step cap.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TREE_PLANNERS = (
    "cnn_rrt_star",
    "cnn_rrt_star_no_energy_parent",
    "cnn_rrt_star_no_rewire",
    "cnn_rrt_star_no_parent_no_rewire",
)
SCORE_WIND_PLANNERS = (
    "cnn_rrt_star_legacy_residual",
    "cnn_rrt_star",
    "cnn_rrt_star_neural_only",
    "cnn_rrt_star_no_wind_legacy_residual",
)
AUDIT_PLANNERS = tuple(dict.fromkeys((*TREE_PLANNERS, *SCORE_WIND_PLANNERS)))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+",
        choices=("test", "tree_budget", "score_wind"),
        default=("test", "tree_budget", "score_wind"),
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
        "--output-dir", default="3D/benchmark_results/p0_remaining_ablation",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def absolute(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()


def run(command: list[object], execute: bool) -> None:
    print("> " + subprocess.list2cmdline([str(item) for item in command]), flush=True)
    if execute:
        subprocess.run([str(item) for item in command], cwd=PROJECT_ROOT, check=True)


def common_command(
    args, planners: tuple[str, ...], reference: str = "cnn_rrt_star",
) -> list[object]:
    production = PROJECT_ROOT / "3D" / "models" / "optimized_v73"
    ablations = PROJECT_ROOT / "3D" / "models" / "v7_score_wind_ablation"
    return [
        sys.executable,
        PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
        "--planners", *planners,
        "--reference", reference,
        "--model", production / "ranker_v73.pt",
        "--cnn-prefilter-model", production / "prefilter_v5a0.pt",
        "--neural-only-model",
        ablations / "neural_only" / "ranker_v73_neural_only.pt",
        "--no-wind-model", ablations / "no_wind" / "ranker_v73_no_wind.pt",
        "--no-wind-prefilter-model",
        ablations / "no_wind" / "prefilter_v5a0_no_wind.pt",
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


def experiment_command(args, planners, stop_policy, output, reference="cnn_rrt_star"):
    return [
        *common_command(args, planners, reference),
        "--map-list", absolute(args.map_list),
        "--one-wind-per-map",
        "--num-maps", args.num_maps,
        "--pairs-per-map", args.pairs_per_map,
        "--runs", args.runs,
        "--sample-steps", args.sample_steps,
        "--stop-policy", stop_policy,
        "--workers", args.workers,
        "--torch-threads", args.torch_threads,
        "--seed", args.seed,
        "--bootstrap-samples", args.bootstrap_samples,
        "--output", output,
    ]


def main(argv=None) -> int:
    args = parse_args(argv)
    counts = (
        args.num_maps, args.pairs_per_map, args.runs, args.sample_steps,
        args.workers, args.torch_threads, args.bootstrap_samples,
    )
    if min(counts) < 1:
        raise ValueError("Experiment counts, cap and worker settings must be positive")

    required = (
        "3D/models/optimized_v73/ranker_v73.pt",
        "3D/models/optimized_v73/prefilter_v5a0.pt",
        "3D/models/v7_score_wind_ablation/neural_only/ranker_v73_neural_only.pt",
        "3D/models/v7_score_wind_ablation/no_wind/ranker_v73_no_wind.pt",
        "3D/models/v7_score_wind_ablation/no_wind/prefilter_v5a0_no_wind.pt",
    )
    for value in required:
        if not absolute(value).is_file():
            raise FileNotFoundError(absolute(value))

    output_dir = absolute(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "tree_budget": output_dir / "tree_mechanisms_budget_b600.csv",
        "score_wind": output_dir / "score_wind_first_b600cap.csv",
    }
    if args.execute and not args.overwrite:
        existing = [path for stage, path in outputs.items() if stage in args.stages and path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing outputs: "
                + ", ".join(str(path) for path in existing)
                + "; pass --overwrite to replace them."
            )

    if "test" in args.stages:
        run([*common_command(args, AUDIT_PLANNERS), "--audit-only"], args.execute)
    if "tree_budget" in args.stages:
        run(
            experiment_command(
                args, TREE_PLANNERS, "budget", outputs["tree_budget"],
            ),
            args.execute,
        )
    if "score_wind" in args.stages:
        run(
            experiment_command(
                args, SCORE_WIND_PLANNERS, "first", outputs["score_wind"],
                reference="cnn_rrt_star_legacy_residual",
            ),
            args.execute,
        )
    if not args.execute:
        print("Dry run only; add --execute to run the stages sequentially.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

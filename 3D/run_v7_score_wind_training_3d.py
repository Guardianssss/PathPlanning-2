#!/usr/bin/env python3
"""Train matched V7-3 Neural-Only and NoWind ablation checkpoints."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=("neural_only", "no_wind"),
        default=("neural_only", "no_wind"),
    )
    parser.add_argument(
        "--ranker-dataset",
        default="datasets/shards_3d_v7_phase_candidate_groups_seed42",
    )
    parser.add_argument(
        "--patch-dataset",
        default="datasets/shards_3d_all_u258_quality_seed42",
    )
    parser.add_argument(
        "--output-dir", default="3D/models/v7_score_wind_ablation",
    )
    parser.add_argument("--ranker-epochs", type=int, default=50)
    parser.add_argument("--prefilter-epochs", type=int, default=80)
    parser.add_argument("--early-stop", type=int, default=8)
    parser.add_argument("--batch-groups", type=int, default=128)
    parser.add_argument("--prefilter-batch-size", type=int, default=128)
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--max-batches", type=int, default=0,
        help="Debug only: cap ranker batches per split; 0 uses all batches.",
    )
    parser.add_argument(
        "--max-prefilter-batches", type=int, default=0,
        help="Debug only: cap prefilter train/eval batches; 0 uses all batches.",
    )
    return parser.parse_args(argv)


def run(command: list[object], execute: bool) -> None:
    printable = subprocess.list2cmdline([str(item) for item in command])
    print(f"> {printable}", flush=True)
    if execute:
        subprocess.run(
            [str(item) for item in command], cwd=PROJECT_ROOT, check=True
        )


def ranker_command(args, variant: str, output: Path) -> list[object]:
    command: list[object] = [
        sys.executable,
        PROJECT_ROOT / "3D" / "train_online_energy_candidate_ranker_3d.py",
        "--dataset", (PROJECT_ROOT / args.ranker_dataset).resolve(),
        "--output", output,
        "--architecture", "v7_relative",
        "--variant", variant,
        "--epochs", args.ranker_epochs,
        "--early-stop", args.early_stop,
        "--batch-groups", args.batch_groups,
        "--device", args.device,
        "--seed", args.seed,
        "--max-batches", args.max_batches,
    ]
    if args.resume:
        command.append("--resume")
    return command


def prefilter_command(args, output: Path) -> list[object]:
    command: list[object] = [
        sys.executable,
        PROJECT_ROOT / "3D" / "train_patch_cnn_3d.py",
        "--dataset", (PROJECT_ROOT / args.patch_dataset).resolve(),
        "--output", output,
        "--architecture", "v5a0",
        "--epochs", args.prefilter_epochs,
        "--early-stop", args.early_stop,
        "--batch-size", args.prefilter_batch_size,
        "--loader-workers", args.loader_workers,
        "--device", args.device,
        "--seed", args.seed,
        "--no-wind-channels",
        "--max-train-batches", args.max_prefilter_batches,
        "--max-eval-batches", args.max_prefilter_batches,
    ]
    if args.resume:
        command.append("--resume")
    return command


def main(argv=None) -> int:
    args = parse_args(argv)
    counts = (
        args.ranker_epochs, args.prefilter_epochs, args.early_stop,
        args.batch_groups, args.prefilter_batch_size,
    )
    if min(counts) < 1 or min(
        args.loader_workers, args.max_batches, args.max_prefilter_batches
    ) < 0:
        raise ValueError("Epochs/batches must be positive and caps/workers non-negative")
    ranker_dataset = (PROJECT_ROOT / args.ranker_dataset).resolve()
    patch_dataset = (PROJECT_ROOT / args.patch_dataset).resolve()
    for dataset in (ranker_dataset, patch_dataset):
        if not dataset.is_dir():
            raise FileNotFoundError(dataset)
    output_dir = (PROJECT_ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if "neural_only" in args.models:
        target = output_dir / "neural_only" / "ranker_v73_neural_only.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        run(ranker_command(args, "neural_only", target), args.execute)

    if "no_wind" in args.models:
        target_dir = output_dir / "no_wind"
        target_dir.mkdir(parents=True, exist_ok=True)
        prefilter = target_dir / "prefilter_v5a0_no_wind.pt"
        ranker = target_dir / "ranker_v73_no_wind.pt"
        run(prefilter_command(args, prefilter), args.execute)
        run(ranker_command(args, "no_wind", ranker), args.execute)

    if not args.execute:
        print("Dry run only; add --execute to start training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

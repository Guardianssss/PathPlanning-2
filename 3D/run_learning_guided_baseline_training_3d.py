"""Sequentially prepare, train, and evaluate NRRT*-3D and RRT*former-3D.

The two models are intentionally trained one after the other so a 4 GB GPU is
not shared by two independent Python processes.  Each child pipeline owns its
dataset and checkpoint and can also be invoked separately.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NRRT_PIPELINE = PROJECT_ROOT / "3D" / "external" / "nirrt_star" / "project_pipeline_3d.py"
RRTFORMER_PIPELINE = PROJECT_ROOT / "3D" / "external" / "RRTformer" / "3d" / "project_pipeline_3d.py"
DEFAULT_SOURCE = PROJECT_ROOT / "datasets" / "scenarios_3d_all_u258_quality_seed42" / "scenarios"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "3D" / "models" / "learning_baselines"


def _run(command: list[str]) -> float:
    print("> " + subprocess.list2cmdline(command), flush=True)
    started = time.perf_counter()
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return time.perf_counter() - started


def _common_command(script: Path, args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(script),
        "--stages",
        *args.stages,
        "--source",
        str(Path(args.source).resolve()),
        "--max-train-scenarios",
        str(args.max_train_scenarios),
        "--max-val-scenarios",
        str(args.max_val_scenarios),
        "--max-test-scenarios",
        str(args.max_test_scenarios),
        "--loader-workers",
        str(args.loader_workers),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
    ]
    if args.overwrite_data:
        command.append("--overwrite")
    return command


def nrrt_command(args: argparse.Namespace) -> list[str]:
    command = _common_command(NRRT_PIPELINE, args)
    command.extend([
        "--dataset",
        str(Path(args.nrrt_dataset).resolve()),
        "--checkpoint",
        str(Path(args.nrrt_checkpoint).resolve()),
        "--n-points",
        str(args.nrrt_n_points),
        "--oversample-scale",
        str(args.nrrt_oversample_scale),
        "--path-radius",
        str(args.nrrt_path_radius),
        "--endpoint-radius",
        str(args.nrrt_endpoint_radius),
        "--epochs",
        str(args.nrrt_epochs),
        "--early-stop",
        str(args.nrrt_early_stop),
        "--val-every",
        str(args.nrrt_val_every),
        "--batch-size",
        str(args.nrrt_batch_size),
    ])
    if args.nrrt_amp:
        command.append("--amp")
    if args.nrrt_resume:
        command.append("--resume")
    if not args.nrrt_preload_data:
        command.append("--no-preload-data")
    return command


def rrtformer_command(args: argparse.Namespace) -> list[str]:
    command = _common_command(RRTFORMER_PIPELINE, args)
    command.extend([
        "--dataset",
        str(Path(args.rrtformer_dataset).resolve()),
        "--checkpoint",
        str(Path(args.rrtformer_checkpoint).resolve()),
        "--grid-size",
        str(args.rrtformer_grid_size),
        "--samples-per-scene",
        str(args.rrtformer_samples_per_scene),
        "--val-samples-per-scene",
        str(args.rrtformer_samples_per_scene),
        "--test-samples-per-scene",
        str(args.rrtformer_samples_per_scene),
        "--epochs",
        str(args.rrtformer_epochs),
        "--early-stop",
        str(args.rrtformer_early_stop),
        "--batch-size",
        str(args.rrtformer_batch_size),
    ])
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("nrrt", "rrtformer"),
        default=("nrrt", "rrtformer"),
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("prepare", "train", "evaluate"),
        default=("prepare", "train", "evaluate"),
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--max-train-scenarios", type=int, default=0)
    parser.add_argument("--max-val-scenarios", type=int, default=0)
    parser.add_argument("--max-test-scenarios", type=int, default=0)
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite-data",
        action="store_true",
        help="Delete and recreate each generated dataset before training.",
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_OUTPUT_DIR / "learning_guided_training_bundle.json"),
    )

    parser.add_argument(
        "--nrrt-dataset",
        default=str(PROJECT_ROOT / "datasets" / "nrrt_star_3d_pointcloud_seed42"),
    )
    parser.add_argument(
        "--nrrt-checkpoint",
        default=str(DEFAULT_OUTPUT_DIR / "nrrt_star_3d.pt"),
    )
    parser.add_argument("--nrrt-n-points", type=int, default=2048)
    parser.add_argument("--nrrt-oversample-scale", type=int, default=5)
    parser.add_argument("--nrrt-path-radius", type=float, default=10.0)
    parser.add_argument("--nrrt-endpoint-radius", type=float, default=10.0)
    parser.add_argument("--nrrt-epochs", type=int, default=40)
    parser.add_argument("--nrrt-early-stop", type=int, default=8)
    parser.add_argument("--nrrt-val-every", type=int, default=2)
    parser.add_argument("--nrrt-batch-size", type=int, default=2)
    parser.add_argument("--nrrt-resume", action="store_true")
    parser.add_argument(
        "--nrrt-preload-data",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--nrrt-amp",
        action="store_true",
        help="Opt in to FP16; the official PointNet++ can overflow on some GPUs.",
    )

    parser.add_argument(
        "--rrtformer-dataset",
        default=str(PROJECT_ROOT / "datasets" / "rrtformer_3d_energy_teacher_g32_seed42"),
    )
    parser.add_argument(
        "--rrtformer-checkpoint",
        default=str(DEFAULT_OUTPUT_DIR / "rrtformer_3d.pt"),
    )
    parser.add_argument("--rrtformer-grid-size", type=int, default=32)
    parser.add_argument("--rrtformer-samples-per-scene", type=int, default=8)
    parser.add_argument("--rrtformer-epochs", type=int, default=40)
    parser.add_argument("--rrtformer-early-stop", type=int, default=8)
    parser.add_argument("--rrtformer-batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.nrrt_n_points < 1024:
        parser.error("official NRRT* PointNet++ requires --nrrt-n-points >= 1024")
    return args


def main() -> int:
    args = parse_args()
    commands = {
        "nrrt": nrrt_command(args),
        "rrtformer": rrtformer_command(args),
    }
    records = []
    total_started = time.perf_counter()
    for model_name in args.models:
        duration = _run(commands[model_name])
        records.append({
            "model": model_name,
            "duration_seconds": duration,
            "command": commands[model_name],
        })
    manifest = {
        "complete": True,
        "models": list(args.models),
        "stages": list(args.stages),
        "source": str(Path(args.source).resolve()),
        "seed": args.seed,
        "duration_seconds": time.perf_counter() - total_started,
        "records": records,
    }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved combined training manifest: {manifest_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

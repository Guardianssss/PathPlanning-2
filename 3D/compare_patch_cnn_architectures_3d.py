#!/usr/bin/env python3
"""Create a reproducible horizontal comparison for PatchCNN3D V0-V4."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (  # noqa: E402
    ARCHITECTURE_NAMES, LEGACY_ARCHITECTURE_NAMES, load_patch_cnn_checkpoint,
)


COMPARISON_FIELDS = (
    "architecture", "parameters", "checkpoint_mb", "best_epoch",
    "val_pr_auc", "val_roc_auc", "val_ece", "test_pr_auc", "test_roc_auc",
    "test_accuracy", "test_ece", "test_loss", "test_samples",
    "latency_batch_size", "latency_mean_ms", "latency_median_ms",
    "latency_p95_ms", "throughput_candidates_s", "delta_test_pr_auc_vs_v0",
    "latency_ratio_vs_v0", "debug_run", "model_path",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", default="3D/benchmark_results/patchcnn_architecture_ablation"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--latency-batch-size", type=int, default=30)
    parser.add_argument("--latency-repeats", type=int, default=30)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument(
        "--architectures", nargs="+", choices=ARCHITECTURE_NAMES,
        default=LEGACY_ARCHITECTURE_NAMES,
        help="Defaults to the historical V0-V4 comparison for backward compatibility.",
    )
    return parser.parse_args()


def percentile(values, quantile):
    return float(np.percentile(np.asarray(values, dtype=float), quantile))


def benchmark_latency(model, patch_size, device, batch_size, repeats):
    generator = torch.Generator(device="cpu").manual_seed(42)
    inputs = torch.randn(
        batch_size, 12, patch_size, patch_size, patch_size, generator=generator
    ).to(device)
    model.eval()
    with torch.inference_mode():
        for _ in range(5):
            model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings = []
        for _ in range(repeats):
            started = time.perf_counter()
            model(inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - started) * 1000.0)
    return {
        "latency_mean_ms": statistics.fmean(timings),
        "latency_median_ms": statistics.median(timings),
        "latency_p95_ms": percentile(timings, 95),
        "throughput_candidates_s": batch_size / (statistics.fmean(timings) / 1000.0),
    }


def save_plots(run_dir: Path, rows: list[dict]):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; CSV/JSON comparison was still saved")
        return

    colors = ("#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2")
    figures = run_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    labels = [row["architecture"].upper() for row in rows]
    for axis, key, title in zip(
        axes,
        ("test_pr_auc", "test_roc_auc", "latency_mean_ms"),
        ("Test PR-AUC", "Test ROC-AUC", "Batch inference latency (ms)"),
        strict=True,
    ):
        axis.bar(labels, [row[key] for row in rows], color=colors[:len(rows)])
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        if key != "latency_mean_ms":
            values = [row[key] for row in rows]
            axis.set_ylim(max(0.0, min(values) - 0.03), min(1.0, max(values) + 0.02))
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figures / f"test_comparison.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    for row, color in zip(rows, colors, strict=False):
        history_path = Path(row["model_path"]).with_suffix(".history.csv")
        if not history_path.is_file():
            continue
        with history_path.open(encoding="utf-8-sig", newline="") as stream:
            history = list(csv.DictReader(stream))
        epochs = [int(item["epoch"]) for item in history]
        axes[0].plot(epochs, [float(item["train_loss"]) for item in history], label=row["architecture"].upper(), color=color)
        axes[1].plot(epochs, [float(item["val_pr_auc"]) for item in history], label=row["architecture"].upper(), color=color)
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Validation PR-AUC", xlabel="Epoch", ylabel="PR-AUC")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figures / f"training_curves.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    if args.latency_batch_size <= 0 or args.latency_repeats <= 0:
        raise ValueError("Latency batch size and repeats must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    run_dir = Path(args.run_dir)
    rows = []
    fingerprints = set()
    missing = []
    for architecture in args.architectures:
        result_path = run_dir / architecture / "model.results.json"
        model_path = run_dir / architecture / "model.pt"
        if not result_path.is_file() or not model_path.is_file():
            missing.append(architecture)
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("architecture") != architecture:
            raise ValueError(f"Architecture mismatch in {result_path}")
        fingerprints.add(result["dataset_fingerprint"])
        model, _extractor, config = load_patch_cnn_checkpoint(model_path, device)
        latency = benchmark_latency(
            model, int(config["patch_size"]), device,
            args.latency_batch_size, args.latency_repeats,
        )
        debug_limits = result.get("debug_limits", {})
        rows.append({
            "architecture": architecture,
            "parameters": int(result["parameter_count"]),
            "checkpoint_mb": model_path.stat().st_size / (1024.0 * 1024.0),
            "best_epoch": int(result["best_epoch"]),
            "val_pr_auc": float(result["validation"]["pr_auc"]),
            "val_roc_auc": float(result["validation"]["roc_auc"]),
            "val_ece": float(result["validation"]["ece"]),
            "test_pr_auc": float(result["test"]["pr_auc"]),
            "test_roc_auc": float(result["test"]["roc_auc"]),
            "test_accuracy": float(result["test"]["accuracy"]),
            "test_ece": float(result["test"]["ece"]),
            "test_loss": float(result["test"]["loss"]),
            "test_samples": int(result["test"]["samples"]),
            "latency_batch_size": args.latency_batch_size,
            **latency,
            "debug_run": bool(
                debug_limits.get("max_train_batches", 0)
                or debug_limits.get("max_eval_batches", 0)
            ),
            "model_path": str(model_path.resolve()),
        })
    if missing and not args.allow_partial:
        raise FileNotFoundError(
            "Missing completed architectures: " + ", ".join(missing)
        )
    if not rows:
        raise FileNotFoundError(f"No completed model results found in {run_dir}")
    if len(fingerprints) != 1:
        raise ValueError("Models were trained from different dataset fingerprints")

    baseline = next((row for row in rows if row["architecture"] == "v0"), None)
    for row in rows:
        row["delta_test_pr_auc_vs_v0"] = (
            row["test_pr_auc"] - baseline["test_pr_auc"] if baseline else ""
        )
        row["latency_ratio_vs_v0"] = (
            row["latency_mean_ms"] / baseline["latency_mean_ms"] if baseline else ""
        )

    csv_path = run_dir / "model_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "device": str(device),
        "dataset_fingerprint": next(iter(fingerprints)),
        "complete": not missing,
        "missing": missing,
        "ranking_by_test_pr_auc": [
            row["architecture"] for row in sorted(
                rows, key=lambda item: item["test_pr_auc"], reverse=True
            )
        ],
        "models": rows,
    }
    json_path = run_dir / "model_comparison.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_plots(run_dir, rows)
    print(f"Saved {csv_path} and {json_path}")
    for rank, row in enumerate(sorted(rows, key=lambda item: item["test_pr_auc"], reverse=True), 1):
        print(
            f"{rank}. {row['architecture'].upper()}: test PR-AUC="
            f"{row['test_pr_auc']:.4f}, latency={row['latency_mean_ms']:.3f} ms"
        )


if __name__ == "__main__":
    main()

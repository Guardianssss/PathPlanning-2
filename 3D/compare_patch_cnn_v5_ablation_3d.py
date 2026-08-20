#!/usr/bin/env python3
"""Aggregate multi-seed offline and map-clustered online V5 ablation results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (  # noqa: E402
    load_patch_cnn_checkpoint,
)

ARCHITECTURES = ("v1", "v5a", "v5b", "v5c", "v5d", "v5e")
OFFLINE_METRICS = (
    "test_pr_auc", "test_roc_auc", "test_accuracy", "test_ece",
    "test_group_top1", "test_group_ndcg", "test_energy_mae", "latency_mean_ms",
)
PLANNER_METRICS = (
    "success", "energy", "first_success_step", "expanded_nodes",
    "total_time", "cnn_inference_time",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(42,))
    parser.add_argument("--architectures", nargs="+", default=ARCHITECTURES)
    parser.add_argument("--reference", default="v1")
    parser.add_argument("--stages", nargs="+", choices=("offline", "planner"), default=("offline", "planner"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--latency-batch-size", type=int, default=30)
    parser.add_argument("--latency-repeats", type=int, default=30)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument(
        "--extra-planner-metrics", nargs="*", default=(),
        help="Additional numeric run columns to include in planner comparisons.",
    )
    parser.add_argument("--planner-subdir", default="planner")
    parser.add_argument(
        "--output-prefix", default="",
        help="Prefix for planner comparison CSVs so screening and confirmation coexist.",
    )
    return parser.parse_args()


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def latency(model, device, batch_size, repeats):
    inputs = torch.randn(batch_size, 12, 9, 9, 9, generator=torch.Generator().manual_seed(42)).to(device)
    model.eval()
    timings = []
    with torch.inference_mode():
        for _ in range(5):
            model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for _ in range(repeats):
            started = time.perf_counter()
            model(inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - started) * 1000.0)
    return statistics.fmean(timings)


def paired_wilcoxon(x, y):
    if len(x) < 2:
        return float("nan")
    try:
        from scipy.stats import wilcoxon
        if np.allclose(x, y):
            return 1.0
        return float(wilcoxon(x, y, alternative="two-sided", method="auto").pvalue)
    except (ImportError, ValueError):
        return float("nan")


def holm_adjust(p_values):
    result = [float("nan")] * len(p_values)
    valid = [(index, value) for index, value in enumerate(p_values) if math.isfinite(value)]
    ordered = sorted(valid, key=lambda item: item[1])
    running = 0.0
    count = len(ordered)
    for rank, (index, value) in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * value))
        result[index] = running
    return result


def bootstrap_mean_difference(x, y, samples, seed=42):
    differences = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    rng = np.random.RandomState(seed)
    means = np.asarray([
        differences[rng.randint(0, len(differences), len(differences))].mean()
        for _ in range(samples)
    ])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare_offline(run_dir, seeds, device, args):
    architectures = tuple(args.architectures)
    runs = []
    for architecture in architectures:
        for seed in seeds:
            model_path = run_dir / architecture / f"seed_{seed}" / "model.pt"
            result_path = model_path.with_suffix(".results.json")
            if not model_path.is_file() or not result_path.is_file():
                raise FileNotFoundError(f"Missing completed offline run: {result_path}")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            model, _extractor, _config = load_patch_cnn_checkpoint(model_path, device)
            test = result["test"]
            runs.append({
                "architecture": architecture, "training_seed": seed,
                "parameters": result["parameter_count"], "best_epoch": result["best_epoch"],
                "selection_metric": result["selection_metric"],
                **{f"test_{key}": test.get(key) for key in (
                    "pr_auc", "roc_auc", "accuracy", "ece", "group_top1", "group_ndcg", "energy_mae"
                )},
                "latency_mean_ms": latency(
                    model, device, args.latency_batch_size, args.latency_repeats
                ),
                "model_path": str(model_path.resolve()),
            })
    write_csv(run_dir / "offline_runs.csv", runs)
    summary = []
    for architecture in architectures:
        selected = [row for row in runs if row["architecture"] == architecture]
        row = {"architecture": architecture, "training_seed_n": len(selected)}
        for metric in OFFLINE_METRICS:
            values = [float(item[metric]) for item in selected if item[metric] is not None]
            row[f"{metric}_mean"] = statistics.fmean(values) if values else ""
            row[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else ""
        summary.append(row)
    write_csv(run_dir / "offline_summary.csv", summary)

    paired = []
    p_values = []
    baseline = {row["training_seed"]: row for row in runs if row["architecture"] == args.reference}
    for architecture in architectures:
        if architecture == args.reference:
            continue
        selected = {row["training_seed"]: row for row in runs if row["architecture"] == architecture}
        for metric in OFFLINE_METRICS:
            common = [
                seed for seed in sorted(set(baseline) & set(selected))
                if selected[seed][metric] is not None and baseline[seed][metric] is not None
            ]
            x = np.asarray([float(selected[seed][metric]) for seed in common])
            y = np.asarray([float(baseline[seed][metric]) for seed in common])
            p = paired_wilcoxon(x, y) if len(x) else float("nan")
            paired.append({
                "architecture": architecture, "reference": args.reference, "metric": metric,
                "training_seed_n": len(x), "mean_difference": float(np.mean(x - y)) if len(x) else "",
                "p_raw": p,
            })
            p_values.append(p)
    adjusted = holm_adjust(p_values)
    for row, value in zip(paired, adjusted, strict=True):
        row["p_holm_all_offline_contrasts"] = value
    write_csv(run_dir / "offline_paired.csv", paired)


def is_success(value):
    return str(value).strip().lower() in ("1", "true", "yes")


def compare_planner(run_dir, seeds, args):
    architectures = tuple(args.architectures)
    planner_metrics = PLANNER_METRICS + tuple(args.extra_planner_metrics)
    output = lambda name: run_dir / f"{args.output_prefix}{name}"  # noqa: E731
    by_architecture = {}
    key_fields = ("map", "scenario", "run", "seed", "start", "goal", "training_seed")
    for architecture in architectures:
        records = []
        for training_seed in seeds:
            path = run_dir / args.planner_subdir / architecture / f"seed_{training_seed}_runs.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                current = list(csv.DictReader(stream))
            for row in current:
                row["training_seed"] = str(training_seed)
                row["architecture"] = architecture
            records.extend(current)
        by_architecture[architecture] = {
            tuple(row[field] for field in key_fields): row for row in records
        }
    common_keys = set.intersection(*[
        {key for key, row in records.items() if is_success(row["success"])}
        for records in by_architecture.values()
    ])

    map_rows = []
    summary = []
    for architecture in architectures:
        records = by_architecture[architecture]
        maps = sorted({key[0] for key in records})
        all_rows = list(records.values())
        summary_row = {
            "architecture": architecture, "map_n": len(maps),
            "training_seed_n": len(seeds), "attempt_n": len(all_rows),
            "success_rate": float(np.mean([is_success(row["success"]) for row in all_rows])),
            "common_success_n": sum(key in common_keys for key in records),
        }
        for metric in planner_metrics[1:]:
            common_values = [float(records[key][metric]) for key in common_keys]
            summary_row[f"common_{metric}_mean"] = (
                statistics.fmean(common_values) if common_values else ""
            )
        summary.append(summary_row)
        for map_name in maps:
            map_all = [row for key, row in records.items() if key[0] == map_name]
            map_common = [records[key] for key in common_keys if key[0] == map_name]
            row = {
                "architecture": architecture, "map": map_name,
                "attempt_n": len(map_all),
                "success": float(np.mean([is_success(item["success"]) for item in map_all])),
                "common_success_n": len(map_common),
            }
            for metric in planner_metrics[1:]:
                row[metric] = statistics.fmean(float(item[metric]) for item in map_common) if map_common else ""
            map_rows.append(row)
    write_csv(output("planner_map_units.csv"), map_rows)
    write_csv(output("planner_summary_multiseed.csv"), summary)

    paired = []
    p_values = []
    baseline = {row["map"]: row for row in map_rows if row["architecture"] == args.reference}
    for architecture in architectures:
        if architecture == args.reference:
            continue
        selected = {row["map"]: row for row in map_rows if row["architecture"] == architecture}
        for metric in planner_metrics:
            common_maps = [name for name in sorted(set(baseline) & set(selected)) if selected[name][metric] != "" and baseline[name][metric] != ""]
            x = np.asarray([float(selected[name][metric]) for name in common_maps])
            y = np.asarray([float(baseline[name][metric]) for name in common_maps])
            p = paired_wilcoxon(x, y) if len(x) else float("nan")
            ci_low, ci_high = (
                bootstrap_mean_difference(x, y, args.bootstrap_samples)
                if len(x) else (float("nan"), float("nan"))
            )
            paired.append({
                "architecture": architecture, "reference": args.reference, "metric": metric,
                "independent_map_n": len(common_maps),
                "mean_difference": float(np.mean(x - y)) if len(x) else "",
                "ci95_low": ci_low, "ci95_high": ci_high, "p_raw": p,
            })
            p_values.append(p)
    adjusted = holm_adjust(p_values)
    for row, value in zip(paired, adjusted, strict=True):
        row["p_holm_all_planner_contrasts"] = value
    write_csv(output("planner_paired_multiseed.csv"), paired)

    try:
        from scipy.stats import friedmanchisquare
        omnibus = []
        for metric in planner_metrics:
            tables = {
                architecture: {row["map"]: row for row in map_rows if row["architecture"] == architecture}
                for architecture in architectures
            }
            common_maps = sorted(set.intersection(*[set(table) for table in tables.values()]))
            common_maps = [name for name in common_maps if all(tables[a][name][metric] != "" for a in architectures)]
            if len(common_maps) < 2:
                omnibus.append({
                    "metric": metric, "independent_map_n": len(common_maps),
                    "test": "Friedman repeated-measures by map",
                    "statistic": "", "p_value": "",
                })
                continue
            values = [np.asarray([float(tables[a][name][metric]) for name in common_maps]) for a in architectures]
            statistic, p = friedmanchisquare(*values)
            omnibus.append({
                "metric": metric, "independent_map_n": len(common_maps),
                "test": "Friedman repeated-measures by map", "statistic": statistic, "p_value": p,
            })
        write_csv(output("planner_omnibus_multiseed.csv"), omnibus)
    except ImportError:
        print("scipy unavailable; omnibus CSV was not generated")


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    if len(args.architectures) < 2 or args.reference not in args.architectures:
        raise ValueError("Provide at least two architectures and include --reference")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    if "offline" in args.stages:
        compare_offline(run_dir, args.seeds, device, args)
    if "planner" in args.stages:
        compare_planner(run_dir, args.seeds, args)
    print(f"Saved V5 ablation comparisons to {run_dir}")


if __name__ == "__main__":
    main()

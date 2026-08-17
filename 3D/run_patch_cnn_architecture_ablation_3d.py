#!/usr/bin/env python3
"""Prepare, train, and compare the controlled PatchCNN3D V0-V4 ablation."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARCHITECTURES = ("v0", "v1", "v2", "v3", "v4")

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+", choices=("prepare", "train", "compare", "planner"),
        default=("prepare", "train", "compare"),
    )
    parser.add_argument(
        "--scenarios",
        default="datasets/scenarios_3d_all_u258_quality_seed42/scenarios",
    )
    parser.add_argument(
        "--dataset", default="datasets/shards_3d_all_u258_quality_seed42"
    )
    parser.add_argument(
        "--run-dir", default="3D/benchmark_results/patchcnn_architecture_ablation"
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ranking-weight", type=float, default=0.20)
    parser.add_argument("--early-stop", type=int, default=15)
    parser.add_argument("--quality-ratios", nargs=3, type=float, default=(0.25, 0.30, 0.45))
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--latency-repeats", type=int, default=30)
    parser.add_argument("--planner-map-list")
    parser.add_argument("--planner-num-maps", type=int, default=30)
    parser.add_argument("--planner-pairs-per-map", type=int, default=3)
    parser.add_argument("--planner-runs", type=int, default=3)
    parser.add_argument("--planner-workers", type=int, default=6)
    parser.add_argument("--planner-sample-steps", type=int, default=600)
    return parser.parse_args()


def run(command):
    print("\n> " + subprocess.list2cmdline([str(item) for item in command]), flush=True)
    subprocess.run([str(item) for item in command], cwd=PROJECT_ROOT, check=True)


def validate_dataset(dataset: Path):
    config_path = dataset / "extract_config.json"
    if not config_path.is_file():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if int(config.get("patch_size", -1)) != 9:
        raise ValueError(f"Ablation requires P9 shards, got {config.get('patch_size')}")
    expected = [
        "traversable", "clearance", "wind_x", "wind_y", "wind_z",
        "wind_goal_alignment", "goal_dx", "goal_dy", "goal_dz",
        "goal_distance", "z_relative", "vertical_clearance",
    ]
    if config.get("channel_names") != expected:
        raise ValueError("Dataset does not use the required ordered 12-channel features")
    for split in ("train", "val", "test"):
        if not any((dataset / split).glob("shard-*.npz")):
            raise FileNotFoundError(f"Dataset split has no shards: {dataset / split}")
    return True


def prepare_dataset(args, dataset: Path):
    if validate_dataset(dataset):
        print(f"Reusing validated shared P9 dataset: {dataset}")
        return
    scenarios = (PROJECT_ROOT / args.scenarios).resolve()
    if not scenarios.is_dir():
        raise FileNotFoundError(f"Scenario directory not found: {scenarios}")
    run([
        sys.executable, PROJECT_ROOT / "3D" / "extract_shards.py",
        "--input", scenarios, "--output", dataset, "--patch-size", "9",
        "--wind-reference-speed", "15", "--negatives-per-positive", "3",
        "--max-positives-per-scenario", "128", "--seed", str(args.seed),
    ])
    validate_dataset(dataset)


def train_models(args, dataset: Path, run_dir: Path):
    durations = {}
    for architecture in tqdm(ARCHITECTURES, desc="architectures", dynamic_ncols=True):
        model_dir = run_dir / architecture
        model_dir.mkdir(parents=True, exist_ok=True)
        output = model_dir / "model.pt"
        results = model_dir / "model.results.json"
        if results.is_file() and output.is_file():
            print(f"Skipping completed {architecture.upper()}: {output}")
            continue
        last = output.with_suffix(".last.pt")
        if output.exists() and not (args.resume and last.exists()):
            raise FileExistsError(
                f"Incomplete output already exists: {output}. Use --resume when "
                "model.last.pt is available, or choose a new --run-dir."
            )
        command = [
            sys.executable, PROJECT_ROOT / "3D" / "train_patch_cnn_3d.py",
            "--dataset", dataset, "--output", output,
            "--architecture", architecture,
            "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
            "--lr", str(args.lr), "--weight-decay", str(args.weight_decay),
            "--ranking-weight", str(args.ranking_weight),
            "--early-stop", str(args.early_stop),
            "--quality-ratios", *[str(value) for value in args.quality_ratios],
            "--loader-workers", str(args.loader_workers),
            "--device", args.device, "--seed", str(args.seed),
            "--max-train-batches", str(args.max_train_batches),
            "--max-eval-batches", str(args.max_eval_batches),
        ]
        if args.resume and last.exists():
            command.append("--resume")
        started = time.perf_counter()
        run(command)
        durations[architecture] = time.perf_counter() - started
        completed = len(durations)
        remaining = len([name for name in ARCHITECTURES if not (run_dir / name / "model.results.json").is_file()])
        if completed and remaining:
            mean_seconds = sum(durations.values()) / completed
            print(f"Estimated remaining training time: {mean_seconds * remaining / 3600:.2f} h")
    return durations


def compare_models(args, run_dir: Path):
    run([
        sys.executable, PROJECT_ROOT / "3D" / "compare_patch_cnn_architectures_3d.py",
        "--run-dir", run_dir, "--device", args.device,
        "--latency-repeats", str(args.latency_repeats),
    ])


def aggregate_planner_results(run_dir: Path):
    fields = (
        "architecture", "n_scenarios", "success_rate", "energy_mean",
        "energy_median", "first_success_step_mean", "expanded_nodes_mean",
        "total_time_mean", "cnn_inference_time_mean", "common_success_n",
        "common_success_energy_mean", "common_success_energy_median",
        "common_success_first_step_mean", "common_energy_change_vs_v0_percent",
    )
    rows = []
    run_rows = {}
    key_fields = ("map", "scenario", "run", "seed", "start", "goal")
    for architecture in ARCHITECTURES:
        path = run_dir / "planner" / f"{architecture}_summary.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            source_rows = list(csv.DictReader(stream))
        if len(source_rows) != 1:
            raise ValueError(f"Expected one planner row in {path}, got {len(source_rows)}")
        source = source_rows[0]
        rows.append({"architecture": architecture, **{
            key: source.get(key, "") for key in fields
            if key != "architecture" and not key.startswith("common_success_")
        }})
        runs_path = run_dir / "planner" / f"{architecture}_runs.csv"
        with runs_path.open(encoding="utf-8-sig", newline="") as stream:
            architecture_runs = list(csv.DictReader(stream))
        run_rows[architecture] = {
            tuple(item[field] for field in key_fields): item
            for item in architecture_runs
        }
    common_keys = None
    for architecture in ARCHITECTURES:
        successful = {
            key for key, item in run_rows[architecture].items()
            if str(item["success"]).lower() in ("1", "true", "yes")
        }
        common_keys = successful if common_keys is None else common_keys & successful
    common_keys = common_keys or set()
    for row in rows:
        selected = [run_rows[row["architecture"]][key] for key in common_keys]
        energies = [float(item["energy"]) for item in selected]
        first_steps = [float(item["first_success_step"]) for item in selected]
        row.update({
            "common_success_n": len(selected),
            "common_success_energy_mean": (
                sum(energies) / len(energies) if energies else ""
            ),
            "common_success_energy_median": (
                statistics.median(energies) if energies else ""
            ),
            "common_success_first_step_mean": (
                sum(first_steps) / len(first_steps) if first_steps else ""
            ),
        })
    baseline_energy = next(
        (
            float(row["common_success_energy_mean"])
            for row in rows
            if row["architecture"] == "v0" and row["common_success_energy_mean"] != ""
        ),
        None,
    )
    for row in rows:
        row["common_energy_change_vs_v0_percent"] = (
            round(
                100.0 * (
                    float(row["common_success_energy_mean"]) / baseline_energy - 1.0
                ),
                10,
            )
            if baseline_energy and row["common_success_energy_mean"] != "" else ""
        )
    output = run_dir / "planner_comparison.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output}")


def run_planner_comparison(args, run_dir: Path):
    if not args.planner_map_list:
        raise ValueError("The planner stage requires --planner-map-list")
    planner_dir = run_dir / "planner"
    planner_dir.mkdir(parents=True, exist_ok=True)
    for architecture in tqdm(ARCHITECTURES, desc="planner benchmarks", dynamic_ncols=True):
        model = run_dir / architecture / "model.pt"
        if not model.is_file():
            raise FileNotFoundError(model)
        output = planner_dir / f"{architecture}.csv"
        summary = planner_dir / f"{architecture}_summary.csv"
        if summary.is_file():
            print(f"Skipping completed planner benchmark: {architecture.upper()}")
            continue
        run([
            sys.executable, PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
            "--map-list", args.planner_map_list, "--one-wind-per-map",
            "--planners", "cnn_rrt_star", "--reference", "cnn_rrt_star",
            "--model", model, "--num-maps", str(args.planner_num_maps),
            "--pairs-per-map", str(args.planner_pairs_per_map),
            "--runs", str(args.planner_runs),
            "--sample-steps", str(args.planner_sample_steps),
            "--stop-policy", "budget", "--workers", str(args.planner_workers),
            "--torch-threads", "1", "--output", output,
        ])
    aggregate_planner_results(run_dir)


def write_manifest(args, dataset: Path, run_dir: Path, durations: dict):
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        commit = None
    payload = {
        "created_at_unix": time.time(),
        "project_root": str(PROJECT_ROOT),
        "git_commit": commit,
        "python": sys.version,
        "platform": platform.platform(),
        "arguments": vars(args),
        "dataset": str(dataset.resolve()),
        "training_seconds_this_invocation": durations,
        "architectures": list(ARCHITECTURES),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "experiment_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main():
    args = parse_args()
    dataset = (PROJECT_ROOT / args.dataset).resolve()
    run_dir = (PROJECT_ROOT / args.run_dir).resolve()
    durations = {}
    if "prepare" in args.stages:
        prepare_dataset(args, dataset)
    else:
        validate_dataset(dataset)
    if "train" in args.stages:
        durations = train_models(args, dataset, run_dir)
    if "compare" in args.stages:
        compare_models(args, run_dir)
    if "planner" in args.stages:
        run_planner_comparison(args, run_dir)
    write_manifest(args, dataset, run_dir, durations)


if __name__ == "__main__":
    main()

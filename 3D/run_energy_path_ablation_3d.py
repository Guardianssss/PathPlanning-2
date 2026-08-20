#!/usr/bin/env python3
"""Prepare, train, select, test, and compare the E0-E6 energy-path ablation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ("e0", "e1", "e2", "e3", "e4", "e5", "e6")
TRAIN_MODELS = {
    "e3": "energy_q_local",
    "e4": "energy_q_state",
    "e6": "energy_q_global",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+", choices=("prepare", "train", "select", "test", "compare"),
        default=("prepare", "train", "select", "test", "compare"),
    )
    parser.add_argument("--scenarios", default="datasets/scenarios_3d_all_u258_quality_seed42/scenarios")
    parser.add_argument("--dataset", default="datasets/shards_3d_online_energy_seed42")
    parser.add_argument("--run-dir", default="3D/benchmark_results/energy_path_ablation")
    parser.add_argument(
        "--baseline-model",
        default="3D/benchmark_results/patchcnn_v5a_refinement/v5a0/seed_42/model.pt",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--early-stop", type=int, default=8)
    parser.add_argument("--batch-groups", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--ranking-temperature", type=float, default=20.0)
    parser.add_argument("--top-k-checkpoints", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dataset-workers", type=int, default=6)
    parser.add_argument("--planner-workers", type=int, default=6)
    parser.add_argument("--max-train-scenarios", type=int, default=300)
    parser.add_argument("--max-val-scenarios", type=int, default=60)
    parser.add_argument("--max-test-scenarios", type=int, default=60)
    parser.add_argument("--snapshots-per-scenario", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=120)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--selection-map-list", default="datasets/scenarios_3d_all_u258_quality_seed42/val_maps.txt")
    parser.add_argument("--selection-maps-per-density", type=int, default=3)
    parser.add_argument("--selection-pairs-per-map", type=int, default=1)
    parser.add_argument("--selection-runs", type=int, default=1)
    parser.add_argument("--selection-steps", type=int, default=300)
    parser.add_argument("--test-map-list", default="3D/benchmark_results/test_maps_30.txt")
    parser.add_argument("--test-num-maps", type=int, default=30)
    parser.add_argument("--test-pairs-per-map", type=int, default=3)
    parser.add_argument("--test-runs", type=int, default=3)
    parser.add_argument("--test-steps", type=int, default=600)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def command_text(command):
    return subprocess.list2cmdline([str(item) for item in command])


def run(command, execute):
    print("\n> " + command_text(command), flush=True)
    if execute:
        subprocess.run([str(item) for item in command], cwd=PROJECT_ROOT, check=True)


def model_source(variant, run_dir, baseline):
    if variant in ("e0", "e1", "e2"):
        return baseline
    selected = run_dir / "selected" / variant / "model.pt"
    if selected.is_file():
        return selected
    owner = "e4" if variant == "e5" else variant
    return run_dir / "models" / owner / "model.pt"


def variant_flags(variant):
    flags = []
    if variant != "e0":
        flags += ["--cnn-frontier-mode", "energy"]
    if variant not in ("e0", "e1"):
        flags += ["--cnn-score-location", "steered"]
    if variant in ("e5", "e6"):
        flags.append("--cnn-phase-aware")
    return flags


def planner_command(args, variant, model, map_list, num_maps, pairs, runs, steps, output):
    return [
        sys.executable, PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
        "--map-list", map_list, "--one-wind-per-map",
        "--planners", "cnn_rrt_star", "--reference", "cnn_rrt_star",
        "--model", model, "--num-maps", str(num_maps),
        "--pairs-per-map", str(pairs), "--runs", str(runs),
        "--sample-steps", str(steps), "--stop-policy", "budget",
        "--workers", str(args.planner_workers), "--torch-threads", "1",
        "--device", "cpu", "--seed", str(args.seed),
        "--bootstrap-samples", str(args.bootstrap_samples),
        *variant_flags(variant), "--output", output,
    ]


def prepare(args, dataset):
    config = dataset / "extract_config.json"
    if config.is_file():
        payload = json.loads(config.read_text(encoding="utf-8"))
        if payload.get("dataset_schema") != "online_energy_candidate_groups_v1":
            raise ValueError(f"Unexpected dataset schema in {config}")
        print(f"Reusing online energy dataset: {dataset}")
        return
    run([
        sys.executable, PROJECT_ROOT / "3D" / "generate_online_energy_candidate_dataset_3d.py",
        "--input", PROJECT_ROOT / args.scenarios, "--output", dataset,
        "--workers", str(args.dataset_workers), "--seed", str(args.seed),
        "--snapshots-per-scenario", str(args.snapshots_per_scenario),
        "--rollout-steps", str(args.rollout_steps),
        "--max-train-scenarios", str(args.max_train_scenarios),
        "--max-val-scenarios", str(args.max_val_scenarios),
        "--max-test-scenarios", str(args.max_test_scenarios),
    ], args.execute)


def train(args, dataset, run_dir):
    durations = {}
    for variant, architecture in TRAIN_MODELS.items():
        output = run_dir / "models" / variant / "model.pt"
        candidates = output.parent / "offline_candidates.json"
        if output.is_file() and candidates.is_file():
            print(f"Skipping completed training {variant.upper()}")
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, PROJECT_ROOT / "3D" / "train_online_energy_candidate_ranker_3d.py",
            "--dataset", dataset, "--output", output, "--architecture", architecture,
            "--epochs", str(args.epochs), "--early-stop", str(args.early_stop),
            "--batch-groups", str(args.batch_groups), "--lr", str(args.lr),
            "--ranking-temperature", str(args.ranking_temperature),
            "--top-k-checkpoints", str(args.top_k_checkpoints),
            "--device", args.device, "--seed", str(args.seed),
            "--max-batches", str(args.max_train_batches),
            "--amp" if args.amp else "--no-amp",
        ]
        if args.resume:
            command.append("--resume")
        started = time.perf_counter()
        run(command, args.execute)
        if args.execute:
            durations[variant] = time.perf_counter() - started
    return durations


def balanced_maps(source, output, per_density, execute):
    if not execute:
        return output, 3 * per_density
    names = [
        line.strip() for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    selected = []
    for density in ("dense", "normal", "sparse"):
        current = [name for name in names if f"_{density}_" in name]
        if len(current) < per_density:
            raise ValueError(f"Not enough {density} validation maps")
        selected.extend(current[:per_density])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(selected) + "\n", encoding="utf-8")
    return output, len(selected)


def read_summary(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return next(csv.DictReader(stream))


def energy_selection_key(summary):
    def number(name, default=math.inf):
        try:
            value = float(summary.get(name, ""))
            return value if math.isfinite(value) else default
        except ValueError:
            return default
    return (
        -number("success_rate", -math.inf),
        number("energy_mean"),
        number("first_success_step_mean"),
        number("total_time_mean"),
    )


def select(args, run_dir, baseline):
    maps, map_count = balanced_maps(
        (PROJECT_ROOT / args.selection_map_list).resolve(),
        run_dir / "selection_maps_balanced.txt", args.selection_maps_per_density,
        args.execute,
    )
    for variant in ("e3", "e4", "e5", "e6"):
        owner = "e4" if variant == "e5" else variant
        manifest = run_dir / "models" / owner / "offline_candidates.json"
        destination = run_dir / "selected" / variant / "model.pt"
        selected_json = destination.with_name("selected_checkpoint.json")
        if destination.is_file() and selected_json.is_file():
            print(f"Skipping completed online selection {variant.upper()}")
            continue
        if args.execute and not manifest.is_file():
            raise FileNotFoundError(manifest)
        candidates = json.loads(manifest.read_text(encoding="utf-8")) if args.execute else [
            {"epoch": index, "path": f"candidate_{index}.pt"}
            for index in range(args.top_k_checkpoints)
        ]
        evaluated = []
        for candidate in candidates:
            epoch = int(candidate["epoch"])
            model = Path(candidate["path"])
            output = run_dir / "selection" / variant / f"epoch_{epoch:03d}.csv"
            summary_path = output.with_name(f"{output.stem}_summary.csv")
            if not summary_path.is_file():
                output.parent.mkdir(parents=True, exist_ok=True)
                run(planner_command(
                    args, variant, model, maps, map_count,
                    args.selection_pairs_per_map, args.selection_runs,
                    args.selection_steps, output,
                ), args.execute)
            if args.execute:
                summary = read_summary(summary_path)
                evaluated.append({
                    "epoch": epoch, "path": str(model.resolve()),
                    "key": list(energy_selection_key(summary)), "summary": summary,
                })
        if args.execute:
            chosen = min(evaluated, key=lambda item: tuple(item["key"]))
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(chosen["path"], destination)
            selected_json.write_text(json.dumps({
                "priority": ["success_rate", "energy", "first_success_step", "total_time"],
                "chosen": chosen, "all_candidates": evaluated,
                "independent_validation_maps": map_count,
            }, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Selected {variant.upper()} epoch {chosen['epoch']} by energy-first validation")


def test(args, run_dir, baseline):
    maps = (PROJECT_ROOT / args.test_map_list).resolve()
    for variant in VARIANTS:
        model = model_source(variant, run_dir, baseline)
        if args.execute and not model.is_file():
            raise FileNotFoundError(model)
        output = run_dir / "planner" / variant / f"seed_{args.seed}.csv"
        summary = output.with_name(f"{output.stem}_summary.csv")
        if summary.is_file():
            print(f"Skipping completed final test {variant.upper()}")
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        run(planner_command(
            args, variant, model, maps, args.test_num_maps,
            args.test_pairs_per_map, args.test_runs, args.test_steps, output,
        ), args.execute)


def compare(args, run_dir):
    run([
        sys.executable, PROJECT_ROOT / "3D" / "compare_patch_cnn_v5_ablation_3d.py",
        "--run-dir", run_dir, "--seeds", str(args.seed),
        "--architectures", *VARIANTS, "--reference", "e0",
        "--stages", "planner", "--device", args.device,
        "--bootstrap-samples", str(args.bootstrap_samples),
    ], args.execute)


def write_manifest(args, dataset, run_dir, durations):
    if not args.execute:
        return
    payload = {
        "created_at_unix": time.time(), "python": sys.version,
        "platform": platform.platform(), "arguments": vars(args),
        "dataset": str(dataset), "variants": list(VARIANTS),
        "ablation": {
            "e0": "current V5-A/CNN-RRT* baseline",
            "e1": "E0 + energy-aware frontier anchors",
            "e2": "E1 + score the realised steered extension",
            "e3": "E2 + online local energy-Q ranker",
            "e4": "E3 + dynamic tree-state conditioning",
            "e5": "E4 + pre/post first-solution sampling phases",
            "e6": "E5 + coarse global spatial context",
        },
        "checkpoint_selection": "success constrained, then energy, first solution, wall time",
        "independent_final_unit": "held-out map",
        "training_seconds_this_invocation": durations,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "experiment_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8",
    )


def main():
    args = parse_args()
    positive = (
        args.epochs, args.early_stop, args.batch_groups, args.top_k_checkpoints,
        args.dataset_workers, args.planner_workers, args.selection_maps_per_density,
    )
    if min(positive) < 1:
        raise ValueError("Epoch, batch, checkpoint, worker, and map values must be positive")
    dataset = (PROJECT_ROOT / args.dataset).resolve()
    run_dir = (PROJECT_ROOT / args.run_dir).resolve()
    baseline = (PROJECT_ROOT / args.baseline_model).resolve()
    if args.execute and not baseline.is_file():
        raise FileNotFoundError(
            f"Baseline V5-A checkpoint is required: {baseline}\n"
            "Run the V5-A refinement training first or pass --baseline-model."
        )
    print(
        "Energy-path ablation E0-E6\n"
        "Checkpoint selection is success-constrained and energy-first.\n"
        f"dataset_workers={args.dataset_workers}, planner_workers={args.planner_workers}"
    )
    durations = {}
    if "prepare" in args.stages:
        prepare(args, dataset)
    if "train" in args.stages:
        durations = train(args, dataset, run_dir)
    if "select" in args.stages:
        select(args, run_dir, baseline)
    if "test" in args.stages:
        test(args, run_dir, baseline)
    if "compare" in args.stages:
        compare(args, run_dir)
    write_manifest(args, dataset, run_dir, durations)
    if not args.execute:
        print("\nDry run only. Add --execute to run all stages.")


if __name__ == "__main__":
    main()

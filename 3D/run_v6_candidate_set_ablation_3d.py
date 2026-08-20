#!/usr/bin/env python3
"""Run the V6 speed-quality candidate-set ablation from data to planner tests."""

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
VARIANTS = ("v60", "v61", "v62", "v63", "v64", "v65")
TRAIN_MODELS = {
    "v62": "v6_listwise",
    "v63": "v6_state",
    "v64": "v6_residual",
    "v65": "v6_set",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+",
        choices=("prepare", "train", "select", "test", "compare"),
        default=("prepare", "train", "select", "test", "compare"),
    )
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--scenarios", default="datasets/scenarios_3d_all_u258_quality_seed42/scenarios")
    parser.add_argument("--dataset", default="datasets/shards_3d_v6_candidate_groups_seed42")
    parser.add_argument("--run-dir", default="3D/benchmark_results/v6_candidate_set_ablation")
    parser.add_argument(
        "--baseline-model",
        default="3D/benchmark_results/patchcnn_v5a_refinement/v5a0/seed_42/model.pt",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--queue-size", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--early-stop", type=int, default=7)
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
    parser.add_argument(
        "--selection-stop-policy", choices=("first", "budget"), default="budget",
    )
    parser.add_argument("--test-map-list", default="3D/benchmark_results/test_maps_30.txt")
    parser.add_argument("--test-num-maps", type=int, default=30)
    parser.add_argument("--test-pairs-per-map", type=int, default=3)
    parser.add_argument("--test-runs", type=int, default=3)
    parser.add_argument("--test-steps", type=int, default=600)
    parser.add_argument(
        "--test-stop-policy", choices=("first", "budget"), default="budget",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def run(command, execute):
    command = [str(item) for item in command]
    print("\n> " + subprocess.list2cmdline(command), flush=True)
    if execute:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def selected_model(run_dir, variant, stop_policy, steps):
    selected = run_dir / f"selected_{stop_policy}_b{steps}" / variant / "model.pt"
    if selected.is_file():
        return selected
    return run_dir / "models" / variant / "model.pt"


def model_for_variant(run_dir, baseline, variant, stop_policy, steps):
    return (
        baseline if variant in ("v60", "v61")
        else selected_model(run_dir, variant, stop_policy, steps)
    )


def planner_command(
    args, variant, model, baseline, map_list, maps, pairs, runs, steps,
    stop_policy, output,
):
    command = [
        sys.executable, PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
        "--map-list", map_list, "--one-wind-per-map",
        "--planners", "cnn_rrt_star", "--reference", "cnn_rrt_star",
        "--model", model, "--num-maps", str(maps),
        "--pairs-per-map", str(pairs), "--runs", str(runs),
        "--sample-steps", str(steps), "--stop-policy", stop_policy,
        "--workers", str(args.planner_workers), "--torch-threads", "1",
        "--device", "cpu", "--seed", str(args.seed),
        "--bootstrap-samples", str(args.bootstrap_samples),
        "--candidates", str(args.candidates), "--queue-size", str(args.queue_size),
        "--output", output,
    ]
    if variant != "v60":
        command += [
            "--cnn-score-location", "steered",
            "--cnn-prefilter-model", baseline,
            "--cnn-two-stage-top-k", str(args.top_k),
        ]
    return command


def prepare(args, dataset, baseline):
    config_path = dataset / "extract_config.json"
    if config_path.is_file():
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        expected = {
            "dataset_schema": "online_energy_candidate_groups_v2",
            "two_stage_top_k": args.top_k,
            "frontier_mode": "euclidean",
        }
        if any(payload.get(key) != value for key, value in expected.items()):
            raise ValueError(
                f"Existing V6 dataset configuration does not match {expected}: {config_path}"
            )
        print(f"Reusing validated V6 candidate-group dataset: {dataset}")
        return
    incomplete = dataset.exists() and not config_path.is_file()
    if incomplete:
        print(f"Discarding incomplete V6 dataset before regeneration: {dataset}")
    command = [
        sys.executable, PROJECT_ROOT / "3D" / "generate_online_energy_candidate_dataset_3d.py",
        "--input", PROJECT_ROOT / args.scenarios, "--output", dataset,
        "--baseline-model", baseline, "--two-stage-top-k", str(args.top_k),
        "--group-size", str(args.top_k), "--frontier-mode", "euclidean",
        "--workers", str(args.dataset_workers), "--seed", str(args.seed),
        "--snapshots-per-scenario", str(args.snapshots_per_scenario),
        "--rollout-steps", str(args.rollout_steps),
        "--max-train-scenarios", str(args.max_train_scenarios),
        "--max-val-scenarios", str(args.max_val_scenarios),
        "--max-test-scenarios", str(args.max_test_scenarios),
    ]
    if incomplete:
        command.append("--overwrite")
    run(command, args.execute)


def train(args, dataset, run_dir):
    durations = {}
    for variant, architecture in TRAIN_MODELS.items():
        if variant not in args.variants:
            continue
        output = run_dir / "models" / variant / "model.pt"
        candidates = output.parent / "offline_candidates.json"
        if output.is_file() and candidates.is_file():
            print(f"Skipping completed V6 training {variant.upper()}")
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, PROJECT_ROOT / "3D" / "train_online_energy_candidate_ranker_3d.py",
            "--dataset", dataset, "--output", output,
            "--architecture", architecture, "--epochs", str(args.epochs),
            "--early-stop", str(args.early_stop), "--batch-groups", str(args.batch_groups),
            "--lr", str(args.lr), "--ranking-temperature", str(args.ranking_temperature),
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
        return output, per_density * 3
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


def selection_key(summary):
    def number(name, default=math.inf):
        try:
            value = float(summary.get(name, ""))
            return value if math.isfinite(value) else default
        except (TypeError, ValueError):
            return default
    return (
        -number("success_rate", -math.inf), number("energy_mean"),
        number("first_success_step_mean"), number("total_time_mean"),
    )


def select(args, run_dir, baseline):
    maps, map_count = balanced_maps(
        (PROJECT_ROOT / args.selection_map_list).resolve(),
        run_dir / "selection_maps_balanced.txt",
        args.selection_maps_per_density, args.execute,
    )
    for variant in TRAIN_MODELS:
        if variant not in args.variants:
            continue
        destination = (
            run_dir / f"selected_{args.selection_stop_policy}_b{args.selection_steps}"
            / variant / "model.pt"
        )
        selected_json = destination.with_name("selected_checkpoint.json")
        if destination.is_file() and selected_json.is_file():
            print(f"Skipping completed V6 selection {variant.upper()}")
            continue
        manifest = run_dir / "models" / variant / "offline_candidates.json"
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
            selection_subdir = (
                f"selection_{args.selection_stop_policy}_b{args.selection_steps}"
            )
            output = run_dir / selection_subdir / variant / f"epoch_{epoch:03d}.csv"
            summary_path = output.with_name(f"{output.stem}_summary.csv")
            if not summary_path.is_file():
                output.parent.mkdir(parents=True, exist_ok=True)
                run(planner_command(
                    args, variant, model, baseline, maps, map_count,
                    args.selection_pairs_per_map, args.selection_runs,
                    args.selection_steps, args.selection_stop_policy, output,
                ), args.execute)
            if args.execute:
                summary = read_summary(summary_path)
                evaluated.append({
                    "epoch": epoch, "path": str(model.resolve()),
                    "key": list(selection_key(summary)), "summary": summary,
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
            print(f"Selected {variant.upper()} epoch {chosen['epoch']}")


def test(args, run_dir, baseline):
    maps = (PROJECT_ROOT / args.test_map_list).resolve()
    planner_subdir = f"planner_{args.test_stop_policy}_b{args.test_steps}"
    for variant in args.variants:
        model = model_for_variant(
            run_dir, baseline, variant,
            args.selection_stop_policy, args.selection_steps,
        )
        if args.execute and not model.is_file():
            raise FileNotFoundError(model)
        output = run_dir / planner_subdir / variant / f"seed_{args.seed}.csv"
        summary = output.with_name(f"{output.stem}_summary.csv")
        if summary.is_file():
            print(f"Skipping completed V6 planner test {variant.upper()}")
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        run(planner_command(
            args, variant, model, baseline, maps, args.test_num_maps,
            args.test_pairs_per_map, args.test_runs, args.test_steps,
            args.test_stop_policy, output,
        ), args.execute)


def compare(args, run_dir):
    if args.execute:
        offline_rows = []
        for variant, architecture in TRAIN_MODELS.items():
            if variant not in args.variants:
                continue
            path = run_dir / "models" / variant / "model.results.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            test_metrics = payload["test"]
            chosen = payload["top_candidates"][0]
            offline_rows.append({
                "variant": variant, "architecture": architecture,
                "best_epoch": chosen["epoch"],
                "validation_mean_regret_j": chosen["validation"]["mean_regret_j"],
                "validation_top1": chosen["validation"]["top1"],
                "test_mean_regret_j": test_metrics["mean_regret_j"],
                "test_top1": test_metrics["top1"],
                "test_group_n": test_metrics["groups"],
            })
        if offline_rows:
            output = run_dir / "offline_summary.csv"
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(offline_rows[0]))
                writer.writeheader()
                writer.writerows(offline_rows)
            print(f"Saved V6 offline comparison: {output}")
    if len(args.variants) < 2:
        raise ValueError("Planner comparison requires at least two --variants")
    planner_subdir = f"planner_{args.test_stop_policy}_b{args.test_steps}"
    output_prefix = f"{args.test_stop_policy}_b{args.test_steps}_"
    run([
        sys.executable, PROJECT_ROOT / "3D" / "compare_patch_cnn_v5_ablation_3d.py",
        "--run-dir", run_dir, "--seeds", str(args.seed),
        "--architectures", *args.variants, "--reference", args.variants[0],
        "--stages", "planner", "--device", args.device,
        "--bootstrap-samples", str(args.bootstrap_samples),
        "--extra-planner-metrics", "prefilter_inference_time",
        "candidate_projection_count",
        "--planner-subdir", planner_subdir, "--output-prefix", output_prefix,
    ], args.execute)


def write_manifest(args, dataset, run_dir, durations):
    if not args.execute:
        return
    payload = {
        "created_at_unix": time.time(), "python": sys.version,
        "platform": platform.platform(), "arguments": vars(args),
        "dataset": str(dataset), "variants": list(args.variants),
        "ablation": {
            "v60": "V5-A baseline: score 30 requested candidates",
            "v61": "V6-0 + V5-A top-8 prefilter and steered-point rescore",
            "v62": "V6-1 + dual-input candidate-group listwise training",
            "v63": "V6-2 + live RRT* tree-state conditioning",
            "v64": "V6-3 + bounded neural residual on analytic energy score",
            "v65": "V6-4 + one 2-head attention layer across the eight candidates",
        },
        "primary_endpoint": "common-success final path energy at fixed budget",
        "secondary_endpoints": [
            "success", "first_success_step", "total_time",
            "cnn_inference_time", "candidate_projection_count",
        ],
        "checkpoint_selection": "success constrained; energy, first solution, wall time",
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
        args.candidates, args.top_k, args.queue_size, args.epochs,
        args.early_stop, args.batch_groups, args.top_k_checkpoints,
        args.dataset_workers, args.planner_workers,
    )
    if min(positive) < 1:
        raise ValueError("All count, epoch, batch, and worker values must be positive")
    if not args.queue_size <= args.top_k <= args.candidates:
        raise ValueError("Require queue_size <= top_k <= candidates")
    dataset = (PROJECT_ROOT / args.dataset).resolve()
    run_dir = (PROJECT_ROOT / args.run_dir).resolve()
    baseline = (PROJECT_ROOT / args.baseline_model).resolve()
    if args.execute and not baseline.is_file():
        raise FileNotFoundError(f"V5-A baseline checkpoint is required: {baseline}")
    print(
        "V6 candidate-set ablation V60-V65\n"
        f"30-to-{args.top_k} two-stage ranking; planner workers={args.planner_workers}\n"
        "Final checkpoint selection is success-constrained and energy-first."
    )
    durations = {}
    if "prepare" in args.stages:
        prepare(args, dataset, baseline)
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
        print("\nDry run only. Add --execute to run the selected stages.")


if __name__ == "__main__":
    main()

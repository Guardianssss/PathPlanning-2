#!/usr/bin/env python3
"""Run the V7 planner-aligned ablation from phase data to planner comparison."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ("v70", "v71", "v72", "v73", "v74")
TRAINING = {
    "v72": ("v7_relative", "listwise"),
    "v73": ("v7_relative", "v7_composite"),
    "v74": ("v7_confidence", "v7_composite"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+", choices=("prepare", "train", "test", "compare"),
        default=("prepare", "train", "test", "compare"),
    )
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--scenarios", default="datasets/scenarios_3d_all_u258_quality_seed42/scenarios")
    parser.add_argument("--dataset", default="datasets/shards_3d_v7_phase_candidate_groups_seed42")
    parser.add_argument("--run-dir", default="3D/benchmark_results/v7_planner_aligned_ablation")
    parser.add_argument(
        "--prefilter-model",
        default="3D/benchmark_results/patchcnn_v5a_refinement/v5a0/seed_42/model.pt",
    )
    parser.add_argument(
        "--v6-reference-model",
        default="3D/benchmark_results/v6_candidate_set_ablation/selected_first_b300/v64/model.pt",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--queue-size", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--early-stop", type=int, default=7)
    parser.add_argument("--batch-groups", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--ranking-temperature", type=float, default=0.50)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dataset-workers", type=int, default=6)
    parser.add_argument("--planner-workers", type=int, default=6)
    parser.add_argument("--max-train-scenarios", type=int, default=300)
    parser.add_argument("--max-val-scenarios", type=int, default=60)
    parser.add_argument("--max-test-scenarios", type=int, default=60)
    parser.add_argument("--pre-snapshot-steps", nargs="+", type=int, default=(30, 60, 90, 120))
    parser.add_argument("--post-snapshot-offsets", nargs="+", type=int, default=(0, 30, 100))
    parser.add_argument("--rollout-steps", type=int, default=400)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--test-map-list", default="3D/benchmark_results/test_maps_30.txt")
    parser.add_argument("--test-num-maps", type=int, default=30)
    parser.add_argument("--test-pairs-per-map", type=int, default=3)
    parser.add_argument("--test-runs", type=int, default=1)
    parser.add_argument("--test-steps", type=int, default=600)
    parser.add_argument("--test-stop-policy", choices=("first", "budget"), default="first")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--overwrite-dataset", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def run(command, execute):
    command = [str(item) for item in command]
    print("\n> " + subprocess.list2cmdline(command), flush=True)
    if execute:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def model_path(args, run_dir, variant):
    if variant in ("v70", "v71"):
        return (PROJECT_ROOT / args.v6_reference_model).resolve()
    return run_dir / "models" / variant / "model.pt"


def prepare(args, dataset, prefilter):
    config_path = dataset / "extract_config.json"
    expected = {
        "dataset_schema": "online_energy_candidate_groups_v3",
        "two_stage_top_k": args.top_k,
        "snapshot_mode": "phase",
        "pre_snapshot_steps": list(args.pre_snapshot_steps),
        "post_snapshot_offsets": list(args.post_snapshot_offsets),
    }
    if config_path.is_file() and not args.overwrite_dataset:
        actual = json.loads(config_path.read_text(encoding="utf-8"))
        mismatch = {key: (actual.get(key), value) for key, value in expected.items() if actual.get(key) != value}
        if mismatch:
            raise ValueError(f"Existing V7 dataset configuration mismatch: {mismatch}")
        print(f"Reusing validated V7 phase dataset: {dataset}")
        return
    command = [
        sys.executable, PROJECT_ROOT / "3D" / "generate_online_energy_candidate_dataset_3d.py",
        "--input", PROJECT_ROOT / args.scenarios, "--output", dataset,
        "--baseline-model", prefilter, "--two-stage-top-k", str(args.top_k),
        "--group-size", str(args.top_k), "--frontier-mode", "euclidean",
        "--snapshot-mode", "phase", "--workers", str(args.dataset_workers),
        "--seed", str(args.seed), "--rollout-steps", str(args.rollout_steps),
        "--pre-snapshot-steps", *map(str, args.pre_snapshot_steps),
        "--post-snapshot-offsets", *map(str, args.post_snapshot_offsets),
        "--max-train-scenarios", str(args.max_train_scenarios),
        "--max-val-scenarios", str(args.max_val_scenarios),
        "--max-test-scenarios", str(args.max_test_scenarios),
    ]
    if args.overwrite_dataset or dataset.exists():
        command.append("--overwrite")
    run(command, args.execute)


def train(args, dataset, run_dir):
    durations = {}
    for variant, (architecture, loss_mode) in TRAINING.items():
        if variant not in args.variants:
            continue
        output = run_dir / "models" / variant / "model.pt"
        results = output.with_suffix(".results.json")
        if output.is_file() and results.is_file():
            print(f"Skipping completed training {variant.upper()}")
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, PROJECT_ROOT / "3D" / "train_online_energy_candidate_ranker_3d.py",
            "--dataset", dataset, "--output", output,
            "--architecture", architecture, "--loss-mode", loss_mode,
            "--epochs", str(args.epochs), "--early-stop", str(args.early_stop),
            "--batch-groups", str(args.batch_groups), "--lr", str(args.lr),
            "--ranking-temperature", str(args.ranking_temperature),
            "--top-k-checkpoints", "1", "--device", args.device,
            "--seed", str(args.seed), "--max-batches", str(args.max_train_batches),
            "--amp" if args.amp else "--no-amp",
        ]
        if args.resume:
            command.append("--resume")
        started = time.perf_counter()
        run(command, args.execute)
        if args.execute:
            durations[variant] = time.perf_counter() - started
    return durations


def planner_command(args, variant, model, prefilter, output):
    execution = "queue" if variant == "v70" else "requested"
    return [
        sys.executable, PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
        "--map-list", PROJECT_ROOT / args.test_map_list, "--one-wind-per-map",
        "--planners", "cnn_rrt_star", "--reference", "cnn_rrt_star",
        "--model", model, "--cnn-prefilter-model", prefilter,
        "--cnn-two-stage-top-k", str(args.top_k), "--cnn-score-location", "steered",
        "--cnn-candidate-execution", execution,
        "--num-maps", str(args.test_num_maps),
        "--pairs-per-map", str(args.test_pairs_per_map), "--runs", str(args.test_runs),
        "--sample-steps", str(args.test_steps), "--stop-policy", args.test_stop_policy,
        "--workers", str(args.planner_workers), "--torch-threads", "1",
        "--device", "cpu", "--seed", str(args.seed),
        "--bootstrap-samples", str(args.bootstrap_samples),
        "--candidates", str(args.candidates), "--queue-size", str(args.queue_size),
        "--output", output,
    ]


def test(args, run_dir, prefilter):
    subdir = f"planner_{args.test_stop_policy}_b{args.test_steps}"
    for variant in args.variants:
        model = model_path(args, run_dir, variant)
        if args.execute and not model.is_file():
            raise FileNotFoundError(model)
        output = run_dir / subdir / variant / f"seed_{args.seed}.csv"
        summary = output.with_name(f"{output.stem}_summary.csv")
        if summary.is_file():
            print(f"Skipping completed planner test {variant.upper()}")
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        run(planner_command(args, variant, model, prefilter, output), args.execute)


def compare(args, run_dir):
    if len(args.variants) < 2:
        raise ValueError("Comparison requires at least two variants")
    if args.execute:
        rows = []
        for variant in args.variants:
            result = run_dir / "models" / variant / "model.results.json"
            if not result.is_file():
                continue
            payload = json.loads(result.read_text(encoding="utf-8"))
            rows.append({
                "variant": variant, "architecture": payload["architecture"],
                "loss_mode": payload.get("loss_mode", "listwise"),
                "test_mean_regret_j": payload["test"]["mean_regret_j"],
                "test_top1": payload["test"]["top1"],
                "test_group_n": payload["test"]["groups"],
            })
        if rows:
            output = run_dir / "offline_summary.csv"
            with output.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            print(f"Saved V7 offline comparison: {output}")
    subdir = f"planner_{args.test_stop_policy}_b{args.test_steps}"
    prefix = f"{args.test_stop_policy}_b{args.test_steps}_"
    run([
        sys.executable, PROJECT_ROOT / "3D" / "compare_patch_cnn_v5_ablation_3d.py",
        "--run-dir", run_dir, "--seeds", str(args.seed),
        "--architectures", *args.variants, "--reference", args.variants[0],
        "--stages", "planner", "--device", args.device,
        "--bootstrap-samples", str(args.bootstrap_samples),
        "--extra-planner-metrics", "prefilter_inference_time", "candidate_projection_count",
        "--planner-subdir", subdir, "--output-prefix", prefix,
    ], args.execute)


def main():
    args = parse_args()
    if min(args.candidates, args.top_k, args.queue_size, args.epochs, args.dataset_workers, args.planner_workers) < 1:
        raise ValueError("Counts, epochs and workers must be positive")
    if not args.queue_size <= args.top_k <= args.candidates:
        raise ValueError("Require queue-size <= top-k <= candidates")
    dataset = (PROJECT_ROOT / args.dataset).resolve()
    run_dir = (PROJECT_ROOT / args.run_dir).resolve()
    prefilter = (PROJECT_ROOT / args.prefilter_model).resolve()
    reference = (PROJECT_ROOT / args.v6_reference_model).resolve()
    if args.execute:
        for required in (prefilter, reference):
            if not required.is_file():
                raise FileNotFoundError(required)
    print(
        "V7 planner-aligned ablation V70-V74\n"
        "V70 projected-queue baseline; V71 live re-steering queue; V72 relative state; "
        "V73 composite loss; V74 dual-phase confidence residual."
    )
    durations = {}
    if "prepare" in args.stages:
        prepare(args, dataset, prefilter)
    if "train" in args.stages:
        durations = train(args, dataset, run_dir)
    if "test" in args.stages:
        test(args, run_dir, prefilter)
    if "compare" in args.stages:
        compare(args, run_dir)
    if args.execute:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "experiment_manifest.json").write_text(json.dumps({
            "created_at_unix": time.time(), "python": sys.version,
            "platform": platform.platform(), "arguments": vars(args),
            "variants": {
                "v70": "V6 residual reference with projected queue of six",
                "v71": "V70 queues original targets and re-steers them against the live tree",
                "v72": "V71 retrained on phase-scheduled data with robust group-relative state",
                "v73": "V72 with composite ranking/feasibility/advantage loss",
                "v74": "V73 with dual phase heads and confidence-gated physical residual",
            },
            "primary_endpoint": "common-success path energy",
            "secondary_endpoints": ["success", "first_success_step", "total_time"],
            "training_seconds_this_invocation": durations,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        print("\nDry run only. Add --execute to run the experiment.")


if __name__ == "__main__":
    main()

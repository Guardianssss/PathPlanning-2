#!/usr/bin/env python3
"""Run the complete V1-to-V5 offline and online ablation in one command."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARCHITECTURES = ("v1", "v5a", "v5b", "v5c", "v5d", "v5e")

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments", nargs="+", choices=("offline", "planner"),
        default=("offline", "planner"),
        help="Run offline training/evaluation first, then online planner evaluation.",
    )
    parser.add_argument(
        "--scenarios",
        default="datasets/scenarios_3d_all_u258_quality_seed42/scenarios",
    )
    parser.add_argument(
        "--dataset", default="datasets/shards_3d_v5_grouped_u258_seed42",
    )
    parser.add_argument(
        "--run-dir", default="3D/benchmark_results/patchcnn_v5_ablation",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=(42,),
        help="Model-training seeds. The default trains each architecture once with seed 42.",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-groups", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--groups-per-shard", type=int, default=384)
    parser.add_argument("--max-positives-per-scenario", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stop", type=int, default=15)
    parser.add_argument("--quality-ratios", nargs=3, type=float, default=(0.25, 0.30, 0.45))
    parser.add_argument("--binary-weight", type=float, default=1.0)
    parser.add_argument("--listwise-weight", type=float, default=0.5)
    parser.add_argument("--feasibility-weight", type=float, default=0.25)
    parser.add_argument("--energy-weight", type=float, default=0.25)
    parser.add_argument("--progress-weight", type=float, default=0.10)
    parser.add_argument("--ranking-temperature", type=float, default=0.20)
    parser.add_argument("--hard-fraction", type=float, default=0.20)
    parser.add_argument("--hard-replay-factor", type=int, default=3)
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--latency-repeats", type=int, default=30)
    parser.add_argument("--planner-map-list", default="3D/benchmark_results/test_maps_30.txt")
    parser.add_argument("--planner-num-maps", type=int, default=30)
    parser.add_argument("--planner-pairs-per-map", type=int, default=3)
    parser.add_argument(
        "--planner-runs", type=int, default=3,
        help="Stochastic planner repeats for each endpoint; default 3 with one trained model.",
    )
    parser.add_argument("--planner-workers", type=int, default=6)
    parser.add_argument("--planner-sample-steps", type=int, default=600)
    parser.add_argument("--planner-seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument(
        "--execute", action="store_true",
        help="Execute commands. Without this flag, print the complete plan only.",
    )
    return parser.parse_args()


def command_text(command):
    return subprocess.list2cmdline([str(item) for item in command])


def run(command, execute):
    print("\n> " + command_text(command), flush=True)
    if execute:
        subprocess.run([str(item) for item in command], cwd=PROJECT_ROOT, check=True)


def validate_dataset(dataset, group_size):
    config_path = dataset / "extract_config.json"
    if not config_path.is_file():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("dataset_schema") != "patchcnn3d_grouped_multitask_v1":
        raise ValueError("Existing dataset is not a grouped multitask V1 dataset")
    if int(config.get("patch_size", -1)) != 9 or int(config.get("group_size", -1)) != group_size:
        raise ValueError("Existing dataset patch/group size differs from requested settings")
    for split in ("train", "val", "test"):
        if not any((dataset / split).glob("shard-*.npz")):
            raise FileNotFoundError(f"Dataset split has no shards: {dataset / split}")
    return True


def prepare_dataset(args, dataset):
    if validate_dataset(dataset, args.group_size):
        print(f"Reusing validated grouped dataset: {dataset}")
        return
    scenarios = (PROJECT_ROOT / args.scenarios).resolve()
    if not scenarios.is_dir():
        raise FileNotFoundError(scenarios)
    run([
        sys.executable, PROJECT_ROOT / "3D" / "extract_patch_cnn_multitask_shards_3d.py",
        "--input", scenarios, "--output", dataset,
        "--patch-size", "9", "--group-size", str(args.group_size),
        "--groups-per-shard", str(args.groups_per_shard),
        "--max-positives-per-scenario", str(args.max_positives_per_scenario),
        "--seed", str(args.seeds[0]),
    ], args.execute)
    if args.execute:
        validate_dataset(dataset, args.group_size)


def training_command(args, dataset, architecture, seed, output, hard_manifest=None):
    command = [
        sys.executable, PROJECT_ROOT / "3D" / "train_patch_cnn_multitask_3d.py",
        "--dataset", dataset, "--output", output, "--architecture", architecture,
        "--epochs", str(args.epochs), "--batch-groups", str(args.batch_groups),
        "--lr", str(args.lr), "--weight-decay", str(args.weight_decay),
        "--early-stop", str(args.early_stop), "--quality-ratios",
        *[str(value) for value in args.quality_ratios],
        "--binary-weight", str(args.binary_weight),
        "--listwise-weight", str(args.listwise_weight),
        "--feasibility-weight", str(args.feasibility_weight),
        "--energy-weight", str(args.energy_weight),
        "--progress-weight", str(args.progress_weight),
        "--ranking-temperature", str(args.ranking_temperature),
        "--hard-replay-factor", str(args.hard_replay_factor),
        "--loader-workers", str(args.loader_workers), "--device", args.device,
        "--seed", str(seed), "--max-train-batches", str(args.max_train_batches),
        "--max-eval-batches", str(args.max_eval_batches),
    ]
    if hard_manifest:
        command.extend(("--hard-example-manifest", hard_manifest))
    if args.resume and output.with_suffix(".last.pt").is_file():
        command.append("--resume")
    return command


def run_offline(args, dataset, run_dir):
    durations = {}
    jobs = [(architecture, seed) for architecture in ARCHITECTURES for seed in args.seeds]
    for architecture, seed in tqdm(jobs, desc="offline model runs", dynamic_ncols=True):
        model_dir = run_dir / architecture / f"seed_{seed}"
        output = model_dir / "model.pt"
        result = output.with_suffix(".results.json")
        hard_manifest = run_dir / "hard_examples" / f"seed_{seed}.json"
        if architecture == "v5e" and not hard_manifest.is_file() and args.execute:
            raise FileNotFoundError(
                f"Matched V5-D hard-example manifest was not produced: {hard_manifest}"
            )
        if result.is_file() and output.is_file():
            print(f"Skipping completed {architecture.upper()} seed {seed}")
        else:
            if output.exists() and not (args.resume and output.with_suffix(".last.pt").is_file()):
                raise FileExistsError(
                    f"Incomplete model output exists: {output}. Use --resume when "
                    "model.last.pt is present, or select a new --run-dir."
                )
            model_dir.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            run(training_command(
                args, dataset, architecture, seed, output,
                hard_manifest if architecture == "v5e" else None,
            ), args.execute)
            if args.execute:
                durations[f"{architecture}/seed_{seed}"] = time.perf_counter() - started
                remaining = sum(
                    not (run_dir / other_architecture / f"seed_{other_seed}" / "model.results.json").is_file()
                    for other_architecture, other_seed in jobs
                )
                if durations and remaining:
                    mean_seconds = sum(durations.values()) / len(durations)
                    print(f"Estimated remaining offline training time: {mean_seconds * remaining / 3600:.2f} h")
        if architecture == "v5d" and (not hard_manifest.is_file() or not args.execute):
            run([
                sys.executable, PROJECT_ROOT / "3D" / "mine_patch_cnn_hard_examples_3d.py",
                "--dataset", dataset, "--model", output, "--output", hard_manifest,
                "--fraction", str(args.hard_fraction), "--device", args.device,
            ], args.execute)
    run([
        sys.executable, PROJECT_ROOT / "3D" / "compare_patch_cnn_v5_ablation_3d.py",
        "--run-dir", run_dir, "--seeds", *[str(seed) for seed in args.seeds],
        "--stages", "offline", "--device", args.device,
        "--latency-repeats", str(args.latency_repeats),
        "--bootstrap-samples", str(args.bootstrap_samples),
    ], args.execute)
    return durations


def run_planner(args, run_dir):
    map_list = (PROJECT_ROOT / args.planner_map_list).resolve()
    if args.execute and not map_list.is_file():
        raise FileNotFoundError(map_list)
    jobs = [(architecture, seed) for architecture in ARCHITECTURES for seed in args.seeds]
    for architecture, training_seed in tqdm(jobs, desc="online planner runs", dynamic_ncols=True):
        model = run_dir / architecture / f"seed_{training_seed}" / "model.pt"
        output = run_dir / "planner" / architecture / f"seed_{training_seed}.csv"
        summary = output.with_name(f"{output.stem}_summary.csv")
        if summary.is_file():
            print(f"Skipping completed planner {architecture.upper()} seed {training_seed}")
            continue
        if args.execute and not model.is_file():
            raise FileNotFoundError(model)
        output.parent.mkdir(parents=True, exist_ok=True)
        run([
            sys.executable, PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
            "--map-list", map_list, "--one-wind-per-map",
            "--planners", "cnn_rrt_star", "--reference", "cnn_rrt_star",
            "--model", model, "--num-maps", str(args.planner_num_maps),
            "--pairs-per-map", str(args.planner_pairs_per_map),
            "--runs", str(args.planner_runs), "--sample-steps", str(args.planner_sample_steps),
            "--stop-policy", "budget", "--workers", str(args.planner_workers),
            "--torch-threads", "1", "--seed", str(args.planner_seed),
            "--bootstrap-samples", str(args.bootstrap_samples), "--output", output,
        ], args.execute)
    run([
        sys.executable, PROJECT_ROOT / "3D" / "compare_patch_cnn_v5_ablation_3d.py",
        "--run-dir", run_dir, "--seeds", *[str(seed) for seed in args.seeds],
        "--stages", "planner", "--device", args.device,
        "--bootstrap-samples", str(args.bootstrap_samples),
    ], args.execute)


def write_manifest(args, dataset, run_dir, durations):
    if not args.execute:
        return
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True).strip())
    except Exception:
        commit, dirty = None, None
    payload = {
        "created_at_unix": time.time(), "project_root": str(PROJECT_ROOT),
        "python": sys.version, "platform": platform.platform(),
        "git_commit": commit, "git_dirty": dirty, "arguments": vars(args),
        "dataset": str(dataset.resolve()), "architectures": list(ARCHITECTURES),
        "independent_offline_replicates": (
            "training seeds" if len(args.seeds) > 1
            else "none: one trained model per architecture"
        ),
        "independent_online_inference_unit": "held-out map",
        "planner_repeat_design": (
            f"{args.planner_runs} stochastic planner repeats per endpoint and trained model"
        ),
        "training_seconds_this_invocation": durations,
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
    print(
        "Experiment 1: offline training/evaluation\n"
        "Experiment 2: held-out-map online planner evaluation\n"
        f"architectures={ARCHITECTURES}, seeds={tuple(args.seeds)}"
    )
    if "offline" in args.experiments:
        prepare_dataset(args, dataset)
        durations = run_offline(args, dataset, run_dir)
    elif args.execute:
        validate_dataset(dataset, args.group_size)
    if "planner" in args.experiments:
        run_planner(args, run_dir)
    write_manifest(args, dataset, run_dir, durations)
    if not args.execute:
        print("\nDry run only. Add --execute to run both experiments sequentially.")


if __name__ == "__main__":
    main()

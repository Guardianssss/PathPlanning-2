#!/usr/bin/env python3
"""Train, select, test, and compare the accelerated V5-A refinement ablation."""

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
TRAINED_ARCHITECTURES = ("v5a0", "v5a1", "v5a2", "v5a3", "v5a4")
ARCHITECTURES = TRAINED_ARCHITECTURES + ("v5a5",)

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+",
        choices=("prepare", "train", "select", "test", "compare"),
        default=("prepare", "train", "select", "test", "compare"),
    )
    parser.add_argument(
        "--scenarios", default="datasets/scenarios_3d_all_u258_quality_seed42/scenarios",
    )
    parser.add_argument(
        "--dataset", default="datasets/shards_3d_v5_grouped_u258_seed42",
    )
    parser.add_argument(
        "--run-dir", default="3D/benchmark_results/patchcnn_v5a_refinement",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--early-stop", type=int, default=10)
    parser.add_argument("--batch-groups", type=int, default=192)
    parser.add_argument("--eval-batch-groups", type=int, default=128)
    parser.add_argument("--loader-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=1)
    parser.add_argument(
        "--lr", type=float, default=3e-3,
        help="AdamW learning rate scaled for the larger default group batch.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--quality-ratios", nargs=3, type=float, default=(0.25, 0.30, 0.45))
    parser.add_argument("--top-k-checkpoints", type=int, default=3)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gpu-augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")

    parser.add_argument(
        "--selection-map-list",
        default="datasets/scenarios_3d_all_u258_quality_seed42/val_maps.txt",
    )
    parser.add_argument("--selection-maps-per-density", type=int, default=3)
    parser.add_argument("--selection-pairs-per-map", type=int, default=1)
    parser.add_argument("--selection-runs", type=int, default=1)
    parser.add_argument("--selection-sample-steps", type=int, default=300)

    parser.add_argument(
        "--test-map-list", default="3D/benchmark_results/test_maps_30.txt",
    )
    parser.add_argument("--test-num-maps", type=int, default=30)
    parser.add_argument("--test-pairs-per-map", type=int, default=3)
    parser.add_argument("--test-runs", type=int, default=3)
    parser.add_argument("--test-sample-steps", type=int, default=600)
    parser.add_argument("--planner-workers", type=int, default=6)
    parser.add_argument("--planner-seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--latency-repeats", type=int, default=30)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def command_text(command):
    return subprocess.list2cmdline([str(item) for item in command])


def run(command, execute):
    print("\n> " + command_text(command), flush=True)
    if execute:
        subprocess.run([str(item) for item in command], cwd=PROJECT_ROOT, check=True)


def validated_dataset(dataset):
    config_path = dataset / "extract_config.json"
    if not config_path.is_file():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("dataset_schema") != "patchcnn3d_grouped_multitask_v1":
        raise ValueError("Dataset must use patchcnn3d_grouped_multitask_v1")
    if int(config.get("patch_size", -1)) != 9:
        raise ValueError("V5-A refinements require P9 grouped patches")
    for split in ("train", "val", "test"):
        if not any((dataset / split).glob("shard-*.npz")):
            raise FileNotFoundError(dataset / split)
    return True


def prepare_dataset(args, dataset):
    if validated_dataset(dataset):
        print(f"Reusing validated grouped dataset: {dataset}")
        return
    scenarios = (PROJECT_ROOT / args.scenarios).resolve()
    run([
        sys.executable, PROJECT_ROOT / "3D" / "extract_patch_cnn_multitask_shards_3d.py",
        "--input", scenarios, "--output", dataset,
        "--patch-size", "9", "--group-size", "8",
        "--groups-per-shard", "384", "--max-positives-per-scenario", "128",
        "--seed", str(args.seed),
    ], args.execute)
    if args.execute:
        validated_dataset(dataset)


def performance_flags(args):
    flags = [
        "--batch-groups", str(args.batch_groups),
        "--eval-batch-groups", str(args.eval_batch_groups),
        "--loader-workers", str(args.loader_workers),
        "--prefetch-factor", str(args.prefetch_factor),
        "--amp" if args.amp else "--no-amp",
        "--tf32" if args.tf32 else "--no-tf32",
        "--channels-last" if args.channels_last else "--no-channels-last",
        "--gpu-augment" if args.gpu_augment else "--no-gpu-augment",
    ]
    if args.compile:
        flags.append("--compile")
    return flags


def train_models(args, dataset, run_dir):
    durations = {}
    for architecture in tqdm(TRAINED_ARCHITECTURES, desc="training A0-A4", dynamic_ncols=True):
        model_dir = run_dir / architecture / f"seed_{args.seed}"
        output = model_dir / "model.pt"
        result = output.with_suffix(".results.json")
        candidates = model_dir / "offline_candidates.json"
        if result.is_file() and candidates.is_file():
            print(f"Skipping completed {architecture.upper()}")
            continue
        model_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, PROJECT_ROOT / "3D" / "train_patch_cnn_multitask_3d.py",
            "--dataset", dataset, "--output", output,
            "--architecture", architecture, "--epochs", str(args.epochs),
            "--early-stop", str(args.early_stop), "--lr", str(args.lr),
            "--weight-decay", str(args.weight_decay), "--quality-ratios",
            *[str(value) for value in args.quality_ratios],
            "--top-k-checkpoints", str(args.top_k_checkpoints),
            "--device", args.device, "--seed", str(args.seed), "--skip-test",
            "--max-train-batches", str(args.max_train_batches),
            "--max-eval-batches", str(args.max_eval_batches),
            *performance_flags(args),
        ]
        last = output.with_suffix(".last.pt")
        if args.resume and last.is_file():
            command.append("--resume")
        started = time.perf_counter()
        run(command, args.execute)
        if args.execute:
            durations[architecture] = time.perf_counter() - started
            completed = sum(
                (run_dir / name / f"seed_{args.seed}" / "offline_candidates.json").is_file()
                for name in TRAINED_ARCHITECTURES
            )
            remaining = len(TRAINED_ARCHITECTURES) - completed
            if remaining:
                mean = sum(durations.values()) / len(durations)
                print(f"Estimated remaining training time: {mean * remaining / 3600:.2f} h")
    return durations


def balanced_selection_map_list(source, output, per_density, execute):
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
            raise ValueError(f"Validation map list has fewer than {per_density} {density} maps")
        selected.extend(current[:per_density])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(selected) + "\n", encoding="utf-8")
    return output, len(selected)


def planner_command(args, model, map_list, num_maps, pairs, runs, steps, output, calibrated=False):
    return [
        sys.executable, PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
        "--map-list", map_list, "--one-wind-per-map",
        "--planners", "cnn_rrt_star", "--reference", "cnn_rrt_star",
        "--model", model, "--num-maps", str(num_maps),
        "--pairs-per-map", str(pairs), "--runs", str(runs),
        "--sample-steps", str(steps), "--stop-policy", "budget",
        "--workers", str(args.planner_workers), "--torch-threads", "1",
        "--device", "cpu", "--seed", str(args.planner_seed),
        "--bootstrap-samples", str(args.bootstrap_samples),
        "--cnn-ranking-mode", "calibrated" if calibrated else "cnn",
        "--output", output,
    ]


def read_summary(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return next(csv.DictReader(stream))


def selection_key(summary):
    def finite_or_inf(name):
        value = str(summary.get(name, "")).strip()
        try:
            number = float(value)
            return number if number == number else float("inf")
        except ValueError:
            return float("inf")

    success = finite_or_inf("success_rate")
    return (
        -success if math.isfinite(success) else float("inf"),
        finite_or_inf("first_success_step_mean"),
        finite_or_inf("energy_mean"),
        finite_or_inf("total_time_mean"),
    )


def select_checkpoints(args, dataset, run_dir):
    source = (PROJECT_ROOT / args.selection_map_list).resolve()
    balanced, map_count = balanced_selection_map_list(
        source, run_dir / "selection_maps_balanced.txt",
        args.selection_maps_per_density, args.execute,
    )
    for architecture in tqdm(TRAINED_ARCHITECTURES, desc="online checkpoint selection", dynamic_ncols=True):
        model_dir = run_dir / architecture / f"seed_{args.seed}"
        selected_manifest = model_dir / "selected_checkpoint.json"
        if selected_manifest.is_file() and (model_dir / "model.pt").is_file():
            print(f"Skipping selected {architecture.upper()}")
            continue
        candidate_manifest = model_dir / "offline_candidates.json"
        if args.execute and not candidate_manifest.is_file():
            raise FileNotFoundError(candidate_manifest)
        candidates = (
            json.loads(candidate_manifest.read_text(encoding="utf-8"))
            if args.execute else [{"epoch": n, "path": f"candidate_epoch_{n:03d}.pt"} for n in range(1, args.top_k_checkpoints + 1)]
        )
        evaluated = []
        for candidate in candidates:
            epoch = int(candidate["epoch"])
            model = Path(candidate["path"])
            output = run_dir / "selection" / architecture / f"epoch_{epoch:03d}.csv"
            summary_path = output.with_name(f"{output.stem}_summary.csv")
            if not summary_path.is_file():
                output.parent.mkdir(parents=True, exist_ok=True)
                run(planner_command(
                    args, model, balanced, map_count,
                    args.selection_pairs_per_map, args.selection_runs,
                    args.selection_sample_steps, output,
                ), args.execute)
            if args.execute:
                summary = read_summary(summary_path)
                evaluated.append({
                    "epoch": epoch, "candidate": str(model.resolve()),
                    "selection_key": list(selection_key(summary)),
                    "summary": summary,
                })
        if args.execute:
            chosen = min(evaluated, key=lambda item: tuple(item["selection_key"]))
            destination = model_dir / "model.pt"
            shutil.copy2(chosen["candidate"], destination)
            checkpoint = torch_load(destination)
            checkpoint["online_validation_selection"] = {
                "map_list": str(balanced.resolve()),
                "independent_map_n": map_count,
                "pairs_per_map": args.selection_pairs_per_map,
                "runs": args.selection_runs,
                "sample_steps": args.selection_sample_steps,
                "priority": ["success_rate", "first_success_step", "energy", "total_time"],
                "chosen_epoch": chosen["epoch"],
            }
            save_torch(checkpoint, destination)
            selected_manifest.write_text(json.dumps({
                "chosen": chosen, "all_candidates": evaluated,
            }, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Selected {architecture.upper()} epoch {chosen['epoch']}")

    a4 = run_dir / "v5a4" / f"seed_{args.seed}" / "model.pt"
    a5_dir = run_dir / "v5a5" / f"seed_{args.seed}"
    a5 = a5_dir / "model.pt"
    if not a5.is_file():
        a5_dir.mkdir(parents=True, exist_ok=True)
        run([
            sys.executable, PROJECT_ROOT / "3D" / "finalize_patch_cnn_v5a_model_3d.py",
            "--mode", "calibrate", "--dataset", dataset,
            "--model", a4, "--output", a5, "--device", args.device,
            "--eval-batch-groups", str(args.eval_batch_groups),
            "--loader-workers", str(args.loader_workers),
            "--prefetch-factor", str(args.prefetch_factor),
            "--amp" if args.amp else "--no-amp",
            "--channels-last" if args.channels_last else "--no-channels-last",
        ], args.execute)


def torch_load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def save_torch(payload, path):
    import torch
    torch.save(payload, path)


def run_final_tests(args, dataset, run_dir):
    for architecture in tqdm(ARCHITECTURES, desc="final offline tests", dynamic_ncols=True):
        model = run_dir / architecture / f"seed_{args.seed}" / "model.pt"
        result = model.with_suffix(".results.json")
        complete = False
        if result.is_file():
            try:
                complete = json.loads(result.read_text(encoding="utf-8")).get("test") is not None
            except (json.JSONDecodeError, OSError):
                pass
        if not complete:
            run([
                sys.executable, PROJECT_ROOT / "3D" / "finalize_patch_cnn_v5a_model_3d.py",
                "--mode", "evaluate", "--dataset", dataset, "--model", model,
                "--device", args.device, "--eval-batch-groups", str(args.eval_batch_groups),
                "--loader-workers", str(args.loader_workers),
                "--prefetch-factor", str(args.prefetch_factor),
                "--amp" if args.amp else "--no-amp",
                "--channels-last" if args.channels_last else "--no-channels-last",
                "--max-eval-batches", str(args.max_eval_batches),
            ], args.execute)

    test_maps = (PROJECT_ROOT / args.test_map_list).resolve()
    for architecture in tqdm(ARCHITECTURES, desc="held-out planner tests", dynamic_ncols=True):
        model = run_dir / architecture / f"seed_{args.seed}" / "model.pt"
        output = run_dir / "planner" / architecture / f"seed_{args.seed}.csv"
        summary = output.with_name(f"{output.stem}_summary.csv")
        if summary.is_file():
            print(f"Skipping completed planner test {architecture.upper()}")
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        run(planner_command(
            args, model, test_maps, args.test_num_maps,
            args.test_pairs_per_map, args.test_runs, args.test_sample_steps,
            output, calibrated=architecture == "v5a5",
        ), args.execute)


def compare(args, run_dir):
    run([
        sys.executable, PROJECT_ROOT / "3D" / "compare_patch_cnn_v5_ablation_3d.py",
        "--run-dir", run_dir, "--seeds", str(args.seed),
        "--architectures", *ARCHITECTURES, "--reference", "v5a0",
        "--stages", "offline", "planner", "--device", args.device,
        "--latency-repeats", str(args.latency_repeats),
        "--bootstrap-samples", str(args.bootstrap_samples),
    ], args.execute)


def write_manifest(args, dataset, run_dir, durations):
    if not args.execute:
        return
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True,
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True,
        ).strip())
    except Exception:
        commit, dirty = None, None
    payload = {
        "created_at_unix": time.time(), "python": sys.version,
        "platform": platform.platform(), "git_commit": commit, "git_dirty": dirty,
        "arguments": vars(args), "dataset": str(dataset.resolve()),
        "architectures": list(ARCHITECTURES),
        "trained_architectures": list(TRAINED_ARCHITECTURES),
        "v5a5_derivation": "selected V5-A4 plus validation-set temperature scaling",
        "offline_checkpoint_selection": "top-k by fixed PR/Top1/NDCG composite",
        "online_checkpoint_selection": "balanced held-out validation maps; lexicographic success/first-solution/energy/time",
        "final_test_independent_unit": "held-out map",
        "training_seconds_this_invocation": durations,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "experiment_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8",
    )


def main():
    args = parse_args()
    if min(
        args.batch_groups, args.eval_batch_groups, args.top_k_checkpoints,
        args.selection_maps_per_density, args.planner_workers,
    ) < 1:
        raise ValueError("Batch, checkpoint, map, and worker counts must be positive")
    dataset = (PROJECT_ROOT / args.dataset).resolve()
    run_dir = (PROJECT_ROOT / args.run_dir).resolve()
    durations = {}
    print(
        "V5-A refinement: A0-A4 train once; A5 reuses selected A4 weights.\n"
        "Selection uses validation maps; final reporting uses held-out test maps only.\n"
        f"architectures={ARCHITECTURES}, batch={args.batch_groups * 8} patches/step"
    )
    if "prepare" in args.stages:
        prepare_dataset(args, dataset)
    elif args.execute:
        validated_dataset(dataset)
    if "train" in args.stages:
        durations = train_models(args, dataset, run_dir)
    if "select" in args.stages:
        select_checkpoints(args, dataset, run_dir)
    if "test" in args.stages:
        run_final_tests(args, dataset, run_dir)
    if "compare" in args.stages:
        compare(args, run_dir)
    write_manifest(args, dataset, run_dir, durations)
    if not args.execute:
        print("\nDry run only. Add --execute to run the complete experiment.")


if __name__ == "__main__":
    main()

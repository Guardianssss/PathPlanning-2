#!/usr/bin/env python3
"""Train matched Strict NoWind and run every final component ablation once."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLANNERS = (
    "cnn_rrt_star",
    "energy_rrt_star",
    "energy_frontier_rrt_star",
    "cnn_rrt_star_random_rank",
    "cnn_rrt_star_no_stagnation",
    "cnn_rrt_star_no_queue",
    "cnn_rrt_star_no_wind",
    "cnn_rrt_star_no_energy_parent",
    "cnn_rrt_star_no_rewire",
    "cnn_rrt_star_no_parent_no_rewire",
)
STAGES = ("prepare", "train", "select", "test", "run")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument(
        "--scenarios", default="datasets/scenarios_3d_all_u258_quality_seed42/scenarios",
    )
    parser.add_argument(
        "--dataset", default="datasets/shards_3d_v5_grouped_u258_seed42",
    )
    parser.add_argument(
        "--selection-map-list",
        default="datasets/scenarios_3d_all_u258_quality_seed42/val_maps.txt",
    )
    parser.add_argument("--selection-maps-per-density", type=int, default=3)
    parser.add_argument("--selection-pairs-per-map", type=int, default=1)
    parser.add_argument("--selection-runs", type=int, default=1)
    parser.add_argument("--selection-sample-steps", type=int, default=300)
    parser.add_argument("--map-list", default="3D/benchmark_results/test_maps_30.txt")
    parser.add_argument("--num-maps", type=int, default=30)
    parser.add_argument("--pairs-per-map", type=int, default=3)
    parser.add_argument(
        "--runs", type=int, default=1,
        help="One run reproduces the manuscript's 90 attempts per planner.",
    )
    parser.add_argument("--sample-steps", type=int, default=600)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--planner-device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--early-stop", type=int, default=10)
    parser.add_argument("--batch-groups", type=int, default=192)
    parser.add_argument("--eval-batch-groups", type=int, default=128)
    parser.add_argument("--loader-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--top-k-checkpoints", type=int, default=3)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument(
        "--work-dir", default="3D/models/final_component_ablation",
    )
    parser.add_argument(
        "--output-dir", default="3D/benchmark_results/final_component_ablation_8015",
    )
    parser.add_argument("--resume-training", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def absolute(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()


def run(command: list[object], execute: bool) -> None:
    printable = subprocess.list2cmdline([str(item) for item in command])
    print(f"> {printable}", flush=True)
    if execute:
        subprocess.run([str(item) for item in command], cwd=PROJECT_ROOT, check=True)


def validate_grouped_dataset(path: Path) -> bool:
    config_path = path / "extract_config.json"
    if not config_path.is_file():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("dataset_schema") != "patchcnn3d_grouped_multitask_v1":
        raise ValueError(f"Incompatible grouped dataset: {path}")
    if int(config.get("patch_size", -1)) != 9 or int(config.get("group_size", -1)) != 8:
        raise ValueError("Matched prefilter ablation requires P9 groups of eight")
    if any(not any((path / split).glob("shard-*.npz")) for split in ("train", "val", "test")):
        raise FileNotFoundError("Grouped dataset is incomplete")
    return True


def prepare_command(args) -> list[object]:
    return [
        sys.executable, PROJECT_ROOT / "3D" / "generate_matched_prefilter_dataset_3d.py",
        "--input", absolute(args.scenarios), "--output", absolute(args.dataset),
        "--patch-size", "9", "--group-size", "8", "--groups-per-shard", "384",
        "--max-positives-per-scenario", "128", "--seed", args.seed,
    ]


def model_paths(args) -> tuple[Path, Path, Path]:
    work = absolute(args.work_dir) / "strict_no_wind"
    return (
        work / "training_model.pt",
        work / "offline_candidates.json",
        work / "prefilter_v5a0_strict_no_wind.pt",
    )


def train_command(args) -> list[object]:
    training_model, _, _ = model_paths(args)
    command: list[object] = [
        sys.executable, PROJECT_ROOT / "3D" / "train_matched_prefilter_ablation_3d.py",
        "--dataset", absolute(args.dataset), "--output", training_model,
        "--architecture", "v5a0", "--no-wind-channels",
        "--epochs", args.epochs, "--early-stop", args.early_stop,
        "--batch-groups", args.batch_groups, "--eval-batch-groups", args.eval_batch_groups,
        "--lr", args.lr, "--weight-decay", args.weight_decay,
        "--quality-ratios", "0.25", "0.30", "0.45",
        "--binary-weight", "1.0", "--listwise-weight", "0.5",
        "--feasibility-weight", "0.25", "--energy-weight", "0.25",
        "--progress-weight", "0.10", "--ranking-temperature", "0.20",
        "--loader-workers", args.loader_workers, "--prefetch-factor", args.prefetch_factor,
        "--top-k-checkpoints", args.top_k_checkpoints,
        "--device", args.device, "--seed", args.seed, "--skip-test",
        "--max-train-batches", args.max_train_batches,
        "--max-eval-batches", args.max_eval_batches,
    ]
    if args.resume_training:
        command.append("--resume")
    return command


def balanced_selection_maps(args) -> tuple[Path, int]:
    source = absolute(args.selection_map_list)
    names = [
        line.strip() for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    selected = []
    for density in ("dense", "normal", "sparse"):
        current = [name for name in names if f"_{density}_" in name]
        if len(current) < args.selection_maps_per_density:
            raise ValueError(f"Not enough {density} validation maps")
        selected.extend(current[:args.selection_maps_per_density])
    destination = absolute(args.work_dir) / "selection_maps_balanced.txt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(selected) + "\n", encoding="utf-8")
    return destination, len(selected)


def common_cnn_args(args, no_wind_prefilter: Path) -> list[object]:
    production = PROJECT_ROOT / "3D" / "models" / "optimized_v73"
    return [
        "--cnn-prefilter-model", production / "prefilter_v5a0.pt",
        "--no-wind-prefilter-model", no_wind_prefilter,
        "--cnn-two-stage-top-k", "8", "--cnn-score-location", "steered",
        "--cnn-candidate-execution", "requested", "--cnn-rate", "0.80",
        "--cnn-direct-frontier-rate", "0.0", "--global-rate", "0.15",
        "--stagnation-steps", "100", "--stagnation-global-rate", "0.30",
        "--candidates", "30", "--queue-size", "6",
    ]


def selection_command(args, candidate: Path, maps: Path, map_count: int, output: Path):
    return [
        sys.executable, PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
        "--planners", "cnn_rrt_star_no_wind", "--reference", "cnn_rrt_star_no_wind",
        *common_cnn_args(args, candidate),
        "--map-list", maps, "--one-wind-per-map", "--num-maps", map_count,
        "--pairs-per-map", args.selection_pairs_per_map, "--runs", args.selection_runs,
        "--sample-steps", args.selection_sample_steps, "--stop-policy", "budget",
        "--workers", args.workers, "--torch-threads", args.torch_threads,
        "--device", args.planner_device, "--seed", args.seed,
        "--bootstrap-samples", args.bootstrap_samples, "--output", output,
    ]


def read_selection_key(summary_path: Path):
    with summary_path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))

    def number(name, default=float("inf")):
        try:
            result = float(row.get(name, ""))
            return result if result == result else default
        except (TypeError, ValueError):
            return default

    return (-number("success_rate", 0.0), number("first_success_step_mean"),
            number("energy_mean"), number("total_time_mean"))


def select_checkpoint(args) -> Path:
    _, manifest_path, selected_path = model_paths(args)
    if selected_path.is_file() and not args.overwrite:
        print(f"Reusing selected Strict NoWind checkpoint: {selected_path}")
        return selected_path
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    candidates = json.loads(manifest_path.read_text(encoding="utf-8"))
    maps, map_count = balanced_selection_maps(args)
    evaluated = []
    selection_dir = absolute(args.work_dir) / "selection"
    selection_dir.mkdir(parents=True, exist_ok=True)
    for item in candidates:
        candidate = Path(item["path"])
        output = selection_dir / f"epoch_{int(item['epoch']):03d}.csv"
        summary = output.with_name(f"{output.stem}_summary.csv")
        if not summary.is_file() or args.overwrite:
            run(selection_command(args, candidate, maps, map_count, output), True)
        evaluated.append({
            "epoch": int(item["epoch"]), "candidate": str(candidate.resolve()),
            "selection_key": list(read_selection_key(summary)),
        })
    chosen = min(evaluated, key=lambda item: tuple(item["selection_key"]))
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(chosen["candidate"], selected_path)
    import torch
    payload = torch.load(selected_path, map_location="cpu", weights_only=False)
    payload["online_validation_selection"] = {
        "map_list": str(maps), "independent_map_n": map_count,
        "pairs_per_map": args.selection_pairs_per_map,
        "runs": args.selection_runs, "sample_steps": args.selection_sample_steps,
        "priority": ["success_rate", "first_success_step", "energy", "total_time"],
        "chosen_epoch": chosen["epoch"], "strict_no_wind": True,
    }
    torch.save(payload, selected_path)
    (selected_path.parent / "selected_checkpoint.json").write_text(
        json.dumps({"chosen": chosen, "all_candidates": evaluated}, indent=2),
        encoding="utf-8",
    )
    print(f"Selected Strict NoWind epoch {chosen['epoch']}: {selected_path}")
    return selected_path


def formal_command(args, no_wind_prefilter: Path, audit_only=False):
    command: list[object] = [
        sys.executable, PROJECT_ROOT / "3D" / "benchmark_planner_suite_3d.py",
        "--planners", *PLANNERS, "--reference", "cnn_rrt_star",
        *common_cnn_args(args, no_wind_prefilter),
        "--device", args.planner_device,
    ]
    if audit_only:
        return [*command, "--audit-only"]
    output_dir = absolute(args.output_dir)
    budget = output_dir / f"complete_components_budget_b{args.sample_steps}.csv"
    first = output_dir / f"complete_components_first_b{args.sample_steps}cap.csv"
    return [
        *command, "--map-list", absolute(args.map_list), "--one-wind-per-map",
        "--num-maps", args.num_maps, "--pairs-per-map", args.pairs_per_map,
        "--runs", args.runs, "--sample-steps", args.sample_steps,
        "--stop-policy", "budget", "--workers", args.workers,
        "--torch-threads", args.torch_threads, "--seed", args.seed,
        "--bootstrap-samples", args.bootstrap_samples,
        "--first-snapshot-output", first, "--output", budget,
    ]


def main(argv=None) -> int:
    args = parse_args(argv)
    counts = (
        args.num_maps, args.pairs_per_map, args.runs, args.sample_steps,
        args.workers, args.torch_threads, args.epochs, args.early_stop,
        args.batch_groups, args.eval_batch_groups, args.top_k_checkpoints,
    )
    if min(counts) < 1:
        raise ValueError("All counts, budgets and batch settings must be positive")
    if min(args.loader_workers, args.max_train_batches, args.max_eval_batches) < 0:
        raise ValueError("Worker and debug-cap settings cannot be negative")
    dataset = absolute(args.dataset)
    training_model, candidate_manifest, selected_model = model_paths(args)
    training_model.parent.mkdir(parents=True, exist_ok=True)

    if "prepare" in args.stages:
        if validate_grouped_dataset(dataset):
            print(f"Reusing validated grouped dataset: {dataset}")
        else:
            run(prepare_command(args), args.execute)
            if args.execute:
                validate_grouped_dataset(dataset)
    elif args.execute:
        validate_grouped_dataset(dataset)

    if "train" in args.stages:
        if candidate_manifest.is_file() and not args.overwrite:
            print(f"Reusing completed Strict NoWind training: {candidate_manifest}")
        else:
            run(train_command(args), args.execute)

    if "select" in args.stages:
        if args.execute:
            selected_model = select_checkpoint(args)
        else:
            print("Selection will evaluate the Top-3 NoWind validation checkpoints.")

    if any(stage in args.stages for stage in ("test", "run")) and args.execute:
        if not selected_model.is_file():
            raise FileNotFoundError(selected_model)
    if "test" in args.stages:
        run(formal_command(args, selected_model, audit_only=True), args.execute)
    if "run" in args.stages:
        output_dir = absolute(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        budget = output_dir / f"complete_components_budget_b{args.sample_steps}.csv"
        first = output_dir / f"complete_components_first_b{args.sample_steps}cap.csv"
        if args.execute and not args.overwrite and (budget.exists() or first.exists()):
            raise FileExistsError(
                f"Formal output already exists under {output_dir}; pass --overwrite to replace it"
            )
        run(formal_command(args, selected_model), args.execute)
    if not args.execute:
        print("Dry run only; add --execute to run preparation, training, selection and ablation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

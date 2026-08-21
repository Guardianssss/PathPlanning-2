#!/usr/bin/env python3
"""Collect online-consistent RRT* candidate groups and energy-value targets."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import zlib
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "3D"))

from extract_shards import reconstruct_map  # noqa: E402
from python_motion_planning.common.wind.uav_energy_3d import DEFAULT_UAV_ENERGY_MODEL_3D  # noqa: E402
from python_motion_planning.path_planner.sample_search.rrt_star_cnn_3d import CNNRRTStar3D  # noqa: E402

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="datasets/scenarios_3d_all_u258_quality_seed42/scenarios")
    parser.add_argument("--output", default="datasets/shards_3d_online_energy_seed42")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--groups-per-shard", type=int, default=64)
    parser.add_argument("--snapshots-per-scenario", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=120)
    parser.add_argument(
        "--snapshot-mode", choices=("legacy", "phase"), default="legacy",
        help="phase collects scheduled snapshots before and after the first solution.",
    )
    parser.add_argument("--pre-snapshot-steps", nargs="+", type=int, default=(30, 60, 90, 120))
    parser.add_argument("--post-snapshot-offsets", nargs="+", type=int, default=(0, 30, 100))
    parser.add_argument("--baseline-model", default="")
    parser.add_argument("--two-stage-top-k", type=int, default=0)
    parser.add_argument("--frontier-mode", choices=("euclidean", "energy"), default="energy")
    parser.add_argument("--max-train-scenarios", type=int, default=300)
    parser.add_argument("--max-val-scenarios", type=int, default=60)
    parser.add_argument("--max-test-scenarios", type=int, default=60)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def suffix_energy(raw_path, map_):
    points = np.asarray(raw_path, dtype=float)[:, :3]
    suffix = np.zeros(len(points), dtype=float)
    for index in range(len(points) - 2, -1, -1):
        suffix[index] = suffix[index + 1] + DEFAULT_UAV_ENERGY_MODEL_3D.edge_energy(
            points[index], points[index + 1], map_,
        )
    return points, suffix


def tail_energy(point, teacher_points, teacher_suffix, map_, max_anchors=16):
    point = np.asarray(point, dtype=float)
    order = np.argsort(np.sum((teacher_points - point) ** 2, axis=1))[:max_anchors]
    best = math.inf
    point_voxel = tuple(int(round(value)) for value in point)
    for index in order:
        anchor = teacher_points[int(index)]
        if map_.in_collision(point_voxel, tuple(int(round(value)) for value in anchor)):
            continue
        best = min(
            best,
            DEFAULT_UAV_ENERGY_MODEL_3D.edge_energy(point, anchor, map_)
            + float(teacher_suffix[int(index)]),
        )
    return best


def collect_scenario(scenario, seed, config):
    map_ = reconstruct_map(scenario)
    start, goal = tuple(scenario["start"]), tuple(scenario["goal"])
    teacher_points, teacher_suffix = suffix_energy(scenario["teacher_raw_path"], map_)
    rng = np.random.RandomState(seed)
    records = []
    captured_pre = set()
    captured_post = set()
    first_solution_step = None
    desired_snapshots = (
        len(config["pre_snapshot_steps"]) + len(config["post_snapshot_offsets"])
        if config.get("snapshot_mode") == "phase" else config["snapshots"]
    )

    def observer(planner, evaluations, local_patches, global_patches):
        nonlocal first_solution_step
        if len(records) >= desired_snapshots:
            return
        step = int(getattr(planner, "_current_step", 0))
        has_solution = planner.goal in planner._tree
        schedule_key = None
        phase = int(has_solution)
        if config.get("snapshot_mode") == "phase":
            if has_solution and first_solution_step is None:
                first_solution_step = step
            if not has_solution:
                eligible = [
                    value for value in config["pre_snapshot_steps"]
                    if step >= value and value not in captured_pre
                ]
                if not eligible:
                    return
                schedule_key = ("pre", min(eligible))
            else:
                offset = max(0, step - first_solution_step)
                eligible = [
                    value for value in config["post_snapshot_offsets"]
                    if offset >= value and value not in captured_post
                ]
                if not eligible:
                    return
                schedule_key = ("post", min(eligible))
        q_values = []
        feasible = []
        for item in evaluations:
            tail = tail_energy(item["point"], teacher_points, teacher_suffix, map_) if item["valid"] else math.inf
            valid = item["valid"] and math.isfinite(tail)
            feasible.append(valid)
            q_values.append(
                item.get("best_g", 0.0) + tail - 0.25 * item.get("rewire_gain", 0.0)
                if valid else math.inf
            )
        valid_indices = np.flatnonzero(feasible)
        if len(valid_indices) < 2:
            return
        best = int(valid_indices[np.argmin(np.asarray(q_values)[valid_indices])])
        pool = [index for index in range(len(evaluations)) if index != best]
        invalid = [index for index in pool if not feasible[index]]
        selected = [best]
        if invalid:
            selected.append(int(rng.choice(invalid)))
        remaining = [index for index in pool if index not in selected]
        rng.shuffle(remaining)
        selected.extend(remaining[:config["group_size"] - len(selected)])
        if len(selected) < config["group_size"]:
            return
        finite = [q_values[index] for index in selected if math.isfinite(q_values[index])]
        penalty = max(finite) + max(100.0, np.std(finite) if len(finite) > 1 else 100.0)
        state = np.stack([
            evaluations[index].get("state", np.zeros(12, dtype=np.float32))
            for index in selected
        ]).astype(np.float32)
        if config.get("two_stage_top_k", 0):
            # V6 deployment uses only cheap pre-selection state. Rewiring gain
            # remains available for the supervision target but is not an input.
            state[:, -1] = 0.0
        records.append({
            "local": np.stack([local_patches[index] for index in selected]).astype(np.float16),
            "global": np.stack([
                global_patches[index] for index in selected
            ]).astype(np.float16),
            "state": state,
            "q": np.asarray([
                q_values[index] if math.isfinite(q_values[index]) else penalty for index in selected
            ], dtype=np.float32),
            "feasible": np.asarray([feasible[index] for index in selected], dtype=np.uint8),
            "phase": np.asarray(phase, dtype=np.uint8),
            "snapshot_step": np.asarray(step, dtype=np.int32),
        })
        if schedule_key is not None:
            (captured_pre if schedule_key[0] == "pre" else captured_post).add(schedule_key[1])

    np.random.seed(seed)
    model_path = config.get("baseline_model") or None
    planner = CNNRRTStar3D(
        map_=map_, start=start, goal=goal, model_path=model_path,
        prefilter_model_path=model_path if config.get("two_stage_top_k", 0) else None,
        two_stage_top_k=config.get("two_stage_top_k", 0),
        ranking_mode="cnn" if model_path else "random",
        ranking_seed=seed, max_sample_step=config["rollout_steps"], max_dist=5.0,
        goal_sample_rate=0.05, gamma=50.0, use_faiss=True,
        stop_func=lambda step, _first, maximum: (
            step >= maximum or len(records) >= desired_snapshots
        ),
        frontier_mode=config.get("frontier_mode", "energy"), score_location="steered",
        candidate_observer=observer,
    )
    # Dataset generation always needs the coarse patch, irrespective of the random model.
    planner.model_config["use_global"] = True
    planner.plan()
    return records


def process_file(task):
    path, indices, base_seed, config = task
    scenarios = np.load(path, allow_pickle=True)["scenarios"].tolist()
    output = []
    for index in indices:
        scenario = scenarios[index]
        stable = zlib.crc32(f"{Path(path).name}:{index}".encode("utf-8"))
        seed = base_seed + (stable % 1_000_000)
        output.extend(collect_scenario(scenario, seed, config))
    return output


def scan_tasks(source, limits, seed, config):
    counts = {split: 0 for split in limits}
    tasks = []
    for path in sorted(source.glob("*.npz")):
        scenarios = np.load(path, allow_pickle=True)["scenarios"].tolist()
        indices = []
        for index, scenario in enumerate(scenarios):
            split = str(scenario.get("split", "train"))
            if split not in limits or counts[split] >= limits[split]:
                continue
            indices.append(index)
            counts[split] += 1
        if indices:
            tasks.append((str(path), indices, seed, config))
        if all(counts[key] >= limits[key] for key in limits):
            break
    return tasks, counts


def write_shard(output, split, index, groups):
    target = output / split / f"shard-{index:05d}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        local_features=np.stack([item["local"] for item in groups]),
        global_features=np.stack([item["global"] for item in groups]),
        state_features=np.stack([item["state"] for item in groups]),
        q_targets=np.stack([item["q"] for item in groups]),
        feasibility=np.stack([item["feasible"] for item in groups]),
        phase=np.stack([item["phase"] for item in groups]),
        snapshot_step=np.stack([item["snapshot_step"] for item in groups]),
    )


def main():
    args = parse_args()
    if min(args.workers, args.group_size, args.groups_per_shard, args.snapshots_per_scenario, args.rollout_steps) < 1:
        raise ValueError("Worker, group, shard, snapshot, and rollout values must be positive")
    if any(value < 0 for value in (*args.pre_snapshot_steps, *args.post_snapshot_offsets)):
        raise ValueError("Snapshot steps and offsets must be non-negative")
    source = (PROJECT_ROOT / args.input).resolve()
    output = (PROJECT_ROOT / args.output).resolve()
    config_path = output / "extract_config.json"
    if config_path.is_file() and not args.overwrite:
        print(f"Reusing completed dataset: {output}")
        return
    if args.overwrite and output.exists():
        import shutil
        shutil.rmtree(output)
    limits = {
        "train": args.max_train_scenarios,
        "val": args.max_val_scenarios,
        "test": args.max_test_scenarios,
    }
    config = {
        "group_size": args.group_size, "snapshots": args.snapshots_per_scenario,
        "rollout_steps": args.rollout_steps,
        "snapshot_mode": args.snapshot_mode,
        "pre_snapshot_steps": list(args.pre_snapshot_steps),
        "post_snapshot_offsets": list(args.post_snapshot_offsets),
        "baseline_model": str(Path(args.baseline_model).resolve()) if args.baseline_model else "",
        "two_stage_top_k": args.two_stage_top_k,
        "frontier_mode": args.frontier_mode,
    }
    tasks, scenario_counts = scan_tasks(source, limits, args.seed, config)
    buffers = {split: [] for split in limits}
    shard_indices = {split: 0 for split in limits}
    group_counts = {split: 0 for split in limits}
    phase_counts = {split: {"pre": 0, "post": 0} for split in limits}

    def consume(groups, split):
        phase_counts[split]["pre"] += sum(int(item["phase"]) == 0 for item in groups)
        phase_counts[split]["post"] += sum(int(item["phase"]) == 1 for item in groups)
        buffers[split].extend(groups)
        while len(buffers[split]) >= args.groups_per_shard:
            chunk = buffers[split][:args.groups_per_shard]
            del buffers[split][:args.groups_per_shard]
            write_shard(output, split, shard_indices[split], chunk)
            shard_indices[split] += 1
            group_counts[split] += len(chunk)

    # Files are selected in split order by the scenario generator; recover the
    # split from the first selected scenario before dispatching results.
    task_splits = {}
    for task in tasks:
        scenarios = np.load(task[0], allow_pickle=True)["scenarios"].tolist()
        task_splits[task[0]] = [str(scenarios[index].get("split", "train")) for index in task[1]]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_map = {executor.submit(process_file, task): task for task in tasks}
        for future in tqdm(concurrent.futures.as_completed(future_map), total=len(future_map), desc="online rollouts", dynamic_ncols=True):
            task = future_map[future]
            groups = future.result()
            # A scenario file normally belongs to one split. If not, process it
            # serially per scenario to preserve split integrity.
            splits = set(task_splits[task[0]])
            if len(splits) != 1:
                raise RuntimeError(f"Mixed split scenario file is unsupported: {task[0]}")
            consume(groups, splits.pop())
    for split, groups in buffers.items():
        if groups:
            write_shard(output, split, shard_indices[split], groups)
            shard_indices[split] += 1
            group_counts[split] += len(groups)
    metadata = {
        "dataset_schema": (
            "online_energy_candidate_groups_v3"
            if args.snapshot_mode == "phase" else
            "online_energy_candidate_groups_v2" if args.two_stage_top_k else
            "online_energy_candidate_groups_v1"
        ),
        "source": str(source), "seed": args.seed,
        "group_size": args.group_size, "patch_size": 9,
        "global_patch_size": 9, "global_stride": 4,
        "state_features": 12,
        "target": "best_parent_g + teacher_energy_to_go - 0.25*rewire_gain",
        "candidate_semantics": "actual steered extension from the live RRT* tree",
        "frontier_mode": args.frontier_mode,
        "two_stage_top_k": args.two_stage_top_k,
        "baseline_model": config["baseline_model"],
        "runtime_state_semantics": (
            "cheap nearest-parent state; rewiring_gain input fixed to zero"
            if args.two_stage_top_k else "full neighborhood state"
        ),
        "snapshot_mode": args.snapshot_mode,
        "pre_snapshot_steps": list(args.pre_snapshot_steps),
        "post_snapshot_offsets": list(args.post_snapshot_offsets),
        "scenario_counts": scenario_counts,
        "group_counts": group_counts, "phase_counts": phase_counts,
        "shard_counts": shard_indices,
    }
    output.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved online energy dataset to {output}")
    print(f"scenarios={scenario_counts}, groups={group_counts}, shards={shard_indices}")


if __name__ == "__main__":
    # Spawned workers need deterministic thread counts and must not oversubscribe.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()

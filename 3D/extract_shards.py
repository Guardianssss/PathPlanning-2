#!/usr/bin/env python3
"""Extract 12-channel patches with stratified hard negatives."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    CHANNEL_NAMES, FEATURE_VERSION, PatchFeatureExtractor3D,
)
from planning_common_3d import GRID_BOUNDS, GRID_RESOLUTION


def reconstruct_map(scenario):
    map_ = Grid(bounds=GRID_BOUNDS, resolution=GRID_RESOLUTION)
    blocked = np.asarray(scenario["obstacle_map"], dtype=bool)
    map_.type_map.data[...] = np.where(blocked, TYPES.OBSTACLE, TYPES.FREE)
    map_.update_esdf()
    map_.set_dense_wind_3d(np.asarray(scenario["wind_map"], dtype=float))
    return map_


def _unique_path_points(path, map_):
    result = []
    seen = set()
    for point in path:
        voxel = tuple(int(round(value)) for value in point[:3])
        if voxel not in seen and map_.is_expandable(voxel):
            seen.add(voxel); result.append(voxel)
    return result, seen


def _candidate_pool(map_):
    free = (
        (map_.type_map.data != TYPES.OBSTACLE)
        & (map_.type_map.data != TYPES.INFLATION)
    )
    return [tuple(int(value) for value in point) for point in np.argwhere(free)[::2]]


def select_hard_negatives(path_points, positives, candidates, features, goal, count, rng):
    selected = []
    selected_set = set()
    candidate_set = set(candidates)

    def add(points, quota):
        points = list(points); rng.shuffle(points)
        for point in points:
            if point not in candidate_set or point in positives or point in selected_set:
                continue
            selected.append(point); selected_set.add(point)
            if len(selected) >= quota:
                break

    # 35%: near-path alternatives, including parallel corridors and local detours.
    near = []
    offsets = [
        (dx, dy, dz) for dx in range(-4, 5) for dy in range(-4, 5)
        for dz in range(-3, 4) if 2 <= abs(dx) + abs(dy) + abs(dz) <= 6
    ]
    for point in path_points:
        for offset in offsets[::3]:
            candidate = tuple(point[d] + offset[d] for d in range(3))
            if all(0 <= candidate[d] < features.shape[d + 1] for d in range(3)):
                near.append(candidate)
    add(near, round(count * 0.35))

    # 30%: goal-distance matched negatives remove the easy proximity shortcut.
    diagonal = max(1.0, np.linalg.norm(np.asarray(features.shape[1:]) - 1))
    positive_distances = np.asarray([np.linalg.norm(np.asarray(p) - goal) / diagonal for p in path_points])
    bins = np.clip((positive_distances * 20).astype(int), 0, 19)
    target_bins = set(int(value) for value in bins)
    matched = [
        point for point in candidates
        if int(min(19, np.linalg.norm(np.asarray(point) - goal) / diagonal * 20)) in target_bins
    ]
    add(matched, round(count * 0.65))

    # 20%: high local headwind / climb burden among matched candidates.
    hard_energy = sorted(
        matched,
        key=lambda point: (
            features[5, point[0], point[1], point[2]]
            - max(0.0, features[8, point[0], point[1], point[2]])
        ),
    )
    add(hard_energy[:max(count, 1) * 3], round(count * 0.85))

    # 15%: obstacle-near and then unrestricted random negatives.
    obstacle_near = [
        point for point in candidates
        if features[1, point[0], point[1], point[2]] <= 0.30
    ]
    add(obstacle_near, count)
    if len(selected) < count:
        add(candidates, count)
    return selected[:count]


def extract_scenario(scenario, extractor, map_, candidates, rng, negatives_per_positive=3.0):
    if "teacher_raw_path" not in scenario:
        raise KeyError("Scenario lacks teacher_raw_path; legacy datasets must be regenerated.")
    start, goal = tuple(scenario["start"]), tuple(scenario["goal"])
    path_points, positive_set = _unique_path_points(scenario["teacher_raw_path"], map_)
    if not path_points:
        return None
    features = extractor.build_full_features(map_, start, goal)
    negative_count = int(round(len(path_points) * negatives_per_positive))
    negatives = select_hard_negatives(
        path_points, positive_set, candidates, features, np.asarray(goal), negative_count, rng
    )
    points = path_points + negatives
    patches = np.stack([extractor.extract_patch(*point) for point in points]).astype(np.float32)
    labels = np.concatenate((
        np.ones(len(path_points), dtype=np.float32),
        np.zeros(len(negatives), dtype=np.float32),
    ))
    order = rng.permutation(len(labels))
    return patches[order], labels[order]


def main():
    parser = argparse.ArgumentParser(description="Extract 12-channel 3D CNN patches.")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--shard-size", type=int, default=3000)
    parser.add_argument("--patch-size", type=int, choices=(9, 12, 15), default=12)
    parser.add_argument("--wind-reference-speed", type=float, default=15.0)
    parser.add_argument("--negatives-per-positive", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.negatives_per_positive <= 0:
        parser.error("--negatives-per-positive must be positive")
    output = Path(args.output or f"datasets/shards_3d_12ch_p{args.patch_size}_seed{args.seed}")
    for split in ("train", "val", "test"):
        (output / split).mkdir(parents=True, exist_ok=True)
    extractor = PatchFeatureExtractor3D(
        patch_size=args.patch_size,
        wind_reference_speed=args.wind_reference_speed,
    )
    rng = np.random.RandomState(args.seed)
    buffers = {split: [[], []] for split in ("train", "val", "test")}
    shard_indices = {split: 0 for split in buffers}

    def flush(split, force=False):
        features, labels = buffers[split]
        total = sum(len(array) for array in labels)
        if not features or (not force and total < args.shard_size):
            return
        x, y = np.concatenate(features), np.concatenate(labels)
        while len(y) >= args.shard_size or (force and len(y)):
            take = min(args.shard_size, len(y))
            path = output / split / f"shard-{shard_indices[split]:04d}.npz"
            np.savez_compressed(path, features=x[:take], labels=y[:take])
            shard_indices[split] += 1; x, y = x[take:], y[take:]
        buffers[split] = ([x] if len(y) else [], [y] if len(y) else [])

    scenario_count = sample_count = 0
    started = time.time()
    for scenario_file in sorted(Path(args.input).glob("*.npz")):
        scenarios = np.load(scenario_file, allow_pickle=True)["scenarios"].tolist()
        if not scenarios:
            continue
        map_ = reconstruct_map(scenarios[0])
        candidates = _candidate_pool(map_)
        for scenario in scenarios:
            split = str(scenario.get("split", ""))
            if split not in buffers:
                raise ValueError(f"Invalid or missing scenario split: {split!r}")
            extracted = extract_scenario(
                scenario, extractor, map_, candidates, rng, args.negatives_per_positive
            )
            if extracted is None:
                continue
            x, y = extracted
            buffers[split][0].append(x); buffers[split][1].append(y)
            scenario_count += 1; sample_count += len(y); flush(split)
    for split in buffers:
        flush(split, force=True)
    config = {
        **extractor.feature_config,
        "negatives_per_positive": args.negatives_per_positive,
        "negative_strategy": "near_path+goal_matched+energy_hard+obstacle_near",
        "input": str(Path(args.input).resolve()), "seed": args.seed,
        "scenario_count": scenario_count, "sample_count": sample_count,
        "train_shards": shard_indices["train"], "val_shards": shard_indices["val"],
        "test_shards": shard_indices["test"],
        "elapsed_seconds": time.time() - started,
    }
    (output / "extract_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved {sample_count} samples from {scenario_count} scenarios to {output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate the maintained grouped P9 dataset for matched prefilter ablations.

Each group represents one local decision around a teacher-path anchor: one
teacher point, several hard collision-free alternatives, and (when available)
one locally blocked alternative.  This is an explicit static approximation to
an online candidate set; the approximation is recorded in extract_config.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "3D"))

from extract_shards import (  # noqa: E402
    _candidate_pool, _subsample_path_points, _unique_path_points,
    reconstruct_map, select_hard_negatives,
)
from python_motion_planning.common.wind.uav_energy_3d import (  # noqa: E402
    DEFAULT_UAV_ENERGY_MODEL_3D,
)
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (  # noqa: E402
    PatchFeatureExtractor3D,
)

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


ARRAY_NAMES = (
    "features", "labels", "quality_codes", "group_ids", "scenario_ids",
    "ranking_targets", "feasibility_targets", "energy_targets",
    "energy_masks", "progress_targets",
)


def path_suffix_energy(raw_path, map_):
    points = np.asarray(raw_path, dtype=float)
    suffix = np.zeros(len(points), dtype=np.float32)
    for index in range(len(points) - 2, -1, -1):
        suffix[index] = suffix[index + 1] + DEFAULT_UAV_ENERGY_MODEL_3D.edge_energy(
            points[index, :3], points[index + 1, :3], map_
        )
    return points[:, :3], suffix, max(float(suffix[0]), 1e-6)


def feasible_energy_target(point, raw_points, suffix, total_energy, map_, max_anchors=16):
    """Energy of a collision-free connection followed by the teacher suffix.

    This is a physically evaluated feasible-route upper bound, not an invented
    energy label.  Targets are scaled by twice the scenario teacher energy and
    clipped to [0, 1] for the sigmoid regression head.
    """
    point_array = np.asarray(point, dtype=float)
    order = np.argsort(np.sum((raw_points - point_array) ** 2, axis=1))[:max_anchors]
    best = None
    point_voxel = tuple(int(round(value)) for value in point_array)
    for index in order:
        anchor = raw_points[int(index)]
        anchor_voxel = tuple(int(round(value)) for value in anchor)
        if map_.in_collision(point_voxel, anchor_voxel):
            continue
        value = (
            DEFAULT_UAV_ENERGY_MODEL_3D.edge_energy(point_array, anchor, map_)
            + float(suffix[int(index)])
        )
        best = value if best is None else min(best, value)
    if best is None:
        return 0.0, 0.0
    return float(np.clip(best / (2.0 * total_energy), 0.0, 1.0)), 1.0


def nearest_blocked(anchor, map_, rng, radius=4):
    candidates = []
    shape = map_.shape
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                if dx == dy == dz == 0:
                    continue
                point = (anchor[0] + dx, anchor[1] + dy, anchor[2] + dz)
                if not all(0 <= point[axis] < shape[axis] for axis in range(3)):
                    continue
                if not map_.is_expandable(point):
                    candidates.append(point)
    if not candidates:
        return None
    distances = np.asarray([
        sum((point[axis] - anchor[axis]) ** 2 for axis in range(3))
        for point in candidates
    ])
    best = np.flatnonzero(distances == distances.min())
    return candidates[int(rng.choice(best))]


def build_groups(
    scenario, extractor, map_, free_candidates, rng, group_size,
    max_positives_per_scenario, group_offset, scenario_id,
):
    raw_path = np.asarray(scenario["teacher_raw_path"], dtype=float)
    path_points, _ = _unique_path_points(raw_path, map_)
    if not path_points:
        return None
    start, goal = tuple(scenario["start"]), tuple(scenario["goal"])
    full_features = extractor.build_full_features(map_, start, goal)
    path_points = _subsample_path_points(
        path_points, full_features,
        None if max_positives_per_scenario == 0 else max_positives_per_scenario,
    )
    free_needed = len(path_points) * (group_size - 1)
    hard_free = select_hard_negatives(
        path_points, set(path_points), free_candidates, full_features,
        np.asarray(goal), free_needed, rng,
    )
    if len(hard_free) < free_needed:
        raise RuntimeError("Insufficient collision-free alternatives for grouped extraction")

    remaining = list(hard_free)
    raw_points, suffix, total_energy = path_suffix_energy(raw_path, map_)
    energy_cache = {}
    diagonal = max(1.0, float(np.linalg.norm(np.asarray(map_.shape) - 1)))
    quality_names = ("neutral", "weak", "strong")
    quality = str(scenario.get("quality_class", "neutral"))
    if quality not in quality_names:
        raise ValueError(f"Invalid scenario quality class: {quality!r}")

    arrays = {name: [] for name in ARRAY_NAMES}
    for local_group, anchor in enumerate(path_points):
        blocked = nearest_blocked(anchor, map_, rng)
        free_count = group_size - 2 if blocked is not None else group_size - 1
        remaining.sort(key=lambda point: sum(
            (point[axis] - anchor[axis]) ** 2 for axis in range(3)
        ))
        alternatives, remaining = remaining[:free_count], remaining[free_count:]
        points = [anchor, *alternatives]
        feasibility = [1.0] * len(points)
        if blocked is not None:
            points.append(blocked)
            feasibility.append(0.0)
        if len(points) != group_size:
            raise RuntimeError("Grouped extraction produced an incomplete candidate set")

        progress = np.asarray([
            1.0 - min(1.0, np.linalg.norm(np.asarray(point) - np.asarray(goal[:3])) / diagonal)
            for point in points
        ], dtype=np.float32)
        energy_values = []
        energy_masks = []
        for point, is_feasible in zip(points, feasibility, strict=True):
            if not is_feasible:
                energy_values.append(0.0)
                energy_masks.append(0.0)
                continue
            if point not in energy_cache:
                energy_cache[point] = feasible_energy_target(
                    point, raw_points, suffix, total_energy, map_
                )
            value, mask = energy_cache[point]
            energy_values.append(value)
            energy_masks.append(mask)
        energy = np.asarray(energy_values, dtype=np.float32)
        energy_mask = np.asarray(energy_masks, dtype=np.float32)
        labels = np.zeros(group_size, dtype=np.float32)
        labels[0] = 1.0
        ranking = 0.10 * progress
        ranking[0] = 1.0 + 0.25 * (1.0 - energy[0])
        group_id = group_offset + local_group

        arrays["features"].append(np.stack([
            extractor.extract_patch(*point) for point in points
        ]).astype(np.float32))
        arrays["labels"].append(labels)
        arrays["quality_codes"].append(np.full(
            group_size, quality_names.index(quality), dtype=np.int8
        ))
        arrays["group_ids"].append(np.full(group_size, group_id, dtype=np.int64))
        arrays["scenario_ids"].append(np.full(group_size, scenario_id, dtype=np.int64))
        arrays["ranking_targets"].append(ranking.astype(np.float32))
        arrays["feasibility_targets"].append(np.asarray(feasibility, dtype=np.float32))
        arrays["energy_targets"].append(energy)
        arrays["energy_masks"].append(energy_mask)
        arrays["progress_targets"].append(progress)
    return {name: np.concatenate(chunks) for name, chunks in arrays.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--patch-size", type=int, choices=(9,), default=9)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--groups-per-shard", type=int, default=384)
    parser.add_argument("--wind-reference-speed", type=float, default=15.0)
    parser.add_argument("--max-positives-per-scenario", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.group_size < 3:
        parser.error("--group-size must be at least 3")
    if args.groups_per_shard < 1:
        parser.error("--groups-per-shard must be positive")
    if args.max_positives_per_scenario == 1 or args.max_positives_per_scenario < 0:
        parser.error("--max-positives-per-scenario must be 0 or at least 2")

    output = Path(args.output)
    for split in ("train", "val", "test"):
        (output / split).mkdir(parents=True, exist_ok=True)
    extractor = PatchFeatureExtractor3D(
        patch_size=args.patch_size,
        wind_reference_speed=args.wind_reference_speed,
    )
    rng = np.random.RandomState(args.seed)
    buffers = {split: {name: [] for name in ARRAY_NAMES} for split in ("train", "val", "test")}
    shard_indices = {split: 0 for split in buffers}
    group_counts = {split: 0 for split in buffers}
    sample_counts = {split: 0 for split in buffers}
    scenario_counts = {split: 0 for split in buffers}
    group_offset = 0
    scenario_id = 0

    def flush(split, force=False):
        nonlocal buffers
        count = sum(len(chunk) for chunk in buffers[split]["group_ids"]) // args.group_size
        if count == 0 or (not force and count < args.groups_per_shard):
            return
        merged = {name: np.concatenate(chunks) for name, chunks in buffers[split].items()}
        take_samples = args.groups_per_shard * args.group_size
        while len(merged["labels"]) >= take_samples or (force and len(merged["labels"])):
            take = min(take_samples, len(merged["labels"]))
            if take % args.group_size:
                raise RuntimeError("Shard boundary would split a candidate group")
            path = output / split / f"shard-{shard_indices[split]:04d}.npz"
            np.savez_compressed(path, **{name: values[:take] for name, values in merged.items()})
            shard_indices[split] += 1
            merged = {name: values[take:] for name, values in merged.items()}
        buffers[split] = {
            name: ([values] if len(values) else []) for name, values in merged.items()
        }

    started = time.time()
    scenario_files = sorted(Path(args.input).glob("*.npz"))
    for scenario_file in tqdm(scenario_files, desc="grouped shard extraction", dynamic_ncols=True):
        scenarios = np.load(scenario_file, allow_pickle=True)["scenarios"].tolist()
        if not scenarios:
            continue
        map_ = reconstruct_map(scenarios[0])
        free_candidates = _candidate_pool(map_)
        for scenario in scenarios:
            split = str(scenario.get("split", ""))
            if split not in buffers:
                raise ValueError(f"Invalid scenario split: {split!r}")
            grouped = build_groups(
                scenario, extractor, map_, free_candidates, rng, args.group_size,
                args.max_positives_per_scenario, group_offset, scenario_id,
            )
            scenario_id += 1
            if grouped is None:
                continue
            groups = len(grouped["labels"]) // args.group_size
            for name in ARRAY_NAMES:
                buffers[split][name].append(grouped[name])
            group_offset += groups
            group_counts[split] += groups
            sample_counts[split] += len(grouped["labels"])
            scenario_counts[split] += 1
            flush(split)
    for split in buffers:
        flush(split, force=True)

    config = {
        **extractor.feature_config,
        "dataset_schema": "patchcnn3d_grouped_multitask_v1",
        "group_semantics": "teacher_anchor_local_candidate_set",
        "group_size": args.group_size,
        "ranking_target": "teacher_preference_plus_normalized_suffix_energy",
        "energy_target": "collision_free_connection_plus_teacher_suffix_energy",
        "energy_normalization": "clip(route_energy/(2*scenario_teacher_energy),0,1)",
        "energy_mask_semantics": "candidate_has_collision_free_connection_to_teacher_route",
        "progress_target": "one_minus_normalized_euclidean_goal_distance",
        "feasibility_target": "center_voxel_expandability",
        "hard_negative_strategy": "near_path+goal_matched+energy_hard+obstacle_near+blocked_local",
        "input": str(Path(args.input).resolve()),
        "seed": args.seed,
        "scenario_counts": scenario_counts,
        "group_counts": group_counts,
        "sample_counts": sample_counts,
        "shard_counts": shard_indices,
        "elapsed_seconds": time.time() - started,
    }
    (output / "extract_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved grouped multitask shards to {output}")
    print(f"groups={group_counts}, samples={sample_counts}, shards={shard_indices}")


if __name__ == "__main__":
    main()

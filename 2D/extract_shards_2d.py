"""Extract versioned 8-channel patches with stratified hard negatives."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from planning_common_2d import build_grid_from_slice, save_json, scalar_value

from python_motion_planning.path_planner.sample_search.nn_sampling_patch_2d import (
    CHANNEL_NAMES,
    FEATURE_VERSION,
    PatchFeatureExtractor2D,
)


NEGATIVE_CATEGORIES = ("near_path", "matched_goal_distance", "high_energy", "obstacle_or_random")


def _load_scenario(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {name: np.asarray(data[name]).copy() for name in data.files}


def _candidate_groups(data: dict, map_, positives: np.ndarray) -> dict[str, np.ndarray]:
    free = np.argwhere(
        (map_.type_map.data == 0)
        & np.asarray(data["valid_mask"], dtype=bool)
    )
    path_set = {tuple(map(int, point)) for point in positives}
    free = np.asarray([point for point in free if tuple(map(int, point)) not in path_set], dtype=int)
    if not len(free):
        return {name: free for name in NEGATIVE_CATEGORIES}
    distances_to_path = np.min(
        np.linalg.norm(free[:, None, :] - positives[None, :, :], axis=2), axis=1
    )
    near = free[(distances_to_path >= 1.5) & (distances_to_path <= 8.0)]
    goal = np.asarray(data["goal"], dtype=float)
    positive_goal_distances = np.linalg.norm(positives - goal, axis=1)
    cell_goal_distances = np.linalg.norm(free - goal, axis=1)
    matched = free[np.min(np.abs(cell_goal_distances[:, None] - positive_goal_distances), axis=1) <= 2.0]
    wx = np.asarray(data["wind_x"], dtype=float)[tuple(free.T)]
    wy = np.asarray(data["wind_y"], dtype=float)[tuple(free.T)]
    to_goal = goal - free
    norms = np.linalg.norm(to_goal, axis=1)
    unit = np.divide(to_goal, norms[:, None], out=np.zeros_like(to_goal), where=norms[:, None] > 1e-6)
    along = wx * unit[:, 0] + wy * unit[:, 1]
    burden = np.hypot(wx, wy) - along
    threshold = np.quantile(burden, 0.75) if len(burden) else np.inf
    high_energy = free[burden >= threshold]
    obstacle_near = free[map_.esdf[tuple(free.T)] <= 3.0]
    return {
        "near_path": near,
        "matched_goal_distance": matched,
        "high_energy": high_energy,
        "obstacle_or_random": obstacle_near if len(obstacle_near) else free,
        "all": free,
    }


def _sample_group(group: np.ndarray, fallback: np.ndarray, count: int, rng) -> list[tuple[int, int]]:
    source = group if len(group) else fallback
    if not len(source) or count <= 0:
        return []
    indices = rng.choice(len(source), size=count, replace=len(source) < count)
    return [tuple(map(int, source[index])) for index in indices]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--patch-size", type=int, default=9)
    parser.add_argument("--negative-ratio", type=int, default=3)
    parser.add_argument("--wind-reference-speed", type=float, default=15.0)
    parser.add_argument("--max-positives-per-scenario", type=int, default=128)
    parser.add_argument("--shard-size", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.negative_ratio < 1:
        raise ValueError("negative-ratio must be positive.")
    root, output = Path(args.input), Path(args.output)
    rng = np.random.default_rng(args.seed)
    buffers = {split: {"x": [], "y": [], "scenario": [], "category": []} for split in ("train", "val", "test")}
    shard_indices = {split: 0 for split in buffers}

    def flush(split: str, force=False):
        buffer = buffers[split]
        while len(buffer["y"]) >= args.shard_size or (force and buffer["y"]):
            take = min(args.shard_size, len(buffer["y"]))
            directory = output / split
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / f"shard-{shard_indices[split]:04d}.npz"
            np.savez_compressed(
                destination,
                features=np.stack(buffer["x"][:take]).astype(np.float32),
                labels=np.asarray(buffer["y"][:take], dtype=np.float32),
                scenario_ids=np.asarray(buffer["scenario"][:take]),
                category_codes=np.asarray(buffer["category"][:take], dtype=np.int8),
            )
            for key in buffer:
                del buffer[key][:take]
            shard_indices[split] += 1

    files = []
    for split in buffers:
        files.extend((split, path) for path in sorted((root / split).glob("*.npz")))
    if not files:
        raise FileNotFoundError(f"No split scenario files found below {root}.")
    category_code = {name: index + 1 for index, name in enumerate(NEGATIVE_CATEGORIES)}
    for file_index, (split, path) in enumerate(files, 1):
        data = _load_scenario(path)
        map_ = build_grid_from_slice(data)
        extractor = PatchFeatureExtractor2D(args.patch_size, args.wind_reference_speed)
        extractor.build_full_features(map_, data["start"], data["goal"])
        positives = np.unique(np.asarray(data["energy_path"], dtype=int), axis=0)
        if len(positives) > args.max_positives_per_scenario:
            positives = positives[
                np.sort(rng.choice(len(positives), args.max_positives_per_scenario, replace=False))
            ]
        groups = _candidate_groups(data, map_, positives)
        negative_count = len(positives) * args.negative_ratio
        proportions = np.asarray((0.35, 0.30, 0.20, 0.15))
        counts = np.floor(proportions * negative_count).astype(int)
        for index in range(negative_count - int(counts.sum())):
            counts[index % 4] += 1
        samples = [(tuple(map(int, point)), 1.0, 0) for point in positives]
        for name, count in zip(NEGATIVE_CATEGORIES, counts, strict=True):
            samples.extend(
                (point, 0.0, category_code[name])
                for point in _sample_group(groups[name], groups["all"], int(count), rng)
            )
        scenario_id = str(scalar_value(data.get("scenario_id", path.stem)))
        rng.shuffle(samples)
        for point, label, code in samples:
            buffers[split]["x"].append(extractor.extract_patch(*point))
            buffers[split]["y"].append(label)
            buffers[split]["scenario"].append(scenario_id)
            buffers[split]["category"].append(code)
        flush(split)
        print(f"[{file_index}/{len(files)}] {path.name}: {len(samples)} patches")
    for split in buffers:
        flush(split, force=True)
    save_json(output / "feature_config.json", {
        "feature_version": FEATURE_VERSION,
        "channel_names": list(CHANNEL_NAMES),
        "in_channels": len(CHANNEL_NAMES),
        "patch_size": args.patch_size,
        "wind_reference_speed": args.wind_reference_speed,
        "negative_ratio": args.negative_ratio,
        "negative_categories": list(NEGATIVE_CATEGORIES),
        "seed": args.seed,
        "shard_counts": shard_indices,
    })


if __name__ == "__main__":
    main()

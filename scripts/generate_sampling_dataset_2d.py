"""
Generate an offline sharded NPZ dataset for 2D neural-guided RRT* sampling.

The dataset is built from mixed sources:
1. Existing local maps (`map2D1` ~ `map2D5`)
2. Randomized free-space start / goal pairs
3. Randomized 2D wind fields derived from a common template

Each successful teacher-planner run yields:
- feature tensor: (C, H, W)
- soft target heatmap: (1, H, W) after load
- traversability mask: (1, H, W) after load

Output layout:
    datasets/rrt2d_sampling_v1/
        train/shard-0000.npz
        val/shard-0000.npz
        metadata.json
        generation_summary.json
        README.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.sample_search.nn_sampling_2d import NeuralSamplingHeatmap2D
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D


MAP_FILES = {
    "map2D1": PROJECT_ROOT / "map2D-1.py",
    "map2D2": PROJECT_ROOT / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "map2D-5.py",
}


@dataclass
class DatasetSample:
    features: np.ndarray
    target: np.ndarray
    mask: np.ndarray
    start: Tuple[int, int]
    goal: Tuple[int, int]
    map_name: str
    teacher_cost: float
    teacher_length: float
    teacher_steps: int
    sample_id: str
    wind_params: str


class ShardWriter:
    def __init__(self, split_dir: Path, shard_size: int) -> None:
        self.split_dir = split_dir
        self.split_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.samples: List[DatasetSample] = []
        self.shard_index = 0
        self.total_written = 0

    def add(self, sample: DatasetSample) -> None:
        self.samples.append(sample)
        if len(self.samples) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.samples:
            return

        shard_path = self.split_dir / f"shard-{self.shard_index:04d}.npz"
        features = np.stack([sample.features for sample in self.samples], axis=0).astype(np.float32)
        targets = np.stack([sample.target for sample in self.samples], axis=0).astype(np.float32)
        masks = np.stack([sample.mask for sample in self.samples], axis=0).astype(np.uint8)
        starts = np.asarray([sample.start for sample in self.samples], dtype=np.int32)
        goals = np.asarray([sample.goal for sample in self.samples], dtype=np.int32)
        map_names = np.asarray([sample.map_name for sample in self.samples], dtype="<U32")
        teacher_costs = np.asarray([sample.teacher_cost for sample in self.samples], dtype=np.float32)
        teacher_lengths = np.asarray([sample.teacher_length for sample in self.samples], dtype=np.float32)
        teacher_steps = np.asarray([sample.teacher_steps for sample in self.samples], dtype=np.int32)
        sample_ids = np.asarray([sample.sample_id for sample in self.samples], dtype="<U64")
        wind_params = np.asarray([sample.wind_params for sample in self.samples], dtype="<U1024")

        np.savez_compressed(
            shard_path,
            features=features,
            targets=targets,
            masks=masks,
            starts=starts,
            goals=goals,
            map_names=map_names,
            teacher_costs=teacher_costs,
            teacher_lengths=teacher_lengths,
            teacher_steps=teacher_steps,
            sample_ids=sample_ids,
            wind_params=wind_params,
        )

        self.total_written += len(self.samples)
        self.shard_index += 1
        self.samples = []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate offline 2D sampling dataset shards.")
    parser.add_argument(
        "--maps",
        nargs="+",
        default=["map2D1", "map2D2", "map2D3", "map2D4", "map2D5"],
        choices=sorted(MAP_FILES.keys()),
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(PROJECT_ROOT / "datasets" / "rrt2d_sampling_v1"),
    )
    parser.add_argument("--samples-per-map", type=int, default=256)
    parser.add_argument("--max-attempts-factor", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--target-sigma", type=float, default=3.0)
    parser.add_argument("--min-start-goal-distance", type=float, default=25.0)
    parser.add_argument("--boundary-margin", type=int, default=3)
    parser.add_argument("--teacher-max-sample-step", type=int, default=2500)
    parser.add_argument("--teacher-max-dist", type=float, default=5.0)
    parser.add_argument("--teacher-goal-sample-rate", type=float, default=0.05)
    parser.add_argument("--teacher-rewire-radius", type=float, default=10.0)
    parser.add_argument("--teacher-wind-aware-sample-rate", type=float, default=0.35)
    parser.add_argument("--teacher-wind-base-step", type=float, default=2.0)
    parser.add_argument("--teacher-wind-gradient-threshold", type=float, default=0.40)
    parser.add_argument("--teacher-wind-max-refine-depth", type=int, default=4)
    parser.add_argument("--start-goal-sigma", type=float, default=5.0)
    parser.add_argument("--corridor-sigma", type=float, default=10.0)
    return parser.parse_args()


def choose_split(
    train_count: int,
    val_count: int,
    produced_count: int,
    target_total: int,
    train_ratio: float,
    rng: random.Random,
) -> str:
    remaining = max(0, target_total - produced_count)
    if target_total >= 2:
        if train_count == 0:
            return "train"
        if remaining == 1 and val_count == 0:
            return "val"

    current_total = max(1, train_count + val_count)
    current_train_ratio = train_count / current_total
    if current_train_ratio < train_ratio - 0.05:
        return "train"
    if current_train_ratio > train_ratio + 0.05:
        return "val"
    return "train" if rng.random() < train_ratio else "val"


def load_map_module(map_name: str):
    map_path = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location(f"dataset_map_{map_name}", map_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load map module from {map_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build_map"):
        raise AttributeError(f"{map_path} must define build_map()")
    return mod


def base_wind_layer_templates(map_: Grid) -> List[Dict[str, object]]:
    bounds = map_.bounds
    x0, x1 = float(bounds[0, 0]), float(bounds[0, 1])
    y0, y1 = float(bounds[1, 0]), float(bounds[1, 1])
    cx = x0 + 0.52 * (x1 - x0)
    cy = y0 + 0.48 * (y1 - y0)
    w = x1 - x0
    h = y1 - y0
    return [
        {
            "label": "Prevailing urban flow",
            "center": (x0 + 0.51 * w, y0 + 0.50 * h),
            "size": (0.62 * w, 0.64 * h),
            "vector": (0.55, 0.15),
        },
        {
            "label": "Central disturbed zone",
            "center": (cx, cy),
            "size": (0.32 * w, 0.30 * h),
            "vector": (-1.85, 0.70),
        },
        {
            "label": "Main corridor assist",
            "center": (x0 + 0.51 * w, cy),
            "size": (0.82 * w, 0.16 * h),
            "vector": (0.85, 0.0),
        },
    ]


def configure_random_wind_field(map_: Grid, rng: random.Random) -> Dict[str, object]:
    base_speed = rng.uniform(0.6, 1.8)
    base_angle = rng.uniform(-math.pi, math.pi)
    base_vector = np.asarray(
        (base_speed * math.cos(base_angle), base_speed * math.sin(base_angle)),
        dtype=float,
    )

    bounds = map_.bounds
    width = float(bounds[0, 1] - bounds[0, 0])
    height = float(bounds[1, 1] - bounds[1, 0])

    layers = []
    layer_records = []
    for template in base_wind_layer_templates(map_):
        size_scale_x = rng.uniform(0.85, 1.25)
        size_scale_y = rng.uniform(0.85, 1.25)
        jitter_x = rng.uniform(-0.08 * width, 0.08 * width)
        jitter_y = rng.uniform(-0.08 * height, 0.08 * height)
        vec_scale = rng.uniform(0.8, 1.35)
        vec_rot = rng.uniform(-0.35, 0.35)

        center_x = float(template["center"][0]) + jitter_x
        center_y = float(template["center"][1]) + jitter_y
        size_x = max(4.0, float(template["size"][0]) * size_scale_x)
        size_y = max(4.0, float(template["size"][1]) * size_scale_y)

        vec = np.asarray(template["vector"], dtype=float)
        rot = np.asarray(
            (
                vec[0] * math.cos(vec_rot) - vec[1] * math.sin(vec_rot),
                vec[0] * math.sin(vec_rot) + vec[1] * math.cos(vec_rot),
            ),
            dtype=float,
        ) * vec_scale

        layer = {
            "bounds": (
                (center_x - size_x * 0.5, center_x + size_x * 0.5),
                (center_y - size_y * 0.5, center_y + size_y * 0.5),
            ),
            "vector": (float(rot[0]), float(rot[1])),
            "label": str(template["label"]),
        }
        layers.append(layer)
        layer_records.append(
            {
                "label": str(template["label"]),
                "center": [center_x, center_y],
                "size": [size_x, size_y],
                "vector": [float(rot[0]), float(rot[1])],
            }
        )

    map_.wind2d_enabled = True
    map_.wind2d_base = base_vector.astype(float)
    map_.wind2d_layers = layers
    map_.wind2d_metadata = {"default_stride": 10, "speed_unit": "m/s"}

    return {
        "base_vector": [float(base_vector[0]), float(base_vector[1])],
        "base_speed": float(base_speed),
        "base_angle": float(base_angle),
        "layers": layer_records,
    }


def random_free_point(map_: Grid, rng: random.Random, boundary_margin: int) -> Tuple[int, int]:
    min_x = max(1, boundary_margin)
    max_x = min(map_.shape[0] - 2, map_.shape[0] - 1 - boundary_margin)
    min_y = max(1, boundary_margin)
    max_y = min(map_.shape[1] - 2, map_.shape[1] - 1 - boundary_margin)
    while True:
        x = rng.randint(min_x, max_x)
        y = rng.randint(min_y, max_y)
        if map_.is_expandable((x, y)):
            return (x, y)


def prepare_feature_extractor(start_goal_sigma: float, corridor_sigma: float) -> NeuralSamplingHeatmap2D:
    predictor = object.__new__(NeuralSamplingHeatmap2D)
    predictor.model_path = ""
    predictor.device = "cpu"
    predictor.start_goal_sigma = start_goal_sigma
    predictor.corridor_sigma = corridor_sigma
    return predictor


def path_to_target_heatmap(
    map_: Grid,
    path: Sequence[Tuple[float, ...]],
    traversable_mask: np.ndarray,
    sigma: float,
) -> np.ndarray:
    target = np.zeros((map_.shape[0], map_.shape[1]), dtype=np.float32)
    if not path:
        return target
    for point in path:
        px, py = map_.point_float_to_int(point)
        if 0 <= px < map_.shape[0] and 0 <= py < map_.shape[1]:
            target[px, py] = 1.0
    target = gaussian_filter(target, sigma=sigma).astype(np.float32)
    total = float(np.sum(target[traversable_mask]))
    if total > 1e-12:
        target[traversable_mask] /= total
    target[~traversable_mask] = 0.0
    return target


def make_teacher_planner(
    map_: Grid,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    args: argparse.Namespace,
) -> WindAwareRRTStar2D:
    return WindAwareRRTStar2D(
        map_=map_,
        start=start,
        goal=goal,
        max_sample_step=args.teacher_max_sample_step,
        max_dist=args.teacher_max_dist,
        goal_sample_rate=args.teacher_goal_sample_rate,
        rewire_radius=args.teacher_rewire_radius,
        use_wind_aware_sample=True,
        wind_aware_sample_rate=args.teacher_wind_aware_sample_rate,
        use_nn_guided_sample=False,
        use_adaptive_wind_sampling=True,
        wind_base_step=args.teacher_wind_base_step,
        wind_gradient_threshold=args.teacher_wind_gradient_threshold,
        wind_max_refine_depth=args.teacher_wind_max_refine_depth,
        post_optimize=False,
    )


def write_metadata(output_root: Path, args: argparse.Namespace, counts: Dict[str, int]) -> None:
    metadata = {
        "dataset_version": output_root.name,
        "feature_names": list(NeuralSamplingHeatmap2D.FEATURE_NAMES),
        "maps": list(args.maps),
        "split_ratio": {"train": args.train_ratio, "val": 1.0 - args.train_ratio},
        "shard_size": args.shard_size,
        "target_sigma": args.target_sigma,
        "min_start_goal_distance": args.min_start_goal_distance,
        "boundary_margin": args.boundary_margin,
        "teacher_planner": {
            "name": "WindAwareRRTStar2D",
            "max_sample_step": args.teacher_max_sample_step,
            "max_dist": args.teacher_max_dist,
            "goal_sample_rate": args.teacher_goal_sample_rate,
            "rewire_radius": args.teacher_rewire_radius,
            "use_wind_aware_sample": True,
            "use_nn_guided_sample": False,
            "use_adaptive_wind_sampling": True,
            "post_optimize": False,
            "wind_aware_sample_rate": args.teacher_wind_aware_sample_rate,
            "wind_base_step": args.teacher_wind_base_step,
            "wind_gradient_threshold": args.teacher_wind_gradient_threshold,
            "wind_max_refine_depth": args.teacher_wind_max_refine_depth,
        },
        "wind_randomization": {
            "base_speed_range": [0.6, 1.8],
            "base_angle_range": [-math.pi, math.pi],
            "layer_size_scale_range": [0.85, 1.25],
            "layer_center_jitter_ratio": 0.08,
            "layer_vector_scale_range": [0.8, 1.35],
            "layer_vector_rotation_range": [-0.35, 0.35],
            "layer_count": 3,
        },
        "counts": counts,
        "seed": args.seed,
    }
    (output_root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def write_dataset_readme(output_root: Path) -> None:
    readme = """# rrt2d_sampling_v1

Offline dataset for 2D wind-aware neural-guided RRT* sampling.

## Layout

- `train/shard-XXXX.npz`
- `val/shard-XXXX.npz`
- `metadata.json`
- `generation_summary.json`

## NPZ fields

- `features`: `(N, C, H, W)` float32
- `targets`: `(N, H, W)` float32
- `masks`: `(N, H, W)` uint8
- `starts`: `(N, 2)` int32
- `goals`: `(N, 2)` int32
- `map_names`: `(N,)` unicode
- `teacher_costs`: `(N,)` float32
- `teacher_lengths`: `(N,)` float32
- `teacher_steps`: `(N,)` int32
- `sample_ids`: `(N,)` unicode
- `wind_params`: `(N,)` JSON string

Targets are soft heatmaps derived from successful teacher paths.
"""
    (output_root / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    train_writer = ShardWriter(output_root / "train", args.shard_size)
    val_writer = ShardWriter(output_root / "val", args.shard_size)
    output_root.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    predictor = prepare_feature_extractor(args.start_goal_sigma, args.corridor_sigma)

    summary = {
        "seed": args.seed,
        "target_samples_per_map": args.samples_per_map,
        "max_attempts_factor": args.max_attempts_factor,
        "maps": {},
        "drops": {
            "teacher_failure": 0,
            "path_too_short": 0,
            "goal_too_close": 0,
            "invalid_target": 0,
            "retry_exhausted": 0,
        },
    }

    total_success = 0
    target_total = args.samples_per_map * len(args.maps)

    for map_name in args.maps:
        mod = load_map_module(map_name)
        target_success = args.samples_per_map
        max_attempts = max(target_success, args.max_attempts_factor * target_success)
        map_success = 0
        map_attempts = 0

        while map_success < target_success and map_attempts < max_attempts:
            map_attempts += 1
            base_map = mod.build_map()
            start = random_free_point(base_map, rng, args.boundary_margin)
            goal = random_free_point(base_map, rng, args.boundary_margin)
            if np.linalg.norm(np.asarray(goal, dtype=float) - np.asarray(start, dtype=float)) < args.min_start_goal_distance:
                summary["drops"]["goal_too_close"] += 1
                continue

            map_ = mod.build_map()
            map_.type_map[start] = TYPES.START
            map_.type_map[goal] = TYPES.GOAL
            wind_record = configure_random_wind_field(map_, rng)

            planner = make_teacher_planner(map_, start, goal, args)
            path, info = planner.plan()
            info_d = dict(info)
            if not info_d.get("success") or len(path) < 2:
                summary["drops"]["teacher_failure"] += 1
                continue
            if len(path) < 3:
                summary["drops"]["path_too_short"] += 1
                continue

            features, traversable_mask = predictor.build_feature_stack(map_, start, goal)
            target = path_to_target_heatmap(map_, path, traversable_mask, sigma=args.target_sigma)
            if float(np.sum(target)) <= 1e-12:
                summary["drops"]["invalid_target"] += 1
                continue

            sample_id = f"{map_name}-{map_success:05d}-{total_success:06d}"
            sample = DatasetSample(
                features=features.astype(np.float32),
                target=target.astype(np.float32),
                mask=traversable_mask.astype(np.uint8),
                start=start,
                goal=goal,
                map_name=map_name,
                teacher_cost=float(info_d.get("cost", 0.0)),
                teacher_length=float(info_d.get("length", 0.0)),
                teacher_steps=int(info_d.get("total_step", 0)),
                sample_id=sample_id,
                wind_params=json.dumps(wind_record, ensure_ascii=True),
            )

            split_name = choose_split(
                train_count=train_writer.total_written + len(train_writer.samples),
                val_count=val_writer.total_written + len(val_writer.samples),
                produced_count=total_success,
                target_total=target_total,
                train_ratio=args.train_ratio,
                rng=rng,
            )
            if split_name == "train":
                train_writer.add(sample)
            else:
                val_writer.add(sample)

            map_success += 1
            total_success += 1
            print(
                f"[{map_name}] success {map_success:4d}/{target_success} "
                f"(attempt {map_attempts:4d}/{max_attempts}) "
                f"start={start} goal={goal} cost={sample.teacher_cost:.3f}"
            )

        if map_success < target_success:
            summary["drops"]["retry_exhausted"] += target_success - map_success

        summary["maps"][map_name] = {
            "attempts": map_attempts,
            "successes": map_success,
            "target_successes": target_success,
        }

    train_writer.flush()
    val_writer.flush()

    counts = {
        "total": train_writer.total_written + val_writer.total_written,
        "train": train_writer.total_written,
        "val": val_writer.total_written,
        "train_shards": train_writer.shard_index,
        "val_shards": val_writer.shard_index,
    }
    summary["counts"] = counts

    write_metadata(output_root, args, counts)
    write_dataset_readme(output_root)
    (output_root / "generation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("Dataset generation complete.")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()


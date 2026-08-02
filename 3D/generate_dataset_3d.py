#!/usr/bin/env python3
"""Generate 3D CNN-teacher scenarios using only minimum-energy Dijkstra."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.uav_energy_3d import DEFAULT_UAV_ENERGY_MODEL_3D
from energy_dijkstra_teacher_3d import EnergyDijkstraTeacher3D
from planning_common_3d import GRID_BOUNDS, GRID_RESOLUTION


HEIGHTS = [
    ("verylow", 2, 4), ("low", 5, 10), ("mid", 15, 25),
    ("midhigh", 30, 45), ("high", 55, 75),
]
DIR_CFG = [
    ("tailwind", (0, 4), (0, 99), (95, 99), (0, 99)),
    ("headwind", (95, 99), (0, 99), (0, 4), (0, 99)),
    ("crosswind", (0, 99), (0, 4), (0, 99), (95, 99)),
    ("crosswind_r", (0, 99), (95, 99), (0, 99), (0, 4)),
    ("diag_tail", (0, 4), (0, 4), (95, 99), (95, 99)),
    ("diag_head", (95, 99), (95, 99), (0, 4), (0, 4)),
    ("diag_x1", (0, 4), (95, 99), (95, 99), (0, 4)),
    ("diag_x2", (95, 99), (0, 4), (0, 4), (95, 99)),
    ("short_tail", (0, 4), (45, 54), (40, 60), (45, 54)),
    ("short_head", (95, 99), (45, 54), (40, 60), (45, 54)),
]


def build_map(buildings: list, wind_npy_path: Path) -> Grid:
    map_ = Grid(bounds=GRID_BOUNDS, resolution=GRID_RESOLUTION)
    W, H, D = map_.shape
    for building in buildings:
        cx, cy = float(building["x"]), float(building["z"])
        width, depth, height = (
            float(building["width"]), float(building["depth"]),
            float(building["height"]),
        )
        x0 = max(0, min(W - 1, int(cx - width / 2 - GRID_BOUNDS[0][0])))
        x1 = max(x0 + 1, min(W, int(cx + width / 2 - GRID_BOUNDS[0][0])))
        y0 = max(0, min(H - 1, int(cy - depth / 2 - GRID_BOUNDS[1][0])))
        y1 = max(y0 + 1, min(H, int(cy + depth / 2 - GRID_BOUNDS[1][0])))
        map_.type_map[x0:x1, y0:y1, 0:max(1, min(D, int(height)))] = TYPES.OBSTACLE
    map_.inflate_obstacles(radius=1)
    wind_model = np.load(wind_npy_path).astype(np.float64)
    wind_grid = wind_model.transpose(0, 2, 1, 3).copy()
    wind_grid[..., [0, 1, 2]] = wind_grid[..., [0, 2, 1]]
    blocked = map_.type_map.data[..., None] != TYPES.FREE
    map_.set_dense_wind_3d(np.where(blocked, 0.0, wind_grid))
    return map_


def generate_start_goal(map_: Grid, rng: np.random.RandomState, max_tries=100):
    for _ in range(max_tries):
        direction, sxr, syr, gxr, gyr = DIR_CFG[rng.randint(len(DIR_CFG))]
        height_name, zmin, zmax = HEIGHTS[rng.randint(len(HEIGHTS))]
        start = (rng.randint(*_inclusive(sxr)), rng.randint(*_inclusive(syr)), rng.randint(zmin, zmax + 1))
        goal = (rng.randint(*_inclusive(gxr)), rng.randint(*_inclusive(gyr)), rng.randint(zmin, zmax + 1))
        if start == goal or not map_.is_expandable(start) or not map_.is_expandable(goal):
            continue
        minimum = 40 if "short" in direction else 80
        if math.dist(start, goal) < minimum:
            continue
        return f"{direction}_{height_name}", start, goal
    return None


def _inclusive(bounds):
    return bounds[0], bounds[1] + 1


def run_teacher(map_, start, goal):
    planner = EnergyDijkstraTeacher3D(
        map_=map_, start=start, goal=goal, diagonal=True,
    )
    path, info = planner.plan()
    info = dict(info)
    if not info.get("success"):
        return None, float("inf"), False
    energy = DEFAULT_UAV_ENERGY_MODEL_3D.path_energy(path, map_)
    if not math.isclose(energy, info["cost"], rel_tol=1e-10, abs_tol=1e-10):
        raise RuntimeError("Teacher path energy differs from Dijkstra cost.")
    return path, energy, True


def _stable_seed(base_seed: int, *names: str) -> int:
    digest = hashlib.sha256("|".join(names).encode("utf-8")).digest()
    return (base_seed + int.from_bytes(digest[:4], "little")) % (2**32 - 1)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def process_map(json_path_str, wind_path_str, cfg, split):
    json_path, wind_path = Path(json_path_str), Path(wind_path_str)
    try:
        with json_path.open(encoding="utf-8") as handle:
            buildings = json.load(handle).get("buildings", [])
    except (OSError, json.JSONDecodeError):
        return [], []
    if not buildings:
        return [], []
    map_ = build_map(buildings, wind_path)
    rng = np.random.RandomState(_stable_seed(cfg["seed"], json_path.stem, wind_path.stem))
    wind = map_._dense_wind_3d
    obstacles = (map_.type_map.data != TYPES.FREE).astype(np.int8)
    scenarios, rows = [], []
    for _ in range(cfg["max_tries"]):
        if len(scenarios) >= cfg["accepted_per_map"]:
            break
        task = generate_start_goal(map_, rng)
        if task is None:
            continue
        label, start, goal = task
        path, energy, success = run_teacher(map_, start, goal)
        if not success:
            continue
        scenario = {
            "map_name": json_path.stem, "wind_name": wind_path.stem,
            "label": label, "start": list(start), "goal": list(goal),
            "teacher_raw_path": np.asarray(path, dtype=np.float32),
            "teacher_energy": float(energy), "wind_map": wind,
            "obstacle_map": obstacles, "split": split,
            "teacher_objective": "pure_uav_energy",
            "teacher_search": "dijkstra_h0_26_neighbor_grid",
            "teacher_global_optimum_scope": "finite_directed_26_neighbor_grid_graph",
        }
        scenarios.append(scenario)
        rows.append({
            "map": json_path.stem, "wind": wind_path.stem, "label": label,
            "start": str(start), "goal": str(goal),
            "teacher_energy": f"{energy:.6f}", "split": split,
        })
    print(f"  [{json_path.stem}/{wind_path.stem}] {len(scenarios)}/{cfg['accepted_per_map']}")
    return scenarios, rows


def discover_pairs(geometry_dir: Path, wind_dir: Path):
    pairs = []
    for geometry in sorted(geometry_dir.glob("building_*.json")):
        exact = wind_dir / f"{geometry.stem}.npy"
        winds = ([exact] if exact.exists() else []) + sorted(
            wind_dir.glob(f"{geometry.stem}__*.npy")
        )
        pairs.extend((geometry, wind) for wind in winds)
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Generate pure-energy Dijkstra teacher scenarios.")
    parser.add_argument("--geometry", default="3D/fluent_batch/geometry")
    parser.add_argument("--wind", default="3D/fluent_batch/wind_fields")
    parser.add_argument("-n", "--num-maps", type=int, default=50)
    parser.add_argument("--output", default=None)
    parser.add_argument("--accepted-per-map", type=int, default=12)
    parser.add_argument("--max-tries-per-map", type=int, default=300)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1 or not 0 < args.test_fraction < 1:
        parser.error("--val-fraction and --test-fraction must be in (0, 1)")
    if args.val_fraction + args.test_fraction >= 1:
        parser.error("validation and test fractions must sum to less than 1")

    output = Path(args.output or f"datasets/scenarios_3d_energy_teacher_seed{args.seed}")
    scenario_dir = output / "scenarios"
    scenario_dir.mkdir(parents=True, exist_ok=True)
    discovered = discover_pairs(Path(args.geometry), Path(args.wind))
    selected_geometries = sorted({geometry.stem for geometry, _ in discovered})[:args.num_maps]
    pairs = [(geometry, wind) for geometry, wind in discovered if geometry.stem in selected_geometries]
    geometry_names = sorted({geometry.stem for geometry, _ in pairs})
    split_rng = np.random.RandomState(args.seed)
    split_rng.shuffle(geometry_names)
    n_val = max(1, round(len(geometry_names) * args.val_fraction)) if geometry_names else 0
    n_test = max(1, round(len(geometry_names) * args.test_fraction)) if geometry_names else 0
    if n_val + n_test >= len(geometry_names) and geometry_names:
        raise ValueError("At least one training geometry is required; add maps or reduce split fractions.")
    test_names = set(geometry_names[-n_test:])
    val_names = set(geometry_names[-(n_test + n_val):-n_test])
    def split_for(geometry):
        if geometry.stem in test_names:
            return "test"
        return "val" if geometry.stem in val_names else "train"
    (output / "train_maps.txt").write_text(
        "\n".join(name for name in geometry_names if name not in val_names | test_names), encoding="utf-8"
    )
    (output / "val_maps.txt").write_text("\n".join(sorted(val_names)), encoding="utf-8")
    (output / "test_maps.txt").write_text("\n".join(sorted(test_names)), encoding="utf-8")
    manifest = [
        {
            "geometry": str(geometry.resolve()), "geometry_sha256": _file_sha256(geometry),
            "wind": str(wind.resolve()), "wind_sha256": _file_sha256(wind),
            "split": split_for(geometry),
        }
        for geometry, wind in pairs
    ]
    (output / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    config = {
        "dataset": "scenarios_3d_energy_teacher", "seed": args.seed,
        "grid_bounds": GRID_BOUNDS, "grid_resolution": GRID_RESOLUTION,
        "teacher_path_field": "teacher_raw_path", "teacher_objective": "pure_uav_energy",
        "teacher_search": "dijkstra_h0_26_neighbor_grid",
        "split_unit": "building_geometry", "val_fraction": args.val_fraction,
        "test_fraction": args.test_fraction,
        "energy_model": vars(DEFAULT_UAV_ENERGY_MODEL_3D),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    cfg = {
        "accepted_per_map": args.accepted_per_map,
        "max_tries": args.max_tries_per_map, "seed": args.seed,
    }
    all_rows = []
    tasks = [(str(g), str(w), cfg, split_for(g)) for g, w in pairs]
    if args.workers <= 1:
        results = [process_map(*task) for task in tasks]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_map, *task) for task in tasks]
            for future in as_completed(futures):
                results.append(future.result())
    for scenarios, rows in results:
        if not scenarios:
            continue
        filename = f"{scenarios[0]['map_name']}__{scenarios[0]['wind_name']}.npz"
        np.savez_compressed(scenario_dir / filename, scenarios=np.asarray(scenarios, dtype=object))
        all_rows.extend(rows)
    if all_rows:
        with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
            writer.writeheader(); writer.writerows(all_rows)
    print(f"Saved {len(all_rows)} scenarios to {output}")


if __name__ == "__main__":
    main()

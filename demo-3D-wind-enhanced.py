"""
@file: demo-3D-wind-enhanced.py
@brief: Compare original vs enhanced 3D wind-aware UAV RRT*.

Runs RRTStarUAV3DWind (baseline) and RRTStarUAV3DWindEnhanced
(with sampling bias + adaptive queries + lateral adjustment) on the
same 3D wind map and prints per-component cost differences.

Usage:
  python demo-3D-wind-enhanced.py
  python demo-3D-wind-enhanced.py --seed 42 --max-step 3000
  python demo-3D-wind-enhanced.py --no-wind-sample --no-adaptive
  python demo-3D-wind-enhanced.py --no-show
"""

import argparse
import importlib.util
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer3D
from python_motion_planning.path_planner.sample_search.rrt_star_uav3d_wind import (
    RRTStarUAV3DWind,
)
from python_motion_planning.path_planner.sample_search.rrt_star_uav3d_wind_enhanced import (
    RRTStarUAV3DWindEnhanced,
)

Point3D = Tuple[int, int, int]

MAP_FILES = {
    "map3D1": PROJECT_ROOT / "maps" / "3D" / "map3D-1.py",
    "map3DWind1": PROJECT_ROOT / "maps" / "3D" / "map3D-wind-1.py",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="3D wind-aware RRT* comparison.")
    p.add_argument("--map", dest="map_name", default="map3DWind1", choices=sorted(MAP_FILES.keys()))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", nargs=3, type=int, metavar=("X", "Y", "Z"), default=(8, 8, 8))
    p.add_argument("--goal", nargs=3, type=int, metavar=("X", "Y", "Z"), default=(98, 98, 16))
    p.add_argument("--max-step", type=int, default=4000, help="Max RRT* steps")
    p.add_argument("--max-dist", type=float, default=4.0)
    p.add_argument("--no-wind-sample", action="store_true", help="Disable sampling bias")
    p.add_argument("--no-adaptive", action="store_true", help="Disable adaptive wind sampling")
    p.add_argument("--no-lateral", action="store_true", help="Disable lateral adjustment")
    p.add_argument("--no-post-optimize", dest="post_optimize", action="store_false",
                   help="Disable all post-processing")
    p.set_defaults(post_optimize=True)
    p.add_argument("--no-tree", action="store_true", help="Hide tree in viz")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--show-wind-field", dest="show_wind_field", action="store_true", default=True)
    p.add_argument("--no-show-wind-field", dest="show_wind_field", action="store_false")
    return p.parse_args()


def load_map_module(map_name: str):
    map_path = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location(f"enhanced_map_{map_name}", map_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load map from {map_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_map"):
        raise AttributeError(f"{map_path} must define build_map()")
    return module


def prepare_map(map_name: str, seed: int) -> Grid:
    map_module = load_map_module(map_name)
    return map_module.build_map(seed=seed)


def validate_path(map_: Grid, path: List[Tuple[float, ...]]) -> bool:
    if not path:
        return False
    for pt in path:
        pm = map_.point_float_to_int(pt)
        if not map_.is_expandable(pm):
            return False
    for i in range(len(path) - 1):
        if map_.in_collision(map_.point_float_to_int(path[i]), map_.point_float_to_int(path[i + 1])):
            return False
    return True


def run_planner(label: str, planner, seed: int):
    seed_everything(seed)
    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0
    info_d = dict(info)
    print(f"\n--- {label} ---")
    print(f"  Success:      {info_d.get('success', bool(path))}")
    print(f"  Time:         {elapsed:.2f} s")
    print(f"  Path length:  {float(info_d.get('length', 0)):.2f}")
    print(f"  Total cost:   {float(info_d.get('cost', 0)):.2f}")
    print(f"  Energy-like:  {float(info_d.get('energy_like_cost', 0)):.2f}")
    print(f"  Headwind:     {float(info_d.get('headwind_cost', 0)):.3f}")
    print(f"  Crosswind:    {float(info_d.get('crosswind_cost', 0)):.3f}")
    print(f"  Vertical wind:{float(info_d.get('vertical_wind_cost', 0)):.3f}")
    print(f"  Wind (net):   {float(info_d.get('wind_cost', 0)):.3f}")
    print(f"  Climb:        {float(info_d.get('climb_cost', 0)):.3f}")
    print(f"  Altitude:     {float(info_d.get('altitude_cost', 0)):.3f}")
    print(f"  Turn:         {float(info_d.get('turn_cost', 0)):.3f}")
    print(f"  Flight time:  {float(info_d.get('flight_time', 0)):.3f}")
    print(f"  Path valid:   {validate_path(planner.map_, path)}")
    return path, info_d, elapsed


def print_comparison(info_base: dict, info_enhanced: dict):
    print("\n" + "=" * 65)
    print("  Comparison: Enhanced vs Baseline")
    print("=" * 65)
    for key, label in [
        ("length", "Path length"), ("cost", "Total cost"),
        ("energy_like_cost", "Energy-like"), ("headwind_cost", "Headwind"),
        ("crosswind_cost", "Crosswind"), ("vertical_wind_cost", "Vertical wind"),
        ("wind_cost", "Wind cost (net)"), ("climb_cost", "Climb"),
        ("altitude_cost", "Altitude"), ("turn_cost", "Turn"),
        ("flight_time", "Flight time"),
    ]:
        b = float(info_base.get(key, 0))
        e = float(info_enhanced.get(key, 0))
        delta = e - b
        sign = "+" if delta >= 0 else ""
        print(f"  {label:<18s}: base={b:9.3f}  enhanced={e:9.3f}  "
              f"delta={sign}{delta:.3f}")


def plot_result(
    map_: Grid, args: argparse.Namespace, path_base, info_base,
    path_enhanced, info_enhanced,
):
    wind_metadata = getattr(map_, "wind_metadata", {})
    wind_stride = tuple(wind_metadata.get("default_stride", (10, 10, 8)))
    wind_z_levels = wind_metadata.get("default_z_levels")

    vis = Visualizer3D(cmap_dict={
        TYPES.FREE: "#ffffff", TYPES.OBSTACLE: "#808080",
        TYPES.START: "#ff0000", TYPES.GOAL: "#1155cc",
        TYPES.INFLATION: "#d9d9d9", TYPES.EXPAND: "#eeeeee",
        TYPES.CUSTOM: "#bbbbbb",
    })
    vis.plot_grid_map(map_, alpha_3d={
        TYPES.FREE: 0.0, TYPES.OBSTACLE: 0.85,
        TYPES.START: 0.8, TYPES.GOAL: 0.8,
        TYPES.INFLATION: 0.0, TYPES.EXPAND: 0.01,
        TYPES.CUSTOM: 1.0,
    })

    if args.show_wind_field:
        vis.plot_wind_field(
            map_, stride=wind_stride, z_levels=wind_z_levels,
            scale=4.0, min_magnitude=0.1, map_frame=False,
        )

    # Baseline path in grey
    if path_base and info_base.get("success"):
        final = info_base.get("optimized_path", path_base)
        vis.plot_path(final, color="#999999", linewidth=4)
    # Enhanced path in green
    if path_enhanced and info_enhanced.get("success"):
        final = info_enhanced.get("optimized_path", path_enhanced)
        vis.plot_path(final, color="#13ae00", linewidth=6)

    vis.plot_points([tuple(args.start)], color="#ff0000", point_size=24)
    vis.plot_points([tuple(args.goal)], color="#1155cc", point_size=24)

    if not args.no_tree and info_enhanced.get("expand"):
        vis.plot_expand_tree(info_enhanced["expand"])

    vis.set_title("3D Wind RRT*: Baseline (grey) vs Enhanced (green)")
    vis.show()
    vis.close()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    start = tuple(args.start)
    goal = tuple(args.goal)

    # ===== Prepare map =====
    map_ = prepare_map(args.map_name, args.seed)
    map_.type_map[start] = TYPES.START
    map_.type_map[goal] = TYPES.GOAL

    print(f"Map: {args.map_name}  Seed: {args.seed}")
    print(f"Start: {start}  Goal: {goal}")
    print(f"Wind layers: {len(getattr(map_, 'wind_layers', []))}")

    # ===== Baseline: RRTStarUAV3DWind =====
    planner_base = RRTStarUAV3DWind(
        map_=map_, start=start, goal=goal,
        max_sample_step=args.max_step, max_dist=args.max_dist,
        post_optimize=args.post_optimize,
    )
    path_base, info_base, _ = run_planner("Baseline (RRTStarUAV3DWind)", planner_base, args.seed)

    # ===== Enhanced: RRTStarUAV3DWindEnhanced =====
    planner_enhanced = RRTStarUAV3DWindEnhanced(
        map_=map_, start=start, goal=goal,
        max_sample_step=args.max_step, max_dist=args.max_dist,
        post_optimize=args.post_optimize,
        use_wind_aware_sample=not args.no_wind_sample,
        use_adaptive_wind_sampling=not args.no_adaptive,
        wind_post_optimize=not args.no_lateral,
    )
    path_enhanced, info_enhanced, _ = run_planner(
        "Enhanced (RRTStarUAV3DWindEnhanced)", planner_enhanced, args.seed
    )

    print_comparison(info_base, info_enhanced)

    if not args.no_show:
        plot_result(map_, args, path_base, info_base, path_enhanced, info_enhanced)


if __name__ == "__main__":
    main()

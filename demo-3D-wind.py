import argparse
import importlib.util
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer3D
from python_motion_planning.path_planner import RRTStar, UAVRRTStar3D
from python_motion_planning.path_planner.sample_search.rrt_star_uav3d_wind import RRTStarUAV3DWind

Point3D = Tuple[int, int, int]

MAP_FILES = {
    "map3D1": PROJECT_ROOT / "maps" / "3D" / "map3D-1.py",
    "map3DWind1": PROJECT_ROOT / "maps" / "3D" / "map3D-wind-1.py",
}

PLANNER_REGISTRY = {
    "rrt_star": RRTStar,
    "rrt_star_uav3d": UAVRRTStar3D,
    "rrt_star_uav3d_wind": RRTStarUAV3DWind,
}

SAMPLE_SEARCH_PLANNERS = {"rrt_star", "rrt_star_uav3d", "rrt_star_uav3d_wind"}
UAV_PLANNERS = {"rrt_star_uav3d", "rrt_star_uav3d_wind"}
WIND_PLANNERS = {"rrt_star_uav3d_wind"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-goal static wind-aware 3D UAV planning demo.")
    parser.add_argument("--planner", default="rrt_star_uav3d_wind", choices=sorted(PLANNER_REGISTRY.keys()))
    parser.add_argument("--map", dest="map_name", default="map3DWind1", choices=sorted(MAP_FILES.keys()))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", nargs=3, type=int, metavar=("X", "Y", "Z"), default=(8, 8, 8))
    parser.add_argument("--goal", nargs=3, type=int, metavar=("X", "Y", "Z"), default=(98, 98, 12))
    parser.add_argument("--inflate-radius", type=int, default=0)
    parser.add_argument("--max-dist", type=float, default=4.0)
    parser.add_argument("--max-sample-step", type=int, default=5000)
    parser.add_argument("--goal-sample-rate", type=float, default=0.05)
    parser.add_argument("--climb-weight", type=float, default=1.25)
    parser.add_argument("--altitude-weight", type=float, default=0.35)
    parser.add_argument("--z-variation-weight", type=float, default=0.85)
    parser.add_argument("--reference-altitude", type=float, default=None)
    parser.add_argument("--altitude-band", type=float, default=8.0)
    parser.add_argument("--post-optimize", dest="post_optimize", action="store_true")
    parser.add_argument("--no-post-optimize", dest="post_optimize", action="store_false")
    parser.set_defaults(post_optimize=True)
    parser.add_argument("--continuous", dest="discrete", action="store_false")
    parser.set_defaults(discrete=True)
    parser.add_argument("--length-weight", type=float, default=1.0)
    parser.add_argument("--descent-weight", type=float, default=0.40)
    parser.add_argument("--headwind-weight", type=float, default=1.40)
    parser.add_argument("--crosswind-weight", type=float, default=0.95)
    parser.add_argument("--vertical-wind-weight", type=float, default=1.05)
    parser.add_argument("--turn-weight", type=float, default=0.30)
    parser.add_argument("--cruise-speed", type=float, default=10.0)
    parser.add_argument("--min-ground-speed", type=float, default=2.5)
    parser.add_argument("--headwind-speed-penalty", type=float, default=0.70)
    parser.add_argument("--wind-sample-step", type=float, default=1.0)
    parser.add_argument("--show-wind-field", dest="show_wind_field", action="store_true")
    parser.add_argument("--no-show-wind-field", dest="show_wind_field", action="store_false")
    parser.set_defaults(show_wind_field=True)
    parser.add_argument("--wind-stride", nargs=3, type=int, metavar=("SX", "SY", "SZ"), default=None)
    parser.add_argument("--wind-z-levels", nargs="*", type=float, default=None)
    parser.add_argument("--wind-scale", type=float, default=4.0)
    parser.add_argument("--wind-min-magnitude", type=float, default=0.1)
    parser.add_argument("--show-wind-layer-boxes", action="store_true")
    parser.add_argument("--no-tree", action="store_true")
    parser.add_argument("--no-show", action="store_true")

    # ---- 从外部 .npz 加载风场数据 ----
    parser.add_argument("--wind-data", type=str, default=None,
                        help="从 .npz 文件加载风场数据 (覆盖 map 文件中的层式风场)")
    return parser.parse_args()


def load_map_module(map_name: str):
    map_path = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location(f"wind_demo_map_{map_name}", map_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load map module from {map_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_map"):
        raise AttributeError(f"{map_path} must define build_map()")
    return module


def prepare_map(map_name: str, seed: int, inflate_radius: int) -> Grid:
    map_module = load_map_module(map_name)
    map_ = map_module.build_map(seed=seed)
    if inflate_radius > 0:
        map_.inflate_obstacles(radius=inflate_radius)
    return map_


def make_planner(args: argparse.Namespace, map_: Grid, start: Point3D, goal: Point3D):
    planner_name = args.planner
    planner_cls = PLANNER_REGISTRY[planner_name]
    kwargs: Dict[str, object] = {"map_": map_, "start": start, "goal": goal}

    if planner_name in SAMPLE_SEARCH_PLANNERS:
        kwargs.update(
            {
                "max_dist": args.max_dist,
                "max_sample_step": args.max_sample_step,
                "goal_sample_rate": args.goal_sample_rate,
                "discrete": args.discrete,
            }
        )

    if planner_name in UAV_PLANNERS:
        kwargs.update(
            {
                "climb_weight": args.climb_weight,
                "altitude_weight": args.altitude_weight,
                "z_variation_weight": args.z_variation_weight,
                "reference_altitude": args.reference_altitude,
                "altitude_band": args.altitude_band,
                "post_optimize": args.post_optimize,
            }
        )

    if planner_name in WIND_PLANNERS:
        kwargs.update(
            {
                "length_weight": args.length_weight,
                "descent_weight": args.descent_weight,
                "headwind_weight": args.headwind_weight,
                "crosswind_weight": args.crosswind_weight,
                "vertical_wind_weight": args.vertical_wind_weight,
                "turn_weight": args.turn_weight,
                "cruise_speed": args.cruise_speed,
                "min_ground_speed": args.min_ground_speed,
                "headwind_speed_penalty": args.headwind_speed_penalty,
                "wind_sample_step": args.wind_sample_step,
            }
        )

    return planner_cls(**kwargs)


def compute_path_length(path: List[Tuple[float, ...]]) -> float:
    if len(path) <= 1:
        return 0.0
    return float(sum(np.linalg.norm(np.asarray(path[i + 1]) - np.asarray(path[i])) for i in range(len(path) - 1)))


def validate_path_geometry(map_: Grid, path: List[Tuple[float, ...]]) -> bool:
    if not path:
        return False
    for point in path:
        point_map = map_.point_float_to_int(point)
        if not map_.is_expandable(point_map):
            return False
    for i in range(len(path) - 1):
        p1 = map_.point_float_to_int(path[i])
        p2 = map_.point_float_to_int(path[i + 1])
        if map_.in_collision(p1, p2):
            return False
    return True


def summarize_metric(path_info: dict, key: str) -> float:
    value = path_info.get(key, 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def print_summary(
    args: argparse.Namespace,
    plan_elapsed: float,
    path: List[Tuple[float, ...]],
    path_info: dict,
    path_valid: bool,
) -> None:
    print(f"Planner: {args.planner}")
    print(f"Map: {args.map_name}")
    print(f"Success: {bool(path_info.get('success', bool(path)))}")
    print(f"Path valid: {path_valid}")
    print(f"Planning time: {plan_elapsed:.3f} s")
    print(f"Length: {float(path_info.get('length', compute_path_length(path))):.3f}")
    print(f"Cost: {summarize_metric(path_info, 'cost'):.3f}")
    print(f"Total climb: {summarize_metric(path_info, 'total_climb'):.3f}")
    print(f"Headwind cost: {summarize_metric(path_info, 'headwind_cost'):.3f}")
    print(f"Crosswind cost: {summarize_metric(path_info, 'crosswind_cost'):.3f}")
    print(f"Vertical wind cost: {summarize_metric(path_info, 'vertical_wind_cost'):.3f}")
    print(f"Wind cost: {summarize_metric(path_info, 'wind_cost'):.3f}")
    print(f"Flight time: {summarize_metric(path_info, 'flight_time'):.3f}")
    print(f"Energy-like cost: {summarize_metric(path_info, 'energy_like_cost'):.3f}")
    if "first_success_step" in path_info:
        print(f"First success step: {path_info.get('first_success_step')}")
    if "best_step" in path_info:
        print(f"Best step: {path_info.get('best_step')}")
    if "total_step" in path_info:
        print(f"Total step: {path_info.get('total_step')}")


def plot_result(
    map_: Grid,
    args: argparse.Namespace,
    planner_name: str,
    map_name: str,
    start: Point3D,
    goal: Point3D,
    path: List[Tuple[float, ...]],
    path_info: dict,
    show_tree: bool,
) -> None:
    wind_metadata = getattr(map_, "wind_metadata", {})
    wind_stride = tuple(args.wind_stride) if args.wind_stride is not None else tuple(wind_metadata.get("default_stride", (10, 10, 8)))
    wind_z_levels = args.wind_z_levels if args.wind_z_levels is not None else wind_metadata.get("default_z_levels")

    vis = Visualizer3D(
        cmap_dict={
            TYPES.FREE: "#ffffff",
            TYPES.OBSTACLE: "#808080",
            TYPES.START: "#ff0000",
            TYPES.GOAL: "#1155cc",
            TYPES.INFLATION: "#d9d9d9",
            TYPES.EXPAND: "#eeeeee",
            TYPES.CUSTOM: "#bbbbbb",
        }
    )
    vis.plot_grid_map(
        map_,
        alpha_3d={
            TYPES.FREE: 0.0,
            TYPES.OBSTACLE: 1.0,
            TYPES.START: 0.8,
            TYPES.GOAL: 0.8,
            TYPES.INFLATION: 0.0,
            TYPES.EXPAND: 0.01,
            TYPES.CUSTOM: 1.0,
        },
    )
    vis.set_title(f"{planner_name} on {map_name}")

    if args.show_wind_field:
        vis.plot_wind_field(
            map_,
            stride=wind_stride,
            z_levels=wind_z_levels,
            scale=args.wind_scale,
            min_magnitude=args.wind_min_magnitude,
            map_frame=False,
        )
    if args.show_wind_layer_boxes:
        vis.plot_wind_layer_boxes(map_)

    raw_path = path_info.get("raw_path")
    if raw_path and raw_path != path:
        vis.plot_path(raw_path, color="#999999", linewidth=3)

    final_path = path_info.get("optimized_path", path)
    if final_path:
        vis.plot_path(final_path, color="#13ae00", linewidth=5)
        vis.plot_points(final_path, color="#000000", point_size=12)

    vis.plot_points([start], color="#ff0000", point_size=24)
    vis.plot_points([goal], color="#1155cc", point_size=24)

    if show_tree and path_info.get("expand"):
        vis.plot_expand_tree(path_info["expand"])

    vis.show()
    vis.close()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    start = tuple(args.start)
    goal = tuple(args.goal)
    map_ = prepare_map(args.map_name, args.seed, args.inflate_radius)
    map_.type_map[start] = TYPES.START
    map_.type_map[goal] = TYPES.GOAL

    # ---- 加载外部风场数据 (可选) ----
    if args.wind_data:
        wind_path = Path(args.wind_data)
        if not wind_path.exists():
            print(f"错误: 风场数据文件不存在: {wind_path}")
            return
        print(f"加载外部风场数据: {wind_path}")
        wind_data = np.load(wind_path, allow_pickle=False)
        wind_3d = np.asarray(wind_data["wind_3d"], dtype=float)
        map_.set_dense_wind_3d(wind_3d)

        # 重建 wind_metadata
        try:
            map_.wind_metadata["generation_mode"] = str(wind_data.get("generation_mode", "external"))
        except Exception:
            pass
        try:
            map_.wind_metadata["direction_deg"] = float(wind_data.get("direction_deg", -1.0))
        except Exception:
            pass
        try:
            map_.wind_metadata["wind_speed"] = float(wind_data.get("wind_speed", -1.0))
        except Exception:
            pass
        map_.wind_metadata["speed_unit"] = "m/s"

        # 重新计算 visualization 推荐参数
        W, H, D = int(map_.shape[0]), int(map_.shape[1]), int(map_.shape[2])
        map_.wind_metadata["default_stride"] = (
            max(1, W // 12), max(1, H // 12), max(1, D // 10),
        )
        z_mid = D // 2
        map_.wind_metadata["default_z_levels"] = [
            max(2, D // 8), z_mid, min(D - 2, D * 3 // 4),
        ]
        print(f"  风场模式: {map_.wind_metadata.get('generation_mode', '未知')}  "
              f"风速: {map_.wind_metadata.get('wind_speed', -1):.0f} m/s  "
              f"风向: {map_.wind_metadata.get('direction_deg', -1):.0f}°")

    planner = make_planner(args, map_, start, goal)
    plan_start = time.perf_counter()
    path, path_info = planner.plan()
    plan_elapsed = time.perf_counter() - plan_start
    path_valid = validate_path_geometry(map_, path)

    print_summary(args, plan_elapsed, path, dict(path_info), path_valid)

    if not args.no_show:
        plot_result(map_, args, args.planner, args.map_name, start, goal, path, dict(path_info), not args.no_tree)


if __name__ == "__main__":
    main()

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
from python_motion_planning.path_planner import (
    AStar,
    Dijkstra,
    GBFS,
    LazyThetaStar,
    RRT,
    RRTConnect,
    RRTConnectTANGENT3D,
    RRTStar,
    RRTStarTangent3D,
    UAVRRTStar3D,
    ThetaStar,
)

Point3D = Tuple[int, int, int]

MAP_FILES = {
    "map3D1": PROJECT_ROOT / "maps" / "3D" / "map3D-1.py",
}

PLANNER_REGISTRY = {
    "dijkstra": Dijkstra,
    "astar": AStar,
    "gbfs": GBFS,
    "theta_star": ThetaStar,
    "lazy_theta_star": LazyThetaStar,
    "rrt": RRT,
    "rrt_connect": RRTConnect,
    "rrt_connect_tangent3d": RRTConnectTANGENT3D,
    "rrt_star": RRTStar,
    "rrt_star_tangent3d": RRTStarTangent3D,
    "rrt_star_uav3d": UAVRRTStar3D,
}

SAMPLE_SEARCH_PLANNERS = {"rrt", "rrt_connect", "rrt_connect_tangent3d", "rrt_star", "rrt_star_tangent3d", "rrt_star_uav3d"}
TANGENT_PLANNERS = {"rrt_connect_tangent3d", "rrt_star_tangent3d"}
UAV_PLANNERS = {"rrt_star_uav3d"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3D path planning demo with switchable planners.")
    parser.add_argument(
        "--planner",
        default="rrt_star_tangent3d",
        choices=sorted(PLANNER_REGISTRY.keys()),
        help="Planner name.",
    )
    parser.add_argument(
        "--map",
        dest="map_name",
        default="map3D1",
        choices=sorted(MAP_FILES.keys()),
        help="3D map preset name.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--start", nargs=3, type=int, metavar=("X", "Y", "Z"), default=(8, 8, 6), help="Start point in map frame.")
    parser.add_argument("--goal", nargs=3, type=int, metavar=("X", "Y", "Z"), default=(92, 92, 20), help="Goal point in map frame.")
    parser.add_argument("--inflate-radius", type=int, default=0, help="Optional obstacle inflation radius override.")
    parser.add_argument("--max-dist", type=float, default=4.0, help="Maximum extension distance per sampling step.")
    parser.add_argument("--max-sample-step", type=int, default=5000, help="Maximum number of sampling iterations.")
    parser.add_argument("--goal-sample-rate", type=float, default=0.05, help="Probability of sampling the goal directly.")
    parser.add_argument("--climb-weight", type=float, default=1.25, help="Penalty on absolute z change for UAV-oriented planners.")
    parser.add_argument("--altitude-weight", type=float, default=0.35, help="Penalty on flying above reference altitude for UAV-oriented planners.")
    parser.add_argument("--z-variation-weight", type=float, default=0.85, help="Penalty on local z-axis ripple for UAV-oriented planners.")
    parser.add_argument("--reference-altitude", type=float, default=None, help="Preferred cruise altitude for UAV-oriented planners.")
    parser.add_argument("--altitude-band", type=float, default=8.0, help="Sampling band around the preferred cruise altitude.")
    parser.add_argument("--post-optimize", dest="post_optimize", action="store_true", help="Enable low-altitude shortcut post-processing for UAV-oriented planners.")
    parser.add_argument("--no-post-optimize", dest="post_optimize", action="store_false", help="Disable low-altitude shortcut post-processing for UAV-oriented planners.")
    parser.set_defaults(post_optimize=True)
    parser.add_argument("--continuous", dest="discrete", action="store_false", help="Plan in continuous space instead of discrete grid space.")
    parser.set_defaults(discrete=True)
    parser.add_argument("--no-tree", action="store_true", help="Disable expand tree visualization.")
    parser.add_argument("--no-show", action="store_true", help="Do not open the visualization window.")
    return parser.parse_args()


def load_map_module(map_name: str):
    map_path = MAP_FILES[map_name]
    module_name = f"demo_map_{map_name}"
    spec = importlib.util.spec_from_file_location(module_name, map_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load map module from {map_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_map"):
        raise AttributeError(f"{map_path} must define build_map()")
    return module


def prepare_map(map_name: str, seed: int, start: Point3D, goal: Point3D, inflate_radius: int) -> Grid:
    map_module = load_map_module(map_name)
    map_ = map_module.build_map(seed=seed)
    if inflate_radius > 0:
        map_.inflate_obstacles(radius=inflate_radius)
    map_.type_map[start] = TYPES.START
    map_.type_map[goal] = TYPES.GOAL
    return map_


def make_planner(args: argparse.Namespace, map_: Grid, start: Point3D, goal: Point3D):
    planner_name = args.planner
    planner_cls = PLANNER_REGISTRY[planner_name]
    planner_kwargs: Dict[str, object] = {
        "map_": map_,
        "start": start,
        "goal": goal,
    }

    if planner_name in SAMPLE_SEARCH_PLANNERS:
        planner_kwargs.update(
            {
                "max_dist": args.max_dist,
                "max_sample_step": args.max_sample_step,
                "goal_sample_rate": args.goal_sample_rate,
                "discrete": args.discrete,
            }
        )

    if planner_name in UAV_PLANNERS:
        planner_kwargs.update(
            {
                "climb_weight": args.climb_weight,
                "altitude_weight": args.altitude_weight,
                "z_variation_weight": args.z_variation_weight,
                "reference_altitude": args.reference_altitude,
                "altitude_band": args.altitude_band,
                "post_optimize": args.post_optimize,
            }
        )

    return planner_cls(**planner_kwargs)


def compute_path_length(path: List[Tuple[float, ...]]) -> float:
    if len(path) <= 1:
        return 0.0
    return float(
        sum(
            float(np.linalg.norm(np.asarray(path[i + 1]) - np.asarray(path[i])))
            for i in range(len(path) - 1)
        )
    )


def print_summary(
    planner_name: str,
    map_name: str,
    plan_elapsed: float,
    path: List[Tuple[float, ...]],
    path_info: dict,
) -> None:
    success = bool(path_info.get("success", bool(path)))
    path_length = float(path_info.get("length", compute_path_length(path)))
    tangent_pruned = bool(path_info.get("tangent_pruned", False))
    raw_path = path_info.get("raw_path", [])

    print(f"Planner: {planner_name}")
    print(f"Map: {map_name}")
    print(f"Success: {success}")
    print(f"Planning time: {plan_elapsed:.3f} s")
    print(f"Path length: {path_length:.3f}")
    print(f"Path points: {len(path)}")

    if raw_path:
        print(f"Raw path points: {len(raw_path)}")
    if "first_success_step" in path_info:
        print(f"First success step: {path_info.get('first_success_step')}")
    if "best_step" in path_info:
        print(f"Best step: {path_info.get('best_step')}")
    if "total_step" in path_info:
        print(f"Total step: {path_info.get('total_step')}")
    if "cost" in path_info:
        print(f"Path cost: {float(path_info['cost']):.3f}")
    if "total_climb" in path_info:
        print(f"Total climb: {float(path_info['total_climb']):.3f}")
    if "max_altitude" in path_info:
        print(f"Max altitude: {float(path_info['max_altitude']):.3f}")
    if "z_profile_final" in path_info:
        print(f"Final z profile: {path_info.get('z_profile_final')}")
    if "z_profile_raw" in path_info:
        print(f"Raw z profile: {path_info.get('z_profile_raw')}")
    if "post_optimized" in path_info:
        print(f"Post optimized: {bool(path_info['post_optimized'])}")
    if "tangent_pruned" in path_info:
        print(f"Tangent pruned: {tangent_pruned}")
    if "tangent_points" in path_info:
        print(f"Tangent points: {len(path_info.get('tangent_points', []))}")

def plot_result(
    map_: Grid,
    planner_name: str,
    map_name: str,
    path: List[Tuple[float, ...]],
    path_info: dict,
    show_tree: bool,
) -> None:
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

    raw_path = path_info.get("raw_path")
    if raw_path and raw_path != path:
        vis.plot_path(raw_path, color="#999999", linewidth=3)
        raw_only_points = [point for point in raw_path if point not in path]
        if raw_only_points:
            vis.plot_points(raw_only_points, color="#777777", point_size=10)

    final_path = path_info.get("optimized_path", path)
    vis.plot_path(final_path, color="#13ae00", linewidth=5)
    if path:
        vis.plot_points(final_path, color="#000000", point_size=12)

    tangent_points = path_info.get("tangent_points", [])
    if tangent_points:
        vis.plot_points(tangent_points, color="#ff0000", point_size=18)

    expand_tree = path_info.get("expand")
    if show_tree and expand_tree:
        vis.plot_expand_tree(expand_tree)

    vis.show()
    vis.close()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    start = tuple(args.start)
    goal = tuple(args.goal)
    map_ = prepare_map(args.map_name, args.seed, start, goal, args.inflate_radius)

    planner = make_planner(args, map_, start, goal)

    plan_start_time = time.perf_counter()
    path, path_info = planner.plan()
    plan_elapsed = time.perf_counter() - plan_start_time

    print_summary(args.planner, args.map_name, plan_elapsed, path, path_info)

    if not args.no_show:
        plot_result(map_, args.planner, args.map_name, path, path_info, show_tree=not args.no_tree)


if __name__ == "__main__":
    main()

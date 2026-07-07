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

from python_motion_planning.common import Grid, TYPES, Visualizer2D
from python_motion_planning.path_planner import (
    AStar,
    Dijkstra,
    GBFS,
    JPS,
    LazyThetaStar,
    RRT,
    RRTConnect,
    RRTConnectTANGENT,
    RRTStar,
    RRTStarTangent,
    ThetaStar,
    VoronoiPlanner,
)

Point = Tuple[float, float]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


MAP_FILES = {
    "map2D1": PROJECT_ROOT / "maps" / "2D" / "map2D-1.py",
    "map2D2": PROJECT_ROOT / "maps" / "2D" / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "maps" / "2D" / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "maps" / "2D" / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "maps" / "2D" / "map2D-5.py",
}

PLANNER_REGISTRY = {
    "astar": AStar,
    "dijkstra": Dijkstra,
    "gbfs": GBFS,
    "jps": JPS,
    "theta_star": ThetaStar,
    "lazy_theta_star": LazyThetaStar,
    "rrt": RRT,
    "rrt_connect": RRTConnect,
    "rrt_connect_tangent": RRTConnectTANGENT,
    "rrt_star": RRTStar,
    "rrt_star_tangent": RRTStarTangent,
    "voronoi": VoronoiPlanner,
}

PLANNER_DEFAULT_KWARGS = {
    "astar": {},
    "dijkstra": {},
    "gbfs": {},
    "jps": {},
    "theta_star": {},
    "lazy_theta_star": {},
    "rrt": {},
    "rrt_connect": {},
    "rrt_connect_tangent": {},
    "rrt_star": {},
    "rrt_star_tangent": {},
    "voronoi": {"base_planner": AStar},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D path planning demo for multiple algorithms.")
    parser.add_argument(
        "--planner",
        default="astar",
        choices=sorted(PLANNER_REGISTRY.keys()),
        help="Planner name.",
    )
    parser.add_argument(
        "--map",
        dest="map_name",
        default="map2D1",
        choices=sorted(MAP_FILES.keys()),
        help="Map preset name.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--start", nargs=2, type=int, metavar=("X", "Y"), default=(5, 5), help="Start point in map frame.")
    parser.add_argument("--goal", nargs=2, type=int, metavar=("X", "Y"), default=(95, 95), help="Goal point in map frame.")
    parser.add_argument("--inflate-radius", type=int, default=0, help="Optional obstacle inflation radius.")
    parser.add_argument("--no-tree", action="store_true", help="Disable expand tree visualization.")
    parser.add_argument("--no-show", action="store_true", help="Do not open the matplotlib window.")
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


def prepare_map(map_name: str, start: Tuple[int, int], goal: Tuple[int, int], inflate_radius: int) -> Grid:
    map_module = load_map_module(map_name)
    map_ = map_module.build_map()
    if inflate_radius > 0:
        map_.inflate_obstacles(radius=inflate_radius)
    map_.type_map[start] = TYPES.START
    map_.type_map[goal] = TYPES.GOAL
    return map_


def make_planner(planner_name: str, map_: Grid, start: Tuple[int, int], goal: Tuple[int, int]):
    planner_cls = PLANNER_REGISTRY[planner_name]
    planner_kwargs = dict(PLANNER_DEFAULT_KWARGS.get(planner_name, {}))
    planner_kwargs.update({"map_": map_, "start": start, "goal": goal})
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


def collect_redundant_points(map_: Grid, path: List[Tuple[float, ...]]) -> List[Tuple[int, Tuple[float, ...]]]:
    redundant_points: List[Tuple[int, Tuple[float, ...]]] = []
    for i in range(1, len(path) - 1):
        if not map_.in_collision(
            map_.point_float_to_int(path[i - 1]),
            map_.point_float_to_int(path[i + 1]),
        ):
            redundant_points.append((i, path[i]))
    return redundant_points


def print_summary(
    planner_name: str,
    map_name: str,
    plan_elapsed: float,
    path: List[Tuple[float, ...]],
    path_info: dict,
    redundant_points: List[Tuple[int, Tuple[float, ...]]],
) -> None:
    success = bool(path_info.get("success", bool(path)))
    path_length = float(path_info.get("length", compute_path_length(path)))
    tangent_points = path_info.get("tangent_points", [])
    raw_path = path_info.get("raw_path", [])

    print(f"Planner: {planner_name}")
    print(f"Map: {map_name}")
    print(f"Success: {success}")
    print(f"Planning time: {plan_elapsed:.3f} s")
    print(f"Path length: {path_length:.3f}")
    print(f"Path points: {len(path)}")
    if raw_path:
        print(f"Raw path points: {len(raw_path)}")
    print(f"Tangent points: {len(tangent_points)}")
    print(f"Redundant points: {len(redundant_points)}")

    if "cost" in path_info:
        print(f"Path cost: {float(path_info['cost']):.3f}")
    if "voronoi_start" in path_info and "voronoi_goal" in path_info:
        print(f"Voronoi anchors: start={path_info['voronoi_start']}, goal={path_info['voronoi_goal']}")
    if redundant_points:
        preview = redundant_points[:10]
        suffix = "" if len(redundant_points) <= 10 else f" ... (+{len(redundant_points) - 10} more)"
        print(f"Redundant point list: {preview}{suffix}")


def plot_result(
    map_: Grid,
    planner_name: str,
    map_name: str,
    path: List[Tuple[float, ...]],
    path_info: dict,
    show_tree: bool,
) -> None:
    vis = Visualizer2D()
    vis.plot_grid_map(map_)
    vis.set_title(f"{planner_name} on {map_name}")

    raw_path = path_info.get("raw_path")
    if raw_path and raw_path != path:
        vis.plot_path(raw_path, style="--", color="#999999", linewidth=1.5)

    vis.plot_path(path, style="-", color="green", linewidth=2)

    if path:
        path_world = [map_.map_to_world(point) for point in path]
        path_x, path_y = zip(*path_world)
        vis.ax.scatter(path_x, path_y, c="black", s=10, zorder=55)

    tangent_points = path_info.get("tangent_points", [])
    if tangent_points:
        tangent_world = [map_.map_to_world(point) for point in tangent_points]
        tangent_x, tangent_y = zip(*tangent_world)
        vis.ax.scatter(tangent_x, tangent_y, c="red", s=22, zorder=56)

    voronoi_start = path_info.get("voronoi_start")
    voronoi_goal = path_info.get("voronoi_goal")
    if voronoi_start is not None:
        vx, vy = map_.map_to_world(voronoi_start)
        vis.ax.scatter(vx, vy, c="#ff9900", s=40, marker="s", zorder=57)
    if voronoi_goal is not None:
        vx, vy = map_.map_to_world(voronoi_goal)
        vis.ax.scatter(vx, vy, c="#00aaff", s=40, marker="s", zorder=57)

    expand_tree = path_info.get("expand")
    if show_tree and expand_tree:
        vis.plot_expand_tree(expand_tree)
    vis.savefig("map2D-1-astar.png", dpi=300, bbox_inches="tight")
    # vis.show()
    vis.close()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    start = tuple(args.start)
    goal = tuple(args.goal)
    map_ = prepare_map(args.map_name, start, goal, args.inflate_radius)
    planner = make_planner(args.planner, map_, start, goal)

    plan_start_time = time.perf_counter()
    path, path_info = planner.plan()
    plan_elapsed = time.perf_counter() - plan_start_time

    redundant_points = collect_redundant_points(map_, path)
    print_summary(args.planner, args.map_name, plan_elapsed, path, path_info, redundant_points)

    if not args.no_show:
        plot_result(map_, args.planner, args.map_name, path, path_info, show_tree=not args.no_tree)


if __name__ == "__main__":
    main()

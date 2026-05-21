import argparse
import importlib.util
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, cast

import faiss
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, Node, TYPES
from python_motion_planning.path_planner import RRTStar
from python_motion_planning.path_planner.sample_search.rrt import TreeType
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStarPathInfoType

Point2D = Tuple[float, float]


MAP_FILES = {
    "map2D1": PROJECT_ROOT / "map2D-1.py",
    "map2D2": PROJECT_ROOT / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "map2D-5.py",
}

DEFAULT_CMAP_DICT = {
    TYPES.FREE: "#ffffff",
    TYPES.OBSTACLE: "#000000",
    TYPES.START: "#ff0000",
    TYPES.GOAL: "#1155cc",
    TYPES.INFLATION: "#f6b26b",
    TYPES.EXPAND: "#eeeeee",
    TYPES.CUSTOM: "#bbbbbb",
}


class WindAwareRRTStar2DPathInfoType(RRTStarPathInfoType, total=False):
    raw_path: List[Tuple[float, ...]]
    headwind_cost: float
    crosswind_cost: float
    tailwind_credit: float
    wind_cost: float
    turn_cost: float
    flight_time: float
    length_cost: float
    energy_like_cost: float


class WindAwareRRTStar2D(RRTStar):
    def __init__(
        self,
        *args,
        length_weight: float = 1.0,
        headwind_weight: float = 1.35,
        crosswind_weight: float = 0.85,
        tailwind_credit_weight: float = 0.30,
        cruise_speed: float = 7.0,
        min_ground_speed: float = 1.8,
        tailwind_speed_bonus: float = 0.45,
        headwind_speed_penalty: float = 0.75,
        wind_sample_step: float = 1.0,
        optimize_after_first_success_factor: float = 3.0,
        min_optimize_steps: int = 1200,
        **kwargs,
    ) -> None:
        default_stop = kwargs.pop("stop_func", None)
        super().__init__(*args, stop_func=(default_stop or self._continue_after_first_success), **kwargs)
        self.length_weight = length_weight
        self.headwind_weight = headwind_weight
        self.crosswind_weight = crosswind_weight
        self.tailwind_credit_weight = tailwind_credit_weight
        self.cruise_speed = cruise_speed
        self.min_ground_speed = min_ground_speed
        self.tailwind_speed_bonus = tailwind_speed_bonus
        self.headwind_speed_penalty = headwind_speed_penalty
        self.wind_sample_step = wind_sample_step
        self.optimize_after_first_success_factor = optimize_after_first_success_factor
        self.min_optimize_steps = min_optimize_steps

    def __str__(self) -> str:
        return "RRT* 2D Wind"

    def plan(self):
        if self.map_.dim != 2:
            raise ValueError("WindAwareRRTStar2D requires a 2D Grid map.")

        self.best_results = (
            self.failed_info[0],
            cast(WindAwareRRTStar2DPathInfoType, dict(self.failed_info[1])),
        )

        self._tree = {}
        self._child = self._child.__class__() if self._child is not None else None
        if self._child is None:
            from python_motion_planning.common.utils.child_tree import ChildTree

            self._child = ChildTree()

        start_node = Node(self.start, None, 0, 0)
        self._tree[self.start] = start_node

        if self.use_faiss:
            faiss_index = faiss.IndexFlatL2(self.dim)
            faiss_nodes: List[Node] = []
            self._faiss_add_node(start_node, faiss_index, faiss_nodes)
        else:
            faiss_index = None
            faiss_nodes = None

        i = 0
        first_success_i: Optional[int] = None

        while True:
            if self.stop_func(i, first_success_i, self.max_sample_step):
                break
            i += 1

            node_rand = self._generate_random_node()
            if node_rand.current in self._tree:
                continue

            node_nearest = self._get_nearest_node(self._tree, node_rand, faiss_index, faiss_nodes)
            node_new = self._steer(node_nearest, node_rand)
            if node_new is None:
                continue

            if self.map_.in_collision(
                self.map_.point_float_to_int(node_nearest.current),
                self.map_.point_float_to_int(node_new.current),
            ):
                continue

            near_nodes = self._get_near_nodes(node_new, faiss_index, faiss_nodes)
            min_parent = node_nearest
            min_cost = self._node_path_cost(node_nearest, node_new.current)

            for node in near_nodes:
                if self.map_.in_collision(
                    self.map_.point_float_to_int(node.current),
                    self.map_.point_float_to_int(node_new.current),
                ):
                    continue
                cost = self._node_path_cost(node, node_new.current)
                if cost < min_cost:
                    min_parent = node
                    min_cost = cost

            if self.propagate_cost_to_children:
                self._child.remove(node_new.parent, node_new.current)
                self._child.add(min_parent.current, node_new.current)

            node_new.parent = min_parent.current
            node_new.g = min_cost
            self._tree[node_new.current] = node_new
            if self.use_faiss:
                self._faiss_add_node(node_new, faiss_index, faiss_nodes)

            for node in near_nodes:
                if node.current == min_parent.current:
                    continue
                if self.map_.in_collision(
                    self.map_.point_float_to_int(node.current),
                    self.map_.point_float_to_int(node_new.current),
                ):
                    continue

                new_cost = self._node_path_cost(node_new, node.current)
                if new_cost < node.g:
                    if self.propagate_cost_to_children:
                        self._child.remove(node.parent, node.current)
                        self._child.add(node_new.current, node.current)

                    node.parent = node_new.current
                    node.g = new_cost
                    self._tree[node.current] = node

                    if self.propagate_cost_to_children:
                        self._propagate_wind_costs(node)

            dist_to_goal = self.map_.get_distance(node_new.current, self.goal)
            if dist_to_goal <= self.max_dist:
                if not self.map_.in_collision(
                    self.map_.point_float_to_int(node_new.current),
                    self.map_.point_float_to_int(self.goal),
                ):
                    goal_cost = self._node_path_cost(node_new, self.goal)
                    if self.goal not in self._tree or goal_cost < self._tree[self.goal].g:
                        if node_new.current == self.goal:
                            self._tree[self.goal] = node_new
                        else:
                            self._tree[self.goal] = Node(self.goal, node_new.current, goal_cost, 0)
                        path, info = self._extract_wind_path_info(self._tree)
                        if first_success_i is None:
                            first_success_i = i
                        info["success"] = True
                        info["start"] = self.start
                        info["goal"] = self.goal
                        info["first_success_step"] = first_success_i
                        info["best_step"] = i
                        info["total_step"] = i
                        info["expand"] = self._tree
                        self.best_results = path, info

        best_info = cast(WindAwareRRTStar2DPathInfoType, dict(self.best_results[1]))
        best_info["total_step"] = i
        best_info["expand"] = self._tree
        return self.best_results[0], best_info

    def _continue_after_first_success(self, cur_step: int, first_success_step: Optional[int], max_sample_step: int) -> bool:
        if first_success_step is None:
            return cur_step >= max_sample_step
        budget = max(
            int(first_success_step * self.optimize_after_first_success_factor),
            first_success_step + self.min_optimize_steps,
        )
        return cur_step >= min(max_sample_step, budget)

    def _node_path_cost(self, parent: Node, child_point: Tuple[float, ...]) -> float:
        prev_point = parent.parent if parent.parent is not None else None
        return parent.g + self._edge_cost(parent.current, child_point, prev_point)

    def _edge_cost(
        self,
        from_point: Tuple[float, ...],
        to_point: Tuple[float, ...],
        prev_point: Optional[Tuple[float, ...]] = None,
    ) -> float:
        return self._edge_metrics(from_point, to_point, prev_point)["cost"]

    def _edge_metrics(
        self,
        from_point: Tuple[float, ...],
        to_point: Tuple[float, ...],
        prev_point: Optional[Tuple[float, ...]] = None,
    ) -> Dict[str, float]:
        start = np.asarray(from_point, dtype=float)
        end = np.asarray(to_point, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length <= 1e-9:
            return self._zero_metrics()

        unit_dir = delta / length
        avg_wind = average_wind_along_segment_2d(self.map_, from_point, to_point, sample_step=self.wind_sample_step)
        along_wind = float(np.dot(avg_wind, unit_dir))
        headwind = max(0.0, -along_wind)
        tailwind = max(0.0, along_wind)
        crosswind = float(np.linalg.norm(avg_wind - along_wind * unit_dir))

        length_cost = self.length_weight * length
        headwind_cost = self.headwind_weight * headwind * length
        crosswind_cost = self.crosswind_weight * crosswind * length
        tailwind_credit = self.tailwind_credit_weight * tailwind * length
        wind_cost = headwind_cost + crosswind_cost - tailwind_credit
        energy_like_cost = length_cost + wind_cost
        total_cost = energy_like_cost

        return {
            "length": length,
            "cost": float(total_cost),
            "headwind_cost": float(headwind_cost),
            "crosswind_cost": float(crosswind_cost),
            "tailwind_credit": float(tailwind_credit),
            "wind_cost": float(wind_cost),
            "turn_cost": 0.0,
            "flight_time": 0.0,
            "length_cost": float(length_cost),
            "energy_like_cost": float(energy_like_cost),
        }

    def _propagate_wind_costs(self, node: Node) -> None:
        child_set = self._child[node.current]
        if child_set is None:
            return
        for child in child_set:
            node_child = self._tree.get(child)
            if node_child is None:
                continue
            old_g = node_child.g
            node_child.g = self._node_path_cost(node, node_child.current)
            if not math.isclose(node_child.g, old_g):
                self._propagate_wind_costs(node_child)

    def _extract_wind_path_info(self, closed_list: TreeType):
        node = closed_list.get(self.goal)
        if node is None:
            return [], cast(WindAwareRRTStar2DPathInfoType, dict(self.failed_info[1]))

        path = [node.current]
        totals = self._zero_metrics()
        while node.current != self.start:
            parent = closed_list.get(node.parent)
            if parent is None:
                break
            metrics = self._edge_metrics(parent.current, node.current, parent.parent)
            self._accumulate_metrics(totals, metrics)
            node = parent
            path.append(node.current)
        path.reverse()

        info: WindAwareRRTStar2DPathInfoType = {
            "success": True,
            "start": self.start,
            "goal": self.goal,
            "length": totals["length"],
            "cost": totals["cost"],
            "raw_path": path,
            "headwind_cost": totals["headwind_cost"],
            "crosswind_cost": totals["crosswind_cost"],
            "tailwind_credit": totals["tailwind_credit"],
            "wind_cost": totals["wind_cost"],
            "turn_cost": totals["turn_cost"],
            "flight_time": totals["flight_time"],
            "length_cost": totals["length_cost"],
            "energy_like_cost": totals["energy_like_cost"],
        }
        return path, info

    def _zero_metrics(self) -> Dict[str, float]:
        return {
            "length": 0.0,
            "cost": 0.0,
            "headwind_cost": 0.0,
            "crosswind_cost": 0.0,
            "tailwind_credit": 0.0,
            "wind_cost": 0.0,
            "turn_cost": 0.0,
            "flight_time": 0.0,
            "length_cost": 0.0,
            "energy_like_cost": 0.0,
        }

    def _accumulate_metrics(self, totals: Dict[str, float], metrics: Dict[str, float]) -> None:
        for key in totals:
            totals[key] += float(metrics.get(key, 0.0))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D RRT* wind disturbance comparison demo.")
    parser.add_argument("--map", dest="map_name", default="map2D2", choices=sorted(MAP_FILES.keys()), help="Map preset name.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--start", nargs=2, type=int, metavar=("X", "Y"), default=(5, 5), help="Start point in map frame.")
    parser.add_argument("--goal", nargs=2, type=int, metavar=("X", "Y"), default=(95, 95), help="Goal point in map frame.")
    parser.add_argument("--inflate-radius", type=int, default=0, help="Optional extra obstacle inflation radius.")
    parser.add_argument("--max-sample-step", type=int, default=5000, help="Maximum sampling steps.")
    parser.add_argument("--max-dist", type=float, default=5.0, help="Maximum extension distance.")
    parser.add_argument("--goal-sample-rate", type=float, default=0.05, help="Goal bias for RRT*.")
    parser.add_argument("--rewire-radius", type=float, default=10.0, help="Fixed rewire radius for fair comparison.")
    parser.add_argument("--no-show", action="store_true", help="Do not open the matplotlib window.")
    return parser.parse_args()


def load_map_module(map_name: str):
    map_path = MAP_FILES[map_name]
    module_name = f"demo_map_{map_name}_wind_compare"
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


def configure_wind_field_2d(map_: Grid) -> None:
    bounds = map_.bounds
    x0, x1 = float(bounds[0, 0]), float(bounds[0, 1])
    y0, y1 = float(bounds[1, 0]), float(bounds[1, 1])
    cx = x0 + 0.52 * (x1 - x0)
    cy = y0 + 0.48 * (y1 - y0)
    width = x1 - x0
    height = y1 - y0

    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray((1.2, 0.25), dtype=float)
    map_.wind2d_layers = [
        {
            "bounds": ((x0 + 0.20 * width, x0 + 0.82 * width), (y0 + 0.18 * height, y0 + 0.82 * height)),
            "vector": (0.55, 0.15),
            "label": "Prevailing urban flow",
        },
        {
            "bounds": ((cx - 0.16 * width, cx + 0.16 * width), (cy - 0.15 * height, cy + 0.15 * height)),
            "vector": (-1.85, 0.70),
            "label": "Central disturbed zone",
        },
        {
            "bounds": ((x0 + 0.10 * width, x0 + 0.92 * width), (cy - 0.08 * height, cy + 0.08 * height)),
            "vector": (0.85, 0.0),
            "label": "Main corridor assist",
        },
    ]
    map_.wind2d_metadata = {"default_stride": 10, "speed_unit": "m/s"}


def has_wind_field_2d(map_: Grid) -> bool:
    return bool(getattr(map_, "wind2d_enabled", False))


def wind_at_point_2d(map_: Grid, point: Tuple[float, ...], map_frame: bool = True) -> np.ndarray:
    if not has_wind_field_2d(map_):
        return np.zeros(2, dtype=float)
    point_map = tuple(float(v) for v in (point if map_frame else map_.world_to_map(point, discrete=False)))
    wind = np.asarray(getattr(map_, "wind2d_base", np.zeros(2, dtype=float)), dtype=float).copy()
    for layer in getattr(map_, "wind2d_layers", []):
        if _point_in_box_2d(point_map, layer["bounds"]):
            wind += np.asarray(layer["vector"], dtype=float)
    return wind


def average_wind_along_segment_2d(
    map_: Grid,
    p1: Tuple[float, ...],
    p2: Tuple[float, ...],
    sample_step: float = 1.0,
    map_frame: bool = True,
) -> np.ndarray:
    start = np.asarray(p1 if map_frame else map_.world_to_map(p1, discrete=False), dtype=float)
    end = np.asarray(p2 if map_frame else map_.world_to_map(p2, discrete=False), dtype=float)
    length = float(np.linalg.norm(end - start))
    if length <= 1e-9:
        return wind_at_point_2d(map_, tuple(start.tolist()), map_frame=True)
    steps = max(2, int(math.ceil(length / max(sample_step, 1e-6))))
    winds = []
    for i in range(steps + 1):
        point = start + (end - start) * (i / steps)
        winds.append(wind_at_point_2d(map_, tuple(point.tolist()), map_frame=True))
    return np.mean(np.asarray(winds, dtype=float), axis=0)


def sample_wind_field_2d(map_: Grid, stride: int = 10, min_speed: float = 0.1):
    if not has_wind_field_2d(map_):
        return np.empty((0, 2)), np.empty((0, 2)), np.empty((0,))

    x_bounds = map_.bounds[0]
    y_bounds = map_.bounds[1]
    xs = np.arange(x_bounds[0] + stride * 0.5, x_bounds[1], stride, dtype=float)
    ys = np.arange(y_bounds[0] + stride * 0.5, y_bounds[1], stride, dtype=float)

    points = []
    vectors = []
    speeds = []
    for x in xs:
        for y in ys:
            point_map = map_.world_to_map((x, y), discrete=True)
            if not map_.within_bounds(point_map):
                continue
            if map_.type_map[point_map] != TYPES.FREE:
                continue
            vector = wind_at_point_2d(map_, (x, y), map_frame=False)
            speed = float(np.linalg.norm(vector))
            if speed < min_speed:
                continue
            points.append((x, y))
            vectors.append(vector)
            speeds.append(speed)
    return np.asarray(points), np.asarray(vectors), np.asarray(speeds)


def _point_in_box_2d(point: Tuple[float, float], bounds: Tuple[Tuple[float, float], Tuple[float, float]]) -> bool:
    return bounds[0][0] <= point[0] <= bounds[0][1] and bounds[1][0] <= point[1] <= bounds[1][1]


def make_rrt_star(planner_cls, map_: Grid, start: Tuple[int, int], goal: Tuple[int, int], args: argparse.Namespace):
    return planner_cls(
        map_=map_,
        start=start,
        goal=goal,
        max_sample_step=args.max_sample_step,
        max_dist=args.max_dist,
        goal_sample_rate=args.goal_sample_rate,
        rewire_radius=args.rewire_radius,
    )


def run_planner(label: str, planner, seed: int):
    seed_everything(seed)
    plan_start_time = time.perf_counter()
    path, path_info = planner.plan()
    plan_elapsed = time.perf_counter() - plan_start_time
    print_summary(label, plan_elapsed, path, path_info)
    return path, path_info, plan_elapsed


def print_summary(label: str, plan_elapsed: float, path: List[Tuple[float, ...]], path_info: dict) -> None:
    print(f"\n=== {label} ===")
    print(f"Success: {bool(path_info.get('success', bool(path)))}")
    print(f"Planning time: {plan_elapsed:.3f} s")
    print(f"Path length: {float(path_info.get('length', 0.0)):.3f}")
    print(f"Path cost: {float(path_info.get('cost', 0.0)):.3f}")
    print(f"Path points: {len(path)}")
    if "wind_cost" in path_info:
        print(f"Wind cost: {float(path_info.get('wind_cost', 0.0)):.3f}")
        print(f"Headwind cost: {float(path_info.get('headwind_cost', 0.0)):.3f}")
        print(f"Crosswind cost: {float(path_info.get('crosswind_cost', 0.0)):.3f}")
        print(f"Tailwind credit: {float(path_info.get('tailwind_credit', 0.0)):.3f}")
        print(f"Turn cost: {float(path_info.get('turn_cost', 0.0)):.3f}")
        print(f"Flight time: {float(path_info.get('flight_time', 0.0)):.3f}")


def print_comparison(base_info: dict, wind_info: dict, base_time: float, wind_time: float) -> None:
    print("\n=== Comparison ===")
    print(f"Length delta (wind - baseline): {float(wind_info.get('length', 0.0)) - float(base_info.get('length', 0.0)):.3f}")
    print(f"Cost delta (wind - baseline): {float(wind_info.get('cost', 0.0)) - float(base_info.get('cost', 0.0)):.3f}")
    print(f"Time delta (wind - baseline): {wind_time - base_time:.3f} s")


def plot_grid_map_on_axis(ax, map_: Grid) -> None:
    cmap = mcolors.ListedColormap([DEFAULT_CMAP_DICT[k] for k in DEFAULT_CMAP_DICT])
    norm = mcolors.BoundaryNorm([i for i in range(len(DEFAULT_CMAP_DICT) + 1)], len(DEFAULT_CMAP_DICT))
    ax.imshow(
        np.transpose(map_.type_map.data),
        cmap=cmap,
        norm=norm,
        origin="lower",
        interpolation="nearest",
        extent=[*map_.bounds[0], *map_.bounds[1]],
        zorder=1,
    )
    ax.set_aspect("equal")


def plot_path_on_axis(ax, map_: Grid, path: List[Tuple[float, ...]], color: str, label: str) -> None:
    if not path:
        return
    path_world = np.asarray([map_.map_to_world(point) for point in path], dtype=float)
    ax.plot(path_world[:, 0], path_world[:, 1], "-", color=color, linewidth=2.2, zorder=6, label=label)
    ax.scatter(path_world[:, 0], path_world[:, 1], c=color, s=10, zorder=7)


def plot_expand_tree_on_axis(ax, map_: Grid, expand_tree: Dict[Tuple[float, ...], Node], edge_color: str) -> None:
    for node in expand_tree.values():
        current = map_.map_to_world(node.current)
        ax.scatter(current[0], current[1], c="#8c564b", s=4, zorder=3, alpha=0.75)
        if node.parent is not None:
            parent = map_.map_to_world(node.parent)
            ax.plot([parent[0], current[0]], [parent[1], current[1]], color=edge_color, linewidth=0.55, alpha=0.45, zorder=2)


def plot_wind_field_on_axis(ax, map_: Grid):
    points, vectors, speeds = sample_wind_field_2d(map_, stride=int(getattr(map_, "wind2d_metadata", {}).get("default_stride", 10)))
    if len(points) == 0:
        return None
    return ax.quiver(
        points[:, 0],
        points[:, 1],
        vectors[:, 0],
        vectors[:, 1],
        speeds,
        cmap="viridis",
        angles="xy",
        scale_units="xy",
        scale=0.9,
        width=0.0035,
        alpha=0.82,
        zorder=5,
    )


def plot_comparison(
    baseline_map: Grid,
    wind_map: Grid,
    baseline_path: List[Tuple[float, ...]],
    wind_path: List[Tuple[float, ...]],
    baseline_info: dict,
    wind_info: dict,
    output_name: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)

    plot_grid_map_on_axis(axes[0], baseline_map)
    quiver_left = plot_wind_field_on_axis(axes[0], baseline_map)
    plot_expand_tree_on_axis(axes[0], baseline_map, baseline_info.get("expand", {}), edge_color="#e3a6b8")
    plot_path_on_axis(axes[0], baseline_map, baseline_path, color="#1b9e77", label="Baseline RRT*")
    axes[0].set_title("Baseline RRT*")

    plot_grid_map_on_axis(axes[1], wind_map)
    quiver_right = plot_wind_field_on_axis(axes[1], wind_map)
    plot_expand_tree_on_axis(axes[1], wind_map, wind_info.get("expand", {}), edge_color="#9ecae1")
    plot_path_on_axis(axes[1], wind_map, wind_path, color="#d95f02", label="Wind-aware RRT*")
    axes[1].set_title("Wind-aware RRT*")

    for ax in axes:
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper right")

    quiver = quiver_right if quiver_right is not None else quiver_left
    if quiver is not None:
        cbar = fig.colorbar(quiver, ax=axes, location="right", fraction=0.046, pad=0.04)
        cbar.set_label("Wind speed (2m/s)", rotation=270, labelpad=15)

    fig.suptitle("2D RRT* Comparison", fontsize=14)
    fig.savefig(output_name, dpi=300, bbox_inches="tight")
    return fig


def main() -> None:
    args = parse_args()
    start = tuple(args.start)
    goal = tuple(args.goal)

    baseline_map = prepare_map(args.map_name, start, goal, args.inflate_radius)
    wind_map = prepare_map(args.map_name, start, goal, args.inflate_radius)
    configure_wind_field_2d(baseline_map)
    configure_wind_field_2d(wind_map)

    baseline_planner = make_rrt_star(RRTStar, baseline_map, start, goal, args)
    wind_planner = make_rrt_star(WindAwareRRTStar2D, wind_map, start, goal, args)

    baseline_path, baseline_info, baseline_time = run_planner("Baseline RRT*", baseline_planner, args.seed)
    wind_path, wind_info, wind_time = run_planner("Wind-aware RRT*", wind_planner, args.seed)
    print_comparison(baseline_info, wind_info, baseline_time, wind_time)

    output_name = f"{args.map_name}_rrt_star_wind_compare.png"
    fig = plot_comparison(baseline_map, wind_map, baseline_path, wind_path, baseline_info, wind_info, output_name)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

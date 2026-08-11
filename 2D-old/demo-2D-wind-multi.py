"""
@file: demo-2D-wind-multi.py
@brief: Multi-goal 2D wind-aware RRT* path planning demo.

Usage:
  python demo-2D-wind-multi.py
  python demo-2D-wind-multi.py --map map2D2 --seed 42
  python demo-2D-wind-multi.py --goals 90 90 50 80 20 70
  python demo-2D-wind-multi.py --map map2D1 --goals 80 70 30 85 60 20 --max-sample-step 4000
"""

import argparse
import importlib.util
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind_multi import (
    WindAwareRRTStar2DMulti,
)

Point2D = Tuple[int, int]

# ---------------------------------------------------------------------------
# Map registry
# ---------------------------------------------------------------------------

MAP_FILES = {
    "map2D1": PROJECT_ROOT / "maps" / "2D" / "map2D-1.py",
    "map2D2": PROJECT_ROOT / "maps" / "2D" / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "maps" / "2D" / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "maps" / "2D" / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "maps" / "2D" / "map2D-5.py",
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


# ---------------------------------------------------------------------------
# Wind field helpers (duck-typed 2D wind on Grid)
# ---------------------------------------------------------------------------

def configure_wind_field_2d(map_: Grid) -> None:
    """Apply a representative 2D wind field to *map_*."""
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
            "bounds": ((x0 + 0.20 * width, x0 + 0.82 * width),
                       (y0 + 0.18 * height, y0 + 0.82 * height)),
            "vector": (0.55, 0.15),
            "label": "Prevailing urban flow",
        },
        {
            "bounds": ((cx - 0.16 * width, cx + 0.16 * width),
                       (cy - 0.15 * height, cy + 0.15 * height)),
            "vector": (-1.85, 0.70),
            "label": "Central disturbed zone",
        },
        {
            "bounds": ((x0 + 0.10 * width, x0 + 0.92 * width),
                       (cy - 0.08 * height, cy + 0.08 * height)),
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


def sample_wind_field_2d(map_: Grid, stride: int = 10, min_speed: float = 0.1):
    if not has_wind_field_2d(map_):
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    x_bounds = map_.bounds[0]
    y_bounds = map_.bounds[1]
    xs = np.arange(x_bounds[0] + stride * 0.5, x_bounds[1], stride, dtype=float)
    ys = np.arange(y_bounds[0] + stride * 0.5, y_bounds[1], stride, dtype=float)
    points, vectors, speeds = [], [], []
    for x in xs:
        for y in ys:
            point_map = map_.world_to_map((x, y), discrete=True)
            if not map_.within_bounds(point_map) or map_.type_map[point_map] != TYPES.FREE:
                continue
            vector = wind_at_point_2d(map_, (x, y), map_frame=False)
            speed = float(np.linalg.norm(vector))
            if speed < min_speed:
                continue
            points.append((x, y))
            vectors.append(vector)
            speeds.append(speed)
    return np.asarray(points), np.asarray(vectors), np.asarray(speeds)


def _point_in_box_2d(point: Tuple[float, float],
                     bounds: Tuple[Tuple[float, float], Tuple[float, float]]) -> bool:
    return bounds[0][0] <= point[0] <= bounds[0][1] and bounds[1][0] <= point[1] <= bounds[1][1]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-goal 2D wind-aware RRT* demo.")

    p.add_argument("--map", dest="map_name", default="map2D2",
                   choices=sorted(MAP_FILES.keys()), help="Map preset name.")
    p.add_argument("--seed", type=int, default=0, help="Random seed.")
    p.add_argument("--start", nargs=2, type=int, metavar=("X", "Y"),
                   default=(5, 5), help="Start point in world frame.")
    p.add_argument("--goals", nargs="+", type=int,
                   default=(80, 20, 20, 80, 50, 50),
                   help="Goal points as x1 y1 x2 y2 ... flat list.")
    p.add_argument("--inflate-radius", type=int, default=0,
                   help="Optional extra obstacle inflation.")
    p.add_argument("--max-sample-step", type=int, default=5000,
                   help="Max RRT* steps per pair.")
    p.add_argument("--max-dist", type=float, default=5.0,
                   help="Maximum extension distance per step.")
    p.add_argument("--goal-sample-rate", type=float, default=0.05,
                   help="Goal bias probability.")
    p.add_argument("--rewire-radius", type=float, default=10.0,
                   help="Fixed rewire radius.")
    p.add_argument("--no-tree", action="store_true",
                   help="Hide all sampling trees.")
    p.add_argument("--no-wind-sample", action="store_true",
                   help="Disable wind-aware sampling bias (uniform random).")
    p.add_argument("--no-adaptive", action="store_true",
                   help="Disable gradient-adaptive wind sampling (uniform step).")
    p.add_argument("--no-wind", action="store_true",
                   help="Disable wind field (fall back to geometric TSP).")
    p.add_argument("--no-show", action="store_true",
                   help="Do not open the matplotlib window.")
    p.add_argument("--save", action="store_true",
                   help="Save the figure to a PNG file.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Map loading
# ---------------------------------------------------------------------------

def load_map_module(map_name: str):
    map_path = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location(f"multi_demo_map_{map_name}", map_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load map module from {map_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_map"):
        raise AttributeError(f"{map_path} must define build_map()")
    return module


def prepare_map(map_name: str, start: Point2D, goals: List[Point2D],
                inflate_radius: int, enable_wind: bool) -> Grid:
    map_module = load_map_module(map_name)
    map_ = map_module.build_map()
    if inflate_radius > 0:
        map_.inflate_obstacles(radius=inflate_radius)
    if enable_wind:
        configure_wind_field_2d(map_)
    # Mark start on the type_map for visualization; goals are overlaid
    # in the plot function directly.
    map_.type_map[start] = TYPES.START
    return map_


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def validate_path(map_: Grid, path: List[Tuple[float, ...]]) -> bool:
    if not path:
        return False
    for p in path:
        pm = map_.point_float_to_int(p)
        if not map_.is_expandable(pm):
            return False
    for i in range(len(path) - 1):
        if map_.in_collision(
            map_.point_float_to_int(path[i]),
            map_.point_float_to_int(path[i + 1]),
        ):
            return False
    return True


# ---------------------------------------------------------------------------
# Summary output
# ---------------------------------------------------------------------------

def print_multi_summary(elapsed: float, path: List, info: dict) -> None:
    success = bool(info.get("success", bool(path)))
    goals: list = info.get("goals", [])
    order: list = info.get("tsp_order", [])
    segment_infos: list = info.get("segment_infos", [])

    print("\n" + "=" * 70)
    print("  Wind-Aware RRT* 2D Multi-Goal — Planning Results")
    print("=" * 70)
    print(f"  Success            : {success}")
    print(f"  Total time         : {elapsed:.3f} s")
    print(f"  Pairwise time      : {float(info.get('pairwise_time', 0)):.3f} s")
    print(f"  TSP solver time    : {float(info.get('tsp_time', 0)):.4f} s")
    cached = int(info.get("cached_pair_count", 0))
    planned = int(info.get("pairwise_plan_count", 0))
    print(f"  Pairs planned      : {planned}  (cached: {cached})")

    if order and len(order) >= 2:
        print(f"\n  Optimal visiting order (TSP cost = {float(info.get('tsp_total_cost', 0)):.3f}):")
        names = ["Start"] + [f"G{i+1}" for i in range(len(goals))]
        route_str = "  " + "  ->  ".join(names[idx] for idx in order)
        print(route_str)
        print()

        print(f"  Per-segment breakdown:")
        print(f"  {'Segment':<20s} {'Length':>8s} {'Energy':>8s} {'Headwind':>10s} {'Crosswind':>10s} {'Tailwind':>10s} {'Wind Net':>10s}")
        print(f"  {'-'*18}  {'-'*8} {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
        for si, seg in enumerate(segment_infos):
            frm_idx = order[si]
            to_idx = order[si + 1]
            frm_name = names[frm_idx]
            to_name = names[to_idx]
            label = f"{frm_name} -> {to_name}"
            print(f"  {label:<20s} "
                  f"{float(seg.get('length', 0)):8.2f} "
                  f"{float(seg.get('energy_like_cost', 0)):8.2f} "
                  f"{float(seg.get('headwind_cost', 0)):10.3f} "
                  f"{float(seg.get('crosswind_cost', 0)):10.3f} "
                  f"{float(seg.get('tailwind_credit', 0)):10.3f} "
                  f"{float(seg.get('wind_cost', 0)):10.3f}")

    print(f"\n  Aggregated metrics:")
    print(f"  Path length        : {float(info.get('length', 0)):.3f}")
    print(f"  Total cost         : {float(info.get('cost', 0)):.3f}")
    print(f"  Energy-like cost   : {float(info.get('energy_like_cost', 0)):.3f}")
    print(f"  Headwind cost      : {float(info.get('headwind_cost', 0)):.3f}")
    print(f"  Crosswind cost     : {float(info.get('crosswind_cost', 0)):.3f}")
    print(f"  Tailwind credit    : {float(info.get('tailwind_credit', 0)):.3f}")
    print(f"  Wind cost (net)    : {float(info.get('wind_cost', 0)):.3f}")
    print(f"  Turn cost          : {float(info.get('turn_cost', 0)):.3f}")
    print(f"  Flight time        : {float(info.get('flight_time', 0)):.3f}")
    print(f"  Path points        : {len(path)}")
    if not success:
        print("\n  *** PLANNING FAILED ***")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_multi_result(
    map_: Grid,
    start: Point2D,
    goals: List[Point2D],
    path: List[Tuple[float, ...]],
    info: dict,
    show_tree: bool,
    save_file: Optional[str],
) -> None:
    fig, ax = plt.subplots(figsize=(10, 10), constrained_layout=True)

    # --- grid map ---
    cmap = mcolors.ListedColormap([DEFAULT_CMAP_DICT[k] for k in DEFAULT_CMAP_DICT])
    norm = mcolors.BoundaryNorm(list(range(len(DEFAULT_CMAP_DICT) + 1)), len(DEFAULT_CMAP_DICT))
    ax.imshow(
        np.transpose(map_.type_map.data),
        cmap=cmap, norm=norm, origin="lower", interpolation="nearest",
        extent=[*map_.bounds[0], *map_.bounds[1]], zorder=1,
    )
    ax.set_aspect("equal")

    # --- wind field ---
    points_w, vectors_w, speeds_w = sample_wind_field_2d(map_)
    quiver = None
    if len(points_w) > 0:
        quiver = ax.quiver(
            points_w[:, 0], points_w[:, 1],
            vectors_w[:, 0], vectors_w[:, 1],
            speeds_w, cmap="viridis", angles="xy", scale_units="xy",
            scale=0.9, width=0.0035, alpha=0.82, zorder=5,
        )
        cbar = fig.colorbar(quiver, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Wind speed (m/s)")

    # --- sampling trees (one colour per segment, overlaid) ---
    if show_tree:
        segment_infos: list = info.get("segment_infos", [])
        if segment_infos:
            seg_count = len(segment_infos)
            tree_colors = plt.cm.tab10(np.linspace(0, 1, max(1, seg_count)))
            for si, seg_info in enumerate(segment_infos):
                expand = seg_info.get("expand", {})
                if not expand:
                    continue
                edge_c = tree_colors[si % len(tree_colors)]
                node_c = mcolors.to_rgba(edge_c, alpha=0.55)
                for node in expand.values():
                    cur_w = map_.map_to_world(node.current)
                    ax.scatter(cur_w[0], cur_w[1], c=[node_c], s=2.5, zorder=3)
                    if node.parent is not None:
                        par_w = map_.map_to_world(node.parent)
                        ax.plot([par_w[0], cur_w[0]], [par_w[1], cur_w[1]],
                                color=edge_c, linewidth=0.35, alpha=0.25, zorder=2)

    # --- concatenated path with per-segment color gradient ---
    segment_infos: list = info.get("segment_infos", [])
    order: list = info.get("tsp_order", [])
    if path and segment_infos:
        colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(segment_infos))))
        path_world = np.asarray([map_.map_to_world(p) for p in path], dtype=float)
        # Draw full path outline
        ax.plot(path_world[:, 0], path_world[:, 1], "-", color="#333333",
                linewidth=3.5, zorder=6, alpha=0.5)

        # Draw each segment in its own colour
        cursor = 0
        for si, seg_info in enumerate(segment_infos):
            seg_path_raw = seg_info.get("optimized_path", seg_info.get("raw_path", []))
            seg_len = max(1, len(seg_path_raw))
            seg_world = np.asarray([map_.map_to_world(p) for p in seg_path_raw], dtype=float)
            ax.plot(seg_world[:, 0], seg_world[:, 1], "-", color=colors[si % len(colors)],
                    linewidth=2.2, zorder=7,
                    label=f"Seg {si + 1}" if order and si < len(order) - 1 else None)
            cursor += seg_len

    # --- goal markers with visit-order labels ---
    if order and len(order) >= 2:
        names = ["Start"] + [f"G{i}" for i in range(1, len(goals) + 1)]
        for visit_seq, idx in enumerate(order):
            pt = map_.map_to_world(info["start"] if idx == 0 else goals[idx - 1])
            color = "#ff0000" if idx == 0 else "#1155cc"
            size = 160 if idx == 0 else 120
            marker = "s" if idx == 0 else "o"
            ax.scatter(pt[0], pt[1], c=color, s=size, marker=marker,
                       zorder=9, edgecolors="white", linewidths=1.2)
            label = f"{names[idx]} [{visit_seq + 1}]"
            offset = 2.5
            ax.annotate(label, (pt[0] + offset, pt[1] + offset),
                        fontsize=9, fontweight="bold", zorder=10,
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85))
    else:
        # Fallback: just show start and goals
        ax.scatter(*map_.map_to_world(start), c="#ff0000", s=160, marker="s",
                   zorder=9, edgecolors="white", linewidths=1.2)
        for gi, g in enumerate(goals):
            ax.scatter(*map_.map_to_world(g), c="#1155cc", s=120, marker="o",
                       zorder=9, edgecolors="white", linewidths=1.2)
            ax.annotate(f"G{gi + 1}", map_.map_to_world(g) + np.array([2.5, 2.5]),
                        fontsize=9, fontweight="bold", zorder=10)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"Wind-Aware RRT* Multi-Goal  ({len(goals)} goals, "
                 f"L={float(info.get('length', 0)):.1f}, "
                 f"E={float(info.get('energy_like_cost', 0)):.1f})")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", fontsize=8)

    if save_file:
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_file}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    start = tuple(args.start)

    goals_flat = args.goals
    if len(goals_flat) < 2 or len(goals_flat) % 2 != 0:
        sys.exit("Error: --goals requires an even number of coordinates (pairs of x,y).")
    goals = [(goals_flat[i], goals_flat[i + 1]) for i in range(0, len(goals_flat), 2)]

    # Validate that goals are distinct
    unique_goals: List[Point2D] = []
    for g in goals:
        if g not in unique_goals:
            unique_goals.append(g)
    if len(unique_goals) < len(goals):
        print(f"Note: {len(goals) - len(unique_goals)} duplicate goal(s) removed.")
    goals = unique_goals

    print(f"\nMap: {args.map_name}  |  Seed: {args.seed}")
    print(f"Start: {start}")
    print(f"Goals ({len(goals)}): {goals}")
    print(f"Wind: {'OFF' if args.no_wind else 'ON'}")

    # Prepare map
    map_ = prepare_map(args.map_name, start, goals, args.inflate_radius,
                       enable_wind=not args.no_wind)

    # Validate goals are in free space
    for gi, g in enumerate(goals):
        gp = map_.point_float_to_int(g)
        if not map_.within_bounds(gp) or not map_.is_expandable(gp):
            print(f"Warning: Goal {gi + 1} {g} is in collision or out of bounds.")

    # Build planner and run
    planner = WindAwareRRTStar2DMulti(
        map_=map_,
        start=start,
        goals=goals,
        max_sample_step=args.max_sample_step,
        max_dist=args.max_dist,
        goal_sample_rate=args.goal_sample_rate,
        rewire_radius=args.rewire_radius,
        use_wind_aware_sample=not args.no_wind_sample,
        use_adaptive_wind_sampling=not args.no_adaptive,
    )

    print(f"\nPlanning route through {len(goals)} goal(s) ...")
    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0

    info_dict = dict(info) if not isinstance(info, dict) else info
    path_valid = validate_path(map_, path)

    print_multi_summary(elapsed, path, info_dict)

    if not path_valid and path:
        print("WARNING: Path has collisions or out-of-bounds points!")

    if not args.no_show or args.save:
        save_file = f"{args.map_name}_wind_multi_{len(goals)}goals.png" if args.save else None
        plot_multi_result(map_, start, goals, path, info_dict,
                          show_tree=not args.no_tree, save_file=save_file)

    if not args.no_show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()

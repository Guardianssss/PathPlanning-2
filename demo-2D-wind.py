"""
@file: demo-2D-wind.py
@brief: 2D wind-aware RRT* path planning demo (single planner).

Usage:
  python demo-2D-wind.py
  python demo-2D-wind.py --map map2D2 --seed 42
  python demo-2D-wind.py --map map2D2 --start 5 5 --goal 95 95 --max-sample-step 3000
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

from python_motion_planning.common import Grid, TYPES, Visualizer2D
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D

Point2D = Tuple[int, int]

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


# ---------------------------------------------------------------------------
# 2D wind field configuration (same model as map2D-2-wind.py)
# ---------------------------------------------------------------------------

def configure_wind_field(map_: Grid) -> None:
    bounds = map_.bounds
    x0, x1 = float(bounds[0, 0]), float(bounds[0, 1])
    y0, y1 = float(bounds[1, 0]), float(bounds[1, 1])
    cx = x0 + 0.52 * (x1 - x0)
    cy = y0 + 0.48 * (y1 - y0)
    w = x1 - x0
    h = y1 - y0

    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray((1.2, 0.25), dtype=float)
    map_.wind2d_layers = [
        {
            "bounds": ((x0 + 0.20 * w, x0 + 0.82 * w), (y0 + 0.18 * h, y0 + 0.82 * h)),
            "vector": (0.55, 0.15),
            "label": "Prevailing urban flow",
        },
        {
            "bounds": ((cx - 0.16 * w, cx + 0.16 * w), (cy - 0.15 * h, cy + 0.15 * h)),
            "vector": (-1.85, 0.70),
            "label": "Central disturbed zone",
        },
        {
            "bounds": ((x0 + 0.10 * w, x0 + 0.92 * w), (cy - 0.08 * h, cy + 0.08 * h)),
            "vector": (0.85, 0.0),
            "label": "Main corridor assist",
        },
    ]
    map_.wind2d_metadata = {"default_stride": 10, "speed_unit": "m/s"}


def sample_wind_field(map_: Grid, stride: int = 10, min_speed: float = 0.1):
    if not getattr(map_, "wind2d_enabled", False):
        return np.empty((0, 2)), np.empty((0, 2)), np.empty((0,))
    xs = np.arange(map_.bounds[0, 0] + stride * 0.5, map_.bounds[0, 1], stride, dtype=float)
    ys = np.arange(map_.bounds[1, 0] + stride * 0.5, map_.bounds[1, 1], stride, dtype=float)
    pts, vecs, spds = [], [], []
    for x in xs:
        for y in ys:
            pm = map_.world_to_map((x, y), discrete=True)
            if not map_.within_bounds(pm) or map_.type_map[pm] != TYPES.FREE:
                continue
            v = _wind_at_point(map_, (x, y), map_frame=False)
            sp = float(np.linalg.norm(v))
            if sp < min_speed:
                continue
            pts.append((x, y))
            vecs.append(v)
            spds.append(sp)
    return np.asarray(pts), np.asarray(vecs), np.asarray(spds)


def _wind_at_point(map_: Grid, point, map_frame: bool = True) -> np.ndarray:
    pm = tuple(float(v) for v in (point if map_frame else map_.world_to_map(point, discrete=False)))
    wind = np.asarray(getattr(map_, "wind2d_base", np.zeros(2, dtype=float)), dtype=float).copy()
    for layer in getattr(map_, "wind2d_layers", []):
        b = layer["bounds"]
        if b[0][0] <= pm[0] <= b[0][1] and b[1][0] <= pm[1] <= b[1][1]:
            wind += np.asarray(layer["vector"], dtype=float)
    return wind


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2D wind-aware RRT* path planning demo.")

    # Map & problem
    p.add_argument("--map", dest="map_name", default="map2D2", choices=sorted(MAP_FILES.keys()))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", nargs=2, type=int, metavar=("X", "Y"), default=(5, 5))
    p.add_argument("--goal", nargs=2, type=int, metavar=("X", "Y"), default=(95, 95))
    p.add_argument("--inflate-radius", type=int, default=0)

    # Sampling budget
    p.add_argument("--max-sample-step", type=int, default=5000)
    p.add_argument("--max-dist", type=float, default=5.0)
    p.add_argument("--goal-sample-rate", type=float, default=0.05)
    p.add_argument("--rewire-radius", type=float, default=10.0)

    # Wind cost weights
    p.add_argument("--length-weight", type=float, default=1.0)
    p.add_argument("--headwind-weight", type=float, default=1.35)
    p.add_argument("--crosswind-weight", type=float, default=0.85)
    p.add_argument("--tailwind-credit-weight", type=float, default=0.30)
    p.add_argument("--turn-weight", type=float, default=0.25)

    # Flight dynamics
    p.add_argument("--cruise-speed", type=float, default=7.0)
    p.add_argument("--min-ground-speed", type=float, default=1.8)
    p.add_argument("--tailwind-speed-bonus", type=float, default=0.45)
    p.add_argument("--headwind-speed-penalty", type=float, default=0.75)

    # Innovation parameters
    p.add_argument("--wind-aware-sample-rate", type=float, default=0.35)
    p.add_argument("--use-nn-guided-sample", action="store_true",
                   help="Enable neural-guided sampling heatmap.")
    p.add_argument("--nn-guided-sample-rate", type=float, default=0.35)
    p.add_argument("--nn-model-path", type=str, default=None,
                   help="PyTorch CNN checkpoint (.pt/.pth) for neural-guided sampling.")
    p.add_argument("--nn-device", type=str, default="cpu",
                   help="Device for PyTorch CNN inference, e.g. cpu or cuda.")
    p.add_argument("--wind-base-step", type=float, default=2.0)
    p.add_argument("--wind-gradient-threshold", type=float, default=0.40)
    p.add_argument("--wind-max-refine-depth", type=int, default=4)
    p.add_argument("--no-post-optimize", dest="post_optimize", action="store_false", default=True)

    # Visualization
    p.add_argument("--no-tree", action="store_true")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--no-wind-field", dest="show_wind_field", action="store_false", default=True)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_map_module(map_name: str):
    map_path = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location(f"demo_2d_wind_{map_name}", map_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load map module from {map_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build_map"):
        raise AttributeError(f"{map_path} must define build_map()")
    return mod


def prepare_map(map_name: str, start: Point2D, goal: Point2D, inflate_radius: int) -> Grid:
    mod = load_map_module(map_name)
    map_ = mod.build_map()
    if inflate_radius > 0:
        map_.inflate_obstacles(radius=inflate_radius)
    map_.type_map[start] = TYPES.START
    map_.type_map[goal] = TYPES.GOAL
    configure_wind_field(map_)
    return map_


def print_summary(
    planner_name: str,
    map_name: str,
    elapsed: float,
    path: List[Tuple[float, ...]],
    info: dict,
) -> None:
    raw_path = info.get("raw_path", [])
    optimized_path = info.get("optimized_path", [])

    print(f"Planner : {planner_name}")
    print(f"Map     : {map_name}")
    print(f"Success : {bool(info.get('success', bool(path)))}")
    print(f"Planning time : {elapsed:.3f} s")
    print(f"Path length   : {float(info.get('length', 0.0)):.3f}")
    print(f"Total cost    : {float(info.get('cost', 0.0)):.3f}")
    print(f"Path points   : {len(optimized_path or path)}")
    if raw_path:
        print(f"Raw points    : {len(raw_path)}")
    if info.get("post_optimized"):
        print(f"Post-optimized: True")
    for label, key in [
        ("Headwind cost", "headwind_cost"),
        ("Crosswind cost", "crosswind_cost"),
        ("Tailwind credit", "tailwind_credit"),
        ("Wind cost", "wind_cost"),
        ("Turn cost", "turn_cost"),
        ("Energy-like cost", "energy_like_cost"),
    ]:
        if key in info:
            print(f"{label:<14} : {float(info[key]):.3f}")
    if "wind_samples_saved" in info:
        print(f"Wind queries saved (vs uniform) : {info['wind_samples_saved']}")
    if "nn_model_source" in info:
        print(f"NN sampling source           : {info['nn_model_source']}")
    if "nn_heatmap_entropy" in info:
        print(f"NN heatmap entropy           : {float(info['nn_heatmap_entropy']):.3f}")
    if "nn_peak_probability" in info:
        print(f"NN peak probability          : {float(info['nn_peak_probability']):.6f}")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_result(
    map_: Grid,
    planner_name: str,
    map_name: str,
    path: List[Tuple[float, ...]],
    info: dict,
    show_tree: bool,
    show_wind: bool,
) -> None:
    """Plot planning result with wind field and paths."""
    vis = Visualizer2D(cmap_dict=DEFAULT_CMAP_DICT)
    vis.plot_grid_map(map_)
    vis.set_title(f"{planner_name} on {map_name}")

    # Expand tree (zorder 30/40 inside the method, above grid at 10)
    if show_tree and info.get("expand"):
        vis.plot_expand_tree(info["expand"])

    # Wind field quiver — must be above grid (zorder=10) and below path (zorder=50)
    if show_wind:
        pts, vecs, spds = sample_wind_field(map_, stride=10)
        if len(pts) > 0:
            q = vis.ax.quiver(
                pts[:, 0], pts[:, 1], vecs[:, 0], vecs[:, 1], spds,
                cmap="viridis", angles="xy", scale_units="xy", scale=0.9,
                width=0.004, alpha=0.8, zorder=15,
            )
            cbar = vis.fig.colorbar(q, ax=vis.ax, fraction=0.04, pad=0.03)
            cbar.set_label("Wind speed (m/s)")

    raw_path = info.get("raw_path", [])
    optimized_path = info.get("optimized_path", [])
    final_path = optimized_path if optimized_path else path

    # Debug: Print path information
    print(f"\n[DEBUG] Path visualization:")
    print(f"  raw_path length: {len(raw_path)}")
    print(f"  optimized_path length: {len(optimized_path)}")
    print(f"  final_path length: {len(final_path)}")
    if final_path and len(final_path) > 0:
        print(f"  final_path[0]: {final_path[0]}")
        print(f"  final_path[-1]: {final_path[-1]}")

    # Raw path (grey dashed) — only when different from final
    if raw_path and len(raw_path) > 0 and raw_path != final_path:
        print(f"  Plotting raw path with {len(raw_path)} points")
        vis.plot_path(raw_path, style="--", color="#999999", linewidth=1.5, label="Raw path", map_frame=True)

    # Final path (green solid) - map_frame=True because path is in map coordinates
    if final_path and len(final_path) > 0:
        print(f"  Plotting final path with {len(final_path)} points")
        vis.plot_path(final_path, style="-", color="#13ae00", linewidth=2.5, label="Optimized path", map_frame=True)
        # Scatter points on top of the line
        pw = np.asarray([map_.map_to_world(p) for p in final_path], dtype=float)
        vis.ax.scatter(pw[:, 0], pw[:, 1], c="#000000", s=15,
                       zorder=60, edgecolors="white", linewidths=0.5)

    handles, labels = vis.ax.get_legend_handles_labels()
    if handles:
        vis.ax.legend(loc="upper right", fontsize=9)

    vis.fig.tight_layout()
    vis.show()
    vis.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    start = tuple(args.start)
    goal = tuple(args.goal)

    map_ = prepare_map(args.map_name, start, goal, args.inflate_radius)

    planner = WindAwareRRTStar2D(
        map_=map_,
        start=start,
        goal=goal,
        max_sample_step=args.max_sample_step,
        max_dist=args.max_dist,
        goal_sample_rate=args.goal_sample_rate,
        rewire_radius=args.rewire_radius,
        length_weight=args.length_weight,
        headwind_weight=args.headwind_weight,
        crosswind_weight=args.crosswind_weight,
        tailwind_credit_weight=args.tailwind_credit_weight,
        turn_weight=args.turn_weight,
        cruise_speed=args.cruise_speed,
        min_ground_speed=args.min_ground_speed,
        tailwind_speed_bonus=args.tailwind_speed_bonus,
        headwind_speed_penalty=args.headwind_speed_penalty,
        wind_aware_sample_rate=args.wind_aware_sample_rate,
        use_nn_guided_sample=args.use_nn_guided_sample,
        nn_guided_sample_rate=args.nn_guided_sample_rate,
        nn_model_path=args.nn_model_path,
        nn_device=args.nn_device,
        wind_base_step=args.wind_base_step,
        wind_gradient_threshold=args.wind_gradient_threshold,
        wind_max_refine_depth=args.wind_max_refine_depth,
        post_optimize=args.post_optimize,
    )

    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0

    print_summary(str(planner), args.map_name, elapsed, path, dict(info))

    if not args.no_show:
        plot_result(map_, str(planner), args.map_name, path, dict(info),
                    show_tree=not args.no_tree, show_wind=args.show_wind_field)


if __name__ == "__main__":
    main()

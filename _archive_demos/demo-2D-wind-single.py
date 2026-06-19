"""
@file: demo-2D-wind-single.py
@brief: Simple 2D wind-aware RRT* path planning demo (single planner, clean visualization).

Usage:
  python demo-2D-wind-single.py
  python demo-2D-wind-single.py --map map2D2 --seed 42
  python demo-2D-wind-single.py --map map2D1 --start 10 10 --goal 90 90
"""

import argparse
import importlib.util
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D

Point2D = Tuple[int, int]

MAP_FILES = {
    "map2D1": PROJECT_ROOT / "map2D-1.py",
    "map2D2": PROJECT_ROOT / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "map2D-5.py",
}


# ---------------------------------------------------------------------------
# Wind field configuration
# ---------------------------------------------------------------------------

def configure_wind_field(map_: Grid) -> None:
    """Configure a realistic 2D wind field with multiple layers."""
    bounds = map_.bounds
    x0, x1 = float(bounds[0, 0]), float(bounds[0, 1])
    y0, y1 = float(bounds[1, 0]), float(bounds[1, 1])
    cx = x0 + 0.52 * (x1 - x0)
    cy = y0 + 0.48 * (y1 - y0)
    w, h = x1 - x0, y1 - y0

    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray((1.2, 0.25), dtype=float)
    map_.wind2d_layers = [
        {
            "bounds": ((x0 + 0.20 * w, x0 + 0.82 * w), (y0 + 0.18 * h, y0 + 0.82 * h)),
            "vector": (0.55, 0.15),
            "label": "Urban flow",
        },
        {
            "bounds": ((cx - 0.16 * w, cx + 0.16 * w), (cy - 0.15 * h, cy + 0.15 * h)),
            "vector": (-1.85, 0.70),
            "label": "Disturbed zone",
        },
        {
            "bounds": ((x0 + 0.10 * w, x0 + 0.92 * w), (cy - 0.08 * h, cy + 0.08 * h)),
            "vector": (0.85, 0.0),
            "label": "Corridor assist",
        },
    ]


def get_wind_at_point(map_: Grid, point, map_frame: bool = True) -> np.ndarray:
    """Get wind vector at a specific point."""
    pm = tuple(float(v) for v in (point if map_frame else map_.world_to_map(point, discrete=False)))
    wind = np.asarray(getattr(map_, "wind2d_base", np.zeros(2, dtype=float)), dtype=float).copy()
    for layer in getattr(map_, "wind2d_layers", []):
        b = layer["bounds"]
        if b[0][0] <= pm[0] <= b[0][1] and b[1][0] <= pm[1] <= b[1][1]:
            wind += np.asarray(layer["vector"], dtype=float)
    return wind


def sample_wind_field(map_: Grid, stride: int = 10):
    """Sample wind field for visualization."""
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
            v = get_wind_at_point(map_, (x, y), map_frame=False)
            sp = float(np.linalg.norm(v))
            if sp < 0.1:
                continue
            pts.append((x, y))
            vecs.append(v)
            spds.append(sp)
    
    return np.asarray(pts), np.asarray(vecs), np.asarray(spds)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2D wind-aware RRT* demo (single planner).")
    p.add_argument("--map", dest="map_name", default="map2D2", choices=sorted(MAP_FILES.keys()))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", nargs=2, type=int, metavar=("X", "Y"), default=(5, 5))
    p.add_argument("--goal", nargs=2, type=int, metavar=("X", "Y"), default=(95, 95))
    p.add_argument("--inflate-radius", type=int, default=0)
    p.add_argument("--max-sample-step", type=int, default=5000)
    p.add_argument("--max-dist", type=float, default=5.0)
    p.add_argument("--no-tree", action="store_true", help="Hide sampling tree")
    p.add_argument("--no-show", action="store_true", help="Don't display plot")
    p.add_argument("--save", action="store_true", help="Save plot to file")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_map_module(map_name: str):
    map_path = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location(f"map_{map_name}", map_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load map from {map_path}")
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


def print_summary(elapsed: float, path: List, info: dict) -> None:
    print("\n" + "=" * 60)
    print("Wind-Aware RRT* 2D - Planning Results")
    print("=" * 60)
    print(f"Success          : {bool(info.get('success', bool(path)))}")
    print(f"Planning time    : {elapsed:.3f} s")
    print(f"Path length      : {float(info.get('length', 0.0)):.3f}")
    print(f"Total cost       : {float(info.get('cost', 0.0)):.3f}")
    print(f"Path points      : {len(info.get('optimized_path', path))}")
    
    if info.get("raw_path"):
        print(f"Raw points       : {len(info['raw_path'])}")
    if info.get("post_optimized"):
        print(f"Post-optimized   : True")
    
    print(f"\nCost Breakdown:")
    print(f"  Headwind       : {float(info.get('headwind_cost', 0.0)):.3f}")
    print(f"  Crosswind      : {float(info.get('crosswind_cost', 0.0)):.3f}")
    print(f"  Tailwind credit: {float(info.get('tailwind_credit', 0.0)):.3f}")
    print(f"  Wind cost      : {float(info.get('wind_cost', 0.0)):.3f}")
    print(f"  Turn cost      : {float(info.get('turn_cost', 0.0)):.3f}")
    
    if "wind_samples_saved" in info:
        print(f"\nWind queries saved: {info['wind_samples_saved']}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_result(
    map_: Grid,
    path: List,
    info: dict,
    show_tree: bool,
    save_file: str = None,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 1. Plot grid map
    type_map = map_.type_map.data
    colors = {
        TYPES.FREE: "#ffffff",
        TYPES.OBSTACLE: "#000000",
        TYPES.START: "#ff0000",
        TYPES.GOAL: "#1155cc",
    }
    
    # Create RGB image
    img = np.zeros((*type_map.shape, 3), dtype=float)
    for type_val, color in colors.items():
        mask = (type_map == type_val)
        rgb = tuple(int(color[i:i+2], 16) / 255.0 for i in (1, 3, 5))
        for c in range(3):
            img[:, :, c][mask] = rgb[c]
    
    ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower",
              extent=[*map_.bounds[0], *map_.bounds[1]], zorder=1)
    
    # 2. Plot wind field
    pts, vecs, spds = sample_wind_field(map_, stride=10)
    if len(pts) > 0:
        q = ax.quiver(
            pts[:, 0], pts[:, 1], vecs[:, 0], vecs[:, 1], spds,
            cmap="viridis", angles="xy", scale_units="xy", scale=0.9,
            width=0.004, alpha=0.75, zorder=5,
        )
        cbar = fig.colorbar(q, ax=ax, fraction=0.04, pad=0.03)
        cbar.set_label("Wind speed (m/s)", fontsize=10)
    
    # 3. Plot sampling tree
    if show_tree and info.get("expand"):
        expand = info["expand"]
        for node in expand.values():
            c = map_.map_to_world(node.current)
            ax.scatter(c[0], c[1], c="#8c564b", s=2, zorder=3, alpha=0.5)
            if node.parent is not None:
                p = map_.map_to_world(node.parent)
                ax.plot([p[0], c[0]], [p[1], c[1]], color="#d9a6b8", 
                       linewidth=0.3, alpha=0.3, zorder=2)
    
    # 4. Plot raw path (if exists)
    raw_path = info.get("raw_path")
    if raw_path and len(raw_path) > 0:
        raw_world = np.asarray([map_.map_to_world(p) for p in raw_path], dtype=float)
        ax.plot(raw_world[:, 0], raw_world[:, 1], "--", 
               color="#999999", linewidth=2.0, alpha=0.6, zorder=8, label="Raw path")
    
    # 5. Plot final optimized path
    final_path = info.get("optimized_path") or path
    if final_path and len(final_path) > 0:
        pw = np.asarray([map_.map_to_world(p) for p in final_path], dtype=float)
        ax.plot(pw[:, 0], pw[:, 1], "-", color="#13ae00", 
               linewidth=3.0, zorder=9, label="Final path")
        ax.scatter(pw[:, 0], pw[:, 1], c="#000000", s=20, zorder=10, edgecolors="white", linewidths=0.5)
        
        # Mark start and goal
        ax.scatter(pw[0, 0], pw[0, 1], c="#ff0000", s=150, marker="*", 
                  zorder=11, edgecolors="white", linewidths=1.5, label="Start")
        ax.scatter(pw[-1, 0], pw[-1, 1], c="#1155cc", s=150, marker="*", 
                  zorder=11, edgecolors="white", linewidths=1.5, label="Goal")
    
    ax.set_xlabel("X", fontsize=11)
    ax.set_ylabel("Y", fontsize=11)
    ax.set_title("Wind-Aware RRT* 2D Path Planning", fontsize=13, fontweight="bold")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.2, linestyle="--", linewidth=0.5)
    
    fig.tight_layout()
    
    if save_file:
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"\n✓ Plot saved to: {save_file}")
    
    plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    start = tuple(args.start)
    goal = tuple(args.goal)

    # Prepare map with wind field
    map_ = prepare_map(args.map_name, start, goal, args.inflate_radius)

    # Create planner
    planner = WindAwareRRTStar2D(
        map_=map_,
        start=start,
        goal=goal,
        max_sample_step=args.max_sample_step,
        max_dist=args.max_dist,
        goal_sample_rate=0.05,
        rewire_radius=10.0,
        wind_aware_sample_rate=0.35,
        wind_base_step=2.0,
        post_optimize=True,
    )

    # Plan
    print(f"\n🚀 Planning with Wind-Aware RRT* 2D...")
    print(f"   Map: {args.map_name}")
    print(f"   Start: {start}")
    print(f"   Goal: {goal}")
    print(f"   Max steps: {args.max_sample_step}")
    
    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0

    # Print results
    print_summary(elapsed, path, dict(info))

    # Visualize
    if not args.no_show:
        save_file = f"{args.map_name}_wind_aware_rrt_star.png" if args.save else None
        plot_result(map_, path, dict(info), show_tree=not args.no_tree, save_file=save_file)


if __name__ == "__main__":
    main()

"""
@file: demo-2D-wind-gnn-compare.py
@brief: Three-panel comparison -- Favorability vs PatchCNN v7 vs GNN guided sampling.

Left:   Favorability (linear bias)
Center: PatchCNN v7 (local 25x25 patch scoring)
Right:  GNN (global tree graph attention)

Usage:
  python demo-2D-wind-gnn-compare.py --map map2D2 --seed 42 --save --no-show
  python demo-2D-wind-gnn-compare.py --gnn-model models/gnn_rrt_v1.pt
"""

import argparse
import importlib.util
import random
import sys
import time
from pathlib import Path
from typing import Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.visualizer.wind_quiver import plot_wind_quiver
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import (
    WindAwareRRTStar2D,
)

Point2D = Tuple[int, int]

MAP_FILES = {
    "map2D2": PROJECT_ROOT / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "map2D-5.py",
}

DEFAULT_GNN_MODEL = str(PROJECT_ROOT / "models" / "gnn_rrt_v1.pt")
DEFAULT_PATCH_MODEL = str(PROJECT_ROOT / "models" / "patch_cnn_v7.pt")


# ---------------------------------------------------------------------------
# Wind helpers
# ---------------------------------------------------------------------------

def configure_wind_field(map_: Grid) -> None:
    bounds = map_.bounds
    x0, x1 = float(bounds[0, 0]), float(bounds[0, 1])
    y0, y1 = float(bounds[1, 0]), float(bounds[1, 1])
    cx, cy = x0 + 0.52 * (x1 - x0), y0 + 0.48 * (y1 - y0)
    w, h = x1 - x0, y1 - y0
    W, H = int(map_.shape[0]), int(map_.shape[1])
    base_wx, base_wy = 1.2, 0.25
    wx = np.full((W, H), base_wx, dtype=np.float32)
    wy = np.full((W, H), base_wy, dtype=np.float32)
    layers = [
        {"bounds": ((x0 + 0.20 * w, x0 + 0.82 * w), (y0 + 0.18 * h, y0 + 0.82 * h)),
         "vector": (0.55, 0.15)},
        {"bounds": ((cx - 0.16 * w, cx + 0.16 * w), (cy - 0.15 * h, cy + 0.15 * h)),
         "vector": (-1.85, 0.70)},
        {"bounds": ((x0 + 0.10 * w, x0 + 0.92 * w), (cy - 0.08 * h, cy + 0.08 * h)),
         "vector": (0.85, 0.0)},
    ]
    for ix in range(W):
        for iy in range(H):
            for layer in layers:
                bx, by = layer["bounds"]
                if bx[0] <= ix <= bx[1] and by[0] <= iy <= by[1]:
                    wx[ix, iy] += layer["vector"][0]
                    wy[ix, iy] += layer["vector"][1]
    map_.set_dense_wind_2d(wx, wy)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

CMAP = {
    TYPES.FREE: "#fafafa", TYPES.OBSTACLE: "#2d2d2d",
    TYPES.START: "#e63946", TYPES.GOAL: "#1d3557",
    TYPES.INFLATION: "#e0e0e0", TYPES.EXPAND: "#f0f0f0",
    TYPES.CUSTOM: "#cccccc",
}


def plot_panel(ax, map_, path, tree, title):
    cm = mcolors.ListedColormap([CMAP[k] for k in CMAP])
    no = mcolors.BoundaryNorm(list(range(len(CMAP) + 1)), len(CMAP))
    ax.imshow(np.transpose(map_.type_map.data), cmap=cm, norm=no,
              origin="lower", interpolation="nearest",
              extent=[*map_.bounds[0], *map_.bounds[1]], zorder=1)
    ax.set_aspect("equal")

    # Wind quiver
    plot_wind_quiver(ax, map_, stride=5, min_speed=0.5)

    for node in tree.values():
        if node.parent is not None:
            pw = map_.map_to_world(node.parent)
            cw = map_.map_to_world(node.current)
            ax.plot([pw[0], cw[0]], [pw[1], cw[1]],
                    color="#4575b4", linewidth=0.30, alpha=0.45, zorder=4)
    for node in tree.values():
        cw = map_.map_to_world(node.current)
        ax.scatter(cw[0], cw[1], c="#4575b4", s=2.0, zorder=5, alpha=0.50)

    if path:
        pw = np.asarray([map_.map_to_world(p) for p in path])
        ax.plot(pw[:, 0], pw[:, 1], "-", color="#d73027", linewidth=3.2, zorder=7)

    start = tuple(path[0]) if path else (5, 5)
    goal = tuple(path[-1]) if path else (95, 95)
    sw = map_.map_to_world(start)
    gw = map_.map_to_world(goal)
    ax.scatter(*sw, c="#e63946", s=180, marker="s", zorder=9, edgecolors="white", linewidths=1.5)
    ax.scatter(*gw, c="#1d3557", s=180, marker="s", zorder=9, edgecolors="white", linewidths=1.5)
    ax.annotate("S", sw + np.array([3, 3]), fontsize=13, fontweight="bold", zorder=10,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9))
    ax.annotate("G", gw + np.array([-7, -1]), fontsize=13, fontweight="bold", zorder=10,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9))

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(title, fontsize=10.5, fontweight="bold")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Favorability vs PatchCNN vs GNN comparison.")
    p.add_argument("--map", default="map2D2", choices=sorted(MAP_FILES.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start", nargs=2, type=int, default=(5, 5))
    p.add_argument("--goal", nargs=2, type=int, default=(95, 95))
    p.add_argument("--max-step", type=int, default=3500)
    p.add_argument("--gnn-model", type=str, default=DEFAULT_GNN_MODEL)
    p.add_argument("--patch-model", type=str, default=DEFAULT_PATCH_MODEL)
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--save", action="store_true")
    return p.parse_args()


def load_map(map_name):
    spec = importlib.util.spec_from_file_location(f"gnn_cmp_{map_name}", MAP_FILES[map_name])
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load map: {map_name}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map()


def run_planner(map_, start, goal, max_step, **kwargs):
    random.seed(42)
    np.random.seed(42)
    configure_wind_field(map_)
    planner = WindAwareRRTStar2D(
        map_, start, goal,
        max_sample_step=max_step, max_dist=5.0,
        post_optimize=False,
        use_adaptive_wind_sampling=True,
        **kwargs,
    )
    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0
    return path, dict(info), planner._tree, elapsed


def main():
    args = parse_args()
    start = tuple(args.start)
    goal = tuple(args.goal)

    # --- Panel A: Favorability ---
    print("Running Favorability baseline ...")
    map_A = load_map(args.map)
    map_A.type_map[start] = TYPES.START
    map_A.type_map[goal] = TYPES.GOAL
    path_A, info_A, tree_A, t_A = run_planner(
        map_A, start, goal, args.max_step,
        use_wind_aware_sample=True,
    )

    # --- Panel B: PatchCNN ---
    print("Running PatchCNN v7 ...")
    map_B = load_map(args.map)
    map_B.type_map[start] = TYPES.START
    map_B.type_map[goal] = TYPES.GOAL
    path_B, info_B, tree_B, t_B = run_planner(
        map_B, start, goal, args.max_step,
        use_wind_aware_sample=False,
        use_nn_patch_sample=True,
        nn_patch_sample_rate=0.35,
        nn_patch_model_path=args.patch_model,
    )

    # --- Panel C: GNN ---
    print("Running GNN guided ...")
    map_C = load_map(args.map)
    map_C.type_map[start] = TYPES.START
    map_C.type_map[goal] = TYPES.GOAL
    path_C, info_C, tree_C, t_C = run_planner(
        map_C, start, goal, args.max_step,
        use_wind_aware_sample=False,
        use_nn_gnn_sample=True,
        nn_gnn_sample_rate=0.35,
        nn_gnn_model_path=args.gnn_model,
    )

    # --- Print ---
    print()
    print(f"Favorability:  cost={info_A.get('cost',0):.1f}  len={info_A.get('length',0):.1f}  "
          f"wind={info_A.get('wind_cost',0):.1f}  time={t_A:.1f}s  tree={len(tree_A)}")
    print(f"PatchCNN v7:   cost={info_B.get('cost',0):.1f}  len={info_B.get('length',0):.1f}  "
          f"wind={info_B.get('wind_cost',0):.1f}  time={t_B:.1f}s  tree={len(tree_B)}")
    print(f"GNN:           cost={info_C.get('cost',0):.1f}  len={info_C.get('length',0):.1f}  "
          f"wind={info_C.get('wind_cost',0):.1f}  time={t_C:.1f}s  tree={len(tree_C)}")

    # --- Plot ---
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), constrained_layout=True)

    plot_panel(axes[0], map_A, path_A, tree_A,
               f"Favorability  cost={info_A.get('cost',0):.0f}  len={info_A.get('length',0):.0f}  wind={info_A.get('wind_cost',0):.0f}")

    plot_panel(axes[1], map_B, path_B, tree_B,
               f"PatchCNN v7  cost={info_B.get('cost',0):.0f}  len={info_B.get('length',0):.0f}  wind={info_B.get('wind_cost',0):.0f}")

    plot_panel(axes[2], map_C, path_C, tree_C,
               f"GNN  cost={info_C.get('cost',0):.0f}  len={info_C.get('length',0):.0f}  wind={info_C.get('wind_cost',0):.0f}")

    fig.suptitle(f"Favorability vs PatchCNN vs GNN  (map={args.map} seed={args.seed})",
                 fontsize=13, fontweight="bold")

    if args.save:
        out = PROJECT_ROOT / "gnn_compare.png"
        fig.savefig(str(out), dpi=180, bbox_inches="tight")
        print(f"Saved: {out}")

    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

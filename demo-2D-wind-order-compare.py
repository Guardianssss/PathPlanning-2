"""
@file: demo-2D-wind-order-compare.py
@brief: Side-by-side comparison — original RRT* vs wind-aware RRT* (no post-process).

Obstacle layout forces path choices through different corridors.
Wind makes one corridor cheaper than the other, reversing the TSP order.

Usage:
  python demo-2D-wind-order-compare.py
  python demo-2D-wind-order-compare.py --no-show --save
"""

import argparse
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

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

# ---------------------------------------------------------------------------
# Map with obstacles — force interesting path choices
# ---------------------------------------------------------------------------


def build_map() -> Grid:
    """100x100 city-block map.

    Three horizontal barriers with narrow gaps create distinct corridors.
    The upper route is geometrically shorter but faces strong headwind;
    the lower route is longer but has tailwind assist.
    """
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    map_.fill_boundary_with_obstacles()

    # --- horizontal barrier row (y: 48-52) with three gaps ---
    map_.type_map[0:18, 48:52] = TYPES.OBSTACLE
    map_.type_map[26:42, 48:52] = TYPES.OBSTACLE
    map_.type_map[56:72, 48:52] = TYPES.OBSTACLE
    map_.type_map[86:100, 48:52] = TYPES.OBSTACLE
    # gaps at x:18-26, 42-56, 72-86

    # --- middle building block (y: 72-88) ---
    map_.type_map[32:68, 72:88] = TYPES.OBSTACLE

    # --- scattered buildings ---
    map_.type_map[8:22, 10:25] = TYPES.OBSTACLE
    map_.type_map[68:82, 15:30] = TYPES.OBSTACLE
    map_.type_map[15:28, 62:72] = TYPES.OBSTACLE
    map_.type_map[72:85, 62:78] = TYPES.OBSTACLE
    map_.type_map[80:92, 80:93] = TYPES.OBSTACLE
    map_.type_map[8:18, 82:96] = TYPES.OBSTACLE

    # --- vertical walls to channel flow ---
    map_.type_map[38:42, 10:48] = TYPES.OBSTACLE
    map_.type_map[58:62, 52:72] = TYPES.OBSTACLE

    map_.inflate_obstacles(radius=1)
    return map_


def configure_wind(map_: Grid) -> None:
    """Wind field: upper half = strong leftward headwind; lower half = tailwind.

    - Upper (y > 50):  wind ← (-4.2, 0)  — headwind for → travel
    - Lower (y < 50):  wind → (+1.6, 0)  — tailwind for → travel
    - Central gap (42 < x < 56, y < 50): updraft (0, +2.2) — cheap vertical
    """
    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray((0.0, 0.0), dtype=float)
    map_.wind2d_layers = [
        {
            "bounds": ((0.0, 100.0), (50.0, 100.0)),
            "vector": (-4.2, 0.0),
            "label": "Upper — strong headwind (leftward)",
        },
        {
            "bounds": ((0.0, 100.0), (0.0, 50.0)),
            "vector": (1.6, 0.0),
            "label": "Lower — tailwind (rightward)",
        },
        {
            "bounds": ((42.0, 56.0), (0.0, 50.0)),
            "vector": (0.0, 2.2),
            "label": "Central gap updraft",
        },
    ]
    map_.wind2d_metadata = {"default_stride": 8, "speed_unit": "m/s"}


# ---------------------------------------------------------------------------
# Wind sampling for quiver plot
# ---------------------------------------------------------------------------

def sample_wind(map_: Grid, stride: int = 8):
    if not getattr(map_, "wind2d_enabled", False):
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    xs = np.arange(map_.bounds[0, 0] + stride * 0.5, map_.bounds[0, 1], stride)
    ys = np.arange(map_.bounds[1, 0] + stride * 0.5, map_.bounds[1, 1], stride)
    pts, vecs, spds = [], [], []
    for x in xs:
        for y in ys:
            pm = map_.world_to_map((x, y), discrete=True)
            if not map_.within_bounds(pm) or map_.type_map[pm] != TYPES.FREE:
                continue
            w = _wind_at(map_, (x, y), map_frame=False)
            s = float(np.linalg.norm(w))
            if s < 0.1:
                continue
            pts.append((x, y))
            vecs.append(w)
            spds.append(s)
    return np.asarray(pts), np.asarray(vecs), np.asarray(spds)


def _wind_at(map_: Grid, point, map_frame=True):
    if not getattr(map_, "wind2d_enabled", False):
        return np.zeros(2)
    pm = tuple(float(v) for v in (point if map_frame else map_.world_to_map(point, discrete=False)))
    w = np.asarray(getattr(map_, "wind2d_base", np.zeros(2)), dtype=float).copy()
    for layer in getattr(map_, "wind2d_layers", []):
        b = layer["bounds"]
        if b[0][0] <= pm[0] <= b[0][1] and b[1][0] <= pm[1] <= b[1][1]:
            w += np.asarray(layer["vector"], dtype=float)
    return w


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

CMAP_DICT = {
    TYPES.FREE: "#f8f8f8", TYPES.OBSTACLE: "#2d2d2d",
    TYPES.START: "#ff0000", TYPES.GOAL: "#1155cc",
    TYPES.INFLATION: "#d9d9d9", TYPES.EXPAND: "#eeeeee",
    TYPES.CUSTOM: "#bbbbbb",
}


def plot_one(ax, map_: Grid, path: List, info: dict, title: str, show_tree: bool):
    cmap = mcolors.ListedColormap([CMAP_DICT[k] for k in CMAP_DICT])
    norm = mcolors.BoundaryNorm(list(range(len(CMAP_DICT) + 1)), len(CMAP_DICT))
    ax.imshow(np.transpose(map_.type_map.data), cmap=cmap, norm=norm,
              origin="lower", interpolation="nearest",
              extent=[*map_.bounds[0], *map_.bounds[1]], zorder=1)
    ax.set_aspect("equal")

    # wind quiver (only drawn when wind is ON)
    pts_w, vecs_w, spds_w = sample_wind(map_)
    if len(pts_w) > 0:
        ax.quiver(pts_w[:, 0], pts_w[:, 1], vecs_w[:, 0], vecs_w[:, 1], spds_w,
                  cmap="coolwarm", angles="xy", scale_units="xy",
                  scale=0.6, width=0.005, alpha=0.70, zorder=4)

    seg_infos: list = info.get("segment_infos", [])
    order: list = info.get("tsp_order", [])
    goals: list = info.get("goals", [])
    start_pt = info.get("start", (0, 0))

    # --- sampling trees ---
    if show_tree and seg_infos:
        tree_colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(seg_infos))))
        for si, seg in enumerate(seg_infos):
            expand = seg.get("expand", {})
            if not expand:
                continue
            ec = tree_colors[si % len(tree_colors)]
            for node in expand.values():
                cw = map_.map_to_world(node.current)
                ax.scatter(cw[0], cw[1], c=[ec], s=1.8, zorder=3, alpha=0.45)
                if node.parent is not None:
                    pw = map_.map_to_world(node.parent)
                    ax.plot([pw[0], cw[0]], [pw[1], cw[1]],
                            color=ec, linewidth=0.25, alpha=0.18, zorder=2)

    # --- path segments ---
    if path and seg_infos:
        colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(seg_infos))))
        for si, seg in enumerate(seg_infos):
            sp = seg.get("optimized_path", seg.get("raw_path", []))
            if not sp:
                continue
            sw = np.asarray([map_.map_to_world(p) for p in sp])
            ax.plot(sw[:, 0], sw[:, 1], "-", color=colors[si % len(colors)],
                    linewidth=3.0, zorder=7, label=f"Leg {si + 1}")

    # --- waypoints with order labels ---
    names = ["S"] + [f"G{i}" for i in range(1, len(goals) + 1)]
    if order and len(order) >= 2:
        for seq, idx in enumerate(order):
            pt = map_.map_to_world(start_pt if idx == 0 else goals[idx - 1])
            c = "#ff0000" if idx == 0 else "#1155cc"
            ax.scatter(*pt, c=c, s=150, marker="s" if idx == 0 else "o",
                       zorder=9, edgecolors="white", linewidths=1.5)
            ax.annotate(f"{names[idx]}[{seq + 1}]", pt + np.array([2.5, 2.5]),
                        fontsize=9, fontweight="bold", zorder=10,
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                                  alpha=0.9, edgecolor="gray"))

    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(title, fontsize=11, fontweight="bold")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", fontsize=7)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Wind-order comparison with obstacles.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-step", type=int, default=4000)
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--no-tree", action="store_true")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Waypoints: placed so different corridors make sense
    start = (22, 50)     # in the first barrier gap, at the wind boundary
    g1 = (50, 92)        # top-centre, behind upper building block + headwind
    g2 = (92, 30)        # mid-right, reachable via lower tailwind corridor
    goals = [g1, g2]

    print(f"Start: {start}    G1: {g1}    G2: {g2}")
    print(f"Euclidean:  S->G1={np.linalg.norm(np.array(g1) - np.array(start)):.0f}"
          f"  S->G2={np.linalg.norm(np.array(g2) - np.array(start)):.0f}"
          f"  G1<->G2={np.linalg.norm(np.array(g2) - np.array(g1)):.0f}")
    print()

    # ==================================================================
    # Run #1: Original RRT*   (no wind → geometric edge cost only)
    # ==================================================================
    map_orig = build_map()
    map_orig.type_map[start] = TYPES.START

    planner_orig = WindAwareRRTStar2DMulti(
        map_=map_orig, start=start, goals=goals,
        max_sample_step=args.max_step, max_dist=5.0,
    )
    t0 = time.perf_counter()
    path_orig, info_orig = planner_orig.plan()
    t_orig = time.perf_counter() - t0
    info_orig = dict(info_orig)

    order_orig = info_orig.get("tsp_order", [])
    orig_order_str = " -> ".join(
        ["S"] + [f"G{idx}" for idx in order_orig[1:]]
    ) if len(order_orig) >= 2 else "N/A"

    print(f"[Original RRT*]      {t_orig:.1f}s  "
          f"order: {orig_order_str}  "
          f"cost: {info_orig.get('tsp_total_cost', 0):.1f}  "
          f"len: {info_orig.get('length', 0):.1f}")

    # ==================================================================
    # Run #2: Wind-aware RRT*   (wind ON, post_optimize OFF)
    # ==================================================================
    map_wind = build_map()
    map_wind.type_map[start] = TYPES.START
    configure_wind(map_wind)

    planner_wind = WindAwareRRTStar2DMulti(
        map_=map_wind, start=start, goals=goals,
        max_sample_step=args.max_step, max_dist=5.0,
        post_optimize=False,  # <-- key: no shortcut / lateral adjustment
    )
    t0 = time.perf_counter()
    path_wind, info_wind = planner_wind.plan()
    t_wind = time.perf_counter() - t0
    info_wind = dict(info_wind)

    order_wind = info_wind.get("tsp_order", [])
    wind_order_str = " -> ".join(
        ["S"] + [f"G{idx}" for idx in order_wind[1:]]
    ) if len(order_wind) >= 2 else "N/A"

    print(f"[Wind-Aware RRT*]    {t_wind:.1f}s  "
          f"order: {wind_order_str}  "
          f"cost: {info_wind.get('tsp_total_cost', 0):.1f}  "
          f"len: {info_wind.get('length', 0):.1f}  "
          f"wind-cost: {info_wind.get('wind_cost', 0):.1f}")

    # ==================================================================
    # Summary
    # ==================================================================
    print()
    print(f"{'='*60}")
    if order_orig != order_wind:
        print("  >>> Orders DIFFER — wind-aware edge cost changed the route <<<")
    else:
        print("  Orders SAME (paths may still differ in quality)")
    print(f"  Original:    {orig_order_str}   cost={info_orig.get('tsp_total_cost', 0):.1f}")
    print(f"  Wind-aware:  {wind_order_str}   cost={info_wind.get('tsp_total_cost', 0):.1f}")
    print(f"{'='*60}")

    # ==================================================================
    # Side-by-side plot
    # ==================================================================
    fig, axes = plt.subplots(1, 2, figsize=(17, 8), constrained_layout=True)

    plot_one(axes[0], map_orig, path_orig, info_orig,
             f"Original RRT* (geometric) — {orig_order_str}",
             show_tree=not args.no_tree)

    plot_one(axes[1], map_wind, path_wind, info_wind,
             f"Wind-Aware RRT* (no post-proc) — {wind_order_str}",
             show_tree=not args.no_tree)

    fig.suptitle("Multi-Goal Order: Original RRT*  vs  Wind-Aware RRT*",
                 fontsize=13, fontweight="bold")

    if args.save:
        fname = "wind_order_compare.png"
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        print(f"Saved: {fname}")

    if not args.no_show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()

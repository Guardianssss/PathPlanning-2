"""
@file: plot_adaptive_sampling.py
@brief: PPT figure — uniform vs adaptive wind sampling step size comparison.

Two panels, same map, same wind layers (boundaries at y=30, y=60).
  - Left:  Uniform-step sampling — every edge uses the same fixed step,
           same query count everywhere.
  - Right: Gradient-adaptive sampling — edges at wind boundaries get
           many queries (dense, red/orange), edges in uniform layers
           get few queries (sparse, light yellow).

Usage:
  python plot_adaptive_sampling.py
"""

import math
import random
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

START = (10, 10)
GOAL = (90, 90)
MAX_STEP = 2500

WIND_BASE = (0.0, 0.0)
WIND_LAYERS_DATA = [
    {"bounds": ((0, 100), (0, 30)),  "vector": (1.0, 5.0)},
    {"bounds": ((0, 100), (30, 60)), "vector": (6.0, -2.0)},
    {"bounds": ((0, 100), (60, 100)), "vector": (-4.0, 3.0)},
]


def build_map() -> Grid:
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    map_.fill_boundary_with_obstacles()
    map_.type_map[30:44, 38:50] = TYPES.OBSTACLE
    map_.type_map[60:72, 68:80] = TYPES.OBSTACLE
    map_.type_map[45:52, 15:22] = TYPES.OBSTACLE
    map_.type_map[75:82, 48:55] = TYPES.OBSTACLE
    return map_


def configure_wind(map_: Grid) -> None:
    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray(WIND_BASE, dtype=float)
    map_.wind2d_layers = WIND_LAYERS_DATA
    map_.wind2d_metadata = {"default_stride": 10}


# ---- Monkey-patch to track per-edge queries ----
import python_motion_planning.path_planner.sample_search.rrt_star_2d_wind as wind_mod

_edge_query_counts: Dict[Tuple[Tuple[float, ...], Tuple[float, ...]], int] = {}
_collect_mode = False

_orig_adaptive = wind_mod._wind_along_segment_adaptive
_orig_uniform = wind_mod._wind_along_segment_uniform


def _tracked_adaptive(map_, p1, p2, base_step=2.0, gradient_threshold=0.40,
                      max_depth=4, map_frame=True, counter=None):
    local = [0]
    r = _orig_adaptive(map_, p1, p2, base_step, gradient_threshold, max_depth,
                       map_frame, counter=local)
    if _collect_mode:
        _edge_query_counts[(tuple(p1), tuple(p2))] = local[0]
    if counter is not None:
        counter[0] += local[0]
    return r


def _tracked_uniform(map_, p1, p2, sample_step=2.0, map_frame=True, counter=None):
    local = [0]
    r = _orig_uniform(map_, p1, p2, sample_step, map_frame, counter=local)
    if _collect_mode:
        _edge_query_counts[(tuple(p1), tuple(p2))] = local[0]
    if counter is not None:
        counter[0] += local[0]
    return r


wind_mod._wind_along_segment_adaptive = _tracked_adaptive
wind_mod._wind_along_segment_uniform = _tracked_uniform

from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import \
    WindAwareRRTStar2D


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def run_planner(map_, use_adaptive):
    global _collect_mode, _edge_query_counts
    _collect_mode = True
    _edge_query_counts.clear()

    planner = WindAwareRRTStar2D(
        map_, START, GOAL,
        max_sample_step=MAX_STEP, max_dist=5.0,
        post_optimize=False,
        use_wind_aware_sample=False,
        use_adaptive_wind_sampling=use_adaptive,
    )
    path, info = planner.plan()
    info_d = dict(info)
    tree = info_d.get("expand", {})
    _collect_mode = False

    edges = []
    max_q = 1
    total_q = 0
    for node in tree.values():
        if node.parent is not None:
            p1, p2 = node.parent, node.current
            key = (p1, p2)
            q = _edge_query_counts.get(key, 2)
            edges.append((p1, p2, q))
            total_q += q
            if q > max_q:
                max_q = q

    return path, tree, edges, total_q, max_q


def plot_panel(ax, map_, path, tree, edges, max_q, title, global_norm):
    cmap = mcolors.ListedColormap(["#fafafa", "#2d2d2d", "#e63946", "#1d3557",
                                   "#e0e0e0", "#f0f0f0", "#cccccc"])
    norm_t = mcolors.BoundaryNorm(list(range(8)), 7)
    ax.imshow(np.transpose(map_.type_map.data), cmap=cmap, norm=norm_t,
              origin="lower", interpolation="nearest",
              extent=[*map_.bounds[0], *map_.bounds[1]], zorder=1)
    ax.set_aspect("equal")

    # wind layer bg
    ax.axhspan(0, 30, facecolor="#d4e6f1", alpha=0.18, zorder=1)
    ax.axhspan(30, 60, facecolor="#d5f5e3", alpha=0.18, zorder=1)
    ax.axhspan(60, 100, facecolor="#fdebd0", alpha=0.18, zorder=1)
    ax.axhline(y=30, color="#999999", linewidth=1.0, linestyle="--", alpha=0.45, zorder=2)
    ax.axhline(y=60, color="#999999", linewidth=1.0, linestyle="--", alpha=0.45, zorder=2)

    # wind arrows
    for layer in WIND_LAYERS_DATA:
        v = layer["vector"]
        cy = (layer["bounds"][1][0] + layer["bounds"][1][1]) / 2
        s = float(np.linalg.norm(v))
        for cx in np.arange(10, 95, 18):
            ax.arrow(cx, cy, v[0] / s * 5.5, v[1] / s * 5.5,
                     head_width=1.8, head_length=1.8, fc="#aaaaaa",
                     ec="#aaaaaa", alpha=0.35, linewidth=0.5, zorder=2)

    # tree edges colored by query count
    for p1, p2, q in edges:
        pw1 = map_.map_to_world(p1)
        pw2 = map_.map_to_world(p2)
        color = plt.get_cmap("plasma")(global_norm(q))
        lw = 0.35 + 1.2 * (q / max(1, max_q))
        ax.plot([pw1[0], pw2[0]], [pw1[1], pw2[1]],
                color=color, linewidth=lw, alpha=0.78, zorder=3)

    # tree nodes
    for node in tree.values():
        cw = map_.map_to_world(node.current)
        nq = 2
        for p1, p2, q in edges:
            if p1 == node.current or p2 == node.current:
                if q > nq:
                    nq = q
        nc = plt.get_cmap("plasma")(global_norm(nq))
        ax.scatter(cw[0], cw[1], c=[nc], s=3.5, zorder=4, alpha=0.7, edgecolors="none")

    # best path
    if path:
        pw = np.asarray([map_.map_to_world(p) for p in path])
        ax.plot(pw[:, 0], pw[:, 1], "-", color="#1a3a5c", linewidth=3.8, zorder=6)
        ax.scatter(pw[:, 0], pw[:, 1], c="#1a3a5c", s=18, zorder=7,
                   edgecolors="white", linewidths=0.8)

    # layer labels
    for cx, cy, txt in [(50, 15, "Layer 1"), (50, 45, "Layer 2"), (50, 80, "Layer 3")]:
        ax.text(cx, cy, txt, fontsize=9, ha="center", va="center",
                color="#666666", fontweight="bold", alpha=0.55)

    # start / goal
    ax.scatter(*map_.map_to_world(START), c="#e63946", s=180, marker="s",
               zorder=9, edgecolors="white", linewidths=1.5)
    ax.scatter(*map_.map_to_world(GOAL), c="#1d3557", s=180, marker="s",
               zorder=9, edgecolors="white", linewidths=1.5)
    ax.annotate("S", map_.map_to_world(START) + np.array([3, 3]),
                fontsize=14, fontweight="bold", zorder=10,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9))
    ax.annotate("G", map_.map_to_world(GOAL) + np.array([-7, -1]),
                fontsize=14, fontweight="bold", zorder=10,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9))

    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(title, fontsize=11.5, fontweight="bold")


def main():
    random.seed(42)
    np.random.seed(42)

    # ===== Uniform =====
    map_uni = build_map()
    map_uni.type_map[START] = TYPES.START
    map_uni.type_map[GOAL] = TYPES.GOAL
    configure_wind(map_uni)
    path_uni, tree_uni, edges_uni, total_uni, max_uni = run_planner(map_uni, use_adaptive=False)

    # ===== Adaptive =====
    map_adp = build_map()
    map_adp.type_map[START] = TYPES.START
    map_adp.type_map[GOAL] = TYPES.GOAL
    configure_wind(map_adp)
    path_adp, tree_adp, edges_adp, total_adp, max_adp = run_planner(map_adp, use_adaptive=True)

    avg_uni = total_uni / max(1, len(edges_uni))
    avg_adp = total_adp / max(1, len(edges_adp))
    print(f"Uniform:   {len(edges_uni)} edges, {total_uni} queries, "
          f"avg {avg_uni:.1f}/edge, range 2–{max_uni}")
    print(f"Adaptive:  {len(edges_adp)} edges, {total_adp} queries, "
          f"avg {avg_adp:.1f}/edge, range 2–{max_adp}")
    print(f"Query savings: {(1 - total_adp / max(1, total_uni)) * 100:.0f}%")

    # Shared color scale: use global max of both
    global_max = max(max_uni, max_adp)
    global_norm = mcolors.LogNorm(vmin=2, vmax=global_max)

    # ===== Figure =====
    fig, axes = plt.subplots(1, 2, figsize=(17, 8), constrained_layout=True)

    plot_panel(axes[0], map_uni, path_uni, tree_uni, edges_uni, max_uni,
               f"Uniform-Step Sampling\n"
               f"({len(edges_uni)} edges, {total_uni} queries, "
               f"avg {avg_uni:.1f}/edge, all edges similar)",
               global_norm)

    plot_panel(axes[1], map_adp, path_adp, tree_adp, edges_adp, max_adp,
               f"Gradient-Adaptive Sampling\n"
               f"({len(edges_adp)} edges, {total_adp} queries, "
               f"avg {avg_adp:.1f}/edge, dense at boundaries / sparse in layers)",
               global_norm)

    # shared colorbar
    sm = plt.cm.ScalarMappable(norm=global_norm, cmap=plt.get_cmap("plasma"))
    cbar = fig.colorbar(sm, ax=axes, fraction=0.04, pad=0.02)
    cbar.set_label("Wind queries per edge  (log scale)", fontsize=11)

    fig.suptitle(
        "Gradient-Adaptive Wind Sampling — Innovation #3\n"
        "Left: uniform fixed-step (same queries everywhere)   |   "
        "Right: adaptive (dense at wind boundaries y=30, y=60)",
        fontsize=13, fontweight="bold",
    )

    fname = "adaptive_sampling_comparison.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

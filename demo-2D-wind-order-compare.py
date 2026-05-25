"""
@file: demo-2D-wind-order-compare.py
@brief: Clean comparison — geometric vs wind-aware multi-goal ordering.

Map design:
  - Upper half (y > 50): wind <- (-5.0, 0)  leftward
  - Lower half (y < 50): wind -> (+5.0, 0)  rightward
  - Start on dividing line (left), G2 on dividing line (right).
  - G3 in upper half, right of start — S->G3 goes right+up = headwind.
  - One obstacle blocks the direct Start-G2 line.

Expected:
  - Original RRT* : Start -> G3 -> G2   (G3 is geometrically closer)
  - Wind-aware   : Start -> G2 -> G3   (lower-half detour gets tailwind,
                                         S->G3 rightward in upper = headwind)

Usage:
  python demo-2D-wind-order-compare.py
  python demo-2D-wind-order-compare.py --start 35 50 --goals 72 50 4 88
  python demo-2D-wind-order-compare.py --save --no-show
  python demo-2D-wind-order-compare.py --no-tree  # cleaner view
"""

import argparse
import random
import sys
import time
from pathlib import Path
from typing import List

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

OBS = TYPES.OBSTACLE


def build_map() -> Grid:
    """100x100. Only boundary + one central block on the dividing line."""
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    map_.fill_boundary_with_obstacles()

    # Obstacle on the dividing line, blocking direct Start->G2 path
    map_.type_map[44:58, 46:54] = OBS

    map_.inflate_obstacles(radius=1)
    return map_


def configure_wind(map_: Grid) -> None:
    """Upper half -> rightward, lower half <- leftward. Same magnitude."""
    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray((0.0, 0.0), dtype=float)
    map_.wind2d_layers = [
        {
            "bounds": ((0.0, 100.0), (50.0, 100.0)),
            "vector": (-5.0, 0.0),
            "label": "Upper half — leftward (5 m/s)",
        },
        {
            "bounds": ((0.0, 100.0), (0.0, 50.0)),
            "vector": (5.0, 0.0),
            "label": "Lower half — rightward (5 m/s)",
        },
    ]
    map_.wind2d_metadata = {"default_stride": 10, "speed_unit": "m/s"}


# ---------------------------------------------------------------------------
# wind helpers
# ---------------------------------------------------------------------------

def _has_wind(m):
    return bool(getattr(m, "wind2d_enabled", False))


def _wind_at(m, pt, map_frame=True):
    if not _has_wind(m):
        return np.zeros(2)
    pm = tuple(float(v) for v in (pt if map_frame else m.world_to_map(pt, discrete=False)))
    w = np.asarray(getattr(m, "wind2d_base", np.zeros(2)), dtype=float).copy()
    for layer in getattr(m, "wind2d_layers", []):
        b = layer["bounds"]
        if b[0][0] <= pm[0] <= b[0][1] and b[1][0] <= pm[1] <= b[1][1]:
            w += np.asarray(layer["vector"], dtype=float)
    return w


def sample_wind(m, stride=10):
    if not _has_wind(m):
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    xs = np.arange(m.bounds[0, 0] + stride * 0.5, m.bounds[0, 1], stride)
    ys = np.arange(m.bounds[1, 0] + stride * 0.5, m.bounds[1, 1], stride)
    pts, vecs, spds = [], [], []
    for x in xs:
        for y in ys:
            pm = m.world_to_map((x, y), discrete=True)
            if not m.within_bounds(pm) or m.type_map[pm] != TYPES.FREE:
                continue
            v = _wind_at(m, (x, y), map_frame=False)
            s = float(np.linalg.norm(v))
            if s < 0.1:
                continue
            pts.append((x, y))
            vecs.append(v)
            spds.append(s)
    return np.asarray(pts), np.asarray(vecs), np.asarray(spds)


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------

CMAP = {
    TYPES.FREE: "#fafafa", TYPES.OBSTACLE: "#2d2d2d",
    TYPES.START: "#e63946", TYPES.GOAL: "#1d3557",
    TYPES.INFLATION: "#e0e0e0", TYPES.EXPAND: "#f5f5f5",
    TYPES.CUSTOM: "#cccccc",
}


def plot_one(ax, m, path, info, title, show_tree):
    cm = mcolors.ListedColormap([CMAP[k] for k in CMAP])
    no = mcolors.BoundaryNorm(list(range(len(CMAP) + 1)), len(CMAP))
    ax.imshow(np.transpose(m.type_map.data), cmap=cm, norm=no,
              origin="lower", interpolation="nearest",
              extent=[*m.bounds[0], *m.bounds[1]], zorder=1)
    ax.set_aspect("equal")

    # dividing line
    ax.axhline(y=50.0, color="#888888", linewidth=1.2, linestyle="--", alpha=0.6, zorder=2)

    # wind quiver
    pw, vw, sw = sample_wind(m)
    if len(pw) > 0:
        ax.quiver(pw[:, 0], pw[:, 1], vw[:, 0], vw[:, 1], sw,
                  cmap="coolwarm", angles="xy", scale_units="xy",
                  scale=0.55, width=0.006, alpha=0.7, zorder=4)

    segs = info.get("segment_infos", [])
    order = info.get("tsp_order", [])
    goals = info.get("goals", [])
    sp = info.get("start", (0, 0))

    # trees
    if show_tree and segs:
        tcolors = plt.cm.tab10(np.linspace(0, 1, max(1, len(segs))))
        for si, seg in enumerate(segs):
            expand = seg.get("expand", {})
            if not expand:
                continue
            ec = tcolors[si % len(tcolors)]
            for node in expand.values():
                cw = m.map_to_world(node.current)
                ax.scatter(cw[0], cw[1], c=[ec], s=1.5, zorder=3, alpha=0.4)
                if node.parent is not None:
                    pw_ = m.map_to_world(node.parent)
                    ax.plot([pw_[0], cw[0]], [pw_[1], cw[1]],
                            color=ec, linewidth=0.22, alpha=0.16, zorder=2)

    # path
    if path and segs:
        colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(segs))))
        for si, seg in enumerate(segs):
            pp = seg.get("optimized_path", seg.get("raw_path", []))
            if not pp:
                continue
            pw = np.asarray([m.map_to_world(p) for p in pp])
            ax.plot(pw[:, 0], pw[:, 1], "-", color=colors[si % len(colors)],
                    linewidth=3.5, zorder=7, label=f"Leg {si + 1}")

    # waypoints
    names = ["S"] + [f"G{i}" for i in range(1, len(goals) + 1)]
    if order and len(order) >= 2:
        for seq, idx in enumerate(order):
            pt = m.map_to_world(sp if idx == 0 else goals[idx - 1])
            c = "#e63946" if idx == 0 else "#1d3557"
            ax.scatter(*pt, c=c, s=180, marker="s" if idx == 0 else "o",
                       zorder=9, edgecolors="white", linewidths=1.5)
            ax.annotate(f"{names[idx]}[{seq + 1}]", pt + np.array([3, 3]),
                        fontsize=10, fontweight="bold", zorder=10,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                                  alpha=0.92, edgecolor="gray"))

    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(title, fontsize=12, fontweight="bold")
    h, l = ax.get_legend_handles_labels()
    if h:
        ax.legend(loc="upper right", fontsize=8)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Clean wind-order comparison.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-step", type=int, default=5000)
    p.add_argument("--start", nargs=2, type=int, metavar=("X", "Y"),
                   default=(25, 50),
                   help="Start point (default: 25 50)")
    p.add_argument("--goals", nargs="+", type=int,
                   default=(88, 50, 60, 82),
                   help="Goal points as x1 y1 x2 y2 ... (default: 88 50 60 82)")
    p.add_argument("--headwind-weight", type=float, default=1.0,
                   help="Headwind penalty weight (default: 1.0)")
    p.add_argument("--tailwind-credit", type=float, default=0.7,
                   help="Tailwind credit weight (default: 0.7)")
    p.add_argument("--crosswind-weight", type=float, default=0.85,
                   help="Crosswind penalty weight (default: 0.85)")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--no-tree", action="store_true")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # --- scenario -------------------------------------------------------
    start = tuple(args.start)

    goals_flat = args.goals
    if len(goals_flat) < 2 or len(goals_flat) % 2 != 0:
        sys.exit("--goals must have an even number of coordinates (pairs of x,y).")
    goals = [(goals_flat[i], goals_flat[i + 1]) for i in range(0, len(goals_flat), 2)]

    print(f"Start: {start}    Goals: {goals}")
    for i, g in enumerate(goals):
        d = np.linalg.norm(np.array(g) - np.array(start))
        print(f"  Euclidean S->G{i+1} {g}: {d:.0f}")
    print()

    # ===== Run #1: Original RRT* (no wind) =============================
    m_orig = build_map()
    m_orig.type_map[start] = TYPES.START

    pl_orig = WindAwareRRTStar2DMulti(
        map_=m_orig, start=start, goals=goals,
        max_sample_step=args.max_step, max_dist=5.0,
    )
    t0 = time.perf_counter()
    pth_orig, inf_orig = pl_orig.plan()
    t_orig = time.perf_counter() - t0
    inf_orig = dict(inf_orig)

    o_orig = inf_orig.get("tsp_order", [])
    os_orig = " -> ".join(["S"] + [f"G{idx}" for idx in o_orig[1:]]) if len(o_orig) >= 2 else "N/A"

    print(f"[Original RRT*]    {t_orig:.0f}s  order: {os_orig}")
    segs = inf_orig.get("segment_infos", [])
    for si, seg in enumerate(segs):
        print(f"  Leg{si+1}: len={seg.get('length',0):.1f}  energy={seg.get('energy_like_cost',0):.1f}")
    print(f"  Total cost: {inf_orig.get('tsp_total_cost', 0):.1f}  len: {inf_orig.get('length', 0):.1f}")

    # ===== Run #2: Wind-aware RRT* (wind ON, no post-process) ==========
    m_wind = build_map()
    m_wind.type_map[start] = TYPES.START
    configure_wind(m_wind)

    pl_wind = WindAwareRRTStar2DMulti(
        map_=m_wind, start=start, goals=goals,
        max_sample_step=args.max_step, max_dist=5.0,
        post_optimize=True,
        headwind_weight=args.headwind_weight,
        tailwind_credit_weight=args.tailwind_credit,
        crosswind_weight=args.crosswind_weight,
    )
    t0 = time.perf_counter()
    pth_wind, inf_wind = pl_wind.plan()
    t_wind = time.perf_counter() - t0
    inf_wind = dict(inf_wind)

    o_wind = inf_wind.get("tsp_order", [])
    os_wind = " -> ".join(["S"] + [f"G{idx}" for idx in o_wind[1:]]) if len(o_wind) >= 2 else "N/A"

    print(f"\n[Wind-Aware RRT*]  {t_wind:.0f}s  order: {os_wind}")
    segs_w = inf_wind.get("segment_infos", [])
    for si, seg in enumerate(segs_w):
        print(f"  Leg{si+1}: len={seg.get('length',0):.1f}  energy={seg.get('energy_like_cost',0):.1f}  "
              f"wind={seg.get('wind_cost',0):.1f}  headwind={seg.get('headwind_cost',0):.1f}")
    print(f"  Total cost: {inf_wind.get('tsp_total_cost', 0):.1f}  "
          f"len: {inf_wind.get('length', 0):.1f}  wind: {inf_wind.get('wind_cost', 0):.1f}")

    # ===== Summary =====================================================
    print()
    print("=" * 60)
    if o_orig != o_wind:
        print("  Orders DIFFER — wind-aware cost changed the route!")
    else:
        print("  Orders SAME")
    print(f"  Original:    {os_orig}   cost={inf_orig.get('tsp_total_cost',0):.1f}")
    print(f"  Wind-aware:  {os_wind}   cost={inf_wind.get('tsp_total_cost',0):.1f}")
    print("=" * 60)

    # ===== Plot ========================================================
    fig, axes = plt.subplots(1, 2, figsize=(17, 8), constrained_layout=True)

    plot_one(axes[0], m_orig, pth_orig, inf_orig,
             f"Original RRT*  [{os_orig}]",
             show_tree=not args.no_tree)

    plot_one(axes[1], m_wind, pth_wind, inf_wind,
             f"Wind-Aware RRT*  [{os_wind}]",
             show_tree=not args.no_tree)

    fig.suptitle("Original RRT*  vs  Wind-Aware RRT*",
                 fontsize=14, fontweight="bold")

    if args.save:
        fname = "wind_order_compare.png"
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        print(f"Saved: {fname}")

    if not args.no_show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()

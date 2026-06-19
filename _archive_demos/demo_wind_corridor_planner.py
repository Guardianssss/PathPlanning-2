"""
@file: demo_wind_corridor_planner.py
@brief: Teacher RRT* on map2D-2 with obstacle-aware corridor wind.

Shows obstacles + wind quiver + sampling tree + best path.

Usage:
  python demo_wind_corridor_planner.py
"""

import random
import sys
import time
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

import importlib.util
spec = importlib.util.spec_from_file_location("wcorr", PROJECT_ROOT / "map2D-2-wind-corridor.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

from python_motion_planning.common import TYPES
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
START = (5, 5)
GOAL = (95, 95)
MAX_STEP = 3000
SEED = 42

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    random.seed(SEED)
    np.random.seed(SEED)

    map_ = mod.build_map()
    map_.type_map[START] = TYPES.START
    map_.type_map[GOAL] = TYPES.GOAL

    # Teacher planner (no CNN, no post-process, adaptive wind ON)
    planner = WindAwareRRTStar2D(
        map_, START, GOAL,
        max_sample_step=MAX_STEP, max_dist=5.0,
        post_optimize=False,
        use_wind_aware_sample=False,
        use_adaptive_wind_sampling=True,
        use_nn_patch_sample=False,
    )
    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0
    d = dict(info)

    print(f"success={d.get('success')}  cost={d.get('cost',0):.1f}  "
          f"len={d.get('length',0):.1f}  wind={d.get('wind_cost',0):.1f}  "
          f"hw={d.get('headwind_cost',0):.1f}  tw={d.get('tailwind_credit',0):.1f}  "
          f"time={elapsed:.1f}s")

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(10, 10), constrained_layout=True)

    # Obstacle mask
    obs = np.zeros((100, 100), dtype=float)
    for x in range(100):
        for y in range(100):
            obs[y, x] = 0.0 if map_.is_expandable((x, y)) else 1.0
    ax.imshow(obs, cmap=mcolors.ListedColormap(["#fafafa", "#2d2d2d"]),
              origin="lower", interpolation="nearest",
              extent=[0, 100, 0, 100], zorder=1)
    ax.set_aspect("equal")

    # Wind quiver (dense wind via Grid API)
    stride = 5
    qx, qy, qu, qv, qs = [], [], [], [], []
    for y in range(stride // 2, 100, stride):
        for x in range(stride // 2, 100, stride):
            if not map_.is_expandable((x, y)):
                continue
            w = map_.wind_at_point((x, y), map_frame=True)
            s = float(np.linalg.norm(w))
            if s > 0.3:
                qx.append(float(x))
                qy.append(float(y))
                qu.append(w[0] / s)
                qv.append(w[1] / s)
                qs.append(s)
    if qx:
        ax.quiver(np.array(qx), np.array(qy),
                  np.array(qu), np.array(qv), np.array(qs),
                  cmap="YlOrRd", angles="xy", scale_units="xy",
                  scale=0.36, width=0.003, alpha=0.82, zorder=3,
                  pivot="middle")

    # Sampling tree
    tree = d.get("expand", {})
    for node in tree.values():
        if node.parent is not None:
            p1 = map_.map_to_world(node.parent)
            p2 = map_.map_to_world(node.current)
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                    color="#4575b4", lw=0.25, alpha=0.4, zorder=4)
    for node in tree.values():
        c = map_.map_to_world(node.current)
        ax.scatter(c[0], c[1], c="#4575b4", s=1.5, zorder=5, alpha=0.45)

    # Best path
    if path:
        pw = np.asarray([map_.map_to_world(p) for p in path])
        ax.plot(pw[:, 0], pw[:, 1], "-", color="#d73027", lw=2.8, zorder=6)

    # Start / goal
    ax.scatter(*map_.map_to_world(START), c="#e63946", s=150, marker="s",
               zorder=9, edgecolors="white")
    ax.scatter(*map_.map_to_world(GOAL), c="#1d3557", s=150, marker="s",
               zorder=9, edgecolors="white")

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(
        f"Teacher RRT* on map2D-2 (corridor wind →)  |  "
        f"cost={d.get('cost',0):.0f}  len={d.get('length',0):.0f}  "
        f"wind={d.get('wind_cost',0):.1f}",
        fontsize=11, fontweight="bold",
    )

    fname = "wind_gradient_rrtstar.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

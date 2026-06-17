"""
@file: demo_wind_multi_source.py
@brief: Left-to-right wind field with corridor Venturi effect demo.

Usage:
  python demo_wind_multi_source.py
"""

import random
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.corridor_wind import generate_multi_source_wind


def make_map() -> Grid:
    rng = np.random.RandomState(42)
    map_ = Grid(bounds=[[0, 100], [0, 100]])

    # --- Sparse random obstacles (open areas stay calm) ---
    for _ in range(rng.randint(10, 16)):
        w = rng.randint(2, 6); h = rng.randint(2, 6)
        x0 = rng.randint(2, 98 - w); y0 = rng.randint(2, 98 - h)
        map_.type_map[x0:x0 + w, y0:y0 + h] = TYPES.OBSTACLE

    # --- Corridor walls: horizontal walls spanning left-to-right (rightward wind squeezes) ---
    corridor_walls = [
        #  (y,  x_start, x_end, gap_cx)
        (25,  10, 85, 35),    # wall at y=25, gap at x=35
        (45,  15, 90, 55),    # wall at y=45, gap at x=55
        (65,  10, 85, 45),    # wall at y=65, gap at x=45
        (80,  20, 88, 70),    # wall at y=80, gap at x=70
    ]
    for y, x0, x1, gap_cx in corridor_walls:
        wall_h = 2
        for dx in range(x0, x1):
            for dy in range(-wall_h // 2, wall_h // 2 + 1):
                px, py = dx, y + dy
                if 1 <= px < 99 and 1 <= py < 99:
                    if not (gap_cx - 2 <= px <= gap_cx + 2):
                        map_.type_map[px, py] = TYPES.OBSTACLE

    return map_


def main():
    map_ = make_map()

    # Single source: uniform left-to-right wind across the whole map
    wx, wy = generate_multi_source_wind(map_, sources=[
        {"zone": ((0, 100), (0, 100)),  "vector": (3, 0)},   # full map → rightward
    ], blend_width=10.0, corridor_strength=0.6, venturi_factor=2.0)
    map_.set_dense_wind_2d(wx, wy)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True)

    # ---- Panel 1: Wind quiver ----
    ax = axes[0]
    obs = np.zeros((100, 100));
    for x in range(100):
        for y in range(100): obs[y, x] = 0.0 if map_.is_expandable((x, y)) else 1.0
    ax.imshow(obs, cmap=mcolors.ListedColormap(["#fafafa", "#2d2d2d"]),
              origin="lower", interpolation="nearest", extent=[0, 100, 0, 100], zorder=1)
    ax.set_aspect("equal")

    stride = 4; qx, qy, qu, qv, qs = [], [], [], [], []
    for y in range(stride//2, 100, stride):
        for x in range(stride//2, 100, stride):
            if not map_.is_expandable((x, y)): continue
            s = np.sqrt(wx[x,y]**2 + wy[x,y]**2)
            if s > 0.3: qx.append(float(x)); qy.append(float(y)); qu.append(wx[x,y]/s); qv.append(wy[x,y]/s); qs.append(s)
    if qx: ax.quiver(np.array(qx), np.array(qy), np.array(qu), np.array(qv), np.array(qs),
                      cmap="YlOrRd", angles="xy", scale_units="xy",
                      scale=0.36, width=0.003, alpha=0.82, zorder=3, pivot="middle")
    ax.set_title("Wind Quiver Field", fontsize=11, fontweight="bold")

    # ---- Panel 2: Wind speed heatmap ----
    ax = axes[1]
    speed = np.sqrt(wx**2 + wy**2)
    mask = np.zeros_like(speed, dtype=bool)
    for x in range(100):
        for y in range(100):
            if not map_.is_expandable((x, y)): mask[x, y] = True
    speed_m = np.ma.array(speed.T, mask=mask.T)
    bg = np.zeros((100, 100, 3))
    for x in range(100):
        for y in range(100):
            bg[y, x] = [0.18, 0.18, 0.18] if not map_.is_expandable((x, y)) else [1, 1, 1]
    ax.imshow(bg, origin="lower", extent=[0, 100, 0, 100], zorder=1)
    hm = ax.imshow(speed_m, cmap="YlOrRd", origin="lower", alpha=0.85,
                   extent=[0, 100, 0, 100], zorder=2, vmin=0, vmax=5)
    plt.colorbar(hm, ax=ax, fraction=0.04, pad=0.02, label="Wind speed (m/s)")
    ax.set_aspect("equal")
    ax.set_title("Wind Speed Heatmap", fontsize=11, fontweight="bold")

    fname = "wind_multi_source.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

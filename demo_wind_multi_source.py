"""
@file: demo_wind_multi_source.py
@brief: Multi-source converging wind field demo.

Left half -> rightward wind (5,0)
Top half -> downward wind (0,-4)
Convergence zone in top-right quadrant with wind shear.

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
    map_.fill_boundary_with_obstacles()
    for _ in range(rng.randint(10, 18)):
        w = rng.randint(4, 14); h = rng.randint(4, 14)
        x0 = rng.randint(2, 98 - w); y0 = rng.randint(2, 98 - h)
        map_.type_map[x0:x0 + w, y0:y0 + h] = TYPES.OBSTACLE
    return map_


def main():
    map_ = make_map()

    # Multi-source: left half rightward, top half downward — converge in top-right
    wx, wy = generate_multi_source_wind(map_, sources=[
        {"zone": ((0, 100), (0, 50)),   "vector": (5, 0)},   # lower half -> right
        {"zone": ((0, 50), (0, 100)),   "vector": (0, -5)},   # left half -> down
    ], blend_width=12.0, corridor_strength=0.6)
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
    # Source zone boundaries
    ax.axhline(y=50, color="#1a3a5c", linewidth=1.0, linestyle="--", alpha=0.4)
    ax.axvline(x=50, color="#1a3a5c", linewidth=1.0, linestyle="--", alpha=0.4)
    ax.text(25, 75, "ZONE 2\n(0,-5)", fontsize=9, ha="center", color="#1a3a5c", fontweight="bold")
    ax.text(75, 25, "ZONE 1\n(5,0)", fontsize=9, ha="center", color="#1a3a5c", fontweight="bold")
    ax.text(65, 65, "CONVERGENCE\nZONE", fontsize=9, ha="center", color="#d73027", fontweight="bold",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    ax.set_title("Multi-Source Wind: Left-rightward + Top-downward\n(arrows=wind direction, color=speed)", fontsize=11, fontweight="bold")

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
                   extent=[0, 100, 0, 100], zorder=2, vmin=0, vmax=8)
    plt.colorbar(hm, ax=ax, fraction=0.04, pad=0.02, label="Wind speed (m/s)")
    ax.axhline(y=50, color="#555", linewidth=1.0, linestyle="--", alpha=0.4)
    ax.axvline(x=50, color="#555", linewidth=1.0, linestyle="--", alpha=0.4)
    ax.set_aspect("equal")
    ax.set_title("Wind Speed Heatmap\n(bright = fast in corridors + convergence)", fontsize=11, fontweight="bold")

    fig.suptitle("Multi-Source Converging Wind Field", fontsize=13, fontweight="bold")
    fname = "wind_multi_source.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

"""
@file: demo_wind_multi_source.py
@brief: LBM fluid wind field demo — unidirectional left-to-right wind.

Usage:
  python demo_wind_multi_source.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.corridor_wind import generate_lbm_wind


def make_map() -> Grid:
    rng = np.random.RandomState(42)
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    for _ in range(rng.randint(8, 14)):
        w = rng.randint(3, 8); h = rng.randint(3, 8)
        x0 = rng.randint(5, 95 - w); y0 = rng.randint(5, 95 - h)
        map_.type_map[x0:x0 + w, y0:y0 + h] = TYPES.OBSTACLE
    for y, x0, x1, gap_cx in [(30, 10, 80, 40), (55, 15, 85, 60), (75, 10, 70, 35)]:
        for dx in range(x0, x1):
            for dy in range(-1, 2):
                px, py = dx, y + dy
                if 1 <= px < 99 and 1 <= py < 99:
                    if not (gap_cx - 2 <= px <= gap_cx + 2):
                        map_.type_map[px, py] = TYPES.OBSTACLE
    return map_


def main():
    map_ = make_map()
    print("Generating LBM wind field...")
    wx, wy = generate_lbm_wind(map_, wind_speed=3.0, n_steps=15000, verbose=True)
    map_.set_dense_wind_2d(wx, wy)

    W, H = int(map_.shape[0]), int(map_.shape[1])
    speed = np.sqrt(wx**2 + wy**2)

    # Background: bg[y, x] for imshow
    bg = np.ones((H, W, 3))
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                bg[y, x] = [0.18, 0.18, 0.18]

    # Speed heatmap: img[y, x]
    speed_img = np.zeros((H, W))
    for x in range(W):
        for y in range(H):
            speed_img[y, x] = speed[x, y]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True)

    # ---- Quiver ----
    ax = axes[0]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    ax.set_aspect("equal")
    stride = 3
    qx, qy, qu, qv, qs = [], [], [], [], []
    for sx in range(stride // 2, W, stride):
        for sy in range(stride // 2, H, stride):
            if map_.is_expandable((sx, sy)) and speed[sx, sy] > 0.05:
                s = speed[sx, sy]
                qx.append(sx); qy.append(sy)
                qu.append(wx[sx, sy] / s); qv.append(wy[sx, sy] / s); qs.append(s)
    if qx:
        q = ax.quiver(np.array(qx), np.array(qy), np.array(qu), np.array(qv),
                      np.array(qs), cmap="YlOrRd", angles="xy", scale_units="xy",
                      scale=0.35, width=0.0035, alpha=0.9, zorder=3, pivot="mid")
        plt.colorbar(q, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")
    ax.annotate("", xy=(5, 50), xytext=(-3, 50),
                arrowprops=dict(arrowstyle="->", color="#1a3a5c", lw=2.5))
    ax.text(-2, 55, "Inlet", fontsize=9, color="#1a3a5c", fontweight="bold")
    ax.set_xlim(-3, W); ax.set_ylim(0, H)
    ax.set_title("LBM Wind Quiver (left → right)", fontsize=11, fontweight="bold")

    # ---- Heatmap ----
    ax = axes[1]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    hm = ax.imshow(speed_img, cmap="YlOrRd", origin="lower", alpha=0.85,
                   extent=[0, W, 0, H], zorder=2, vmin=0)
    plt.colorbar(hm, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")
    ax.set_aspect("equal")
    ax.set_title("LBM Wind Speed Heatmap", fontsize=11, fontweight="bold")

    fig.savefig("wind_multi_source.png", dpi=300, bbox_inches="tight")
    print("Saved: wind_multi_source.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

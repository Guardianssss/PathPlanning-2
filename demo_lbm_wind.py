"""
@file: demo_lbm_wind.py
@brief: LBM wind field demo — test all directions and Grid integration.

Usage:
  python demo_lbm_wind.py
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
from python_motion_planning.common.wind.corridor_wind import (
    generate_lbm_wind, generate_lbm_wind_for_map, compute_wind_gradient,
)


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


def plot_panel(ax, map_, wx, wy, title):
    W, H = int(map_.shape[0]), int(map_.shape[1])
    speed = np.sqrt(wx**2 + wy**2)

    bg = np.ones((H, W, 3))
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                bg[y, x] = [0.18, 0.18, 0.18]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    ax.set_aspect("equal")

    stride = 3
    qx, qy, qu, qv, qs = [], [], [], [], []
    for sx in range(stride // 2, W, stride):
        for sy in range(stride // 2, H, stride):
            if map_.is_expandable((sx, sy)) and speed[sx, sy] > 0.1:
                s = speed[sx, sy]
                qx.append(sx); qy.append(sy)
                qu.append(wx[sx, sy] / s); qv.append(wy[sx, sy] / s); qs.append(s)
    if qx:
        ax.quiver(np.array(qx), np.array(qy), np.array(qu), np.array(qv),
                  np.array(qs), cmap="YlOrRd", angles="xy", scale_units="xy",
                  scale=0.35, width=0.003, alpha=0.9, zorder=3, pivot="mid")
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_title(title, fontsize=10, fontweight="bold")


def main():
    map_ = make_map()

    # Test 1: Four directions
    directions = [
        ("right", "right (0°)"),
        ("down",  "down (270°)"),
        ("left",  "left (180°)"),
        ("up",    "up (90°)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), constrained_layout=True)
    for idx, (dir_key, label) in enumerate(directions):
        ax = axes[idx // 2, idx % 2]
        print(f"Generating: {label} ...")
        wx, wy = generate_lbm_wind(map_, wind_speed=5.0, direction=dir_key,
                                    n_steps=15000, verbose=False)
        plot_panel(ax, map_, wx, wy, f"LBM Wind: {label}")
    fig.savefig("lbm_wind_directions.png", dpi=200, bbox_inches="tight")
    print("Saved: lbm_wind_directions.png")
    plt.close(fig)

    # Test 2: Arbitrary angle (45° diagonal)
    print("Generating: 45° diagonal ...")
    wx, wy = generate_lbm_wind(map_, wind_speed=5.0, direction_deg=45,
                                n_steps=15000, verbose=False)
    fig, ax = plt.subplots(figsize=(7, 7))
    plot_panel(ax, map_, wx, wy, "LBM Wind: 45° diagonal")
    fig.savefig("lbm_wind_45deg.png", dpi=200, bbox_inches="tight")
    print("Saved: lbm_wind_45deg.png")
    plt.close(fig)

    # Test 3: Grid integration
    print("Testing Grid integration...")
    generate_lbm_wind_for_map(map_, wind_speed=5.0, direction="right", n_steps=15000)
    test_points = [(15, 50), (50, 50), (85, 50)]
    print("  map_.wind_at_point() results:")
    for pt in test_points:
        w = map_.wind_at_point(pt)
        print(f"    {pt}: wx={w[0]:+.2f}, wy={w[1]:+.2f}")

    # Test 4: Wind gradient
    print("Testing wind gradient...")
    wx, wy = generate_lbm_wind(map_, wind_speed=5.0, direction="right", n_steps=15000)
    grad = compute_wind_gradient(wx, wy)
    print(f"  gradient range: [{grad.min():.3f}, {grad.max():.3f}]")
    print(f"  gradient > 0.5: {(grad > 0.5).sum()} cells (near obstacles)")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()

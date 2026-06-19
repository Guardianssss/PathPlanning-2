"""
LBM 风场可视化通用程序 — 可选择任意 2D 地图，生成对应的 LBM 风场图。

Usage:
  python demo_lbm_map.py                          # 默认 map2D-2
  python demo_lbm_map.py --map map2D1             # 选择地图
  python demo_lbm_map.py --map map2D4 --speed 7   # 自定义风速
  python demo_lbm_map.py --map map2D2 --dir down   # 上→下风向
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common.wind.corridor_wind import generate_lbm_wind_for_map

# Available maps
MAP_FILES = {
    "map2D1": PROJECT_ROOT / "maps" / "2D" / "map2D-1.py",
    "map2D2": PROJECT_ROOT / "maps" / "2D" / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "maps" / "2D" / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "maps" / "2D" / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "maps" / "2D" / "map2D-5.py",
    "map2D6": PROJECT_ROOT / "maps" / "2D" / "map2D-6.py",
    "map2D7": PROJECT_ROOT / "maps" / "2D" / "map2D-7.py",
}


def load_map(map_name: str):
    """Load a map by name."""
    path = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location(map_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map()


def main():
    parser = argparse.ArgumentParser(description="LBM wind field visualization on 2D maps")
    parser.add_argument("--map", default="map2D2", choices=sorted(MAP_FILES.keys()),
                        help="Map name (default: map2D2)")
    parser.add_argument("--speed", type=float, default=5.0,
                        help="Wind speed in m/s (default: 5.0)")
    parser.add_argument("--dir", default="right", choices=["right", "down", "left", "up"],
                        help="Wind direction (default: right)")
    parser.add_argument("--steps", type=int, default=15000,
                        help="LBM iterations (default: 15000)")
    args = parser.parse_args()

    map_name = args.map
    map_ = load_map(map_name)
    W, H = int(map_.shape[0]), int(map_.shape[1])

    print(f"Map: {map_name} ({W}x{H})")
    print(f"Wind: {args.speed} m/s, direction={args.dir}, steps={args.steps}")

    # Generate LBM wind
    wx, wy = generate_lbm_wind_for_map(
        map_, wind_speed=args.speed, direction=args.dir,
        n_steps=args.steps, verbose=True,
    )

    speed = np.sqrt(wx**2 + wy**2)
    free_spd = speed[speed > 0.1]
    print(f"\nWind stats: max={speed.max():.1f}, mean(open)={free_spd.mean():.1f}")

    # ---- Visualization ----
    bg = np.ones((H, W, 3))
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                bg[y, x] = [0.18, 0.18, 0.18]

    speed_img = np.zeros((H, W))
    for x in range(W):
        for y in range(H):
            speed_img[y, x] = speed[x, y]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True)

    # Quiver
    ax = axes[0]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    ax.set_aspect("equal")
    stride = max(2, W // 40)
    qx, qy, qu, qv, qs = [], [], [], [], []
    for sx in range(stride // 2, W, stride):
        for sy in range(stride // 2, H, stride):
            if map_.is_expandable((sx, sy)) and speed[sx, sy] > 0.1:
                s = speed[sx, sy]
                qx.append(sx); qy.append(sy)
                qu.append(wx[sx, sy] / s); qv.append(wy[sx, sy] / s); qs.append(s)
    if qx:
        q = ax.quiver(np.array(qx), np.array(qy), np.array(qu), np.array(qv),
                      np.array(qs), cmap="YlOrRd", angles="xy", scale_units="xy",
                      scale=0.35, width=0.002, alpha=0.9, zorder=3, pivot="mid")
        plt.colorbar(q, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_title(f"{map_name}  LBM Wind Quiver ({args.dir})", fontsize=11, fontweight="bold")

    # Heatmap
    ax = axes[1]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    hm = ax.imshow(speed_img, cmap="YlOrRd", origin="lower", alpha=0.85,
                   extent=[0, W, 0, H], zorder=2, vmin=0)
    plt.colorbar(hm, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")
    ax.set_aspect("equal")
    ax.set_title(f"{map_name}  LBM Wind Speed Heatmap", fontsize=11, fontweight="bold")

    fname = f"{map_name}_lbm_wind.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

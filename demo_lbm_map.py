"""
LBM 风场 + 教师规划器（关闭后处理）联合测试程序。

风场：LBM 流体风场，左侧均匀入口。
规划器：WindAwareRRTStar2D，关闭后处理（post_optimize=False）。

Usage:
  python demo_lbm_map.py
  python demo_lbm_map.py --map map2D2
  python demo_lbm_map.py --map map2D6 --speed 7 --steps 20000
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.corridor_wind import generate_lbm_wind_for_map
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D

# Available maps
MAP_FILES = {
    "map2D1": PROJECT_ROOT / "maps" / "2D" / "map2D-1.py",
    "map2D2": PROJECT_ROOT / "maps" / "2D" / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "maps" / "2D" / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "maps" / "2D" / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "maps" / "2D" / "map2D-5.py",
    "map2D6": PROJECT_ROOT / "maps" / "2D" / "map2D-6.py",
}


def load_map(map_name: str) -> Grid:
    path = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location(map_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map()


def clear_boundary(map_: Grid) -> None:
    """Remove boundary obstacles so LBM wind can enter from the left."""
    W, H = int(map_.shape[0]), int(map_.shape[1])
    for x in range(W):
        for y in range(H):
            if x == 0 or x == W - 1 or y == 0 or y == H - 1:
                if not map_.is_expandable((x, y)):
                    map_.type_map[x, y] = TYPES.FREE


def set_boundary_for_wind(map_: Grid, wind_dir: str) -> None:
    """Set boundary walls: inlet side open, other three sides closed."""
    W, H = int(map_.shape[0]), int(map_.shape[1])
    if wind_dir in ("right", "left"):
        for x in range(W):
            map_.type_map[x, 0] = TYPES.OBSTACLE
            map_.type_map[x, H - 1] = TYPES.OBSTACLE
    else:
        for y in range(H):
            map_.type_map[0, y] = TYPES.OBSTACLE
            map_.type_map[W - 1, y] = TYPES.OBSTACLE


def main():
    parser = argparse.ArgumentParser(description="LBM wind + teacher planner test")
    parser.add_argument("--map", default="map2D2", choices=sorted(MAP_FILES.keys()))
    parser.add_argument("--speed", type=float, default=5.0, help="Wind speed (m/s)")
    parser.add_argument("--dir", default="right", choices=["right", "left", "up", "down"],
                        help="Wind direction (default: right)")
    parser.add_argument("--steps", type=int, default=15000, help="LBM iterations")
    parser.add_argument("--max-sample-step", type=int, default=3000)
    args = parser.parse_args()

    start = (5, 5)
    goal = (95, 95)

    # ---- Load map ----
    map_ = load_map(args.map)
    clear_boundary(map_)
    # Set boundary walls based on wind direction
    set_boundary_for_wind(map_, args.dir)
    map_.type_map[start] = TYPES.START
    map_.type_map[goal] = TYPES.GOAL

    # ---- Generate LBM wind ----
    print(f"Generating LBM wind ({args.speed} m/s, direction={args.dir}, {args.steps} steps)...")
    wx, wy = generate_lbm_wind_for_map(
        map_, wind_speed=args.speed, direction=args.dir,
        n_steps=args.steps, verbose=True,
    )
    speed = np.sqrt(wx**2 + wy**2)
    free = speed[speed > 0.1]
    print(f"Wind stats: max={speed.max():.1f}, mean(open)={free.mean():.1f}")

    # ---- Run teacher planner ----
    print(f"\nRunning WindAwareRRTStar2D (post_optimize=False) ...")
    planner = WindAwareRRTStar2D(
        map_=map_,
        start=start,
        goal=goal,
        max_sample_step=args.max_sample_step,
        post_optimize=False,
        use_nn_patch_sample=False,
        use_wind_aware_sample=True,
        wind_aware_sample_rate=0.30,
        use_wind_gradient_sample=True,
        wind_gradient_sample_rate=0.30,
        wind_gradient_stride=8,
    )
    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0

    info = dict(info)
    print(f"\n{'='*45}")
    print(f"Planner : {planner}")
    print(f"Map     : {args.map}")
    print(f"Success : {info.get('success', False)}")
    print(f"Time    : {elapsed:.2f}s")
    print(f"Path length : {info.get('length', 0):.1f}")
    print(f"Path points : {len(path)}")
    print(f"Headwind    : {info.get('headwind_cost', 0):.2f}")
    print(f"Crosswind   : {info.get('crosswind_cost', 0):.2f}")
    print(f"Tailwind    : {info.get('tailwind_credit', 0):.2f}")
    print(f"Wind cost   : {info.get('wind_cost', 0):.2f}")
    print(f"Turn cost   : {info.get('turn_cost', 0):.2f}")
    print(f"Total cost  : {info.get('energy_like_cost', 0):.2f}")
    print(f"{'='*45}")

    # ---- Visualization ----
    W, H = int(map_.shape[0]), int(map_.shape[1])

    # Background
    bg = np.ones((H, W, 3))
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                bg[y, x] = [0.18, 0.18, 0.18]

    # Speed heatmap
    speed_img = np.zeros((H, W))
    for x in range(W):
        for y in range(H):
            speed_img[y, x] = speed[x, y]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True)

    # ---- Left: wind quiver + path ----
    ax = axes[0]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    ax.set_aspect("equal")

    # Wind quiver (small arrows, YlOrRd)
    stride = 3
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
                      scale=0.35, width=0.002, alpha=0.85, zorder=2, pivot="mid")
        plt.colorbar(q, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")

    # Path
    if path and len(path) > 1:
        px = [p[0] for p in path]
        py = [p[1] for p in path]
        ax.plot(px, py, "-", color="#13ae00", linewidth=2.5, zorder=10, label="Path")
        ax.scatter(px[1:-1], py[1:-1], c="#000000", s=15, zorder=11,
                   edgecolors="white", linewidths=0.5)
    ax.plot(start[0], start[1], "s", color="#d62728", markersize=8, zorder=12, label="Start")
    ax.plot(goal[0], goal[1], "*", color="#1f77b4", markersize=10, zorder=12, label="Goal")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_title(f"LBM Wind + Path ({args.map})", fontsize=11, fontweight="bold")

    # ---- Right: heatmap ----
    ax = axes[1]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    hm = ax.imshow(speed_img, cmap="YlOrRd", origin="lower", alpha=0.85,
                   extent=[0, W, 0, H], zorder=2, vmin=0)
    plt.colorbar(hm, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")
    # Path on heatmap
    if path and len(path) > 1:
        px = [p[0] for p in path]
        py = [p[1] for p in path]
        ax.plot(px, py, "-", color="#13ae00", linewidth=2.5, zorder=10)
        ax.scatter(px[1:-1], py[1:-1], c="#000000", s=15, zorder=11,
                   edgecolors="white", linewidths=0.5)
    ax.plot(start[0], start[1], "s", color="#d62728", markersize=8, zorder=12)
    ax.plot(goal[0], goal[1], "*", color="#1f77b4", markersize=10, zorder=12)
    ax.set_aspect("equal")
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_title("Wind Speed Heatmap + Path", fontsize=11, fontweight="bold")

    fname = f"{args.map}_{args.dir}_lbm.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

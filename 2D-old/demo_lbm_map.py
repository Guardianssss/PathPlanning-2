"""
LBM 风场 + 多教师规划器联合可视化。

对比三种规划器:
  1. Wind-Aware RRT*（风场偏置采样，红色虚线）
  2. A* 风场能耗最优教师（绿色实线）
  3. CNN 引导 RRT*（蓝色实线，可选）

Usage:
  python demo_lbm_map.py
  python demo_lbm_map.py --map map2D2 --cnn
  python demo_lbm_map.py --map map2D6 --compare
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.corridor_wind import generate_lbm_wind_for_map
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D
from astar_wind_teacher import WindAStarTeacher, simplify_path, compute_energy

MODEL_PATH = PROJECT_ROOT / "models" / "patch_cnn_v25.pt"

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
    parser = argparse.ArgumentParser(description="LBM wind + multi-teacher comparison")
    parser.add_argument("--map", default="map2D2", choices=sorted(MAP_FILES.keys()))
    parser.add_argument("--speed", type=float, default=5.0, help="Wind speed (m/s)")
    parser.add_argument("--dir", default="right", choices=["right", "left", "up", "down"])
    parser.add_argument("--steps", type=int, default=15000, help="LBM iterations")
    parser.add_argument("--max-sample-step", type=int, default=3000)
    parser.add_argument("--cnn", action="store_true", help="Enable CNN-guided RRT*")
    parser.add_argument("--compare", action="store_true", help="Compare all three planners")
    parser.add_argument("--tree", action="store_true", help="Overlay RRT exploration tree")
    args = parser.parse_args()

    start = (5, 5)
    goal = (95, 95)

    # ---- Load map ----
    map_ = load_map(args.map)
    clear_boundary(map_)
    set_boundary_for_wind(map_, args.dir)
    map_.type_map[start] = TYPES.START
    map_.type_map[goal] = TYPES.GOAL

    # ---- Generate LBM wind ----
    print(f"Generating LBM wind ({args.speed} m/s, {args.dir}, {args.steps} steps)...")
    wx, wy = generate_lbm_wind_for_map(
        map_, wind_speed=args.speed, direction=args.dir,
        n_steps=args.steps, verbose=True,
    )
    speed_field = np.sqrt(wx**2 + wy**2)
    free = speed_field[speed_field > 0.1]
    print(f"Wind stats: max={speed_field.max():.1f}, mean(open)={free.mean():.1f}")

    # ---- Paths ----
    paths: dict[str, tuple[list[tuple[float, ...]], float, float]] = {}
    trees: dict[str, dict[tuple[float, ...], Any]] = {}

    # 1) Standard RRT*
    if args.compare or not args.cnn:
        print("\n--- Standard RRT* ---")
        t0 = time.perf_counter()
        p_rrt = RRTStar(map_=map_, start=start, goal=goal, max_sample_step=args.max_sample_step)
        raw_r, info_r = p_rrt.plan()
        info_r = dict(info_r)
        t_rrt = time.perf_counter() - t0
        if info_r.get("success") and len(raw_r) >= 2:
            e = compute_energy(raw_r, map_)
            paths["Standard RRT*"] = (raw_r, e, t_rrt)
            if args.tree and "expand" in info_r:
                trees["Standard RRT*"] = info_r["expand"]
            print(f"  energy={e:.1f}J  pts={len(raw_r)}  time={t_rrt:.2f}s")

    # 2) A* Teacher
    if args.compare or not args.cnn:
        print("\n--- A* Wind Energy Teacher ---")
        t0 = time.perf_counter()
        astar = WindAStarTeacher(map_=map_, start=start, goal=goal, diagonal=True)
        raw_a, info_a = astar.plan()
        info_a = dict(info_a)
        t_a = time.perf_counter() - t0
        if info_a.get("success") and len(raw_a) >= 2:
            apath = simplify_path(raw_a, map_=map_)
            e = compute_energy(apath, map_)
            paths["A* Teacher"] = (apath, e, t_a)
            print(f"  energy={e:.1f}J  pts={len(apath)}  time={t_a:.2f}s")

    # 3) CNN-guided RRT*
    if args.cnn or args.compare:
        if not MODEL_PATH.exists():
            print(f"\nCNN model not found: {MODEL_PATH}")
        else:
            print(f"\n--- CNN-guided RRT* ---")
            t0 = time.perf_counter()
            p_cnn = WindAwareRRTStar2D(
                map_=map_, start=start, goal=goal,
                max_sample_step=args.max_sample_step,
                use_wind_aware_sample=False,
                use_adaptive_wind_sampling=False,
                use_wind_gradient_sample=False,
                use_nn_patch_sample=True,
                nn_patch_sample_rate=0.35,
                nn_patch_model_path=str(MODEL_PATH),
                nn_patch_num_candidates=20,
                post_optimize=False,
            )
            raw_c, info_c = p_cnn.plan()
            info_c = dict(info_c)
            t_cnn = time.perf_counter() - t0
            trees_cnn: dict | None = None
    if args.tree:
        trees_cnn = info_c.get("expand", {})  # type: ignore[assignment]
    if info_c.get("success") and len(raw_c) >= 2:
                e = compute_energy(raw_c, map_)
                paths["CNN-RRT*"] = (raw_c, e, t_cnn)
                if trees_cnn:
                    trees["CNN-RRT*"] = trees_cnn  # type: ignore[index]
                print(f"  energy={e:.1f}J  pts={len(raw_c)}  time={t_cnn:.2f}s")

    # ---- Visualization ----
    W, H = int(map_.shape[0]), int(map_.shape[1])
    bg = np.ones((H, W, 3))
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                bg[y, x] = [0.18, 0.18, 0.18]

    speed_img = np.zeros((H, W))
    for x in range(W):
        for y in range(H):
            speed_img[y, x] = speed_field[x, y]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5), constrained_layout=True)

    PATH_STYLES = {
        "Standard RRT*": ("-", "#e74c3c", 1.0),
        "A* Teacher": ("-", "#2ecc71", 1.0),
        "CNN-RRT*": ("-", "#3498db", 1.0),
    }

    for ax_i, ax in enumerate(axes):
        ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
        ax.set_aspect("equal")

        if ax_i == 0:  # quiver
            stride = 3
            qx, qy, qu, qv, qs = [], [], [], [], []
            for sx in range(stride // 2, W, stride):
                for sy in range(stride // 2, H, stride):
                    if map_.is_expandable((sx, sy)) and speed_field[sx, sy] > 0.1:
                        s = speed_field[sx, sy]
                        qx.append(sx); qy.append(sy)
                        qu.append(wx[sx, sy] / s); qv.append(wy[sx, sy] / s); qs.append(s)
            if qx:
                q = ax.quiver(np.array(qx), np.array(qy), np.array(qu), np.array(qv),
                              np.array(qs), cmap="YlOrRd", angles="xy", scale_units="xy",
                              scale=0.35, width=0.002, alpha=0.85, zorder=2, pivot="mid")
                plt.colorbar(q, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")
        else:  # heatmap
            hm = ax.imshow(speed_img, cmap="YlOrRd", origin="lower", alpha=0.85,
                           extent=[0, W, 0, H], zorder=2, vmin=0)
            plt.colorbar(hm, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")

        # Plot all paths
        for name, style in PATH_STYLES.items():
            if name not in paths: continue
            p, e, t = paths[name]
            ls, color, lw = style
            px, py = [pt[0] for pt in p], [pt[1] for pt in p]
            ax.plot(px, py, ls, color=color, linewidth=lw, zorder=10,
                    label=f"{name} ({e:.0f}J, {t:.1f}s)")
            if len(px) < 30:
                ax.scatter(px[1:-1], py[1:-1], c=color, s=10, zorder=11,
                           edgecolors="white", linewidths=0.5)

        # Overlay exploration trees (--tree flag)
        TREE_COLORS = {"Standard RRT*": "#e74c3c", "CNN-RRT*": "#3498db"}
        for tree_name, tree_dict in trees.items():
            if not tree_dict: continue
            color = TREE_COLORS.get(tree_name, "#888888")
            edges_drawn = 0
            for node_key, node_val in tree_dict.items():
                if hasattr(node_val, "parent") and node_val.parent is not None:
                    parent = tree_dict.get(node_val.parent)
                    if parent is not None:
                        ax.plot([node_val.current[0], parent.current[0]],
                                [node_val.current[1], parent.current[1]],
                                "-", color=color, linewidth=0.3, alpha=0.3, zorder=3)
                        edges_drawn += 1
                        if edges_drawn >= 3000:
                            break
            if edges_drawn > 0:
                print(f"  Drew {edges_drawn} tree edges for {tree_name}")

        # Start/Goal markers
        ax.plot(start[0], start[1], "s", color="#e74c3c", markersize=8, zorder=12, label="Start")
        ax.plot(goal[0], goal[1], "*", color="#f1c40f", markersize=10, zorder=12, label="Goal")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax.set_xlim(0, W); ax.set_ylim(0, H)

    axes[0].set_title(f"LBM Wind + Paths ({args.map}, {args.dir})", fontsize=11, fontweight="bold")
    axes[1].set_title("Wind Speed Heatmap + Paths", fontsize=11, fontweight="bold")

    tag = []
    if args.compare: tag.append("compare")
    if args.cnn: tag.append("cnn")
    suffix = "_".join(tag) if tag else "wind_aware"
    fname = f"{args.map}_{args.dir}_{suffix}.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

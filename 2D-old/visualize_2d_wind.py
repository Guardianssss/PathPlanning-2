"""
2D 风场可视化 + 路径规划程序。

读取预生成的 .npz 风场数据文件，可视化风场并选择路径规划算法。

Usage:
  python visualize_2d_wind.py --data wind_data_2d/map2D2_right_5.0_0.0.npz
  python visualize_2d_wind.py --data wind_data_2d/map2D2_right_5.0_0.5.npz --planner wind-aware
  python visualize_2d_wind.py --data wind_data_2d/map2D2_right_5.0_0.5.npz --compare
  python visualize_2d_wind.py --list-data
"""

import argparse
import importlib.util
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.graph_search.a_star import AStar
from python_motion_planning.path_planner.graph_search.dijkstra import Dijkstra
from python_motion_planning.path_planner.graph_search.gbfs import GBFS
from python_motion_planning.path_planner.graph_search.jps import JPS
from python_motion_planning.path_planner.graph_search.theta_star import ThetaStar
from python_motion_planning.path_planner.graph_search.lazy_theta_star import LazyThetaStar
from python_motion_planning.path_planner.sample_search.rrt import RRT
from python_motion_planning.path_planner.sample_search.rrt_connect import RRTConnect
from python_motion_planning.path_planner.sample_search.rrt_connect_tangent import (
    RRTConnectTANGENT,
)
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.rrt_star_tangent import (
    RRTStarTangent,
)
from python_motion_planning.path_planner.hybrid_search.voronoi_planner import (
    VoronoiPlanner,
)
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import (
    WindAwareRRTStar2D,
)
from python_motion_planning.path_planner.sample_search.rrt_star_cnn import CNNRRTStar2D
from astar_wind_teacher import WindAStarTeacher, simplify_path, compute_energy

from wind_io import load_wind_data_2d, list_wind_data_files_2d, DEFAULT_WIND_DATA_2D_DIR

# ---------------------------------------------------------------------------
# 规划器注册
# ---------------------------------------------------------------------------

# 标准图搜索规划器 (不需要风场)
GRAPH_PLANNERS = {
    "astar": AStar,
    "dijkstra": Dijkstra,
    "gbfs": GBFS,
    "jps": JPS,
    "theta_star": ThetaStar,
    "lazy_theta_star": LazyThetaStar,
    "voronoi": VoronoiPlanner,
}

# 标准采样规划器 (不需要风场)
SAMPLE_PLANNERS = {
    "rrt": RRT,
    "rrt_connect": RRTConnect,
    "rrt_connect_tangent": RRTConnectTANGENT,
    "rrt_star": RRTStar,
    "rrt_star_tangent": RRTStarTangent,
}

# 风场感知规划器
WIND_PLANNERS = {"wind-aware", "wind-cnn", "a-star-teacher", "cnn-rrt"}

ALL_PLANNER_NAMES = sorted(list(GRAPH_PLANNERS) + list(SAMPLE_PLANNERS) + list(WIND_PLANNERS))


# ---------------------------------------------------------------------------
# 地图辅助 (从 .npz 重建时不需要，但 compare 模式需要)
# ---------------------------------------------------------------------------

MAP_FILES = {
    "map2D1": PROJECT_ROOT / "maps" / "2D" / "map2D-1.py",
    "map2D2": PROJECT_ROOT / "maps" / "2D" / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "maps" / "2D" / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "maps" / "2D" / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "maps" / "2D" / "map2D-5.py",
    "map2D6": PROJECT_ROOT / "maps" / "2D" / "map2D-6.py",
    "map2D7": PROJECT_ROOT / "maps" / "2D" / "map2D-7.py",
}


# ---------------------------------------------------------------------------
# 能耗计算 (复用 astar_wind_teacher.py)
# ---------------------------------------------------------------------------
DRAG_FACTOR = 0.5 * 1.225 * 0.3 * 0.04 / 0.6
CRUISE_SPEED = 7.0
MIN_GROUND_SPEED = 1.8


def compute_energy(path: list, map_: Grid) -> float:
    if len(path) < 2:
        return 0.0
    total = 0.0
    for i in range(len(path) - 1):
        p0 = np.asarray(path[i][:2], dtype=float)
        p1 = np.asarray(path[i + 1][:2], dtype=float)
        d = p1 - p0
        length = float(np.linalg.norm(d))
        if length < 1e-9:
            continue
        unit = d / length
        mid = tuple(((p0 + p1) / 2.0).tolist())
        w = np.asarray(map_.wind_at_point(mid)[:2], dtype=float)
        along = float(np.dot(w, unit))
        crosswind = float(np.linalg.norm(w - along * unit))
        gs = max(MIN_GROUND_SPEED, CRUISE_SPEED + along)
        airspeed = math.sqrt(CRUISE_SPEED**2 + crosswind**2)
        t = length / gs
        total += DRAG_FACTOR * airspeed**3 * t
    return total


# ---------------------------------------------------------------------------
# 规划器运行
# ---------------------------------------------------------------------------

def run_planner(
    name: str,
    map_: Grid,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    max_sample_step: int = 3000,
    **kwargs: Any,
) -> Optional[Tuple[list, float, float, dict]]:
    """Run a planner and return (path, energy, time, info) or None on failure."""
    t0 = time.perf_counter()

    if name in GRAPH_PLANNERS:
        cls = GRAPH_PLANNERS[name]
        if name == "voronoi":
            planner = cls(map_=map_, start=start, goal=goal, base_planner=AStar)
        else:
            planner = cls(map_=map_, start=start, goal=goal)
        raw_path, info = planner.plan()
        info = dict(info)

    elif name in SAMPLE_PLANNERS:
        cls = SAMPLE_PLANNERS[name]
        planner = cls(map_=map_, start=start, goal=goal, max_sample_step=max_sample_step)
        raw_path, info = planner.plan()
        info = dict(info)

    elif name == "wind-aware":
        planner = WindAwareRRTStar2D(
            map_=map_, start=start, goal=goal,
            max_sample_step=max_sample_step,
            use_wind_aware_sample=True,
            use_adaptive_wind_sampling=True,
            post_optimize=True,
        )
        raw_path, info = planner.plan()
        info = dict(info)

    elif name == "wind-cnn":
        model_path = PROJECT_ROOT / "models" / "patch_cnn_v25.pt"
        if not model_path.exists():
            print(f"  CNN 模型不存在: {model_path}")
            return None
        planner = WindAwareRRTStar2D(
            map_=map_, start=start, goal=goal,
            max_sample_step=max_sample_step,
            use_wind_aware_sample=False,
            use_adaptive_wind_sampling=False,
            use_nn_patch_sample=True,
            nn_patch_sample_rate=0.35,
            nn_patch_model_path=str(model_path),
            nn_patch_num_candidates=20,
            post_optimize=False,
        )
        raw_path, info = planner.plan()
        info = dict(info)

    elif name == "a-star-teacher":
        planner = WindAStarTeacher(map_=map_, start=start, goal=goal, diagonal=True)
        raw_path, info = planner.plan()
        info = dict(info)
        if info.get("success") and len(raw_path) >= 2:
            raw_path = simplify_path(raw_path, map_=map_)

    elif name == "cnn-rrt":
        planner = CNNRRTStar2D(
            map_=map_, start=start, goal=goal,
            max_sample_step=max_sample_step,
            use_nn_patch_sample=False,
            post_optimize=True,
        )
        raw_path, info = planner.plan()
        info = dict(info)

    else:
        print(f"  未知规划器: {name}")
        return None

    elapsed = time.perf_counter() - t0

    if not info.get("success") or len(raw_path) < 2:
        return None

    energy = compute_energy(raw_path, map_)
    return raw_path, energy, elapsed, info


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------

PATH_COLORS = {
    "Standard RRT*": "#e74c3c",
    "RRT* Tangent": "#e67e22",
    "A* Teacher": "#2ecc71",
    "A*": "#2ecc71",
    "Dijkstra": "#2ecc71",
    "GBFS": "#1abc9c",
    "JPS": "#3498db",
    "Theta*": "#9b59b6",
    "Lazy Theta*": "#8e44ad",
    "RRT": "#e74c3c",
    "RRT Connect": "#e74c3c",
    "RRT Connect Tangent": "#e67e22",
    "Voronoi": "#16a085",
    "Wind-Aware RRT*": "#e74c3c",
    "CNN-RRT*": "#3498db",
    "CNN RRT* (Standalone)": "#9b59b6",
    "Wind-Aware A* Teacher": "#2ecc71",
}

PLANNER_DISPLAY = {
    "rrt": "Standard RRT*",
    "rrt_star": "Standard RRT*",
    "rrt_connect": "RRT Connect",
    "rrt_connect_tangent": "RRT Connect Tangent",
    "rrt_star_tangent": "RRT* Tangent",
    "astar": "A*",
    "dijkstra": "Dijkstra",
    "gbfs": "GBFS",
    "jps": "JPS",
    "theta_star": "Theta*",
    "lazy_theta_star": "Lazy Theta*",
    "voronoi": "Voronoi",
    "wind-aware": "Wind-Aware RRT*",
    "wind-cnn": "CNN-RRT*",
    "a-star-teacher": "Wind-Aware A* Teacher",
    "cnn-rrt": "CNN RRT* (Standalone)",
}


def plot_wind_field(
    wind_x: np.ndarray,
    wind_y: np.ndarray,
    map_: Grid,
    ax: plt.Axes,
    mode: str = "quiver",
    stride: int = 2,
) -> None:
    W, H = wind_x.shape
    if mode == "quiver":
        qx, qy, qu, qv, qs = [], [], [], [], []
        for sx in range(stride // 2, W, stride):
            for sy in range(stride // 2, H, stride):
                if not map_.is_expandable((sx, sy)):
                    continue
                s = math.sqrt(wind_x[sx, sy] ** 2 + wind_y[sx, sy] ** 2)
                if s < 0.1:
                    continue
                qx.append(sx)
                qy.append(sy)
                qu.append(wind_x[sx, sy] / s)
                qv.append(wind_y[sx, sy] / s)
                qs.append(s)
        if qx:
            q = ax.quiver(
                np.array(qx), np.array(qy),
                np.array(qu), np.array(qv),
                np.array(qs),
                cmap="YlOrRd", angles="xy", scale_units="xy",
                scale=0.7, width=0.001, alpha=0.85, zorder=2, pivot="mid",
            )
            plt.colorbar(q, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")
    else:
        speed_img = np.zeros((H, W))
        for x in range(W):
            for y in range(H):
                speed_img[y, x] = math.sqrt(wind_x[x, y] ** 2 + wind_y[x, y] ** 2)
        hm = ax.imshow(
            speed_img, cmap="YlOrRd", origin="lower", alpha=0.85,
            extent=[0, W, 0, H], zorder=2, vmin=0,
        )
        plt.colorbar(hm, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")


def plot_background(ax: plt.Axes, map_: Grid) -> np.ndarray:
    W, H = int(map_.shape[0]), int(map_.shape[1])
    bg = np.ones((H, W, 3))
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                bg[y, x] = [0.18, 0.18, 0.18]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    ax.set_aspect("equal")
    return bg


def plot_path_on_ax(ax: plt.Axes, path: list, label: str, color: str) -> None:
    px = [pt[0] for pt in path]
    py = [pt[1] for pt in path]
    ax.plot(px, py, "-", color=color, linewidth=1.5, zorder=10, label=label)
    if len(px) < 30:
        ax.scatter(px[1:-1], py[1:-1], c=color, s=10, zorder=11,
                   edgecolors="white", linewidths=0.5)


def visualize(
    map_: Grid,
    wind_x: np.ndarray,
    wind_y: np.ndarray,
    paths: Dict[str, list],
    energies: Dict[str, float],
    times: Dict[str, float],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    map_label: str,
    output_path: Optional[str] = None,
) -> None:
    W, H = int(map_.shape[0]), int(map_.shape[1])
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5), constrained_layout=True)

    for ax_i, ax in enumerate(axes):
        plot_background(ax, map_)

        if ax_i == 0:
            plot_wind_field(wind_x, wind_y, map_, ax, mode="quiver")
            suffix = "+ Paths" if paths else ""
            ax.set_title(f"LBM Wind {suffix} ({map_label})", fontsize=11, fontweight="bold")
        else:
            plot_wind_field(wind_x, wind_y, map_, ax, mode="heatmap")
            suffix = "+ Paths" if paths else ""
            ax.set_title(f"Wind Speed Heatmap {suffix}", fontsize=11, fontweight="bold")

        for name, path in paths.items():
            color = PATH_COLORS.get(PLANNER_DISPLAY.get(name, name), "#888888")
            display = PLANNER_DISPLAY.get(name, name)
            e = energies.get(name, 0.0)
            t = times.get(name, 0.0)
            plot_path_on_ax(ax, path, f"{display} ({e:.0f}J, {t:.1f}s)", color)

        ax.plot(start[0], start[1], "s", color="#e74c3c", markersize=8, zorder=12, label="Start")
        ax.plot(goal[0], goal[1], "*", color="#f1c40f", markersize=10, zorder=12, label="Goal")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")
    plt.close(fig)


def list_data_files() -> None:
    files = list_wind_data_files_2d()
    if not files:
        print("没有找到 2D 风场数据文件")
        print("运行 'python generate_2d_lbm_wind.py --map <name>' 来生成")
        return

    print("可用的 2D 风场数据文件:")
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name:<45} {size_mb:5.1f} MB")


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="2D 风场可视化 + 路径规划",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --data wind_data_2d/map2D2_right_5.0_0.0.npz
  %(prog)s --data wind_data_2d/map2D2_right_5.0_0.5.npz --planner wind-aware
  %(prog)s --data wind_data_2d/map2D2_right_5.0_0.5.npz --compare
  %(prog)s --list-data

可用规划器:
  图搜索: astar, dijkstra, gbfs, jps, theta_star, lazy_theta_star, voronoi
  采样:   rrt, rrt_connect, rrt_connect_tangent, rrt_star, rrt_star_tangent
  风场:   wind-aware, wind-cnn, a-star-teacher, cnn-rrt
        """,
    )
    parser.add_argument("--data", default=None, help=".npz 风场数据文件路径")
    parser.add_argument("--planner", default=None, choices=ALL_PLANNER_NAMES,
                        help="路径规划器 (不指定则仅可视化风场)")
    parser.add_argument("--compare", action="store_true",
                        help="对比所有规划器 (Standard RRT*, A* Teacher, Wind-Aware RRT*)")
    parser.add_argument("--start", nargs=2, type=int, metavar=("X", "Y"), default=(5, 5),
                        help="起点坐标 (默认 5 5)")
    parser.add_argument("--goal", nargs=2, type=int, metavar=("X", "Y"), default=(95, 95),
                        help="终点坐标 (默认 95 95)")
    parser.add_argument("--max-sample-step", type=int, default=3000,
                        help="RRT* 最大采样步数 (默认 3000)")
    parser.add_argument("--save", default=None, help="保存图片路径 (默认自动生成)")
    parser.add_argument("--list-data", action="store_true", help="列出已有的 2D 风场数据文件")
    args = parser.parse_args()

    if args.list_data:
        list_data_files()
        return

    if not args.data:
        parser.error("--data 参数是必需的 (或使用 --list-data 查看可用文件)")

    # 加载数据
    print(f"加载: {args.data}")
    map_, meta = load_wind_data_2d(args.data)
    print(f"  地图: {meta['shape']}  风向: {meta['wind_direction']}  "
          f"风速: {meta['wind_speed']:.1f} m/s")

    # 恢复 start/goal 标记
    start = tuple(args.start)
    goal = tuple(args.goal)
    map_.type_map[start] = TYPES.START
    map_.type_map[goal] = TYPES.GOAL

    # 提取风场数据
    wind_x = map_._dense_wind_x
    wind_y = map_._dense_wind_y

    # 运行规划器
    paths: Dict[str, list] = {}
    energies: Dict[str, float] = {}
    times: Dict[str, float] = {}

    if args.compare:
        planners_to_run = ["rrt_star", "a-star-teacher", "wind-aware"]
    elif args.planner:
        planners_to_run = [args.planner]
    else:
        planners_to_run = []

    for pname in planners_to_run:
        print(f"\n--- {PLANNER_DISPLAY.get(pname, pname)} ---")
        result = run_planner(pname, map_, start, goal, args.max_sample_step)
        if result is None:
            print(f"  规划失败")
            continue
        raw_path, energy, elapsed, info = result
        paths[pname] = raw_path
        energies[pname] = energy
        times[pname] = elapsed
        print(f"  能耗: {energy:.1f}J  路径点: {len(raw_path)}  耗时: {elapsed:.2f}s")

    # 可视化
    map_label = f"{meta.get('wind_direction', '?')}, {meta['wind_speed']:.0f}m/s"
    output = args.save or f"wind_2d_{Path(args.data).stem}.png"

    if paths:
        visualize(
            map_, wind_x, wind_y,
            paths, energies, times,
            start, goal, map_label,
            output_path=output,
        )
    else:
        visualize(
            map_, wind_x, wind_y,
            {}, {}, {},
            start, goal, map_label,
            output_path=output,
        )


if __name__ == "__main__":
    main()

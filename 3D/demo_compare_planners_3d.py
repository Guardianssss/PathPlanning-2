"""
3D 路径规划算法对比 Demo — A* / 风场 A* / RRT* / CNN-RRT*

功能：
  1. 加载 Fluent 建筑地图 + 风场
  2. 四种规划器同时跑，对比路径能耗和形状
  3. 可切换地图 / 起终点 / 风场可视化

Usage:
  python 3D/demo_compare_planners_3d.py
  python 3D/demo_compare_planners_3d.py --map-index 5 --start 157 157 5 --goal 252 252 60
  python 3D/demo_compare_planners_3d.py --no-wind --no-cnn
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES, Visualizer3D
from python_motion_planning.path_planner.graph_search.a_star import AStar
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    PatchCNN3D,
    PatchFeatureExtractor3D,
)
from astar_wind_teacher_3d import (
    WindAStarTeacher3D,
    GRID_BOUNDS,
    GRID_RESOLUTION,
    simplify_path_3d,
    compute_energy_3d,
    DRAG_FACTOR,
    CRUISE_SPEED,
    MIN_GROUND_SPEED,
    CLIMB_FACTOR,
    DESCENT_FACTOR,
)

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


# ═══════════════════════════════════════════════════════════════
# 地图加载
# ═══════════════════════════════════════════════════════════════

def build_map(buildings: list, wind_npy_path: Path, inflation: int = 1) -> Grid:
    """从 Fluent 数据构建 Grid 地图。"""
    map_ = Grid(bounds=GRID_BOUNDS, resolution=GRID_RESOLUTION)
    W, H, D = map_.shape

    for b in buildings:
        cx, cz = float(b["x"]), float(b["z"])
        w, d, h = float(b["width"]), float(b["depth"]), float(b["height"])
        gx0 = max(0, min(W - 1, int(cx - w / 2.0 - GRID_BOUNDS[0][0])))
        gx1 = max(gx0 + 1, min(W, int(cx + w / 2.0 - GRID_BOUNDS[0][0])))
        gy0 = max(0, min(H - 1, int(cz - d / 2.0 - GRID_BOUNDS[1][0])))
        gy1 = max(gy0 + 1, min(H, int(cz + d / 2.0 - GRID_BOUNDS[1][0])))
        gz0, gz1 = 0, max(1, min(D, int(h)))
        map_.type_map[gx0:gx1, gy0:gy1, gz0:gz1] = TYPES.OBSTACLE

    map_.inflate_obstacles(radius=inflation)

    wind_model = np.load(wind_npy_path).astype(np.float64)
    wind_grid = wind_model.transpose(0, 2, 1, 3).copy()
    wind_grid[..., [0, 1, 2]] = wind_grid[..., [0, 2, 1]]
    obs_mask = map_.type_map.data[..., None] == TYPES.OBSTACLE
    wind_grid = np.where(obs_mask, 0.0, wind_grid)
    map_.set_dense_wind_3d(wind_grid)
    return map_


# ═══════════════════════════════════════════════════════════════
# CNN-guided RRT* wrapper
# ═══════════════════════════════════════════════════════════════

class CNNRRTStar(RRTStar):
    """RRT* with CNN-guided sampling bias."""

    def __init__(self, model_path: str, n_candidates: int = 50, **kwargs):
        super().__init__(**kwargs)
        self.n_candidates = n_candidates
        self._cnn_ready = False
        self._extractor = None
        self._model = None
        self._last_start = None
        self._last_goal = None

        if torch is None:
            raise ImportError("PyTorch required for CNN-guided RRT*")

        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        in_ch = state.get("features.0.weight", state).shape[1]
        self._model = PatchCNN3D(in_channels=in_ch)
        self._model.load_state_dict(state)
        self._model.eval()
        self._extractor = PatchFeatureExtractor3D(
            wind_scale=1.5, use_wind_gradient=True
        )

    def _ensure_cnn(self, start, goal):
        if (self._last_start != start or self._last_goal != goal):
            self._extractor.build_full_features(self.map_, start, goal)
            self._last_start = start
            self._last_goal = goal

    def _wind_cost(self, p1, p2) -> float:
        """风场能耗（父节点选择 + 重布线用）。"""
        import math as _m
        a, b = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
        d, l = b - a, float(np.linalg.norm(b - a))
        if l < 1e-9:
            return 0.0
        u, dz = d / l, b[2] - a[2]
        mid = tuple(((a + b) / 2.0).tolist())
        w = np.asarray(self.map_.wind_at_point(mid), dtype=float)
        along = float(np.dot(w, u))
        cross = float(np.linalg.norm(w - along * u))
        gs = max(MIN_GROUND_SPEED, CRUISE_SPEED + along)
        va = _m.sqrt(CRUISE_SPEED ** 2 + cross ** 2)
        e = DRAG_FACTOR * va ** 3 * l / gs
        return e + (CLIMB_FACTOR * dz if dz > 0 else DESCENT_FACTOR * abs(dz))

    def _euclidean(self, p1, p2) -> float:
        return float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float)))

    def _generate_random_node(self) -> Node:
        """用 CNN 引导在树节点附近采样，80% 局部 + 20% 均匀。"""
        from python_motion_planning.common import Node as N

        if self._model is None or np.random.random() > 0.8:
            return super()._generate_random_node()

        self._ensure_cnn(self.start, self.goal)
        W, H, D = self.map_.shape

        candidates = []
        tree_keys = list(self.tree.keys()) if hasattr(self, 'tree') and self.tree else None
        if tree_keys and len(tree_keys) > 5:
            centers = [np.array(tree_keys[i], dtype=float)
                       for i in np.random.choice(len(tree_keys), min(5, len(tree_keys)), replace=False)]
            for _ in range(self.n_candidates):
                c = centers[np.random.randint(len(centers))] + np.random.randn(3) * 15.0
                candidates.append((float(np.clip(c[0], 0, W - 0.01)),
                                   float(np.clip(c[1], 0, H - 0.01)),
                                   float(np.clip(c[2], 0, D - 0.01))))
        else:
            for _ in range(self.n_candidates):
                candidates.append((float(np.random.uniform(0, W)),
                                   float(np.random.uniform(0, H)),
                                   float(np.random.uniform(0, D))))

        with torch.no_grad():
            patches = [self._extractor.extract_patch(*c) for c in candidates]
            batch = torch.from_numpy(np.stack(patches, 0)).float()
            logits = self._model(batch).squeeze(-1).numpy()
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -15, 15)))
            probs /= probs.sum() + 1e-12

        return N(candidates[int(np.random.choice(len(candidates), p=probs))], None, 0, 0)


# ═══════════════════════════════════════════════════════════════
# 规划器统一接口
# ═══════════════════════════════════════════════════════════════

def run_planner(name: str, map_: Grid, start, goal, opts: dict) -> tuple:
    """运行指定规划器，返回 (path, energy, time, success)。"""
    t0 = time.time()

    if name == "AStar":
        planner = AStar(map_=map_, start=start, goal=goal, diagonal=True)
        raw, info = planner.plan()
        info = dict(info)
        if not info.get("success"):
            return None, float("inf"), time.time() - t0, False
        path = simplify_path_3d(raw, map_=map_)
        energy = compute_energy_3d(path, map_)

    elif name == "WindAStar":
        planner = WindAStarTeacher3D(map_=map_, start=start, goal=goal, diagonal=True)
        raw, info = planner.plan()
        info = dict(info)
        if not info.get("success"):
            return None, float("inf"), time.time() - t0, False
        path = simplify_path_3d(raw, map_=map_)
        energy = compute_energy_3d(path, map_)
        if opts.get("refine"):
            from astar_wind_teacher_3d import refine_path_3d
            ref_path, ref_info = refine_path_3d(path, map_)
            if ref_info["success"] and compute_energy_3d(ref_path, map_) <= energy * 1.02:
                path, energy = ref_path, compute_energy_3d(ref_path, map_)

    elif name == "RRTStar":
        max_step = opts.get("rrt_max_steps", 5000)
        planner = RRTStar(map_=map_, start=start, goal=goal, max_sample_step=max_step)
        raw, info = planner.plan()
        info = dict(info)
        if not info.get("success"):
            return None, float("inf"), time.time() - t0, False
        path = simplify_path_3d(raw, map_=map_)
        energy = compute_energy_3d(path, map_)

    elif name == "CNN_RRTStar":
        max_step = opts.get("rrt_max_steps", 3000)
        model_path = opts.get("model_path", "")
        if not model_path:
            print("  [SKIP CNN_RRTStar] 未指定模型路径")
            return None, float("inf"), 0, False
        planner = CNNRRTStar(
            model_path=model_path,
            n_candidates=50,
            map_=map_, start=start, goal=goal,
            max_sample_step=max_step,
        )
        raw, info = planner.plan()
        info = dict(info)
        if not info.get("success"):
            return None, float("inf"), time.time() - t0, False
        path = simplify_path_3d(raw, map_=map_)
        energy = compute_energy_3d(path, map_)

    else:
        raise ValueError(f"Unknown planner: {name}")

    return path, energy, time.time() - t0, True


# ═══════════════════════════════════════════════════════════════
# 可视化
# ═══════════════════════════════════════════════════════════════

def visualize_all(map_: Grid, results: dict, start_w, goal_w,
                  show_wind: bool = True, screenshot: str | None = None):
    """在 Visualizer3D 中绘制地图 + 多条路径 + 可选风场。"""
    vis = Visualizer3D(
        window_size=(1400, 1000),
        show_axes=True,
        cmap_dict={
            TYPES.FREE: "#ffffff",
            TYPES.OBSTACLE: "#808080",
            TYPES.START: "#ff0000",
            TYPES.GOAL: "#1155cc",
            TYPES.INFLATION: "#d9d9d9",
        },
    )

    vis.plot_grid_map(map_, alpha_3d={
        TYPES.FREE: 0.0,
        TYPES.OBSTACLE: 0.85,
        TYPES.START: 0.8,
        TYPES.GOAL: 0.8,
        TYPES.INFLATION: 0.0,
    })

    # 路径颜色
    colors = {
        "AStar": "#888888",
        "WindAStar": "#13ae00",
        "RRTStar": "#1f77b4",
        "CNN_RRTStar": "#ff6600",
    }

    for name, (path, energy, t, ok) in results.items():
        if not ok or path is None:
            continue
        color = colors.get(name, "#000000")
        vis.plot_path(path, color=color, linewidth=4)
        print(f"  {name}: energy={energy:.0f}  time={t:.2f}s  len={len(path)}")

    # 起终点
    vis.plot_points([start_w], color="#ff0000", point_size=20)
    vis.plot_points([goal_w], color="#0000ff", point_size=20)

    # 标题
    title_lines = [f"Planner Comparison | {Path(screenshot or '').stem}"]
    for name, (path, energy, t, ok) in results.items():
        if ok:
            title_lines.append(f"{name}: E={energy:.0f} t={t:.2f}s")
    vis.set_title(" | ".join(title_lines))

    if show_wind:
        try:
            import pyvista as pv
            points, vectors = map_.sample_wind_field(
                stride=(6, 6, 6), map_frame=True, min_magnitude=0.2
            )
            if len(points) > 0:
                directions = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
                mags = np.linalg.norm(vectors, axis=1)
                cloud = pv.PolyData(points)
                cloud["direction"] = directions
                cloud["magnitude"] = mags
                glyph = cloud.glyph(orient="direction", scale=False, factor=2.0, geom=pv.Arrow())
                vis.pv_plotter.add_mesh(glyph, scalars="magnitude", cmap="YlOrRd",
                                        opacity=0.5, show_scalar_bar=False)
        except Exception:
            pass

    if screenshot:
        vis.savefig(screenshot)
        print(f"截图已保存: {screenshot}")

    vis.show()
    vis.close()


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="3D 规划器对比 Demo")
    parser.add_argument("--geometry", type=str, default="3D/fluent_batch/geometry")
    parser.add_argument("--wind", type=str, default="3D/fluent_batch/wind_fields")
    parser.add_argument("--model", type=str, default="models/patch_cnn_3d_v2.pt")
    parser.add_argument("--map-index", type=int, default=0, help="使用第几个 json+npy 对")
    parser.add_argument("--start", nargs=3, type=int, default=None, help="起点(世界坐标)")
    parser.add_argument("--goal", nargs=3, type=int, default=None, help="终点(世界坐标)")
    parser.add_argument("--refine", action="store_true", help="教师路径精调")
    parser.add_argument("--rrt-steps", type=int, default=5000, help="RRT* 最大迭代")
    parser.add_argument("--cnn-rrt-steps", type=int, default=3000, help="CNN-RRT* 最大迭代")
    parser.add_argument("--no-wind", action="store_true", help="隐藏风场箭头")
    parser.add_argument("--no-cnn", action="store_true", help="跳过 CNN-RRT*")
    parser.add_argument("--no-astar", action="store_true", help="跳过 A*")
    parser.add_argument("--screenshot", type=str, default=None, help="截图保存路径")
    args = parser.parse_args()

    # 加载地图
    json_dir = Path(args.geometry)
    wind_dir = Path(args.wind)
    json_files = sorted(json_dir.glob("building_*.json"))
    if not json_files:
        raise FileNotFoundError(f"未找到 json 文件在 {args.geometry}")
    json_path = json_files[args.map_index]
    wind_path = wind_dir / f"{json_path.stem}.npy"

    with json_path.open() as f:
        buildings = json.load(f).get("buildings", [])
    print(f"地图: {json_path.name}")
    print(f"建筑: {len(buildings)} 个")

    map_ = build_map(buildings, wind_path)
    print(f"Grid: {map_.shape}, 障碍物: {np.count_nonzero(map_.type_map.data == TYPES.OBSTACLE)}")

    # 起终点（统一使用 Grid 索引 0~99）
    if args.start and args.goal:
        start = tuple(args.start)
        goal = tuple(args.goal)
        start_w = start
        goal_w = goal
    else:
        for s, g in [((2, 2, 5), (96, 96, 5)), ((2, 96, 5), (96, 2, 5))]:
            if map_.is_expandable(s) and map_.is_expandable(g):
                start, goal = s, g
                start_w, goal_w = start, goal
                break
    print(f"  Start: {start}  Goal: {goal}")

    # 运行规划器
    results: dict[str, tuple] = {}
    opts = {
        "refine": args.refine,
        "rrt_max_steps": args.rrt_steps,
        "model_path": args.model if not args.no_cnn else "",
    }

    if not args.no_astar:
        print("\n[1/4] AStar (无风基线)...")
        results["AStar"] = run_planner("AStar", map_, start, goal, opts)

    print("\n[2/4] WindAStar (风场教师)...")
    results["WindAStar"] = run_planner("WindAStar", map_, start, goal, opts)

    print("\n[3/4] RRTStar (随机采样)...")
    results["RRTStar"] = run_planner("RRTStar", map_, start, goal, opts)

    if not args.no_cnn and Path(args.model).exists():
        print("\n[4/4] CNN_RRTStar (CNN 引导采样)...")
        results["CNN_RRTStar"] = run_planner("CNN_RRTStar", map_, start, goal, opts)
    else:
        results["CNN_RRTStar"] = (None, float("inf"), 0, False)

    print("\n" + "=" * 60)
    for name, (path, energy, t, ok) in results.items():
        if ok:
            improvement = ""
            if name == "WindAStar" and results.get("AStar") and results["AStar"][3]:
                e_base = results["AStar"][1]
                imp = (e_base - energy) / max(1e-9, e_base)
                improvement = f"  vs AStar: {imp:+.1%}"
            print(f"{name:15s}  energy={energy:>8.0f}  time={t:.2f}s  len={len(path):>4d}{improvement}")
        else:
            print(f"{name:15s}  FAILED")

    # 可视化
    if not args.no_wind:
        visualize_all(map_, results, start_w, goal_w,
                      show_wind=True, screenshot=args.screenshot)
    else:
        visualize_all(map_, results, start_w, goal_w,
                      show_wind=False, screenshot=args.screenshot)


if __name__ == "__main__":
    main()

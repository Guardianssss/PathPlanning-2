"""
批处理实验：RRT* vs CNN-RRT* 多地图多起终点对比

统计维度：
  - 成功率（路径是否找到）
  - 综合能耗（风场感知）
  - 路径欧氏距离
  - 规划时间

Usage:
  python 3D/benchmark_rrt_vs_cnn.py --num-maps 10 --pairs-per-map 5
  python 3D/benchmark_rrt_vs_cnn.py --num-maps 50 --pairs-per-map 8 -o benchmark_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES, Node
from python_motion_planning.common.utils.child_tree import ChildTree
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    PatchCNN3D,
    PatchFeatureExtractor3D,
)
from astar_wind_teacher_3d import (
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
except ImportError:
    torch = None


# ═══════════════════════════════════════════════════════════════
# 地图
# ═══════════════════════════════════════════════════════════════

def build_map(buildings: list, wind_npy_path: Path) -> Grid:
    """构建 Grid 地图（含风场）。"""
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
    map_.inflate_obstacles(radius=1)
    wind_model = np.load(wind_npy_path).astype(np.float64)
    wind_grid = wind_model.transpose(0, 2, 1, 3).copy()
    wind_grid[..., [0, 1, 2]] = wind_grid[..., [0, 2, 1]]
    obs_mask = map_.type_map.data[..., None] == TYPES.OBSTACLE
    wind_grid = np.where(obs_mask, 0.0, wind_grid)
    map_.set_dense_wind_3d(wind_grid)
    return map_


def generate_sg_pair(map_: Grid, rng: np.random.RandomState,
                     max_tries: int = 50) -> tuple | None:
    """随机生成一个有效的起终点对。"""
    height_pool = [(3, 6), (20, 30), (50, 70)]
    dir_pool = [
        ((0, 4), (0, 99), (95, 99), (0, 99)),
        ((95, 99), (0, 99), (0, 4), (0, 99)),
        ((0, 99), (0, 4), (0, 99), (95, 99)),
        ((0, 4), (0, 4), (95, 99), (95, 99)),
        ((95, 99), (95, 99), (0, 4), (0, 4)),
    ]
    for _ in range(max_tries):
        h_min, h_max = height_pool[rng.randint(0, len(height_pool))]
        s_x, s_y, g_x, g_y = dir_pool[rng.randint(0, len(dir_pool))]
        sx, sy, sz = (rng.randint(s_x[0], s_x[1] + 1),
                      rng.randint(s_y[0], s_y[1] + 1),
                      rng.randint(h_min, h_max))
        gx, gy, gz = (rng.randint(g_x[0], g_x[1] + 1),
                      rng.randint(g_y[0], g_y[1] + 1),
                      rng.randint(h_min, h_max))
        if not map_.is_expandable((sx, sy, sz)):
            continue
        if not map_.is_expandable((gx, gy, gz)):
            continue
        if (sx, sy, sz) == (gx, gy, gz):
            continue
        dist = math.hypot(sx - gx, sy - gy, sz - gz)
        if dist < 80:
            continue
        return (sx, sy, sz), (gx, gy, gz)
    return None


# ═══════════════════════════════════════════════════════════════
# CNN-RRT* 包装
# ═══════════════════════════════════════════════════════════════

class CNNRRTStar(RRTStar):
    """RRT* with CNN-guided sampling bias."""

    def __init__(self, model_path: str, n_candidates: int = 50, **kwargs):
        super().__init__(**kwargs)
        self.n_candidates = n_candidates
        self._extractor = None
        self._model = None
        self._start_c = None
        self._goal_c = None

        if torch is None:
            raise ImportError("PyTorch required")
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        in_ch = state.get("features.0.weight", state).shape[1]
        self._model = PatchCNN3D(in_channels=in_ch)
        self._model.load_state_dict(state)
        self._model.eval()
        self._extractor = PatchFeatureExtractor3D(wind_scale=1.5, use_wind_gradient=True)

    def _ensure_cnn(self):
        if self._start_c != self.start or self._goal_c != self.goal:
            self._extractor.build_full_features(self.map_, self.start, self.goal)
            self._start_c, self._goal_c = self.start, self.goal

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

    def _hybrid_cost(self, p1, p2, wind_weight=0.3) -> float:
        """混合代价 = 欧氏距离 + wind_weight × 风场能耗。

        欧氏骨架保证 RRT* 正常收敛，风场项做偏好微调。
        """
        return self._euclidean(p1, p2) + wind_weight * self._wind_cost(p1, p2)

    def _euclidean(self, p1, p2) -> float:
        return float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float)))

    def _generate_random_node(self) -> Node:
        # 80% CNN 局部引导采样，20% 均匀采样（保持探索性）
        if self._model is None or np.random.random() > 0.8:
            return super()._generate_random_node()

        self._ensure_cnn()

        # ── 在树节点附近采样（高斯分布），而非全图均匀 ───────
        candidates = []
        W, H, D = self.map_.shape
        tree_keys = list(self.tree.keys()) if hasattr(self, 'tree') and self.tree else None

        if tree_keys and len(tree_keys) > 5:
            # 从树中随机选 5 个已有节点作为中心
            centers = [np.array(tree_keys[i], dtype=float)
                       for i in np.random.choice(len(tree_keys), min(5, len(tree_keys)), replace=False)]
            for _ in range(self.n_candidates):
                center = centers[np.random.randint(len(centers))]
                # 高斯偏移，std = 15（探索半径）
                pt = center + np.random.randn(3) * 15.0
                pt = np.clip(pt, [0, 0, 0], [W - 0.01, H - 0.01, D - 0.01])
                candidates.append((float(pt[0]), float(pt[1]), float(pt[2])))
        else:
            # 树还未建立，回退到均匀采样
            for _ in range(self.n_candidates):
                candidates.append((
                    float(np.random.uniform(0, W)),
                    float(np.random.uniform(0, H)),
                    float(np.random.uniform(0, D)),
                ))

        with torch.no_grad():
            patches = [self._extractor.extract_patch(*c) for c in candidates]
            batch = torch.from_numpy(np.stack(patches, 0)).float()
            logits = self._model(batch).squeeze(-1).numpy()
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -15, 15)))
            probs = probs / (probs.sum() + 1e-12)

        idx = int(np.random.choice(len(candidates), p=probs))
        return Node(candidates[idx], None, 0, 0)

    def plan(self):
        """覆盖 RRT*.plan()：父节点选择 + 重布线用风场能耗，目标阈值保持欧氏距离。"""
        self._tree = {}
        self._child = ChildTree()
        start_node = Node(self.start, None, 0, 0)
        self._tree[self.start] = start_node
        if self.use_faiss:
            import faiss
            faiss_index = faiss.IndexFlatL2(self.dim)
            faiss_nodes = []
            self._faiss_add_node(start_node, faiss_index, faiss_nodes)

        i = 0
        first_success_i = None
        while True:
            if self.stop_func(i, first_success_i, self.max_sample_step):
                break
            i += 1

            node_rand = self._generate_random_node()
            if node_rand.current in self._tree:
                continue

            node_nearest = self._get_nearest_node(self._tree, node_rand,
                                                  faiss_index if self.use_faiss else None,
                                                  faiss_nodes if self.use_faiss else None)
            node_new = self._steer(node_nearest, node_rand)
            if node_new is None:
                continue
            if self.map_.in_collision(
                self.map_.point_float_to_int(node_nearest.current),
                self.map_.point_float_to_int(node_new.current)
            ):
                continue

            near_nodes = self._get_near_nodes(node_new,
                                              faiss_index if self.use_faiss else None,
                                              faiss_nodes if self.use_faiss else None)

            # 父节点选择（混合代价）
            min_p, min_c = node_nearest, node_nearest.g + self._hybrid_cost(node_nearest.current, node_new.current)
            for node in near_nodes:
                if self.map_.in_collision(
                    self.map_.point_float_to_int(node.current),
                    self.map_.point_float_to_int(node_new.current)
                ):
                    continue
                c = node.g + self._hybrid_cost(node.current, node_new.current)
                if c < min_c:
                    min_p, min_c = node, c

            if self.propagate_cost_to_children:
                self._child.remove(node_new.parent, node_new.current)
                self._child.add(min_p.current, node_new.current)
            node_new.parent = min_p.current
            node_new.g = min_c
            self._tree[node_new.current] = node_new
            if self.use_faiss:
                self._faiss_add_node(node_new, faiss_index, faiss_nodes)

            # 重布线（混合代价）
            for node in near_nodes:
                if node.current == min_p.current:
                    continue
                if self.map_.in_collision(
                    self.map_.point_float_to_int(node.current),
                    self.map_.point_float_to_int(node_new.current)
                ):
                    continue
                nc = node_new.g + self._hybrid_cost(node_new.current, node.current)
                if nc < node.g:
                    if self.propagate_cost_to_children:
                        self._child.remove(node.parent, node.current)
                        self._child.add(node_new.current, node.current)
                    node.parent = node_new.current
                    node.g = nc
                    self._tree[node.current] = node
                    if self.propagate_cost_to_children:
                        self._propagate_cost_to_children(node)

            # 目标检查（欧氏距离阈值，混合代价）
            if self._euclidean(node_new.current, self.goal) <= self.max_dist:
                if not self.map_.in_collision(
                    self.map_.point_float_to_int(node_new.current),
                    self.map_.point_float_to_int(self.goal)
                ):
                    goal_cost = node_new.g + self._hybrid_cost(node_new.current, self.goal)
                    if self.goal not in self._tree or goal_cost < self._tree[self.goal].g:
                        if node_new.current == self.goal:
                            self._tree[self.goal] = node_new
                        else:
                            self._tree[self.goal] = Node(self.goal, node_new.current, goal_cost, 0)
                        path, length, cost = self.extract_path(self._tree)
                        if first_success_i is None:
                            first_success_i = i
                        self.best_results = path, {
                            "success": True, "start": self.start, "goal": self.goal,
                            "length": length, "cost": cost,
                            "first_success_step": first_success_i, "best_step": i,
                            "total_step": i, "expand": self._tree,
                        }

        self.best_results[1]["total_step"] = i
        self.best_results[1]["expand"] = self._tree
        return self.best_results


# ═══════════════════════════════════════════════════════════════
# 运行
# ═══════════════════════════════════════════════════════════════

def run_one(map_, start, goal, model_path, rrt_steps, cnn_steps, runs=3) -> dict:
    """对一组起终点运行规划器多次，取最优能耗。"""
    result = {"start": str(start), "goal": str(goal)}

    best_rrt = {"ok": False, "energy": float("inf"), "length": 0, "nodes": 0, "time": 0}
    best_cnn = {"ok": False, "energy": float("inf"), "length": 0, "nodes": 0, "time": 0}

    for _ in range(runs):
        # —— RRT* ——
        t0 = time.time()
        planner = RRTStar(map_=map_, start=start, goal=goal, max_sample_step=rrt_steps)
        raw, info = planner.plan()
        info = dict(info)
        dt = time.time() - t0
        if info.get("success"):
            path = simplify_path_3d(raw, map_=map_)
            e = compute_energy_3d(path, map_)
            if e < best_rrt["energy"]:
                best_rrt = {"ok": True, "energy": e,
                            "length": sum(math.dist(path[i], path[i+1]) for i in range(len(path)-1)),
                            "nodes": len(path), "time": dt}

        # —— CNN-RRT* ——
        t0 = time.time()
        planner2 = CNNRRTStar(
            model_path=model_path, n_candidates=50,
            map_=map_, start=start, goal=goal, max_sample_step=cnn_steps,
        )
        raw2, info2 = planner2.plan()
        info2 = dict(info2)
        dt = time.time() - t0
        if info2.get("success"):
            path2 = simplify_path_3d(raw2, map_=map_)
            e2 = compute_energy_3d(path2, map_)
            if e2 < best_cnn["energy"]:
                best_cnn = {"ok": True, "energy": e2,
                            "length": sum(math.dist(path2[i], path2[i+1]) for i in range(len(path2)-1)),
                            "nodes": len(path2), "time": dt}

    result["rrt_ok"] = best_rrt["ok"]
    result["rrt_energy"] = best_rrt["energy"]
    result["rrt_length"] = best_rrt["length"]
    result["rrt_nodes"] = best_rrt["nodes"]
    result["rrt_time"] = best_rrt["time"]

    result["cnn_ok"] = best_cnn["ok"]
    result["cnn_energy"] = best_cnn["energy"]
    result["cnn_length"] = best_cnn["length"]
    result["cnn_nodes"] = best_cnn["nodes"]
    result["cnn_time"] = best_cnn["time"]

    return result


# ═══════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="RRT* vs CNN-RRT* 批量实验")
    parser.add_argument("--geometry", type=str, default="3D/fluent_batch/geometry")
    parser.add_argument("--wind", type=str, default="3D/fluent_batch/wind_fields")
    parser.add_argument("--model", type=str, default="models/patch_cnn_3d_v2.pt")
    parser.add_argument("--num-maps", type=int, default=10)
    parser.add_argument("--pairs-per-map", type=int, default=5)
    parser.add_argument("--rrt-steps", type=int, default=5000)
    parser.add_argument("--cnn-steps", type=int, default=3000)
    parser.add_argument("-o", "--output", type=str, default="benchmark_results.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=3,
                        help="每对起终点重复次数，取最优能耗（默认 3，越大越稳定）")
    args = parser.parse_args()

    if not Path(args.model).exists():
        raise FileNotFoundError(f"模型文件不存在: {args.model}")

    # 加载地图对
    pairs: list[tuple[Path, Path]] = []
    for jf in sorted(Path(args.geometry).glob("building_*json"))[:args.num_maps]:
        wf = Path(args.wind) / f"{jf.stem}.npy"
        if wf.exists():
            pairs.append((jf, wf))

    print(f"\n地图: {len(pairs)} 个")
    print(f"每地图: {args.pairs_per_map} 组起终点")
    print(f"RRT* steps: {args.rrt_steps}, CNN steps: {args.cnn_steps}")
    print(f"模型: {args.model}")

    rng = np.random.RandomState(args.seed)
    rows: list[dict] = []

    for map_i, (json_path, wind_path) in enumerate(pairs):
        with json_path.open() as f:
            buildings = json.load(f).get("buildings", [])
        map_ = build_map(buildings, wind_path)
        n_obs = int(np.count_nonzero(map_.type_map.data == TYPES.OBSTACLE))
        print(f"\n[{map_i + 1}/{len(pairs)}] {json_path.stem}  obs={n_obs}")

        for pair_i in range(args.pairs_per_map):
            sg = generate_sg_pair(map_, rng)
            if sg is None:
                continue
            start, goal = sg
            row = {"map": json_path.stem}
            row.update(run_one(map_, start, goal, args.model, args.rrt_steps, args.cnn_steps, args.runs))
            rows.append(row)

            # 打印
            def fmt(v, unit=""):
                if v is None:
                    return "FAIL"
                return f"{v:.1f}{unit}"

            rrt_e = row.get("rrt_energy") if row.get("rrt_ok") else None
            cnn_e = row.get("cnn_energy") if row.get("cnn_ok") else None
            rrt_l = row.get("rrt_length") if row.get("rrt_ok") else None
            cnn_l = row.get("cnn_length") if row.get("cnn_ok") else None

            if rrt_e and cnn_e:
                imp = (rrt_e - cnn_e) / max(1e-9, rrt_e)
                print(f"  [{pair_i + 1}] E: RRT*={fmt(rrt_e)}  CNN={fmt(cnn_e)}  "
                      f"imp={imp:+.1%}  "
                      f"Len: RRT*={fmt(rrt_l)}  CNN={fmt(cnn_l)}")
            else:
                print(f"  [{pair_i + 1}] RRT*={fmt(rrt_e)}  CNN={fmt(cnn_e)}")

    # 统计
    rrt_ok = [r for r in rows if r.get("rrt_ok")]
    cnn_ok = [r for r in rows if r.get("cnn_ok")]
    both_ok = [r for r in rows if r.get("rrt_ok") and r.get("cnn_ok")]

    print(f"\n{'=' * 60}")
    print(f"总计: {len(rows)} 组尝试")
    print(f"RRT* 成功: {len(rrt_ok)}/{len(rows)} ({100 * len(rrt_ok) / max(1, len(rows)):.0f}%)")
    print(f"CNN  成功: {len(cnn_ok)}/{len(rows)} ({100 * len(cnn_ok) / max(1, len(rows)):.0f}%)")

    if both_ok:
        e_base = np.mean([r["rrt_energy"] for r in both_ok])
        e_cnn = np.mean([r["cnn_energy"] for r in both_ok])
        l_base = np.mean([r["rrt_length"] for r in both_ok])
        l_cnn = np.mean([r["cnn_length"] for r in both_ok])
        t_base = np.mean([r["rrt_time"] for r in both_ok])
        t_cnn = np.mean([r["cnn_time"] for r in both_ok])

        print(f"\n—— 双方均成功的 {len(both_ok)} 组 ——")
        print(f"{'指标':<15}  {'RRT*':>12}  {'CNN-RRT*':>12}  {'改善':>10}")
        print(f"{'─' * 51}")
        print(f"{'综合能耗':<15}  {e_base:>10.1f}  {e_cnn:>10.1f}  {(e_cnn - e_base)/e_base:>+9.1%}")
        print(f"{'路径长度':<15}  {l_base:>10.1f}  {l_cnn:>10.1f}  {(l_cnn - l_base)/l_base:>+9.1%}")
        print(f"{'规划时间':<15}  {t_base:>10.2f}s {t_cnn:>10.2f}s  {(t_cnn - t_base)/t_base:>+9.1%}")

    # 保存 CSV
    fieldnames = ["map", "start", "goal",
                  "rrt_ok", "rrt_energy", "rrt_length", "rrt_nodes", "rrt_time",
                  "cnn_ok", "cnn_energy", "cnn_length", "cnn_nodes", "cnn_time"]
    with Path(args.output).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\n结果已保存: {args.output}")


if __name__ == "__main__":
    main()



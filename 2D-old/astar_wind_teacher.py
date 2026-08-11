"""
A* + 风场能耗代价 — 数据集教师路径规划器

继承 AStar，仅覆盖 get_cost 和 get_heuristic：
  - get_cost: 用 UAV 气动能耗模型替代欧氏距离
  - get_heuristic: 用无风最优能耗下界（admissible）

代价函数与 generate_dataset_v10.py::compute_energy 完全一致。

Usage:
  python astar_wind_teacher.py              # 可视化单条路径
  python astar_wind_teacher.py --compare    # 与 RRT* 教师对比
"""

import argparse
import math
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
from python_motion_planning.path_planner.graph_search.a_star import AStar
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import (
    WindAwareRRTStar2D,
)


# ── UAV 气动参数 (与 generate_dataset_v10.py 一致) ───────────

DRAG_FACTOR = 0.5 * 1.225 * 0.3 * 0.04 / 0.6   # ≈ 0.01225
CRUISE_SPEED = 7.0
MIN_GROUND_SPEED = 1.8


# ── 核心规划器 ─────────────────────────────────────────────

class WindAStarTeacher(AStar):
    """A* with UAV wind-aware energy cost — dataset teacher planner.

    仅覆盖两个方法，复用 AStar 的完整 OPEN/CLOSED/邻居/路径提取逻辑：
      - get_cost: 物理能耗模型 (DRAG_FACTOR × airspeed³ × t)
      - get_heuristic: 无风最优能耗下界 (admissible)
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # 预计算启发式常数: DRAG_FACTOR × cruise_speed²
        # h = 该常数 × 距离 = 无风无阻力的最乐观能耗
        self._h_factor = DRAG_FACTOR * CRUISE_SPEED ** 2

    def __str__(self) -> str:
        return "Wind-Aware A* Teacher"

    def get_neighbors(self, node, diagonal=True):
        """对角线扩展时检查伴随格（corner-cutting prevention）。"""
        offsets = self.map_._diagonal_offsets if diagonal else self.map_._orthogonal_offsets
        neighbors = [node + offset for offset in offsets]
        filtered = []
        for neighbor in neighbors:
            if not self.map_.is_expandable(neighbor.current, node.current):
                continue
            dx = neighbor.current[0] - node.current[0]
            dy = neighbor.current[1] - node.current[1]
            if abs(dx) == 1 and abs(dy) == 1:
                if not self.map_.is_expandable((node.current[0] + dx, node.current[1]), node.current):
                    continue
                if not self.map_.is_expandable((node.current[0], node.current[1] + dy), node.current):
                    continue
            filtered.append(neighbor)
        return filtered

    def plan(self):
        """A* plan 覆盖：用 corner-cutting 安全的 get_neighbors。"""
        import heapq
        from python_motion_planning.common import Node

        OPEN = []
        start_node = Node(self.start, None, 0, self.get_heuristic(self.start))
        heapq.heappush(OPEN, start_node)
        CLOSED = dict()

        while OPEN:
            node = heapq.heappop(OPEN)
            if node.current in CLOSED:
                continue
            if node.current == self.goal:
                CLOSED[node.current] = node
                path, length, cost = self.extract_path(CLOSED)
                return path, {"success": True, "start": self.start, "goal": self.goal,
                              "length": length, "cost": cost, "expand": CLOSED}

            for node_n in self.get_neighbors(node, diagonal=self.diagonal):
                if node_n.current in CLOSED:
                    continue
                node_n.g = node.g + self.get_cost(node.current, node_n.current)
                node_n.h = self.get_heuristic(node_n.current)
                if node_n.current == self.goal:
                    heapq.heappush(OPEN, node_n)
                    break
                heapq.heappush(OPEN, node_n)

            CLOSED[node.current] = node

        self.failed_info[1]["expand"] = CLOSED
        return self.failed_info

    def get_cost(self, p1, p2) -> float:
        """单边能耗代价 — 固定油门物理模型。

        空速恒定（油门不变），风改变地速和飞行方向。
        能耗 = ½ρCdA/η × V_A³ × t，其中 V_A = sqrt(V_cruise² + V_cross²)
        """
        d0 = np.asarray(p1, dtype=float)
        d1 = np.asarray(p2, dtype=float)
        delta = d1 - d0
        length = float(np.linalg.norm(delta))
        if length < 1e-9:
            return 0.0

        unit = delta / length
        mid = tuple(((d0 + d1) / 2.0).tolist())
        w = np.asarray(self.map_.wind_at_point(mid)[:2], dtype=float)

        along = float(np.dot(w, unit))
        crosswind = float(np.linalg.norm(w - along * unit))

        gs = max(MIN_GROUND_SPEED, CRUISE_SPEED + along)
        airspeed = math.sqrt(CRUISE_SPEED ** 2 + crosswind ** 2)
        t = length / gs
        return DRAG_FACTOR * airspeed ** 3 * t

    def get_heuristic(self, point) -> float:
        """无风最优能耗下界 — admissible 且 consistent。

        h(n) = DRAG_FACTOR × cruise_speed² × euclidean_dist(n, goal)

        推导：任何路径的实际能耗 ≥ DRAG_FACTOR × cruise_speed² × 总距离，
        因为 airspeed ≥ gs ≥ min_gs，且 airspeed³ × t ≥ cruise_speed² × length。
        """
        dist = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(point, self.goal))
        )
        return self._h_factor * dist


# ── 路径简化 ───────────────────────────────────────────────

def simplify_path(path, map_=None):
    """保留拐点，去除共线中间点。若提供 map_，碰撞段回插原始点。"""
    if len(path) <= 2:
        return path

    W, H = (int(map_.shape[0]), int(map_.shape[1])) if map_ else (100, 100)

    def _cells_crossed_free(p1, p2):
        """DDA 网格遍历：检查线段经过的所有格子是否都是自由格。

        使用 Amanatides & Woo 算法，逐格推进，确保不遗漏擦过障碍物角的情况。
        """
        if map_ is None:
            return True

        x0, y0 = p1[0], p1[1]
        x1, y1 = p2[0], p2[1]
        dx, dy = x1 - x0, y1 - y0
        length = math.sqrt(dx * dx + dy * dy)
        if length < 1e-9:
            return True

        # 起点和终点格子
        ix, iy = int(round(x0)), int(round(y0))
        ix_end, iy_end = int(round(x1)), int(round(y1))

        # 步进方向
        sx = 1 if dx >= 0 else -1
        sy = 1 if dy >= 0 else -1

        # 每步跨越一个格子边界时的 t 增量
        if abs(dx) > 1e-9:
            dt_x = abs(1.0 / dx)
        else:
            dt_x = float("inf")
        if abs(dy) > 1e-9:
            dt_y = abs(1.0 / dy)
        else:
            dt_y = float("inf")

        # 到第一个 x/y 格子边界的 t
        if dx > 0:
            t_max_x = ((ix + 0.5) - x0) / dx
        elif dx < 0:
            t_max_x = ((ix - 0.5) - x0) / dx
        else:
            t_max_x = float("inf")

        if dy > 0:
            t_max_y = ((iy + 0.5) - y0) / dy
        elif dy < 0:
            t_max_y = ((iy - 0.5) - y0) / dy
        else:
            t_max_y = float("inf")

        # 遍历所有经过的格子
        cx, cy = ix, iy
        for _ in range(W + H + 10):  # 安全上限
            cx_c = max(0, min(cx, W - 1))
            cy_c = max(0, min(cy, H - 1))
            if map_.type_map[cx_c, cy_c] != 0:
                return False
            if (cx, cy) == (ix_end, iy_end):
                break
            # 推进到下一个格子边界
            if t_max_x < t_max_y:
                cx += sx
                t_max_x += dt_x
            else:
                cy += sy
                t_max_y += dt_y
        return True

    # Step 1: 去除共线中间点
    collinear = [path[0]]
    for i in range(1, len(path) - 1):
        prev_dir = (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        next_dir = (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        if prev_dir != next_dir:
            collinear.append(path[i])
    collinear.append(path[-1])

    # Step 2: 逐段 DDA 碰撞验证，碰撞段回插原始点
    result = [collinear[0]]
    path_idx = 0
    for i in range(1, len(collinear)):
        p_from = result[-1]
        p_to = collinear[i]
        if _cells_crossed_free(p_from, p_to):
            result.append(p_to)
        else:
            idx_from = _find_closest_idx(path, p_from, path_idx)
            idx_to = _find_closest_idx(path, p_to, idx_from)
            for j in range(idx_from + 1, idx_to + 1):
                result.append(path[j])
            path_idx = idx_to

    return result


def _find_closest_idx(path, target, start_from=0):
    """在 path 中从 start_from 开始找到最接近 target 的索引。"""
    best_idx = start_from
    best_dist = float("inf")
    for i in range(start_from, len(path)):
        d = (path[i][0] - target[0]) ** 2 + (path[i][1] - target[1]) ** 2
        if d < best_dist:
            best_dist = d
            best_idx = i
    return best_idx


# ── 能耗计算（用于评估，与 generate_dataset_v10.py 相同）──

def compute_energy(path, map_):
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
        airspeed = math.sqrt(CRUISE_SPEED ** 2 + crosswind ** 2)
        t = length / gs
        total += DRAG_FACTOR * airspeed ** 3 * t
    return total


# ── 地图生成 ───────────────────────────────────────────────

def build_demo_map(rng):
    """生成一张与 generate_dataset_v10.py 相同风格的地图。"""
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    templates = [
        (3, 3), (4, 4), (5, 5),
        (6, 4), (4, 6), (8, 3), (3, 8),
        (12, 3), (3, 12), (15, 2), (2, 15),
        (7, 7), (8, 8), (6, 9), (9, 6),
        (10, 3), (3, 10), (14, 2), (2, 14),
    ]
    placed = []
    n_target = rng.randint(25, 45)
    for _ in range(2000):
        if len(placed) >= n_target:
            break
        w, h = templates[rng.randint(0, len(templates))]
        if rng.random() < 0.5:
            w, h = h, w
        x0 = rng.randint(10, 90 - w)
        y0 = rng.randint(10, 90 - h)
        x1, y1 = x0 + w, y0 + h
        ok = True
        for px0, py0, px1, py1 in placed:
            dx = max(0, max(x0 - px1, px0 - x1))
            dy = max(0, max(y0 - py1, py0 - y1))
            if math.sqrt(dx ** 2 + dy ** 2) < 6:
                ok = False
                break
        if ok:
            placed.append((x0, y0, x1, y1))
            map_.type_map[x0:x1, y0:y1] = TYPES.OBSTACLE
    return map_


# ── 主函数 ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Wind-Aware A* Teacher")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare", action="store_true", help="与 RRT* 教师对比")
    parser.add_argument("--output", default="astar_teacher_demo.png")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    map_ = build_demo_map(rng)
    W, H = 100, 100

    # 设置风向（右风）
    for x in range(W):
        map_.type_map[x, 0] = TYPES.OBSTACLE
        map_.type_map[x, H - 1] = TYPES.OBSTACLE
    for y in range(H):
        map_.type_map[0, y] = TYPES.FREE
        map_.type_map[W - 1, y] = TYPES.FREE

    generate_lbm_wind_for_map(map_, wind_speed=5.0, direction="right", n_steps=8000)

    start, goal = (10, 50), (90, 50)

    # ── A* 教师 ──
    t0 = time.time()
    planner = WindAStarTeacher(map_=map_, start=start, goal=goal, diagonal=True)
    raw_path, info = planner.plan()
    info = dict(info)
    t_astar = time.time() - t0

    if not info.get("success"):
        print("A* failed to find path")
        return

    path = simplify_path(raw_path, map_=map_)
    energy_astar = compute_energy(path, map_)
    print(f"A* Teacher: {len(raw_path)} raw → {len(path)} simplified points, "
          f"energy={energy_astar:.1f}, time={t_astar:.3f}s")

    # ── RRT* 教师 (对比) ──
    if args.compare:
        t0 = time.time()
        rrt_planner = WindAwareRRTStar2D(
            map_=map_, start=start, goal=goal, max_sample_step=5000,
            post_optimize=False, use_nn_patch_sample=False,
            use_wind_aware_sample=True, wind_aware_sample_rate=0.30,
            use_wind_gradient_sample=True, wind_gradient_sample_rate=0.30,
        )
        rrt_path, rrt_info = rrt_planner.plan()
        rrt_info = dict(rrt_info)
        t_rrt = time.time() - t0

        if rrt_info.get("success"):
            energy_rrt = compute_energy(rrt_path, map_)
            print(f"RRT* Teacher: {len(rrt_path)} points, "
                  f"energy={energy_rrt:.1f}, time={t_rrt:.3f}s")
            print(f"Improvement: {(energy_rrt - energy_astar) / energy_rrt:+.1%}")
        else:
            print("RRT* teacher failed")

    # ── 可视化 ──
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    bg = np.ones((H, W, 3))
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                bg[y, x] = [0.18, 0.18, 0.18]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H])

    # A* 路径
    ax.plot([p[0] for p in path], [p[1] for p in path],
            "-", color="#13ae00", linewidth=2.5, label="A* Teacher", zorder=4)
    # RRT* 路径（如有）
    if args.compare and rrt_info.get("success"):
        ax.plot([p[0] for p in rrt_path], [p[1] for p in rrt_path],
                "--", color="#999999", linewidth=1.5, alpha=0.7,
                label="RRT* Teacher", zorder=3)

    ax.plot(*start, "s", color="#d62728", markersize=8, zorder=5)
    ax.plot(*goal, "*", color="#1f77b4", markersize=10, zorder=5)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.set_title(f"A* Teacher  energy={energy_astar:.0f}", fontsize=11)

    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()

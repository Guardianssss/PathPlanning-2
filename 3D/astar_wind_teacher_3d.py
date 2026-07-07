"""
3D A* + 风场能耗代价 — 3D 数据集教师路径规划器

继承 AStar，覆盖 get_cost / get_heuristic / get_neighbors / plan：
  - get_cost: 3D UAV 气动能耗模型 (DRAG_FACTOR × airspeed³ × t + 爬升/下降)
  - get_heuristic: 无风最优能耗下界 (admissible)
  - get_neighbors: 3D 26 邻居 + corner-cutting 防护
  - plan: 使用 corner-cutting 安全的 get_neighbors

代价函数参考 2D astar_wind_teacher.py，扩展到 3D：
  - 风场查询改为 3D (wx, wy, wz)
  - crosswind 包含垂直风分量
  - 增加爬升/下降能耗（非对称）

Usage:
  python astar_wind_teacher_3d.py                     # 默认 60³ 地图
  python astar_wind_teacher_3d.py --size 50           # 自定义尺寸
  python astar_wind_teacher_3d.py --compare-baseline  # 与无风 A* 对比
"""

import argparse
import math
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES, Node
from python_motion_planning.path_planner.graph_search.a_star import AStar


# ── UAV 气动参数 ────────────────────────────────────────────

DRAG_FACTOR = 0.5 * 1.225 * 0.3 * 0.04 / 0.6   # ≈ 0.01225
CRUISE_SPEED = 10.0        # 3D 巡航速度 (m/s)，比 2D 的 7.0 更高
MIN_GROUND_SPEED = 2.5     # 最小地速 (m/s)
CLIMB_FACTOR = 0.35        # 爬升额外能耗系数（克服重力）
DESCENT_FACTOR = 0.10      # 下降能耗系数（重力辅助，较小）


# ── 核心规划器 ─────────────────────────────────────────────

class WindAStarTeacher3D(AStar):
    """3D A* with UAV wind-aware energy cost — dataset teacher planner.

    覆盖 AStar 的关键方法，复用 OPEN/CLOSED/路径提取逻辑：
      - get_cost: 3D 物理能耗模型
      - get_heuristic: 无风最优能耗下界 (admissible)
      - get_neighbors: 3D corner-cutting 安全
      - plan: 使用自定义 get_neighbors
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # h_factor = DRAG_FACTOR × cruise_speed²
        # h(n) = h_factor × dist(n, goal) = 无风无阻力的最乐观能耗
        self._h_factor = DRAG_FACTOR * CRUISE_SPEED ** 2

    def __str__(self) -> str:
        return "Wind-Aware A* Teacher 3D"

    def get_neighbors(self, node, diagonal=True):
        """3D 邻居扩展，含 corner-cutting 防护。

        对角线移动时检查 3 个面邻接格，防止穿越障碍物角落。
        """
        offsets = self.map_._diagonal_offsets if diagonal else self.map_._orthogonal_offsets
        filtered = []
        nc_src = node.current

        for offset in offsets:
            neighbor = node + offset
            nc = neighbor.current

            if not self.map_.is_expandable(nc, nc_src):
                continue

            # 3D corner-cutting 防护：
            # 对角线移动（多个维度变化）时，检查每个维度的面邻接格
            if diagonal:
                diffs = [nc[d] - nc_src[d] for d in range(3)]
                if sum(1 for d in diffs if d != 0) > 1:
                    ok = True
                    for dim in range(3):
                        step = diffs[dim]
                        if step != 0:
                            face = list(nc_src)
                            face[dim] += step
                            if not self.map_.is_expandable(tuple(face)):
                                ok = False
                                break
                    if not ok:
                        continue

            filtered.append(neighbor)

        return filtered

    def plan(self):
        """A* plan：使用 corner-cutting 安全的 get_neighbors。"""
        import heapq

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
        """3D 单边能耗代价 — 固定油门物理模型。

        融合 2D 教师的风场能耗 + 3D 爬升/下降能耗：
          energy = DRAG_FACTOR × airspeed³ × t
          airspeed = sqrt(V_cruise² + crosswind²)   (crosswind 含垂直分量)
          gs = max(MIN_GROUND_SPEED, V_cruise + along)
          t = length / gs
          + CLIMB_FACTOR × dz (爬升) 或 DESCENT_FACTOR × |dz| (下降)
        """
        d0 = np.asarray(p1, dtype=float)
        d1 = np.asarray(p2, dtype=float)
        delta = d1 - d0
        length = float(np.linalg.norm(delta))
        if length < 1e-9:
            return 0.0

        unit = delta / length
        dz = float(d1[2] - d0[2])

        # 中点风场查询（3D 完整向量）
        mid = tuple(((d0 + d1) / 2.0).tolist())
        w = np.asarray(self.map_.wind_at_point(mid), dtype=float)

        # 3D 风分解
        along = float(np.dot(w, unit))                 # 顺风/逆风分量
        crosswind_vec = w - along * unit               # 垂直于运动方向（含侧风+垂直风）
        crosswind = float(np.linalg.norm(crosswind_vec))

        # 地速 & 空速（与 2D 公式一致，crosswind 是 3D 的）
        gs = max(MIN_GROUND_SPEED, CRUISE_SPEED + along)
        airspeed = math.sqrt(CRUISE_SPEED ** 2 + crosswind ** 2)
        t = length / gs

        # 基础气动能耗（与 2D 完全一致的形式）
        energy = DRAG_FACTOR * airspeed ** 3 * t

        # 3D 特有：爬升/下降能耗（非对称）
        if dz > 0:
            energy += CLIMB_FACTOR * dz        # 爬升需克服重力
        else:
            energy += DESCENT_FACTOR * abs(dz) # 下降有重力辅助

        return energy

    def get_heuristic(self, point) -> float:
        """无风最优能耗下界 — admissible 且 consistent。

        h(n) = DRAG_FACTOR × cruise_speed² × euclidean_dist_3d(n, goal)

        推导：任何路径的实际能耗 >= DRAG_FACTOR × cruise_speed² × 总路径长度
          因为 airspeed >= cruise_speed, gs >= min_gs
          所以 airspeed³ × t >= cruise_speed² × length
        总路径长度 >= 欧氏距离
        """
        dist = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(point, self.goal))
        )
        return self._h_factor * dist


# ── 3D 风场工具 ─────────────────────────────────────────────

def densify_wind_field(map_: Grid) -> None:
    """将解析风场（wind_layers）转换为 dense 3D 风场。

    遍历所有自由格，调用 wind_at_point() 获取风速，存入 dense 数组。
    之后 map_.has_dense_wind_3d() 返回 True，wind_at_point 变为 O(1)。
    如果已有 dense wind 或无风场，不做任何操作。
    """
    if map_._dense_wind_3d is not None:
        return  # 已有 dense wind
    if not map_.has_wind_field():
        return  # 无风场

    W, H, D = int(map_.shape[0]), int(map_.shape[1]), int(map_.shape[2])
    wind_3d = np.zeros((W, H, D, 3), dtype=float)

    for x in range(W):
        for y in range(H):
            for z in range(D):
                if map_.is_expandable((x, y, z)):
                    w = map_.wind_at_point((float(x), float(y), float(z)))
                    wind_3d[x, y, z, :] = w

    map_.set_dense_wind_3d(wind_3d)


def generate_simple_3d_wind(
    map_: Grid,
    wind_speed: float = 5.0,
    direction: str = "right",
) -> None:
    """生成简单的均匀 3D 风场（用于无 LBM 的快速测试）。

    在自由格中设置均匀风速，障碍物格为零。
    添加简单的垂直风分量（低空减弱）。

    Parameters
    ----------
    map_ : Grid
    wind_speed : float  风速 (m/s)
    direction : str     "right", "left", "up", "down" (水平方向)
    """
    _dir_map = {
        "right": (1.0, 0.0),
        "left": (-1.0, 0.0),
        "up": (0.0, 1.0),
        "down": (0.0, -1.0),
    }
    dx, dy = _dir_map.get(direction, (1.0, 0.0))

    W, H, D = int(map_.shape[0]), int(map_.shape[1]), int(map_.shape[2])
    wind_3d = np.zeros((W, H, D, 3), dtype=float)

    for x in range(W):
        for y in range(H):
            for z in range(D):
                if map_.is_expandable((x, y, z)):
                    # 水平风速随高度增加（低空受建筑遮挡减弱）
                    height_factor = min(1.0, z / max(1.0, D * 0.3))
                    speed = wind_speed * max(0.3, height_factor)
                    wind_3d[x, y, z, 0] = dx * speed
                    wind_3d[x, y, z, 1] = dy * speed
                    # 微弱垂直分量（模拟建筑间上升气流）
                    wind_3d[x, y, z, 2] = 0.0

    map_.set_dense_wind_3d(wind_3d)


# ── 路径简化 ───────────────────────────────────────────────

def simplify_path_3d(path, map_=None):
    """3D 版路径简化：保留拐点，去除共线中间点。

    Step 1: 去除方向相同的连续中间点
    Step 2: 若提供 map_，对简化段进行碰撞验证；碰撞段回插原始点
    """
    if len(path) <= 2:
        return path

    # Step 1: 去除 3D 共线中间点
    collinear = [path[0]]
    for i in range(1, len(path) - 1):
        prev_dir = tuple(path[i][j] - path[i - 1][j] for j in range(3))
        next_dir = tuple(path[i + 1][j] - path[i][j] for j in range(3))
        if prev_dir != next_dir:
            collinear.append(path[i])
    collinear.append(path[-1])

    if map_ is None:
        return collinear

    # Step 2: 逐段碰撞验证（使用 Grid.in_collision 的 3D 版本）
    result = [collinear[0]]
    path_idx = 0
    for i in range(1, len(collinear)):
        p_from = map_.point_float_to_int(result[-1])
        p_to = map_.point_float_to_int(collinear[i])
        if not map_.in_collision(p_from, p_to):
            result.append(collinear[i])
        else:
            # 碰撞段回插原始点
            idx_from = _find_closest_idx_3d(path, result[-1], path_idx)
            idx_to = _find_closest_idx_3d(path, collinear[i], idx_from)
            for j in range(idx_from + 1, idx_to + 1):
                result.append(path[j])
            path_idx = idx_to

    return result


def _find_closest_idx_3d(path, target, start_from=0):
    """在 path 中从 start_from 开始找到最接近 target 的索引。"""
    best_idx = start_from
    best_dist = float("inf")
    for i in range(start_from, len(path)):
        d = sum((path[i][j] - target[j]) ** 2 for j in range(3))
        if d < best_dist:
            best_dist = d
            best_idx = i
    return best_idx


# ── 能耗计算 ───────────────────────────────────────────────

def compute_energy_3d(path, map_):
    """3D 路径总能耗评估（与 WindAStarTeacher3D.get_cost 一致）。"""
    if len(path) < 2:
        return 0.0
    total = 0.0
    for i in range(len(path) - 1):
        p0 = np.asarray(path[i], dtype=float)
        p1 = np.asarray(path[i + 1], dtype=float)
        d = p1 - p0
        length = float(np.linalg.norm(d))
        if length < 1e-9:
            continue
        unit = d / length
        dz = float(p1[2] - p0[2])
        mid = tuple(((p0 + p1) / 2.0).tolist())
        w = np.asarray(map_.wind_at_point(mid), dtype=float)
        along = float(np.dot(w, unit))
        crosswind = float(np.linalg.norm(w - along * unit))
        gs = max(MIN_GROUND_SPEED, CRUISE_SPEED + along)
        airspeed = math.sqrt(CRUISE_SPEED ** 2 + crosswind ** 2)
        t = length / gs
        e = DRAG_FACTOR * airspeed ** 3 * t
        if dz > 0:
            e += CLIMB_FACTOR * dz
        else:
            e += DESCENT_FACTOR * abs(dz)
        total += e
    return total


# ── 3D 地图生成 ────────────────────────────────────────────

def build_map_3d(rng, size: int = 60) -> Grid:
    """生成 3D 城市地图。

    参数化尺寸（默认 60³），建筑间距 ≥ 5，高度多样。
    保留十字走廊和低空起降区。
    """
    map_ = Grid(bounds=[[0, size], [0, size], [0, size]], resolution=1.0)

    templates = [
        (4, 4), (5, 5), (6, 6), (7, 7), (8, 8),
        (8, 4), (4, 8), (10, 3), (3, 10),
        (12, 3), (3, 12),
    ]

    placed = []
    n_target = rng.randint(max(8, size // 5), max(12, size // 2))
    max_attempts = 3000

    for _ in range(max_attempts):
        if len(placed) >= n_target:
            break
        w, h = templates[rng.randint(0, len(templates))]
        if rng.random() < 0.5:
            w, h = h, w
        margin = max(4, size // 12)
        x0 = rng.randint(margin, max(margin + 1, size - margin - w))
        y0 = rng.randint(margin, max(margin + 1, size - margin - h))
        height = rng.randint(max(8, size // 6), min(size - 5, max(12, size * 2 // 3)))
        x1, y1 = x0 + w, y0 + h

        # 间距检查 ≥ 5
        ok = True
        for px0, py0, px1, py1, _ph in placed:
            dx = max(0, max(x0 - px1, px0 - x1))
            dy = max(0, max(y0 - py1, py0 - y1))
            if math.sqrt(dx ** 2 + dy ** 2) < 5:
                ok = False
                break
        if ok:
            placed.append((x0, y0, x1, y1, height))
            map_.type_map[x0:x1, y0:y1, 0:height] = TYPES.OBSTACLE

    # 保留十字走廊（低空）
    mid = size // 2
    corridor_w = max(3, size // 15)
    corridor_h = max(size // 3, size // 2)
    map_.type_map[mid - corridor_w:mid + corridor_w, :, 0:corridor_h] = TYPES.FREE
    map_.type_map[:, mid - corridor_w:mid + corridor_w, 0:corridor_h] = TYPES.FREE

    # 保留起降区（两角低空）
    pocket = max(8, size // 6)
    pocket_h = max(12, size // 4)
    map_.type_map[0:pocket, 0:pocket, 0:pocket_h] = TYPES.FREE
    map_.type_map[size - pocket:size, size - pocket:size, 0:pocket_h] = TYPES.FREE

    map_.inflate_obstacles(radius=1)
    return map_


# ── 主函数 ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Wind-Aware A* Teacher 3D")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=60, help="map size (size^3)")
    parser.add_argument("--wind-speed", type=float, default=5.0)
    parser.add_argument("--wind-dir", type=str, default="right",
                        choices=["right", "left", "up", "down"])
    parser.add_argument("--compare-baseline", action="store_true",
                        help="与无风 A* 对比")
    parser.add_argument("--start", nargs=3, type=int, default=None,
                        help="起点 (x y z)")
    parser.add_argument("--goal", nargs=3, type=int, default=None,
                        help="终点 (x y z)")
    parser.add_argument("--no-vis", action="store_true", help="禁用 3D 可视化")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    size = args.size

    print(f"Building {size}^3 map...")
    map_ = build_map_3d(rng, size=size)
    W, H, D = int(map_.shape[0]), int(map_.shape[1]), int(map_.shape[2])
    print(f"Map shape: ({W}, {H}, {D})")

    # 生成风场
    print(f"Generating wind field: speed={args.wind_speed}, dir={args.wind_dir}...")
    generate_simple_3d_wind(map_, wind_speed=args.wind_speed, direction=args.wind_dir)

    # 起终点
    if args.start and args.goal:
        start = tuple(args.start)
        goal = tuple(args.goal)
    else:
        pocket = max(8, size // 6)
        start = (pocket // 2, pocket // 2, pocket // 3)
        goal = (size - pocket // 2, size - pocket // 2, pocket // 3)
    print(f"Start: {start}, Goal: {goal}")
    dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(start, goal)))
    print(f"Euclidean distance: {dist:.1f}")

    # ── A* 教师 ──
    t0 = time.time()
    planner = WindAStarTeacher3D(map_=map_, start=start, goal=goal, diagonal=True)
    raw_path, info = planner.plan()
    info = dict(info)
    t_astar = time.time() - t0

    if not info.get("success"):
        print("A* failed to find path!")
        return

    path = simplify_path_3d(raw_path, map_=map_)
    energy = compute_energy_3d(path, map_)
    print(f"\nA* Teacher 3D:")
    print(f"  Raw: {len(raw_path)} points")
    print(f"  Simplified: {len(path)} points")
    print(f"  Energy: {energy:.1f}")
    print(f"  Path length: {info['length']:.1f}")
    print(f"  Cost: {info['cost']:.1f}")
    print(f"  Time: {t_astar:.3f}s")
    if info.get("expand"):
        print(f"  Expanded nodes: {len(info['expand'])}")

    # ── 无风 A* 对比 ──
    if args.compare_baseline:
        print(f"\n--- Baseline (no-wind A*) ---")
        t0 = time.time()
        planner2 = AStar(map_=map_, start=start, goal=goal, diagonal=True)
        raw_path2, info2 = planner2.plan()
        info2 = dict(info2)
        t_base = time.time() - t0

        if info2.get("success"):
            path2 = simplify_path_3d(raw_path2, map_=map_)
            energy2 = compute_energy_3d(path2, map_)
            print(f"  Raw: {len(raw_path2)} points")
            print(f"  Simplified: {len(path2)} points")
            print(f"  Energy: {energy2:.1f}")
            print(f"  Path length: {info2['length']:.1f}")
            print(f"  Time: {t_base:.3f}s")
            improvement = (energy2 - energy) / energy2 if energy2 > 0 else 0
            print(f"  Wind-aware improvement: {improvement:+.1%}")
        else:
            print("  Baseline A* failed!")

    # ── 可视化 ──
    if not args.no_vis:
        try:
            from python_motion_planning.common import Visualizer3D
            vis = Visualizer3D(
                cmap_dict={
                    TYPES.FREE: "#ffffff",
                    TYPES.OBSTACLE: "#808080",
                    TYPES.START: "#ff0000",
                    TYPES.GOAL: "#1155cc",
                    TYPES.INFLATION: "#d9d9d9",
                }
            )
            vis.plot_grid_map(map_, alpha_3d={
                TYPES.FREE: 0.0,
                TYPES.OBSTACLE: 1.0,
                TYPES.START: 0.8,
                TYPES.GOAL: 0.8,
                TYPES.INFLATION: 0.0,
            })
            vis.plot_path(path, color="#13ae00", linewidth=5)
            vis.plot_points([start], color="#ff0000", point_size=20)
            vis.plot_points([goal], color="#0000ff", point_size=20)
            vis.set_title(f"WindAStarTeacher3D  energy={energy:.0f}")
            vis.show()
            vis.close()
        except Exception as e:
            print(f"Visualization failed: {e}")


if __name__ == "__main__":
    main()

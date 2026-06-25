"""
PatchCNN 数据集生成 v10 — 高质量训练数据

要求：
  1. 障碍物密集（间距≥6），位于 x=[10,90] y=[10,90] 区域内
  2. 障碍物形状/大小多样（矩形、长条、大方块）
  3. 同一地图 × 4种风向（上下左右）
  4. 每个风向：顺风/逆风/侧风三种起终点，距离尽量长，中间有障碍物
  5. 地图风格多变，不偏向任何一种
  6. 代价阈值 15%，RRT* best-of-3 为基线
  7. 输出: datasets/sampling_patch_v10/

Usage:
  python generate_dataset_v10.py -n 50 --verbose
"""

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.corridor_wind import generate_lbm_wind_for_map
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.nn_sampling_patch import (
    PatchFeatureExtractor,
)
from astar_wind_teacher import WindAStarTeacher, simplify_path, compute_energy


# ── 能耗计算 ────────────────────────────────────────────

DRAG_FACTOR = 0.5 * 1.225 * 0.3 * 0.04 / 0.6
CRUISE_SPEED = 7.0
MIN_GROUND_SPEED = 1.8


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
        # 固定油门: 空速恒定, 风改变地速
        gs = max(MIN_GROUND_SPEED, CRUISE_SPEED + along)
        airspeed = math.sqrt(CRUISE_SPEED ** 2 + crosswind ** 2)
        t = length / gs
        total += DRAG_FACTOR * airspeed ** 3 * t
    return total


# ── 地图生成（多样化 + 密集障碍物） ─────────────────────

def build_map(rng):
    """生成障碍物密集、形状多样的地图。"""
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    W, H = 100, 100
    placed = []  # 已放置障碍物的 (x0, y0, x1, y1)

    def can_place(x0, y0, w, h):
        """检查是否与已有障碍物间距≥6。"""
        x1, y1 = x0 + w, y0 + h
        if x0 < 10 or y0 < 10 or x1 > 90 or y1 > 90:
            return False
        for px0, py0, px1, py1 in placed:
            # 间距检查：两个矩形之间的最小距离 ≥ 6
            dx = max(0, max(x0 - px1, px0 - x1))
            dy = max(0, max(y0 - py1, py0 - y1))
            if math.sqrt(dx**2 + dy**2) < 6:
                return False
        return True

    # 障碍物形状模板：(宽, 高) 多样化
    templates = [
        # 小方块
        (3, 3), (4, 4), (5, 5),
        # 中等矩形
        (6, 4), (4, 6), (8, 3), (3, 8),
        # 长条（横向/纵向）
        (12, 3), (3, 12), (15, 2), (2, 15),
        # 大方块
        (7, 7), (8, 8), (6, 9), (9, 6),
        # 扁平矩形
        (10, 3), (3, 10), (14, 2), (2, 14),
    ]

    # 障碍物数量：25-45 个（密集）
    n_target = rng.randint(25, 45)
    attempts = 0
    max_attempts = 2000

    while len(placed) < n_target and attempts < max_attempts:
        attempts += 1
        w, h = templates[rng.randint(0, len(templates))]
        # 随机旋转（交换宽高）
        if rng.random() < 0.5:
            w, h = h, w
        x0 = rng.randint(10, 90 - w)
        y0 = rng.randint(10, 90 - h)
        if can_place(x0, y0, w, h):
            placed.append((x0, y0, x0 + w, y0 + h))
            map_.type_map[x0:x0 + w, y0:y0 + h] = TYPES.OBSTACLE

    # 不在这里加边界墙，在主循环中根据风向动态添加
    return map_


# ── 起终点生成（三种风向关系） ──────────────────────────

WIND_DIRS = ["right", "left", "up", "down"]

# 风向 → (dx, dy) 单位向量
WIND_VEC = {
    "right": (1, 0), "left": (-1, 0),
    "up": (0, 1), "down": (0, -1),
}


def set_boundary_for_wind(map_, wind_dir):
    """根据风向设置边界墙：入口侧开放，其余三侧封闭。"""
    W, H = int(map_.shape[0]), int(map_.shape[1])
    # 先清除所有边界
    for x in range(W):
        map_.type_map[x, 0] = TYPES.FREE
        map_.type_map[x, H - 1] = TYPES.FREE
    for y in range(H):
        map_.type_map[0, y] = TYPES.FREE
        map_.type_map[W - 1, y] = TYPES.FREE

    # 根据风向封闭非入口边界
    if wind_dir == "right":
        # 入口: x=0, 出口: x=W-1, 封闭: y=0, y=H-1
        for x in range(W):
            map_.type_map[x, 0] = TYPES.OBSTACLE
            map_.type_map[x, H - 1] = TYPES.OBSTACLE
    elif wind_dir == "left":
        # 入口: x=W-1, 出口: x=0, 封闭: y=0, y=H-1
        for x in range(W):
            map_.type_map[x, 0] = TYPES.OBSTACLE
            map_.type_map[x, H - 1] = TYPES.OBSTACLE
    elif wind_dir == "up":
        # 入口: y=0, 出口: y=H-1, 封闭: x=0, x=W-1
        for y in range(H):
            map_.type_map[0, y] = TYPES.OBSTACLE
            map_.type_map[W - 1, y] = TYPES.OBSTACLE
    else:  # down
        # 入口: y=H-1, 出口: y=0, 封闭: x=0, x=W-1
        for y in range(H):
            map_.type_map[0, y] = TYPES.OBSTACLE
            map_.type_map[W - 1, y] = TYPES.OBSTACLE


def generate_start_goals(rng, map_, wind_dir):
    """为同一地图+风向生成多组起终点。

    返回最多 5 组 (start, goal)，覆盖：
      - 顺风 / 逆风 / 侧风
      - 对角线-顺风 / 对角线-逆风（路径最长）
    """
    W, H = 100, 100
    wdx, wdy = WIND_VEC[wind_dir]

    def free_random(x_range, y_range):
        for _ in range(80):
            x = rng.randint(x_range[0], x_range[1])
            y = rng.randint(y_range[0], y_range[1])
            if map_.is_expandable((x, y)):
                return (x, y)
        return None

    configs = []

    # 1. 顺风
    if wdx > 0:  # right
        s, g = free_random((10, 30), (10, 90)), free_random((70, 90), (10, 90))
    elif wdx < 0:  # left
        s, g = free_random((70, 90), (10, 90)), free_random((10, 30), (10, 90))
    elif wdy > 0:  # up
        s, g = free_random((10, 90), (10, 30)), free_random((10, 90), (70, 90))
    else:  # down
        s, g = free_random((10, 90), (70, 90)), free_random((10, 90), (10, 30))
    if s and g:
        configs.append(("tailwind", s, g))

    # 2. 逆风
    if wdx > 0:
        s, g = free_random((70, 90), (10, 90)), free_random((10, 30), (10, 90))
    elif wdx < 0:
        s, g = free_random((10, 30), (10, 90)), free_random((70, 90), (10, 90))
    elif wdy > 0:
        s, g = free_random((10, 90), (70, 90)), free_random((10, 90), (10, 30))
    else:
        s, g = free_random((10, 90), (10, 30)), free_random((10, 90), (70, 90))
    if s and g:
        configs.append(("headwind", s, g))

    # 3. 侧风
    if abs(wdx) > 0:
        s, g = free_random((30, 70), (10, 30)), free_random((30, 70), (70, 90))
    else:
        s, g = free_random((10, 30), (30, 70)), free_random((70, 90), (30, 70))
    if s and g:
        configs.append(("crosswind", s, g))

    # 4. 对角线-顺风: 起点在对角逆风侧，终点在对角顺风侧
    # 右风 → 起点左下角，终点右上角
    if wdx > 0 and wdy == 0:  # right
        s, g = free_random((10, 30), (10, 30)), free_random((70, 90), (70, 90))
    elif wdx < 0 and wdy == 0:  # left
        s, g = free_random((70, 90), (70, 90)), free_random((10, 30), (10, 30))
    elif wdx == 0 and wdy > 0:  # up
        s, g = free_random((10, 30), (70, 90)), free_random((70, 90), (10, 30))
    else:  # down
        s, g = free_random((70, 90), (10, 30)), free_random((10, 30), (70, 90))
    if s and g:
        configs.append(("diag_tailwind", s, g))

    # 5. 对角线-逆风: 起点在对角顺风侧，终点在对角逆风侧
    if wdx > 0 and wdy == 0:
        s, g = free_random((70, 90), (70, 90)), free_random((10, 30), (10, 30))
    elif wdx < 0 and wdy == 0:
        s, g = free_random((10, 30), (10, 30)), free_random((70, 90), (70, 90))
    elif wdx == 0 and wdy > 0:
        s, g = free_random((70, 90), (10, 30)), free_random((10, 30), (70, 90))
    else:
        s, g = free_random((10, 30), (70, 90)), free_random((70, 90), (10, 30))
    if s and g:
        configs.append(("diag_headwind", s, g))

    # 过滤距离太短的
    result = []
    for label, s, g in configs:
        dist = math.sqrt((s[0] - g[0])**2 + (s[1] - g[1])**2)
        if dist >= 50 and s is not None and g is not None:
            result.append((label, s, g))
    return result


# ── 规划 ────────────────────────────────────────────────

def validate_path(path, map_):
    """验证路径是否真的穿过障碍物。返回 (is_valid, bad_cells)。"""
    if not path or len(path) < 2:
        return True, []
    W, H = int(map_.shape[0]), int(map_.shape[1])
    bad_cells = []
    for i, pt in enumerate(path):
        x, y = int(round(pt[0])), int(round(pt[1]))
        x = max(0, min(x, W - 1))
        y = max(0, min(y, H - 1))
        if map_.type_map[x, y] != 0:  # 0 = FREE
            bad_cells.append((i, (x, y), int(map_.type_map[x, y])))
    return len(bad_cells) == 0, bad_cells


def run_best_rrt_star(map_, start, goal, max_step, n_runs=3):
    best_path, best_energy = None, float("inf")
    for _ in range(n_runs):
        planner = RRTStar(map_=map_, start=start, goal=goal, max_sample_step=max_step)
        path, info = planner.plan()
        info = dict(info)
        if info.get("success", False) and len(path) >= 2:
            energy = compute_energy(path, map_)
            if energy < best_energy:
                best_energy = energy
                best_path = path
    return best_path, best_energy


def run_teacher(map_, start, goal, max_step=None):
    planner = WindAStarTeacher(map_=map_, start=start, goal=goal, diagonal=True)
    raw_path, info = planner.plan()
    info = dict(info)
    if info.get("success", False) and len(raw_path) >= 2:
        path = simplify_path(raw_path, map_=map_)
        return path, info
    return None, None


# ── 样本提取 ────────────────────────────────────────────

def extract_samples(path, map_, extractor, rng, pos_neg_ratio=3.0):
    W, H = int(map_.shape[0]), int(map_.shape[1])
    pos_pts = []
    for pt in path:
        x, y = int(round(pt[0])), int(round(pt[1]))
        if 0 <= x < W and 0 <= y < H and map_.is_expandable((x, y)):
            pos_pts.append((x, y))
    if not pos_pts:
        return np.array([]), np.array([])

    patches, labels = [], []
    for x, y in pos_pts:
        patches.append(extractor.extract_patch(float(x), float(y)))
        labels.append(1.0)

    n_neg = int(len(pos_pts) * pos_neg_ratio)
    free = [(x, y) for x in range(W) for y in range(H) if map_.is_expandable((x, y))]
    rng.shuffle(free)
    for x, y in free[:n_neg]:
        patches.append(extractor.extract_patch(float(x), float(y)))
        labels.append(0.0)

    return np.stack(patches, axis=0).astype(np.float32), np.array(labels, dtype=np.float32)


# ── 可视化 ───────────────────────────────────────────────

def save_vis(map_, wx, wy, teacher_path, rrt_path, start, goal,
             improvement, label, out_dir):
    W, H = int(map_.shape[0]), int(map_.shape[1])
    speed = np.sqrt(wx**2 + wy**2)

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

    for ax_i, ax in enumerate(axes):
        ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
        ax.set_aspect("equal")

        if ax_i == 0:  # quiver
            stride = 3
            qx, qy, qu, qv, qs = [], [], [], [], []
            for sx in range(stride // 2, W, stride):
                for sy in range(stride // 2, H, stride):
                    if map_.is_expandable((sx, sy)) and speed[sx, sy] > 0.05:
                        s = speed[sx, sy]
                        qx.append(sx); qy.append(sy)
                        qu.append(wx[sx, sy] / s); qv.append(wy[sx, sy] / s); qs.append(s)
            if qx:
                ax.quiver(np.array(qx), np.array(qy), np.array(qu), np.array(qv),
                          np.array(qs), cmap="YlOrRd", angles="xy", scale_units="xy",
                          scale=0.35, width=0.002, alpha=0.8, zorder=2, pivot="mid")
        else:  # heatmap
            hm = ax.imshow(speed_img, cmap="YlOrRd", origin="lower", alpha=0.85,
                           extent=[0, W, 0, H], zorder=2, vmin=0)
            plt.colorbar(hm, ax=ax, fraction=0.03, pad=0.02, label="Wind speed")

        # Paths
        if rrt_path and len(rrt_path) > 1:
            ax.plot([p[0] for p in rrt_path], [p[1] for p in rrt_path],
                    "--", color="#999999", linewidth=1.0, alpha=0.6, zorder=3)
        if teacher_path and len(teacher_path) > 1:
            ax.plot([p[0] for p in teacher_path], [p[1] for p in teacher_path],
                    "-", color="#13ae00", linewidth=1.2, zorder=4)

        ax.plot(start[0], start[1], "s", color="#d62728", markersize=6, zorder=5)
        ax.plot(goal[0], goal[1], "*", color="#1f77b4", markersize=8, zorder=5)
        ax.set_xlim(0, W); ax.set_ylim(0, H)

    axes[0].set_title(f"{label}  improvement={improvement:+.0%}", fontsize=10, fontweight="bold")
    axes[1].set_title("Wind Speed Heatmap", fontsize=10, fontweight="bold")

    fname = out_dir / f"{label}.png"
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ── 主流程 ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="PatchCNN dataset v10")
    parser.add_argument("-n", "--num-maps", type=int, default=50)
    parser.add_argument("-o", "--output", default="datasets/sampling_patch_v10")
    parser.add_argument("--cost-threshold", type=float, default=0.15)
    parser.add_argument("--rrt-runs", type=int, default=3)
    parser.add_argument("--max-step", type=int, default=3000)
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    out_dir = Path(args.output)
    train_dir = out_dir / "train"
    val_dir = out_dir / "val"
    vis_dir = out_dir / "samples"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    extractor = PatchFeatureExtractor(
        wind_scale=1.5, use_sampling_history=False, use_wind_gradient=True
    )

    shard_buf_f, shard_buf_l = [], []
    shard_idx_train, shard_idx_val = 0, 0
    n_accepted, n_rejected, n_total = 0, 0, 0
    n_vis = 0
    val_map_indices = set(rng.choice(args.num_maps, int(args.num_maps * 0.2), replace=False))

    for map_i in range(args.num_maps):
        map_ = build_map(rng)
        W, H = int(map_.shape[0]), int(map_.shape[1])
        is_val_map = map_i in val_map_indices
        vis_saved_this_map = False

        for wind_dir in WIND_DIRS:
            # 根据风向设置边界墙（入口侧开放，其余封闭）
            set_boundary_for_wind(map_, wind_dir)

            # 每个风向生成风场
            wind_speed = rng.uniform(3.0, 8.0)
            generate_lbm_wind_for_map(
                map_, wind_speed=wind_speed, direction=wind_dir,
                n_steps=15000, verbose=False,
            )

            # 生成顺风/逆风/侧风三组起终点
            configs = generate_start_goals(rng, map_, wind_dir)

            for cfg_label, start, goal in configs:
                n_total += 1

                # RRT* best-of-3
                rrt_path, rrt_energy = run_best_rrt_star(
                    map_, start, goal, args.max_step, args.rrt_runs
                )
                if rrt_path is None:
                    n_rejected += 1
                    continue

                # 教师规划器
                teacher_path, teacher_info = run_teacher(map_, start, goal, args.max_step)
                if teacher_path is None:
                    n_rejected += 1
                    continue
                teacher_energy = compute_energy(teacher_path, map_)

                # 验证教师路径是否穿过障碍物
                valid, bad_cells = validate_path(teacher_path, map_)
                if not valid:
                    print(f"  !! INVALID path: map{map_i:03d} {wind_dir} {cfg_label} "
                          f"has {len(bad_cells)} obstacle points, e.g. {bad_cells[:3]}")
                    n_rejected += 1
                    continue

                # 同样验证 RRT* 基线路径
                rrt_valid, rrt_bad = validate_path(rrt_path, map_)
                if not rrt_valid:
                    print(f"  !! INVALID RRT* path: map{map_i:03d} {wind_dir} {cfg_label} "
                          f"has {len(rrt_bad)} obstacle points, e.g. {rrt_bad[:3]}")
                    n_rejected += 1
                    continue

                improvement = (rrt_energy - teacher_energy) / rrt_energy
                if improvement < args.cost_threshold:
                    n_rejected += 1
                    if args.verbose:
                        print(f"  map{map_i:03d} {wind_dir} {cfg_label}: REJECTED {improvement:+.1%}")
                    continue

                n_accepted += 1
                label = f"map{map_i:03d}_{wind_dir}_{cfg_label}"
                if args.verbose:
                    print(f"  {label}: ACCEPTED {improvement:+.1%}  "
                          f"rrt={rrt_energy:.0f} teacher={teacher_energy:.0f}")

                # 可视化（每张地图保存第一个通过的）
                if not vis_saved_this_map:
                    wx_out = np.zeros((W, H))
                    wy_out = np.zeros((W, H))
                    for x in range(W):
                        for y in range(H):
                            w = map_.wind_at_point((x, y))
                            wx_out[x, y], wy_out[x, y] = w[0], w[1]
                    save_vis(map_, wx_out, wy_out, teacher_path, rrt_path,
                             start, goal, improvement, label, vis_dir)
                    vis_saved_this_map = True
                    n_vis += 1

                # 提取样本
                extractor.build_full_features(map_, start, goal)
                features, labels_arr = extract_samples(teacher_path, map_, extractor, rng)
                if len(features) == 0:
                    continue

                shard_buf_f.append(features)
                shard_buf_l.append(labels_arr)

                # 写出 shard
                total_buf = sum(f.shape[0] for f in shard_buf_f)
                if total_buf >= args.shard_size:
                    f_out = np.concatenate(shard_buf_f, axis=0)[:args.shard_size]
                    l_out = np.concatenate(shard_buf_l, axis=0)[:args.shard_size]
                    if is_val_map:
                        np.savez_compressed(val_dir / f"shard-{shard_idx_val:04d}.npz",
                                            features=f_out, labels=l_out)
                        shard_idx_val += 1
                    else:
                        np.savez_compressed(train_dir / f"shard-{shard_idx_train:04d}.npz",
                                            features=f_out, labels=l_out)
                        shard_idx_train += 1
                    overflow_f = np.concatenate(shard_buf_f, axis=0)[args.shard_size:]
                    overflow_l = np.concatenate(shard_buf_l, axis=0)[args.shard_size:]
                    shard_buf_f = [overflow_f] if len(overflow_f) > 0 else []
                    shard_buf_l = [overflow_l] if len(overflow_l) > 0 else []

    # 写出剩余
    if shard_buf_f:
        f_out = np.concatenate(shard_buf_f, axis=0)
        l_out = np.concatenate(shard_buf_l, axis=0)
        d = val_dir if is_val_map else train_dir
        idx = shard_idx_val if is_val_map else shard_idx_train
        np.savez_compressed(d / f"shard-{idx:04d}.npz", features=f_out, labels=l_out)

    print(f"\nDone. Maps: {args.num_maps}, Wind dirs: 4, Configs/wind: 3")
    print(f"Total trials: {n_total}, Accepted: {n_accepted}, Rejected: {n_rejected}")
    print(f"Rate: {100*n_accepted/max(1,n_total):.1f}%, Threshold: {args.cost_threshold:.0%}")
    print(f"Visualizations: {n_vis}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()

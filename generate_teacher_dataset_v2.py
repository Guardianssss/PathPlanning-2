"""
PatchCNN 数据集生成脚本 v2 — 高质量训练数据

改进：
  1. 代价过滤阈值 20%（教师能耗必须比 RRT* 低 20%）
  2. 原版 RRT* 跑 3 次取最优作为基线
  3. 起终点多样化（随机位置 + 多种距离）
  4. 风场复杂化（随机风速 + 随机方向 + 不同地图模板）
  5. 可视化抽样：只保存达到阈值的高质量路径
  6. 7 通道 patch（含 wind_speed）

Usage:
  python generate_teacher_dataset_v2.py -n 50 --trials-per-map 8 -o datasets/sampling_patch_v8 --verbose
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
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import (
    WindAwareRRTStar2D,
)
from python_motion_planning.path_planner.sample_search.nn_sampling_patch import (
    PatchFeatureExtractor,
)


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
        headwind = max(0.0, -along)
        tailwind = max(0.0, along)
        crosswind = float(np.linalg.norm(w - along * unit))
        gs = max(MIN_GROUND_SPEED, CRUISE_SPEED - 0.75 * headwind + 0.45 * tailwind)
        t = length / gs
        airspeed = math.sqrt(gs**2 + crosswind**2)
        total += DRAG_FACTOR * airspeed**3 * t
    return total


# ── 地图生成（多样化） ──────────────────────────────────

def build_random_map(rng, style="mixed"):
    """生成随机障碍物地图，支持多种风格。"""
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    W, H = 100, 100

    if style == "dense":
        n_obs = rng.randint(20, 35)
        size_range = (3, 8)
    elif style == "sparse":
        n_obs = rng.randint(6, 12)
        size_range = (4, 12)
    elif style == "corridor":
        # 长条形障碍物形成走廊
        n_obs = rng.randint(5, 10)
        size_range = (3, 6)
    else:  # mixed
        n_obs = rng.randint(10, 25)
        size_range = (3, 9)

    for _ in range(n_obs):
        w = rng.randint(size_range[0], size_range[1])
        h = rng.randint(size_range[0], size_range[1])
        x0 = rng.randint(3, W - 3 - w)
        y0 = rng.randint(3, H - 3 - h)
        map_.type_map[x0:x0 + w, y0:y0 + h] = TYPES.OBSTACLE

    # 走廊风格：额外添加长条障碍物形成通道
    if style == "corridor":
        for _ in range(3):
            y = rng.randint(15, 85)
            x_start = rng.randint(5, 40)
            x_end = rng.randint(60, 95)
            gap = rng.randint(x_start + 5, x_end - 5)
            for x in range(x_start, x_end):
                if abs(x - gap) > 3:
                    for dy in range(-1, 2):
                        py = y + dy
                        if 0 <= py < H:
                            map_.type_map[x, py] = TYPES.OBSTACLE

    # 水平边界墙
    for x in range(W):
        map_.type_map[x, 0] = TYPES.OBSTACLE
        map_.type_map[x, H - 1] = TYPES.OBSTACLE

    return map_


# ── 起终点生成（多样化） ────────────────────────────────

def generate_start_goal(rng, map_, wind_direction="right"):
    """根据风向生成匹配的起终点对（起点在逆风侧，终点在顺风侧）。"""
    W, H = int(map_.shape[0]), int(map_.shape[1])

    def free_random(rng, x_range, y_range):
        for _ in range(50):
            x = rng.randint(x_range[0], x_range[1])
            y = rng.randint(y_range[0], y_range[1])
            if map_.is_expandable((x, y)):
                return (x, y)
        return None

    # 根据风向决定起终点位置：起点在逆风侧，终点在顺风侧
    if wind_direction == "right":
        start = free_random(rng, (3, 25), (10, 90))
        goal = free_random(rng, (75, 97), (10, 90))
    elif wind_direction == "left":
        start = free_random(rng, (75, 97), (10, 90))
        goal = free_random(rng, (3, 25), (10, 90))
    elif wind_direction == "up":
        start = free_random(rng, (10, 90), (75, 97))
        goal = free_random(rng, (10, 90), (3, 25))
    else:  # down
        start = free_random(rng, (10, 90), (3, 25))
        goal = free_random(rng, (10, 90), (75, 97))

    if start is None or goal is None:
        return None, None
    dist = math.sqrt((start[0] - goal[0])**2 + (start[1] - goal[1])**2)
    if dist < 50:
        return None, None
    return start, goal


# ── RRT* 基线（跑3次取最优） ────────────────────────────

def run_best_rrt_star(map_, start, goal, max_step, n_runs=3):
    """运行 n_runs 次原版 RRT*，返回能耗最低的路径。"""
    best_path = None
    best_energy = float("inf")
    for _ in range(n_runs):
        planner = RRTStar(map_=map_, start=start, goal=goal, max_sample_step=max_step)
        path, info = planner.plan()
        info = dict(info)
        if not info.get("success", False) or len(path) < 2:
            continue
        energy = compute_energy(path, map_)
        if energy < best_energy:
            best_energy = energy
            best_path = path
    return best_path, best_energy


# ── 教师规划器 ──────────────────────────────────────────

def run_teacher(map_, start, goal, max_step):
    planner = WindAwareRRTStar2D(
        map_=map_, start=start, goal=goal,
        max_sample_step=max_step,
        post_optimize=False,
        use_nn_patch_sample=False,
        use_wind_aware_sample=True,
        wind_aware_sample_rate=0.30,
        use_wind_gradient_sample=True,
        wind_gradient_sample_rate=0.30,
        wind_gradient_stride=8,
    )
    path, info = planner.plan()
    info = dict(info)
    if not info.get("success", False) or len(path) < 2:
        return None, None
    return path, info


# ── 样本提取 ─────────────────────────────────────────────

def extract_samples(path, map_, extractor, rng, pos_neg_ratio=3.0):
    W, H = int(map_.shape[0]), int(map_.shape[1])
    pos_points = []
    for pt in path:
        x, y = int(round(pt[0])), int(round(pt[1]))
        if 0 <= x < W and 0 <= y < H and map_.is_expandable((x, y)):
            pos_points.append((x, y))
    if not pos_points:
        return np.array([]), np.array([])

    patches, labels = [], []
    for (x, y) in pos_points:
        patches.append(extractor.extract_patch(float(x), float(y)))
        labels.append(1.0)

    n_neg = int(len(pos_points) * pos_neg_ratio)
    free_cells = [(x, y) for x in range(W) for y in range(H)
                  if map_.is_expandable((x, y))]
    rng.shuffle(free_cells)
    for (x, y) in free_cells[:n_neg]:
        patches.append(extractor.extract_patch(float(x), float(y)))
        labels.append(0.0)

    return np.stack(patches, axis=0).astype(np.float32), np.array(labels, dtype=np.float32)


# ── 可视化 ───────────────────────────────────────────────

def save_visualization(map_, wx, wy, teacher_path, rrt_path,
                       start, goal, improvement, map_name, out_dir):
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

    # 左图：quiver + 路径
    ax = axes[0]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    ax.set_aspect("equal")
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
    if rrt_path and len(rrt_path) > 1:
        ax.plot([p[0] for p in rrt_path], [p[1] for p in rrt_path],
                "--", color="#999999", linewidth=1.5, alpha=0.7, zorder=3, label="RRT*")
    if teacher_path and len(teacher_path) > 1:
        ax.plot([p[0] for p in teacher_path], [p[1] for p in teacher_path],
                "-", color="#13ae00", linewidth=2.5, zorder=4, label="Teacher")
    ax.plot(start[0], start[1], "s", color="#d62728", markersize=6, zorder=5)
    ax.plot(goal[0], goal[1], "*", color="#1f77b4", markersize=8, zorder=5)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.8)
    ax.set_xlim(-3, W); ax.set_ylim(-3, H)
    ax.set_title(f"{map_name}  improvement={improvement:+.0%}", fontsize=10, fontweight="bold")

    # 右图：热力图 + 路径
    ax = axes[1]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    hm = ax.imshow(speed_img, cmap="YlOrRd", origin="lower", alpha=0.85,
                   extent=[0, W, 0, H], zorder=2, vmin=0)
    plt.colorbar(hm, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")
    if rrt_path and len(rrt_path) > 1:
        ax.plot([p[0] for p in rrt_path], [p[1] for p in rrt_path],
                "--", color="#999999", linewidth=1.5, alpha=0.7, zorder=3)
    if teacher_path and len(teacher_path) > 1:
        ax.plot([p[0] for p in teacher_path], [p[1] for p in teacher_path],
                "-", color="#13ae00", linewidth=2.5, zorder=4)
    ax.plot(start[0], start[1], "s", color="#d62728", markersize=6, zorder=5)
    ax.plot(goal[0], goal[1], "*", color="#1f77b4", markersize=8, zorder=5)
    ax.set_aspect("equal")
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_title("Wind Speed Heatmap + Path", fontsize=10, fontweight="bold")

    fname = out_dir / f"{map_name}.png"
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ── 主流程 ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="High-quality PatchCNN dataset generator v2")
    parser.add_argument("-n", "--num-maps", type=int, default=50)
    parser.add_argument("--trials-per-map", type=int, default=8)
    parser.add_argument("-o", "--output", default="datasets/sampling_patch_v8")
    parser.add_argument("--cost-threshold", type=float, default=0.20,
                        help="Teacher must beat RRT* best-of-3 by this fraction (default 20%%)")
    parser.add_argument("--rrt-runs", type=int, default=3,
                        help="Number of RRT* runs to take the best from (default 3)")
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
    n_vis_saved = 0
    val_map_indices = set(rng.choice(args.num_maps, int(args.num_maps * 0.2), replace=False))

    # 地图风格轮换：corridor 占比最高（通过率最高）
    styles = ["corridor", "corridor", "sparse", "corridor", "mixed", "corridor", "dense", "corridor"]

    for map_i in range(args.num_maps):
        style = styles[map_i % len(styles)]
        map_ = build_random_map(rng, style=style)
        W, H = int(map_.shape[0]), int(map_.shape[1])
        is_val_map = map_i in val_map_indices

        # 每张地图随机风速和方向
        wind_speed = rng.uniform(3.0, 8.0)
        direction = rng.choice(["right", "left", "up", "down"])
        generate_lbm_wind_for_map(map_, wind_speed=wind_speed,
                                  direction=direction, n_steps=15000, verbose=False)

        for trial in range(args.trials_per_map):
            n_total += 1

            # 多样化起终点（方向匹配风向）
            start, goal = generate_start_goal(rng, map_, wind_direction=direction)
            if start is None:
                n_rejected += 1
                continue

            # RRT* 基线：跑 3 次取最优
            rrt_path, rrt_energy = run_best_rrt_star(map_, start, goal, args.max_step, args.rrt_runs)
            if rrt_path is None:
                n_rejected += 1
                continue

            # 教师规划器
            teacher_path, teacher_info = run_teacher(map_, start, goal, args.max_step)
            if teacher_path is None:
                n_rejected += 1
                continue
            teacher_energy = compute_energy(teacher_path, map_)

            # 代价过滤：教师必须比 RRT* 最优结果低 ≥ threshold
            improvement = (rrt_energy - teacher_energy) / rrt_energy
            if improvement < args.cost_threshold:
                n_rejected += 1
                if args.verbose:
                    print(f"  map{map_i:03d}-t{trial:02d}: REJECTED  {improvement:+.1%} < {args.cost_threshold:.0%}")
                continue

            n_accepted += 1
            if args.verbose:
                print(f"  map{map_i:03d}-t{trial:02d}: ACCEPTED  {improvement:+.1%}  "
                      f"rrt={rrt_energy:.0f} teacher={teacher_energy:.0f}  "
                      f"wind={wind_speed:.1f}m/s {direction} [{style}]")

            # 保存可视化（每张地图的前2个高质量路径）
            if n_vis_saved < args.num_maps * 2:
                wx_out = np.zeros((W, H))
                wy_out = np.zeros((W, H))
                for x in range(W):
                    for y in range(H):
                        w = map_.wind_at_point((x, y))
                        wx_out[x, y], wy_out[x, y] = w[0], w[1]
                save_visualization(map_, wx_out, wy_out, teacher_path, rrt_path,
                                   start, goal, improvement,
                                   f"map{map_i:03d}_t{trial}", vis_dir)
                n_vis_saved += 1

            # 提取样本
            extractor.build_full_features(map_, start, goal)
            features, labels = extract_samples(teacher_path, map_, extractor, rng)
            if len(features) == 0:
                continue

            shard_buf_f.append(features)
            shard_buf_l.append(labels)

            # 写出 shard
            total_in_buf = sum(f.shape[0] for f in shard_buf_f)
            if total_in_buf >= args.shard_size:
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

    print(f"\nDone. Maps: {args.num_maps}, Trials/map: {args.trials_per_map}, Total: {n_total}")
    print(f"Accepted: {n_accepted}, Rejected: {n_rejected}, Rate: {100*n_accepted/max(1,n_total):.0f}%")
    print(f"Visualizations saved: {n_vis_saved}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()

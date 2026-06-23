"""
PatchCNN 数据集生成脚本 — 基于 LBM 风场 + 教师规划器

流程：
  1. 生成随机地图 + LBM 风场
  2. 教师规划器（趋顺风30% + 梯度引导30%）生成路径
  3. 原版 RRT* 生成基线路径
  4. 仅当教师路径综合代价比 RRT* 低 ≥5% 时纳入数据集
  5. 从教师路径提取正样本，从自由空间提取负样本

Usage:
  python generate_teacher_dataset.py -n 200 -o datasets/sampling_patch_v8
  python generate_teacher_dataset.py -n 50 --cost-threshold 0.03  # 降低阈值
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


# ── 地图生成 ────────────────────────────────────────────

def build_random_map(rng: np.random.RandomState) -> Grid:
    """生成随机障碍物地图（无边界墙）。"""
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    n_obs = rng.randint(10, 25)
    for _ in range(n_obs):
        w = rng.randint(3, 9)
        h = rng.randint(3, 9)
        x0 = rng.randint(3, 97 - w)
        y0 = rng.randint(3, 97 - h)
        map_.type_map[x0:x0 + w, y0:y0 + h] = TYPES.OBSTACLE

    # 添加水平墙（y=0 和 y=99）
    W, H = int(map_.shape[0]), int(map_.shape[1])
    for x in range(W):
        map_.type_map[x, 0] = TYPES.OBSTACLE
        map_.type_map[x, H - 1] = TYPES.OBSTACLE
    return map_


# ── 能耗计算 ─────────────────────────────────────────────

DRAG_FACTOR = 0.5 * 1.225 * 0.3 * 0.04 / 0.6  # 0.5*ρ*Cd*A/η
CRUISE_SPEED = 7.0
MIN_GROUND_SPEED = 1.8


def compute_energy_cost(path, map_):
    """用物理能耗模型计算路径总能耗（与教师规划器一致）。"""
    if len(path) < 2:
        return 0.0
    total = 0.0
    for i in range(len(path) - 1):
        p0 = np.asarray(path[i][:2], dtype=float)
        p1 = np.asarray(path[i + 1][:2], dtype=float)
        delta = p1 - p0
        length = float(np.linalg.norm(delta))
        if length < 1e-9:
            continue
        unit = delta / length
        mid = tuple(((p0 + p1) / 2.0).tolist())
        w = np.asarray(map_.wind_at_point(mid)[:2], dtype=float)
        along = float(np.dot(w, unit))
        headwind = max(0.0, -along)
        tailwind = max(0.0, along)
        crosswind = float(np.linalg.norm(w - along * unit))
        ground_speed = max(MIN_GROUND_SPEED, CRUISE_SPEED - 0.75 * headwind + 0.45 * tailwind)
        t = length / ground_speed
        airspeed = math.sqrt(ground_speed**2 + crosswind**2)
        total += DRAG_FACTOR * airspeed**3 * t
    return total


# ── 规划 ────────────────────────────────────────────────

def run_rrt_star(map_, start, goal, max_step):
    """原版 RRT*，返回 (path, energy_cost)。"""
    planner = RRTStar(map_=map_, start=start, goal=goal, max_sample_step=max_step)
    path, info = planner.plan()
    info = dict(info)
    if not info.get("success", False) or len(path) < 2:
        return None, None
    energy = compute_energy_cost(path, map_)
    return path, energy


def run_teacher(map_, start, goal, max_step):
    """教师规划器，返回 (path, info_dict)。"""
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
    if not info.get("success", False):
        return None, None
    return path, info


# ── 样本提取 ─────────────────────────────────────────────

def extract_samples(path, map_, extractor, rng, pos_neg_ratio=3.0):
    """从教师路径提取正样本，从自由空间提取负样本。"""
    W, H = int(map_.shape[0]), int(map_.shape[1])

    # 正样本：路径上的点
    pos_points = []
    for pt in path:
        x, y = int(round(pt[0])), int(round(pt[1]))
        if 0 <= x < W and 0 <= y < H and map_.is_expandable((x, y)):
            pos_points.append((x, y))

    if not pos_points:
        return np.array([]), np.array([])

    # 提取正样本 patch
    patches = []
    labels = []
    for (x, y) in pos_points:
        p = extractor.extract_patch(float(x), float(y))
        patches.append(p)
        labels.append(1.0)

    # 负样本：随机自由空间点
    n_neg = int(len(pos_points) * pos_neg_ratio)
    free_cells = [(x, y) for x in range(W) for y in range(H)
                  if map_.is_expandable((x, y))]
    rng.shuffle(free_cells)
    for (x, y) in free_cells[:n_neg]:
        p = extractor.extract_patch(float(x), float(y))
        patches.append(p)
        labels.append(0.0)

    features = np.stack(patches, axis=0).astype(np.float32)
    labels = np.array(labels, dtype=np.float32)
    return features, labels


# ── 可视化 ───────────────────────────────────────────────

def save_sample_visualization(map_, wx, wy, teacher_path, rrt_path,
                              map_name, out_dir):
    """保存单张地图的风场+路径可视化图。"""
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

    # ── 左图：风场 quiver + 路径 ──
    ax = axes[0]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    ax.set_aspect("equal")

    # 风场箭头
    stride = 3
    qx, qy, qu, qv, qs = [], [], [], [], []
    for sx in range(stride // 2, W, stride):
        for sy in range(stride // 2, H, stride):
            if map_.is_expandable((sx, sy)) and speed[sx, sy] > 0.1:
                s = speed[sx, sy]
                qx.append(sx); qy.append(sy)
                qu.append(wx[sx, sy] / s); qv.append(wy[sx, sy] / s); qs.append(s)
    if qx:
        ax.quiver(np.array(qx), np.array(qy), np.array(qu), np.array(qv),
                  np.array(qs), cmap="YlOrRd", angles="xy", scale_units="xy",
                  scale=0.35, width=0.002, alpha=0.8, zorder=2, pivot="mid")

    # RRT* 路径（灰色虚线）
    if rrt_path and len(rrt_path) > 1:
        rpx = [p[0] for p in rrt_path]
        rpy = [p[1] for p in rrt_path]
        ax.plot(rpx, rpy, "--", color="#999999", linewidth=1.5, alpha=0.7,
                zorder=3, label="RRT*")

    # 教师路径（绿色实线）
    if teacher_path and len(teacher_path) > 1:
        tpx = [p[0] for p in teacher_path]
        tpy = [p[1] for p in teacher_path]
        ax.plot(tpx, tpy, "-", color="#13ae00", linewidth=2.5, zorder=4,
                label="Teacher")

    ax.set_xlim(-3, W); ax.set_ylim(0, H)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.8)
    ax.set_title(f"{map_name} — Wind + Path", fontsize=11, fontweight="bold")

    # ── 右图：热力图 + 路径 ──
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

    ax.set_aspect("equal")
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_title(f"{map_name} — Heatmap + Path", fontsize=11, fontweight="bold")

    fname = out_dir / f"{map_name}.png"
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ── 主流程 ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate PatchCNN dataset from teacher planner")
    parser.add_argument("-n", "--num-maps", type=int, default=50,
                        help="Number of base map templates")
    parser.add_argument("--trials-per-map", type=int, default=6,
                        help="Trials per map with different wind/start/goal seeds")
    parser.add_argument("-o", "--output", default="datasets/sampling_patch_v8")
    parser.add_argument("--cost-threshold", type=float, default=0.10,
                        help="Teacher must beat RRT* by this fraction (default 10%%)")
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
    shard_idx_train = 0
    shard_idx_val = 0
    n_accepted = 0
    n_rejected = 0
    n_total = 0
    val_ratio = 0.2
    # Each base map gets val_ratio chance to be in val set
    val_map_indices = set(rng.choice(args.num_maps, int(args.num_maps * val_ratio), replace=False))

    for map_i in range(args.num_maps):
        # Build base map and wind field once per map
        map_ = build_random_map(rng)
        W, H = int(map_.shape[0]), int(map_.shape[1])
        is_val_map = map_i in val_map_indices
        wind_speed = rng.uniform(3.0, 7.0)
        generate_lbm_wind_for_map(map_, wind_speed=wind_speed,
                                  direction="right", n_steps=15000, verbose=False)

        for trial in range(args.trials_per_map):
            n_total += 1

            # Each trial: different start/goal (wind field shared)
            start = (int(rng.uniform(3, 20)), int(rng.uniform(10, 90)))
            goal = (int(rng.uniform(80, 97)), int(rng.uniform(10, 90)))

            # RRT* baseline (energy cost)
            rrt_path, rrt_energy = run_rrt_star(map_, start, goal, args.max_step)
            if rrt_path is None or rrt_energy < 1:
                n_rejected += 1
                continue

            # Teacher planner
            teacher_path, teacher_info = run_teacher(map_, start, goal, args.max_step)
            if teacher_path is None:
                n_rejected += 1
                continue
            teacher_energy = compute_energy_cost(teacher_path, map_)

            # Cost filter
            improvement = (rrt_energy - teacher_energy) / rrt_energy
            if improvement < args.cost_threshold:
                n_rejected += 1
                if args.verbose:
                    print(f"  map{map_i:03d}-t{trial}: REJECTED  {improvement:+.1%}")
                continue

            n_accepted += 1
            if args.verbose:
                print(f"  map{map_i:03d}-t{trial}: ACCEPTED  {improvement:+.1%}  "
                      f"rrt={rrt_energy:.0f} teacher={teacher_energy:.0f}")

            # Save visualization for first accepted trial per map
            if not hasattr(main, '_vis_saved'):
                main._vis_saved = set()
            if map_i not in main._vis_saved:
                main._vis_saved.add(map_i)
                wx = np.zeros((W, H))
                wy = np.zeros((W, H))
                for x in range(W):
                    for y in range(H):
                        w = map_.wind_at_point((x, y))
                        wx[x, y], wy[x, y] = w[0], w[1]
                save_sample_visualization(
                    map_, wx, wy, teacher_path, rrt_path,
                    f"map{map_i:03d}_t{trial}", vis_dir,
                )

            # Extract samples
            extractor.build_full_features(map_, start, goal)
            features, labels = extract_samples(teacher_path, map_, extractor, rng)
            if len(features) == 0:
                continue

            shard_buf_f.append(features)
            shard_buf_l.append(labels)

            # Flush shard if full
            total_in_buf = sum(f.shape[0] for f in shard_buf_f)
            if total_in_buf >= args.shard_size:
                f_out = np.concatenate(shard_buf_f, axis=0)[:args.shard_size]
                l_out = np.concatenate(shard_buf_l, axis=0)[:args.shard_size]
                if is_val_map:
                    fname = f"shard-{shard_idx_val:04d}.npz"
                    np.savez_compressed(val_dir / fname, features=f_out, labels=l_out)
                    shard_idx_val += 1
                else:
                    fname = f"shard-{shard_idx_train:04d}.npz"
                    np.savez_compressed(train_dir / fname, features=f_out, labels=l_out)
                    shard_idx_train += 1
                overflow_f = np.concatenate(shard_buf_f, axis=0)[args.shard_size:]
                overflow_l = np.concatenate(shard_buf_l, axis=0)[args.shard_size:]
                shard_buf_f = [overflow_f] if len(overflow_f) > 0 else []
                shard_buf_l = [overflow_l] if len(overflow_l) > 0 else []

    # Flush remaining
    if shard_buf_f:
        f_out = np.concatenate(shard_buf_f, axis=0)
        l_out = np.concatenate(shard_buf_l, axis=0)
        if is_val_map:
            np.savez_compressed(val_dir / f"shard-{shard_idx_val:04d}.npz", features=f_out, labels=l_out)
        else:
            np.savez_compressed(train_dir / f"shard-{shard_idx_train:04d}.npz", features=f_out, labels=l_out)

    print(f"\nDone. Maps: {args.num_maps}, Trials/map: {args.trials_per_map}, "
          f"Total trials: {n_total}")
    print(f"Accepted: {n_accepted}, Rejected: {n_rejected}, "
          f"Rate: {100*n_accepted/max(1,n_total):.0f}%, Threshold: {args.cost_threshold:.0%}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()

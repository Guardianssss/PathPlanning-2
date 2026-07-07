"""
3D PatchCNN 数据集生成 v1 — 3D 风场环境下的训练数据

流程：
  1. 生成 3D 城市地图（参数化尺寸，默认 60^3）
  2. 生成 3D 风场（高度分层 + 障碍物修正）
  3. 生成多组起终点（覆盖顺风/逆风/爬升/对角线）
  4. 对每组起终点：
     a. A* 教师（风场能耗最优） → 教师路径
     b. RRT* 基线（best-of-3） → 基线路径
     c. 若 improvement > 阈值 → 接受
     d. 提取正样本（教师路径上的点）+ 负样本（随机自由格）
     e. 提取 9x9x9 x 8通道 patch
  5. 写入 shard 文件

输出格式：
  datasets/sampling_patch_3d_v1/{train,val}/shard-XXXX.npz
    features: (N, 8, 9, 9, 9) float32
    labels:   (N,) float32  {0.0, 1.0}

Usage:
  python generate_dataset_3d_v1.py -n 50 --map-size 60 --verbose
  python generate_dataset_3d_v1.py -n 10 --map-size 40 --seed 0  # 快速测试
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

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    PatchFeatureExtractor3D,
)
from astar_wind_teacher_3d import (
    WindAStarTeacher3D,
    compute_energy_3d,
    simplify_path_3d,
    build_map_3d,
    generate_simple_3d_wind,
)


# ── 3D 风场生成（带高度分层 + 障碍物修正）──────────────────

def generate_layered_3d_wind(
    map_: Grid,
    wind_speed: float = 5.0,
    direction: str = "right",
) -> None:
    """生成 3D 风场：多方向分层 + 建筑修正 + 出口阻尼层。

    特点：
      - 不同高度层使用不同风向/风速（模拟城市风场垂直切变）
      - 低空风速弱（建筑遮挡），高空风速强
      - 建筑附近加速（Venturi 效应近似）
      - 障碍物格风速为零
      - 出口区域阻尼
    """
    _dir_map = {"right": (1, 0), "left": (-1, 0), "up": (0, 1), "down": (0, -1)}
    dx, dy = _dir_map.get(direction, (1, 0))

    W, H, D = int(map_.shape[0]), int(map_.shape[1]), int(map_.shape[2])
    wind_3d = np.zeros((W, H, D, 3), dtype=float)
    type_data = map_.type_map.data
    free_mask = (type_data != TYPES.OBSTACLE) & (type_data != TYPES.INFLATION)

    # 预计算建筑顶面高度（用于 Venturi 修正）
    # building_top[x,y] = 最高障碍物 z+1，无建筑则为 0
    building_top = np.zeros((W, H), dtype=np.int32)
    obs_mask = (type_data == TYPES.OBSTACLE)
    for z in range(D):
        building_top[obs_mask[:, :, z]] = z + 1

    # 定义风场层：(z_norm_low, z_norm_high, speed_factor, direction_rotation)
    # 不同高度使用不同风向，创造垂直切变
    _perp_dx, _perp_dy = -dy, dx  # 垂直于主风向的方向
    layers = [
        (0.0, 0.20, 0.3, 0.0),     # 低空：弱风，主方向
        (0.20, 0.40, 0.6, 0.3),     # 中低：中风，略偏
        (0.40, 0.65, 1.0, 0.0),     # 中空：满速，主方向
        (0.65, 0.85, 0.8, -0.4),    # 中高：减速，反偏
        (0.85, 1.0, 0.5, 0.2),      # 高空：弱风，略偏
    ]

    for z in range(D):
        z_norm = z / max(1.0, D - 1)

        # 找到当前 z 所属的风场层
        layer_speed_factor = 1.0
        layer_dir_rotation = 0.0
        for z_low, z_high, s_factor, d_rot in layers:
            if z_low <= z_norm < z_high:
                layer_speed_factor = s_factor
                layer_dir_rotation = d_rot
                break

        # 混合相邻层方向（平滑过渡）
        cos_r = math.cos(layer_dir_rotation)
        sin_r = math.sin(layer_dir_rotation)
        layer_dx = dx * cos_r - dy * sin_r
        layer_dy = dx * sin_r + dy * cos_r

        speed = wind_speed * layer_speed_factor
        wind_3d[:, :, z, 0] = layer_dx * speed
        wind_3d[:, :, z, 1] = layer_dy * speed

        # 建筑附近 Venturi 加速（近建筑顶面处风速增大）
        near_building = (building_top > 0) & (np.abs(building_top - z) <= 3) & free_mask[:, :, z]
        if np.any(near_building):
            boost = 1.0 + 0.5 * np.exp(-0.5 * (building_top - z) ** 2)
            wind_3d[:, :, z, 0] = np.where(near_building, wind_3d[:, :, z, 0] * boost, wind_3d[:, :, z, 0])
            wind_3d[:, :, z, 1] = np.where(near_building, wind_3d[:, :, z, 1] * boost, wind_3d[:, :, z, 1])

    # 障碍物格清零
    for z in range(D):
        wind_3d[:, :, z][~free_mask[:, :, z]] = 0.0

    # 出口阻尼层
    _flow_x = abs(dx) > 0
    if _flow_x:
        coords = np.arange(W, dtype=float) / max(W - 1, 1)
    else:
        coords = np.arange(H, dtype=float) / max(H - 1, 1)

    sponge_start = 0.5
    damping = np.ones_like(coords)
    mask = coords > sponge_start
    damping[mask] = 1.0 - 0.5 * (coords[mask] - sponge_start) / (1.0 - sponge_start)

    if _flow_x:
        damping_3d = damping.reshape(W, 1, 1)
    else:
        damping_3d = damping.reshape(1, H, 1)

    for c in range(3):
        wind_3d[:, :, :, c] *= damping_3d

    # 再次清零障碍物
    for z in range(D):
        wind_3d[:, :, z][~free_mask[:, :, z]] = 0.0

    map_.set_dense_wind_3d(wind_3d)


# ── 起终点生成 ─────────────────────────────────────────────

WIND_DIRS = ["right", "left", "up", "down"]


def _free_random(rng, map_, x_range, y_range, z_range, max_attempts=80):
    """在指定范围内随机找一个自由格。"""
    for _ in range(max_attempts):
        x = rng.randint(x_range[0], x_range[1])
        y = rng.randint(y_range[0], y_range[1])
        z = rng.randint(z_range[0], z_range[1])
        if map_.is_expandable((x, y, z)):
            return (x, y, z)
    return None


def generate_start_goals_3d(rng, map_, size: int):
    """生成多组 3D 起终点，覆盖不同风场关系和高度变化。"""
    configs = []
    q1 = max(3, size // 8)
    q2 = size // 4
    q3 = size // 2
    q4 = size * 3 // 4
    hi = max(q3, size * 2 // 3)
    lo_max = max(q2, size // 3)

    # 1. 低空→低空（长距离水平）
    s = _free_random(rng, map_, (q1, q2), (q1, size - q1), (2, lo_max))
    g = _free_random(rng, map_, (q4, size - q1), (q1, size - q1), (2, lo_max))
    if s and g:
        configs.append(("low_level", s, g))

    # 2. 低空→高空（爬升）
    s = _free_random(rng, map_, (q1, q2), (q1, size - q1), (2, max(5, lo_max // 2)))
    g = _free_random(rng, map_, (q3, size - q1), (q1, size - q1), (hi, min(size - 2, hi + q2)))
    if s and g:
        configs.append(("climb", s, g))

    # 3. 高空→高空
    s = _free_random(rng, map_, (q1, q2), (q1, q2), (hi, min(size - 2, hi + q2)))
    g = _free_random(rng, map_, (q3, size - q1), (q3, size - q1), (hi, min(size - 2, hi + q2)))
    if s and g:
        configs.append(("high_level", s, g))

    # 4. 对角线（最长路径）
    s = _free_random(rng, map_, (q1, q2), (q1, q2), (2, lo_max))
    g = _free_random(rng, map_, (q4, size - q1), (q4, size - q1), (hi, min(size - 2, hi + q2)))
    if s and g:
        configs.append(("diagonal", s, g))

    # 5. 高空→低空（下降）
    s = _free_random(rng, map_, (q1, q2), (q1, size - q1), (hi, min(size - 2, hi + q2)))
    g = _free_random(rng, map_, (q3, size - q1), (q1, size - q1), (2, max(5, lo_max // 2)))
    if s and g:
        configs.append(("descent", s, g))

    # 过滤距离太短的
    result = []
    for label, s, g in configs:
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(s, g)))
        if dist >= size * 0.4:
            result.append((label, s, g))
    return result


# ── 规划 ───────────────────────────────────────────────────

def run_teacher_3d(map_, start, goal, max_step_safety=50000):
    """运行 3D A* 教师规划器。"""
    planner = WindAStarTeacher3D(map_=map_, start=start, goal=goal, diagonal=True)
    raw_path, info = planner.plan()
    info = dict(info)
    if info.get("success", False) and len(raw_path) >= 2:
        path = simplify_path_3d(raw_path, map_=map_)
        return path, info
    return None, None


def run_best_rrt_star_3d(map_, start, goal, max_sample_step=800, n_runs=2):
    """运行 RRT* 基线（best-of-N）。

    注意：3D RRT* 较慢，默认 max_sample_step=800, n_runs=2 以保持合理速度。
    """
    from python_motion_planning.path_planner.sample_search.rrt_star_uav3d import UAVRRTStar3D
    best_path, best_energy = None, float("inf")
    for _ in range(n_runs):
        planner = UAVRRTStar3D(
            map_=map_, start=start, goal=goal,
            max_sample_step=max_sample_step,
            post_optimize=False,
        )
        path, info = planner.plan()
        info = dict(info)
        if info.get("success", False) and len(path) >= 2:
            energy = compute_energy_3d(path, map_)
            if energy < best_energy:
                best_energy = energy
                best_path = path
    return best_path, best_energy


# ── 样本提取 ───────────────────────────────────────────────

def extract_samples_3d(path, map_, extractor, rng, pos_neg_ratio=3.0):
    """从 3D 教师路径提取正负样本 patch。"""
    W, H, D = int(map_.shape[0]), int(map_.shape[1]), int(map_.shape[2])

    # 正样本：教师路径上的点
    pos_patches = []
    pos_labels = []
    for pt in path:
        x, y, z = int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))
        x = max(0, min(x, W - 1))
        y = max(0, min(y, H - 1))
        z = max(0, min(z, D - 1))
        if map_.is_expandable((x, y, z)):
            pos_patches.append(extractor.extract_patch(float(x), float(y), float(z)))
            pos_labels.append(1.0)

    if not pos_patches:
        return np.array([]), np.array([])

    # 负样本：随机自由格（使用向量化查询加速）
    n_neg = int(len(pos_patches) * pos_neg_ratio)
    type_data = map_.type_map.data
    free_coords = np.argwhere(
        (type_data != TYPES.OBSTACLE) & (type_data != TYPES.INFLATION)
    )  # (N, 3) array of (x, y, z)

    if len(free_coords) > n_neg:
        indices = rng.choice(len(free_coords), n_neg, replace=False)
        for idx in indices:
            x, y, z = free_coords[idx]
            pos_patches.append(extractor.extract_patch(float(x), float(y), float(z)))
            pos_labels.append(0.0)
    else:
        for x, y, z in free_coords:
            pos_patches.append(extractor.extract_patch(float(x), float(y), float(z)))
            pos_labels.append(0.0)

    return np.stack(pos_patches, axis=0).astype(np.float32), np.array(pos_labels, dtype=np.float32)


# ── 主流程 ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="3D PatchCNN Dataset v1")
    parser.add_argument("-n", "--num-maps", type=int, default=50)
    parser.add_argument("--map-size", type=int, default=60)
    parser.add_argument("-o", "--output", default="datasets/sampling_patch_3d_v1")
    parser.add_argument("--cost-threshold", type=float, default=0.0,
                        help="Minimum improvement threshold (0.0 = accept any positive improvement)")
    parser.add_argument("--rrt-runs", type=int, default=2)
    parser.add_argument("--rrt-max-step", type=int, default=500)
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    out_dir = Path(args.output)
    train_dir = out_dir / "train"
    val_dir = out_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    size = args.map_size
    shard_buf_f: List[np.ndarray] = []
    shard_buf_l: List[np.ndarray] = []
    shard_idx_train = 0
    shard_idx_val = 0
    n_accepted = 0
    n_rejected = 0
    n_total = 0
    val_map_indices = set(rng.choice(args.num_maps, max(1, int(args.num_maps * 0.2)), replace=False))

    print(f"3D PatchCNN Dataset v1", flush=True)
    print(f"  Maps: {args.num_maps}, Size: {size}^3", flush=True)
    print(f"  Output: {out_dir}", flush=True)
    print(f"  Threshold: {args.cost_threshold:.0%}", flush=True)
    print(flush=True)

    for map_i in range(args.num_maps):
        map_ = build_map_3d(rng, size=size)
        is_val_map = map_i in val_map_indices

        for wind_dir in WIND_DIRS:
            # 生成 3D 风场
            generate_layered_3d_wind(map_, wind_speed=rng.uniform(3.0, 8.0), direction=wind_dir)

            # 生成起终点
            configs = generate_start_goals_3d(rng, map_, size)

            for cfg_label, start, goal in configs:
                n_total += 1

                # A* 教师
                t0 = time.time()
                teacher_path, teacher_info = run_teacher_3d(map_, start, goal)
                t_teacher = time.time() - t0

                if teacher_path is None:
                    n_rejected += 1
                    continue

                # RRT* 基线 (best-of-3)
                t0 = time.time()
                rrt_path, rrt_energy = run_best_rrt_star_3d(
                    map_, start, goal,
                    max_sample_step=args.rrt_max_step,
                    n_runs=args.rrt_runs,
                )
                t_rrt = time.time() - t0

                if rrt_path is None:
                    n_rejected += 1
                    continue

                # 评估能耗
                teacher_energy = compute_energy_3d(teacher_path, map_)
                improvement = (rrt_energy - teacher_energy) / max(rrt_energy, 1e-9)

                if improvement < args.cost_threshold:
                    n_rejected += 1
                    if args.verbose:
                        print(f"  map{map_i:03d} {wind_dir} {cfg_label}: "
                              f"REJECTED {improvement:+.1%}  "
                              f"teacher={teacher_energy:.0f} rrt={rrt_energy:.0f}", flush=True)
                    continue

                n_accepted += 1
                label = f"map{map_i:03d}_{wind_dir}_{cfg_label}"
                if args.verbose:
                    print(f"  {label}: ACCEPTED {improvement:+.1%}  "
                          f"teacher={teacher_energy:.0f} rrt={rrt_energy:.0f}  "
                          f"t_astar={t_teacher:.2f}s t_rrt={t_rrt:.2f}s", flush=True)

                # 提取样本
                extractor = PatchFeatureExtractor3D()
                extractor.build_full_features(map_, start, goal)
                features, labels = extract_samples_3d(teacher_path, map_, extractor, rng)
                if len(features) == 0:
                    continue

                shard_buf_f.append(features)
                shard_buf_l.append(labels)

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
                    # 保留溢出部分
                    overflow_f = np.concatenate(shard_buf_f, axis=0)[args.shard_size:]
                    overflow_l = np.concatenate(shard_buf_l, axis=0)[args.shard_size:]
                    shard_buf_f = [overflow_f] if len(overflow_f) > 0 else []
                    shard_buf_l = [overflow_l] if len(overflow_l) > 0 else []

    # 写出剩余
    if shard_buf_f:
        f_out = np.concatenate(shard_buf_f, axis=0)
        l_out = np.concatenate(shard_buf_l, axis=0)
        d = val_dir if (args.num_maps - 1) in val_map_indices else train_dir
        idx = shard_idx_val if (args.num_maps - 1) in val_map_indices else shard_idx_train
        np.savez_compressed(d / f"shard-{idx:04d}.npz", features=f_out, labels=l_out)

    print(f"\nDone. Maps: {args.num_maps}, Size: {size}^3, Wind dirs: 4")
    print(f"Total trials: {n_total}, Accepted: {n_accepted}, Rejected: {n_rejected}")
    print(f"Accept rate: {100 * n_accepted / max(1, n_total):.1f}%")
    print(f"Train shards: {shard_idx_train}, Val shards: {shard_idx_val}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()

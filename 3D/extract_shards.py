#!/usr/bin/env python3
"""
从场景文件提取训练 shard — 无需重跑 A*。

在修改模型结构（通道数、patch 大小等）后只需重新运行此脚本。

Usage:
  # 从场景文件生成 shard
  python 3D/extract_shards.py -i datasets/sampling_patch_3d_v2/scenarios \\
      -o datasets/sampling_patch_3d_v2 --shard-size 3000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    PatchFeatureExtractor3D,
)
from astar_wind_teacher_3d import GRID_BOUNDS, GRID_RESOLUTION


def _reconstruct_map(scenario: dict) -> Grid:
    """从场景数据重建 Grid + 风场。"""
    map_ = Grid(bounds=GRID_BOUNDS, resolution=GRID_RESOLUTION)
    obs = scenario["obstacle_map"]
    map_.type_map.data[:, :, :] = np.where(obs > 0, TYPES.OBSTACLE, TYPES.FREE)
    map_.inflate_obstacles(radius=1)

    wind = scenario["wind_map"]
    map_.set_dense_wind_3d(wind)
    return map_


def extract_samples_from_scenario(
    scenario: dict, extractor: PatchFeatureExtractor3D,
    map_: Grid, rng: np.random.RandomState,
    pos_neg_ratio: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """从单个场景提取 (features, labels)。"""
    path = scenario["teacher_path"]
    start = tuple(scenario["start"])
    goal = tuple(scenario["goal"])

    # 正样本
    pos_pts = {}
    for pt in path:
        x, y, z = int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))
        if map_.is_expandable((x, y, z)):
            pos_pts[(x, y, z)] = True
    pos_list = list(pos_pts.keys())
    if not pos_list:
        return np.empty((0, 8, 9, 9, 9), dtype=np.float32), np.empty(0, dtype=np.float32)

    # 特征
    extractor.build_full_features(map_, start, goal)

    patches, labels = [], []
    for x, y, z in pos_list:
        patches.append(extractor.extract_patch(float(x), float(y), float(z)))
        labels.append(1.0)

    # 负样本
    n_neg = int(len(pos_list) * pos_neg_ratio)
    free = [
        (x, y, z) for x in range(0, 100, 2) for y in range(0, 100, 2)
        for z in range(1, 100, 2)
        if map_.is_expandable((x, y, z)) and (x, y, z) not in pos_pts
    ]
    rng.shuffle(free)
    for x, y, z in free[:n_neg]:
        patches.append(extractor.extract_patch(float(x), float(y), float(z)))
        labels.append(0.0)

    return np.stack(patches, 0).astype(np.float32), np.array(labels, dtype=np.float32)


def main():
    p = argparse.ArgumentParser(description="从场景文件提取训练 shard")
    p.add_argument("-i", "--input", type=str, required=True,
                   help="场景文件夹 (含 building_*.npz)")
    p.add_argument("-o", "--output", type=str, required=True,
                   help="shard 输出文件夹")
    p.add_argument("--shard-size", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    train_dir = out_dir / "train"
    val_dir = out_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(exist_ok=True)

    scene_files = sorted(in_dir.glob("*.npz"))
    if not scene_files:
        print(f"[ERROR] 未找到场景文件在 {in_dir}")
        return

    print(f"场景文件: {len(scene_files)}")
    print(f"输出: {out_dir}")

    rng = np.random.RandomState(args.seed)
    shard_idx_train, shard_idx_val = 0, 0
    buf_f, buf_l = [], []

    def _flush(is_val: bool):
        nonlocal shard_idx_train, shard_idx_val, buf_f, buf_l
        if not buf_f:
            return
        f = np.concatenate(buf_f, 0)
        l = np.concatenate(buf_l, 0)
        d = val_dir if is_val else train_dir
        idx = shard_idx_val if is_val else shard_idx_train
        np.savez_compressed(d / f"shard-{idx:04d}.npz", features=f, labels=l)
        if is_val:
            shard_idx_val += 1
        else:
            shard_idx_train += 1
        buf_f, buf_l = [], []

    t0 = time.time()
    n_total = 0

    for sf in scene_files:
        data = np.load(sf, allow_pickle=True)
        scenarios = data["scenarios"]
        print(f"\n[{sf.stem}] {len(scenarios)} scenarios", end="")

        # 所有场景共用同一个地图，只重建一次
        map_ = _reconstruct_map(scenarios[0])
        extractor = PatchFeatureExtractor3D(wind_scale=1.5, use_wind_gradient=True)

        n_sc_ok = 0
        for sc in scenarios:
            if sc.ndim == 0:
                sc = sc.item()  # 从 0-d array 解包

            # 检查是否已有 shard（按 train/val 分）
            is_val = bool(sc["is_val"]) if isinstance(sc["is_val"], (bool, np.bool_)) else False

            feats, labs = extract_samples_from_scenario(sc, extractor, map_, rng)
            if len(feats) == 0:
                continue

            n_sc_ok += 1
            n_total += 1
            buf_f.append(feats)
            buf_l.append(labs)

            if sum(f.shape[0] for f in buf_f) >= args.shard_size:
                _flush(is_val)

        print(f"  ok={n_sc_ok}")

    if buf_f:
        _flush(False)

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Done! {elapsed:.0f}s  Total scenarios: {n_total}")
    print(f"Train shards: {shard_idx_train}, Val shards: {shard_idx_val}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集生成脚本 - 用于 PatchCNN 训练

生成 5-6 通道特征补丁和对应的标签数据。
标签基于采样点的质量评分（距离障碍物、风场对齐、目标接近度等）。

通道配置：
  0: traversable         - {0,1} 自由空间掩码
  1: wind_alignment      - 风场对齐度
  2: clearance           - ESDF 距离
  3: corridor_progress   - 走廊-进度融合通道
  4: goal_proximity      - 目标接近度
  5: sampling_history    - 采样历史（可选）

使用方法：
    python generate_nn_dataset.py --num_maps 100 --samples_per_map 500 --output_dir ./dataset
"""

import sys
import os
from pathlib import Path
import argparse
import numpy as np
import pickle
from tqdm import tqdm
from typing import List, Tuple, Dict

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid
from python_motion_planning.path_planner.sample_search.nn_sampling_patch import (
    PatchFeatureExtractor
)


def create_random_map(width: int = 100, height: int = 100, obstacle_ratio: float = 0.2) -> Grid:
    """
    创建随机地图
    
    Args:
        width: 地图宽度
        height: 地图高度
        obstacle_ratio: 障碍物比例
    
    Returns:
        Grid 地图对象
    """
    # 创建空地图
    map_data = np.ones((width, height), dtype=int)
    
    # 添加随机障碍物
    num_obstacles = int(width * height * obstacle_ratio)
    for _ in range(num_obstacles):
        x = np.random.randint(0, width)
        y = np.random.randint(0, height)
        # 添加小块障碍物
        size = np.random.randint(1, 5)
        for dx in range(-size, size+1):
            for dy in range(-size, size+1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    map_data[nx, ny] = 0
    
    # 创建 Grid 对象
    map_ = Grid(width, height)
    for x in range(width):
        for y in range(height):
            if map_data[x, y] == 0:
                map_.set_obstacle((x, y))
    
    return map_


def add_wind_field(map_: Grid, wind_type: str = "uniform") -> None:
    """
    为地图添加风场
    
    Args:
        map_: Grid 地图对象
        wind_type: 风场类型 ("uniform", "vortex", "gradient")
    """
    width, height = int(map_.shape[0]), int(map_.shape[1])
    
    if wind_type == "uniform":
        # 均匀风场
        wind_dir = np.random.uniform(0, 2*np.pi)
        wind_mag = np.random.uniform(0.5, 2.0)
        wx = wind_mag * np.cos(wind_dir)
        wy = wind_mag * np.sin(wind_dir)
        
        wind_field = np.zeros((width, height, 2), dtype=float)
        wind_field[:, :, 0] = wx
        wind_field[:, :, 1] = wy
        
    elif wind_type == "vortex":
        # 涡旋风场
        cx, cy = width // 2, height // 2
        wind_field = np.zeros((width, height, 2), dtype=float)
        
        for x in range(width):
            for y in range(height):
                dx, dy = x - cx, y - cy
                r = np.sqrt(dx**2 + dy**2) + 1e-6
                # 切向速度
                wind_field[x, y, 0] = -dy / r
                wind_field[x, y, 1] = dx / r
                
    elif wind_type == "gradient":
        # 梯度风场
        wind_field = np.zeros((width, height, 2), dtype=float)
        for x in range(width):
            for y in range(height):
                wind_field[x, y, 0] = (x / width - 0.5) * 2.0
                wind_field[x, y, 1] = (y / height - 0.5) * 2.0
    
    else:
        raise ValueError(f"Unknown wind type: {wind_type}")
    
    # 设置风场
    map_.set_wind_field(wind_field)


def compute_sample_quality(
    map_: Grid,
    point: Tuple[float, float],
    start: Tuple[float, float],
    goal: Tuple[float, float]
) -> float:
    """
    计算采样点的质量评分（用作训练标签）
    
    评分标准：
    - 可遍历性：必须在自由空间
    - 间隙距离：距离障碍物越远越好
    - 走廊对齐：在起点-目标连线附近
    - 目标接近：靠近目标更好
    - 风场对齐：与起点到目标方向对齐
    
    Args:
        map_: Grid 地图对象
        point: 采样点 (x, y)
        start: 起点 (x, y)
        goal: 目标点 (x, y)
    
    Returns:
        质量评分 [0, 1]，1 表示最优
    """
    x, y = int(point[0]), int(point[1])
    
    # 检查可遍历性
    if not map_.is_expandable((x, y)):
        return 0.0
    
    score = 0.0
    
    # 1. 间隙距离 (权重 0.3)
    clearance = float(map_.esdf.get((x, y), 0.0))
    clearance_score = min(1.0, clearance / 10.0)
    score += 0.3 * clearance_score
    
    # 2. 走廊对齐 (权重 0.3)
    sg = np.array(goal) - np.array(start)
    sg_len = np.linalg.norm(sg)
    if sg_len > 1e-6:
        sg_unit = sg / sg_len
        sp = np.array(point) - np.array(start)
        proj = np.dot(sp, sg_unit)
        lateral = np.linalg.norm(sp - proj * sg_unit)
        corridor_score = np.exp(-0.5 * (lateral / 10.0)**2)
        score += 0.3 * corridor_score
    
    # 3. 目标接近度 (权重 0.2)
    dist_to_goal = np.linalg.norm(np.array(point) - np.array(goal))
    max_dist = np.sqrt(map_.shape[0]**2 + map_.shape[1]**2)
    proximity_score = 1.0 - (dist_to_goal / max_dist)
    score += 0.2 * proximity_score
    
    # 4. 风场对齐 (权重 0.2)
    if map_.has_dense_wind_2d():
        wind = map_.wind_at_point(point, map_frame=True)
        wind_norm = np.linalg.norm(wind)
        if wind_norm > 0.05 and sg_len > 1e-6:
            alignment = np.dot(wind, sg_unit) / wind_norm
            wind_score = (alignment + 1.0) / 2.0  # 归一化到 [0, 1]
            score += 0.2 * wind_score
    
    return np.clip(score, 0.0, 1.0)


def generate_samples_for_map(
    map_: Grid,
    start: Tuple[float, float],
    goal: Tuple[float, float],
    num_samples: int,
    extractor: PatchFeatureExtractor,
    use_sampling_history: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    为单个地图生成训练样本
    
    Args:
        map_: Grid 地图对象
        start: 起点
        goal: 目标点
        num_samples: 样本数量
        extractor: 特征提取器
        use_sampling_history: 是否使用采样历史
    
    Returns:
        patches: (N, C, 25, 25) 特征补丁
        labels: (N,) 质量评分
    """
    width, height = int(map_.shape[0]), int(map_.shape[1])
    
    # 预计算全分辨率特征
    extractor.build_full_features(map_, start, goal)
    
    patches = []
    labels = []
    
    # 生成随机采样点
    for _ in range(num_samples):
        # 随机采样点
        x = np.random.uniform(12, width - 12)
        y = np.random.uniform(12, height - 12)
        point = (x, y)
        
        # 提取补丁
        try:
            patch = extractor.extract_patch(x, y)
            
            # 计算质量评分
            quality = compute_sample_quality(map_, point, start, goal)
            
            patches.append(patch)
            labels.append(quality)
            
            # 更新采样历史（如果启用）
            if use_sampling_history:
                extractor.update_sampling_history(x, y)
                
        except Exception as e:
            # 跳过无效补丁
            continue
    
    if len(patches) == 0:
        return np.array([]), np.array([])
    
    patches = np.stack(patches, axis=0)  # (N, C, 25, 25)
    labels = np.array(labels, dtype=np.float32)  # (N,)
    
    return patches, labels


def generate_dataset(
    num_maps: int = 100,
    samples_per_map: int = 500,
    map_size: int = 100,
    use_sampling_history: bool = False,
    output_dir: str = "./dataset"
) -> None:
    """
    生成完整数据集
    
    Args:
        num_maps: 地图数量
        samples_per_map: 每个地图的样本数
        map_size: 地图大小
        use_sampling_history: 是否使用采样历史通道
        output_dir: 输出目录
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 创建特征提取器
    extractor = PatchFeatureExtractor(
        wind_scale=1.5,
        use_sampling_history=use_sampling_history,
        use_wind_gradient=False
    )
    
    all_patches = []
    all_labels = []
    
    print(f"生成数据集：{num_maps} 个地图，每个地图 {samples_per_map} 个样本")
    print(f"通道配置：{'6 通道（含采样历史）' if use_sampling_history else '5 通道（基础）'}")
    
    for map_idx in tqdm(range(num_maps), desc="生成地图"):
        # 创建随机地图
        map_ = create_random_map(map_size, map_size, obstacle_ratio=0.2)
        
        # 添加风场
        wind_type = np.random.choice(["uniform", "vortex", "gradient"])
        add_wind_field(map_, wind_type)
        
        # 随机起点和目标
        while True:
            start_x = np.random.randint(10, map_size - 10)
            start_y = np.random.randint(10, map_size - 10)
            if map_.is_expandable((start_x, start_y)):
                start = (float(start_x), float(start_y))
                break
        
        while True:
            goal_x = np.random.randint(10, map_size - 10)
            goal_y = np.random.randint(10, map_size - 10)
            dist = np.sqrt((goal_x - start_x)**2 + (goal_y - start_y)**2)
            if map_.is_expandable((goal_x, goal_y)) and dist > 30:
                goal = (float(goal_x), float(goal_y))
                break
        
        # 生成样本
        patches, labels = generate_samples_for_map(
            map_, start, goal, samples_per_map, extractor, use_sampling_history
        )
        
        if len(patches) > 0:
            all_patches.append(patches)
            all_labels.append(labels)
        
        # 清除缓存
        extractor.invalidate_cache()
    
    # 合并所有数据
    all_patches = np.concatenate(all_patches, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    print(f"\n数据集统计：")
    print(f"  总样本数：{len(all_patches)}")
    print(f"  补丁形状：{all_patches.shape}")
    print(f"  标签形状：{all_labels.shape}")
    print(f"  标签范围：[{all_labels.min():.3f}, {all_labels.max():.3f}]")
    print(f"  标签均值：{all_labels.mean():.3f}")
    
    # 保存数据集
    dataset = {
        'patches': all_patches,
        'labels': all_labels,
        'num_channels': all_patches.shape[1],
        'use_sampling_history': use_sampling_history,
        'num_maps': num_maps,
        'samples_per_map': samples_per_map
    }
    
    output_file = output_path / f"dataset_{all_patches.shape[1]}ch.pkl"
    with open(output_file, 'wb') as f:
        pickle.dump(dataset, f)
    
    print(f"\n数据集已保存到：{output_file}")
    
    # 保存为 numpy 格式（可选）
    np.savez_compressed(
        output_path / f"dataset_{all_patches.shape[1]}ch.npz",
        patches=all_patches,
        labels=all_labels
    )
    print(f"NumPy 格式已保存到：{output_path / f'dataset_{all_patches.shape[1]}ch.npz'}")


def main():
    parser = argparse.ArgumentParser(description="生成 PatchCNN 训练数据集")
    parser.add_argument("--num_maps", type=int, default=100, help="地图数量")
    parser.add_argument("--samples_per_map", type=int, default=500, help="每个地图的样本数")
    parser.add_argument("--map_size", type=int, default=100, help="地图大小")
    parser.add_argument("--use_sampling_history", action="store_true", help="使用采样历史通道（6通道）")
    parser.add_argument("--output_dir", type=str, default="./dataset", help="输出目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    
    # 生成数据集
    generate_dataset(
        num_maps=args.num_maps,
        samples_per_map=args.samples_per_map,
        map_size=args.map_size,
        use_sampling_history=args.use_sampling_history,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()

# 3D CNN 引导改进 RRT* 路径规划算法

## 核心设计思路

2D CNN 通过 25×25 patch 评估采样点质量。3D 场景下，**不使用 3D 卷积**（太重），而是：

**在候选点所在 z 层提取 2D patch，用 z 相关通道编码高度信息**。这样：
- 网络结构与 2D CNN 几乎一致（轻量、可复用训练流程）
- 通过通道设计隐式感知 3D 环境

## 新建文件

### 1. `nn_sampling_patch_3d.py` — 3D CNN 采样模块

**通道设计**（8 通道，在候选点 z 层提取 25×25 patch）：

| # | 通道名 | 含义 | 来源 |
|---|--------|------|------|
| 0 | traversable | 该 z 层可通行性 {0,1} | `map_.is_expandable((x,y,z))` |
| 1 | wind_alignment | 风向与 start→goal 方向对齐度 | 3D 风场投影到 xy 平面 |
| 2 | clearance | 归一化 ESDF 距离（3D） | `map_.esdf` |
| 3 | corridor_progress | 走廊×进度（xy 平面） | 与 2D 相同 |
| 4 | goal_proximity | 归一化目标距离 | 3D 欧氏距离 |
| 5 | wind_speed | 归一化风速 | 3D 风场模长 |
| 6 | z_relative | 相对高度编码 (z - min_z) / (max_z - min_z) | 纯几何 |
| 7 | wind_gradient | 风速梯度（Sobel） | 3D 风场梯度 |

**网络架构**（`PatchCNN3D`）：
- 输入: `(B, 8, 25, 25)`
- Conv2d(8→16, 3×3) → ReLU → MaxPool(2) → (B,16,12,12)
- Conv2d(16→24, 3×3) → ReLU → Conv2d(24→24, 3×3) → ReLU
- AdaptiveAvgPool2d(1) → Linear(24→1) → Sigmoid
- ~13K 参数

**类结构**：
- `PatchFeatureExtractor3D` — 预计算 (C, W, H, Z) 特征体，O(1) 切片
- `PatchCNNSampler3D` — 3D 版采样器，生成 (x,y,z) 候选点

### 2. `rrt_star_uav3d_wind_cnn.py` — 3D CNN 引导 RRT* 规划器

**继承链**：
```
RRTStarUAV3DWind
  └── RRTStarUAV3DWindCNN  (新增)
```

**核心改动**：
- 覆盖 `_generate_random_node()`：按 `nn_sample_rate` 概率使用 CNN 采样，其余继承父类三模式采样
- 覆盖 `_average_wind_for_segment()`：继承 Enhanced 版的自适应梯度查询
- 覆盖 `_finalize_path()`：继承 Enhanced 版的横向微调 + 父类 shortcut/flatten
- 新增构造参数：`use_nn_patch_sample`, `nn_patch_model_path`, `nn_sample_rate`, `nn_patch_num_candidates`

## 关键实现细节

### 3D 特征切片（性能核心）
```python
def extract_patch_3d(self, cx, cy, cz):
    """从预计算的 (C, W, H) 特征图在 z 层提取 25×25 patch"""
    z_idx = int(round(cz))
    z_idx = max(0, min(z_idx, self._full_features.shape[2] - 1))
    return self._full_features[:, :, :, z_idx]  # (C, W, H) → 取 (cx,cy) 的 25×25
```

### 采样概率分配
```
goal_sample_rate (默认 0.05)
→ 低空采样 (20%)
→ 走廊采样 (5%)
→ CNN 采样 (nn_sample_rate，默认 0.70)
→ 均匀采样 (剩余)
```

### 训练流程（复用现有 pipeline）
```bash
# 数据生成脚本需适配 3D
python scripts/generate_sampling_patch_dataset_3d.py -n 200 -o datasets/sampling_patch_3d_v1
python scripts/train_patch_cnn.py -d datasets/sampling_patch_3d_v1 -e 40 -o models/patch_cnn_3d_v1.pt
```

## 需修改的文件

| 文件 | 改动 |
|------|------|
| `nn_sampling_patch_3d.py` | **新建** — 3D CNN 网络 + 特征提取 + 采样器 |
| `rrt_star_uav3d_wind_cnn.py` | **新建** — 3D CNN 引导 RRT* 规划器 |
| `__init__.py` | 添加导出 |

## 验证方式

1. 单元验证：`PatchCNN3D` 前向传播输出 shape `(B, 1)`
2. 集成验证：`demo-3D-wind.py` 中注册新规划器并运行
3. 对比验证：与 `RRTStarUAV3DWindEnhanced` 对比路径质量和规划时间

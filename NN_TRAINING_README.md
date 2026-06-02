# PatchCNN 数据集生成与训练指南

本文档说明如何为 5-6 通道 PatchCNN 模型生成训练数据集并进行训练。

---

## 目录

1. [通道架构](#通道架构)
2. [数据集生成](#数据集生成)
3. [模型训练](#模型训练)
4. [模型使用](#模型使用)
5. [高级配置](#高级配置)

---

## 通道架构

### 5 通道配置（基础）

```
通道 0: traversable         - {0,1} 自由空间掩码
通道 1: wind_alignment      - 风场对齐度，范围 [-scale, +scale]
通道 2: clearance           - ESDF 距离，归一化到 [0, 1]
通道 3: corridor_progress   - 走廊-进度融合通道 [0, 1]
通道 4: goal_proximity      - 目标接近度 [0, 1]
```

**参数数量**：~9,449 参数

### 6 通道配置（含采样历史）

```
通道 0-4: 同 5 通道配置
通道 5: sampling_history    - 采样历史密度 [0, 1]
```

**参数数量**：~10,593 参数

---

## 数据集生成

### 基本用法

#### 生成 5 通道数据集（基础配置）

```bash
python generate_nn_dataset.py \
    --num_maps 100 \
    --samples_per_map 500 \
    --map_size 100 \
    --output_dir ./dataset
```

#### 生成 6 通道数据集（含采样历史）

```bash
python generate_nn_dataset.py \
    --num_maps 100 \
    --samples_per_map 500 \
    --map_size 100 \
    --use_sampling_history \
    --output_dir ./dataset
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--num_maps` | int | 100 | 生成的地图数量 |
| `--samples_per_map` | int | 500 | 每个地图的样本数 |
| `--map_size` | int | 100 | 地图大小（宽×高） |
| `--use_sampling_history` | flag | False | 是否使用采样历史通道（6通道） |
| `--output_dir` | str | ./dataset | 输出目录 |
| `--seed` | int | 42 | 随机种子 |

### 数据集特性

**地图生成**：
- 随机障碍物分布（20% 障碍物比例）
- 三种风场类型：均匀风场、涡旋风场、梯度风场
- 随机起点和目标位置

**样本标签**：
基于多个质量指标的加权评分 [0, 1]：
- **间隙距离**（权重 0.3）：距离障碍物越远越好
- **走廊对齐**（权重 0.3）：在起点-目标连线附近
- **目标接近**（权重 0.2）：靠近目标更好
- **风场对齐**（权重 0.2）：与起点到目标方向对齐

### 输出文件

```
dataset/
├── dataset_5ch.pkl          # 5 通道数据集（pickle 格式）
├── dataset_5ch.npz          # 5 通道数据集（numpy 格式）
├── dataset_6ch.pkl          # 6 通道数据集（pickle 格式）
└── dataset_6ch.npz          # 6 通道数据集（numpy 格式）
```

### 数据集规模建议

| 用途 | 地图数 | 样本/地图 | 总样本数 | 生成时间（估计） |
|------|--------|-----------|----------|------------------|
| 快速测试 | 10 | 100 | ~1,000 | ~1 分钟 |
| 小规模训练 | 50 | 500 | ~25,000 | ~5 分钟 |
| 标准训练 | 100 | 500 | ~50,000 | ~10 分钟 |
| 大规模训练 | 500 | 1000 | ~500,000 | ~1 小时 |

---

## 模型训练

### 基本用法

#### 训练 5 通道模型

```bash
python train_patchcnn.py \
    --dataset ./dataset/dataset_5ch.pkl \
    --epochs 50 \
    --batch_size 64 \
    --learning_rate 0.001 \
    --device cuda
```

#### 训练 6 通道模型

```bash
python train_patchcnn.py \
    --dataset ./dataset/dataset_6ch.pkl \
    --epochs 50 \
    --batch_size 64 \
    --learning_rate 0.001 \
    --device cuda
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--dataset` | str | 必需 | 数据集路径 |
| `--epochs` | int | 50 | 训练轮数 |
| `--batch_size` | int | 64 | 批大小 |
| `--learning_rate` | float | 0.001 | 初始学习率 |
| `--val_split` | float | 0.2 | 验证集比例 |
| `--device` | str | cuda | 设备（cuda/cpu） |
| `--output_dir` | str | ./models | 输出目录 |
| `--no_save_best` | flag | False | 不保存最佳模型 |
| `--seed` | int | 42 | 随机种子 |

### 训练特性

**优化器**：Adam
**损失函数**：MSE（均方误差）
**学习率调度**：ReduceLROnPlateau（验证损失不下降时减半）
**早停策略**：保存验证损失最低的模型

### 输出文件

```
models/
├── patchcnn_5ch_best.pt           # 5 通道最佳模型
├── patchcnn_5ch_final.pt          # 5 通道最终模型
├── training_history_5ch.png       # 5 通道训练曲线
├── training_history_5ch.pkl       # 5 通道训练历史
├── patchcnn_6ch_best.pt           # 6 通道最佳模型
├── patchcnn_6ch_final.pt          # 6 通道最终模型
├── training_history_6ch.png       # 6 通道训练曲线
└── training_history_6ch.pkl       # 6 通道训练历史
```

### 训练时间估计

| 数据集规模 | GPU (RTX 3090) | CPU (8核) |
|-----------|----------------|-----------|
| 1,000 样本 | ~1 分钟 | ~5 分钟 |
| 25,000 样本 | ~5 分钟 | ~30 分钟 |
| 50,000 样本 | ~10 分钟 | ~1 小时 |
| 500,000 样本 | ~1.5 小时 | ~10 小时 |

---

## 模型使用

### 在 RRT* 中使用训练好的模型

```python
from python_motion_planning.path_planner.sample_search.nn_sampling_patch import (
    PatchCNNSampler
)

# 创建采样器（5 通道模型）
sampler = PatchCNNSampler(
    model_path="./models/patchcnn_5ch_best.pt",
    device="cpu",
    wind_scale=1.5,
    use_sampling_history=False,
    use_wind_gradient=False
)

# 或者使用 6 通道模型（含采样历史）
sampler = PatchCNNSampler(
    model_path="./models/patchcnn_6ch_best.pt",
    device="cpu",
    wind_scale=1.5,
    use_sampling_history=True,
    use_wind_gradient=False
)

# 预计算特征
sampler.ensure_features(map_, start, goal)

# 在 RRT* 循环中采样
for iteration in range(max_iterations):
    sample = sampler.sample_point(map_, start, goal, num_candidates=20)
    # 使用 sample 进行路径规划...
```

### 模型推理性能

| 操作 | 时间（CPU） | 时间（GPU） |
|------|-------------|-------------|
| 特征预计算（100×100 地图） | ~60 ms | ~10 ms |
| 单个补丁推理 | <0.1 ms | <0.01 ms |
| 批量推理（20 个候选） | ~2 ms | ~0.2 ms |

---

## 高级配置

### 1. 自定义地图生成

修改 `generate_nn_dataset.py` 中的 `create_random_map()` 函数：

```python
def create_random_map(width: int = 100, height: int = 100, obstacle_ratio: float = 0.2):
    # 自定义地图生成逻辑
    # 例如：添加特定形状的障碍物、走廊、房间等
    pass
```

### 2. 自定义质量评分

修改 `generate_nn_dataset.py` 中的 `compute_sample_quality()` 函数：

```python
def compute_sample_quality(map_, point, start, goal):
    # 自定义质量评分逻辑
    # 例如：添加新的评分标准、调整权重等
    pass
```

### 3. 数据增强

在训练脚本中添加数据增强：

```python
class PatchDataset(Dataset):
    def __getitem__(self, idx):
        patch = self.patches[idx]
        label = self.labels[idx]
        
        # 随机旋转
        if np.random.rand() > 0.5:
            k = np.random.randint(1, 4)
            patch = torch.rot90(patch, k, dims=[1, 2])
        
        # 随机翻转
        if np.random.rand() > 0.5:
            patch = torch.flip(patch, dims=[1])
        
        return patch, label
```

### 4. 超参数调优

建议的超参数搜索范围：

| 参数 | 范围 | 推荐值 |
|------|------|--------|
| 学习率 | [0.0001, 0.01] | 0.001 |
| 批大小 | [32, 128] | 64 |
| 训练轮数 | [30, 100] | 50 |
| 优化器 | Adam, AdamW, SGD | Adam |

### 5. 模型架构调整

修改 `nn_sampling_patch.py` 中的 `PatchCNN` 类：

```python
class PatchCNN(nn.Module):
    def __init__(self, in_channels: int = 5):
        super().__init__()
        
        # 调整卷积层数量、通道数、核大小等
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),  # 增加通道数
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # 添加更多层...
        )
```

---

## 完整工作流程示例

### 步骤 1：生成数据集

```bash
# 生成 5 通道数据集
python generate_nn_dataset.py \
    --num_maps 100 \
    --samples_per_map 500 \
    --output_dir ./dataset

# 生成 6 通道数据集
python generate_nn_dataset.py \
    --num_maps 100 \
    --samples_per_map 500 \
    --use_sampling_history \
    --output_dir ./dataset
```

### 步骤 2：训练模型

```bash
# 训练 5 通道模型
python train_patchcnn.py \
    --dataset ./dataset/dataset_5ch.pkl \
    --epochs 50 \
    --batch_size 64 \
    --device cuda \
    --output_dir ./models

# 训练 6 通道模型
python train_patchcnn.py \
    --dataset ./dataset/dataset_6ch.pkl \
    --epochs 50 \
    --batch_size 64 \
    --device cuda \
    --output_dir ./models
```

### 步骤 3：在 RRT* 中使用

```python
# 在 demo-2D-wind.py 或其他规划脚本中
from python_motion_planning.path_planner.sample_search.nn_sampling_patch import (
    PatchCNNSampler
)

# 使用训练好的模型
sampler = PatchCNNSampler(
    model_path="./models/patchcnn_6ch_best.pt",
    device="cpu",
    use_sampling_history=True
)

# 集成到 RRT* 规划器
# ...
```

---

## 故障排除

### 问题 1：CUDA 内存不足

**解决方案**：
- 减小批大小：`--batch_size 32`
- 使用 CPU：`--device cpu`
- 减少数据集规模

### 问题 2：训练损失不下降

**解决方案**：
- 检查数据集质量（标签分布是否合理）
- 降低学习率：`--learning_rate 0.0001`
- 增加训练轮数：`--epochs 100`
- 检查数据归一化

### 问题 3：验证损失震荡

**解决方案**：
- 增加批大小：`--batch_size 128`
- 使用学习率衰减
- 增加验证集大小：`--val_split 0.3`

### 问题 4：模型过拟合

**解决方案**：
- 增加数据集规模
- 添加数据增强
- 使用 Dropout 或权重衰减
- 早停（自动启用）

---

## 性能基准

### 数据集生成性能

| 配置 | 时间 | 内存 |
|------|------|------|
| 100 地图 × 500 样本 | ~10 分钟 | ~2 GB |
| 500 地图 × 1000 样本 | ~1 小时 | ~10 GB |

### 训练性能（RTX 3090）

| 数据集规模 | 训练时间 | GPU 内存 |
|-----------|---------|----------|
| 50,000 样本 | ~10 分钟 | ~2 GB |
| 500,000 样本 | ~1.5 小时 | ~4 GB |

### 推理性能

| 操作 | CPU | GPU |
|------|-----|-----|
| 特征预计算 | 60 ms | 10 ms |
| 单次采样（20 候选） | 2 ms | 0.2 ms |
| RRT* 1000 次迭代 | ~2 秒 | ~0.2 秒 |

---

## 参考资料

- **主实现文件**：`python_motion_planning-2.0/src/python_motion_planning/path_planner/sample_search/nn_sampling_patch.py`
- **RRT* 集成示例**：`demo-2D-wind.py`
- **通道架构说明**：见 `nn_sampling_patch.py` 文件头部注释

---

## 许可证

本项目遵循与 `python_motion_planning-2.0` 相同的许可证。

---

**最后更新**：2025-01-26

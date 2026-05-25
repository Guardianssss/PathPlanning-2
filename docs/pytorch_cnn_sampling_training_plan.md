# 基于 PyTorch CNN 的 2D 采样引导训练方案

## 1. 目标

本方案用于训练一个基于 PyTorch 的 CNN 采样引导模型，让 `RRT*` 在二维风场扰动地图中优先扩展更有价值的区域。模型不直接输出整条路径，而是输出一张采样概率热力图，供风场扰动版 `RRT*` 在采样阶段调用。

当前项目已经切换为两阶段流程：

1. 先离线生成教师数据集；
2. 再用分片 NPZ 数据集训练 CNN。

这样可以避免每次训练都重复运行教师规划器，便于后续批量扩充数据、反复训练和对比实验。

## 2. 输入与输出

模型输入为 `11 x H x W` 的多通道栅格特征，当前包含以下通道：

1. `free_space`：自由空间
2. `obstacle`：障碍物
3. `start_gaussian`：起点高斯分布
4. `goal_gaussian`：终点高斯分布
5. `goal_distance_inv`：到目标距离的倒数
6. `corridor`：起终点连线走廊先验
7. `wind_x`：风场 `x` 分量
8. `wind_y`：风场 `y` 分量
9. `wind_alignment`：风向与目标方向一致性
10. `wind_speed`：风速强度
11. `clearance`：障碍物净空距离

模型输出为 `1 x H x W` 的采样热力图 logits，经掩码约束和 Softmax 归一化后，得到自由空间内的采样概率分布。

## 3. 网络结构

当前采用小型 U-Net 风格 CNN，编码器提取障碍、风场与目标方向之间的空间关系，解码器恢复到原图分辨率并输出采样热力图。默认 `base_channels=24`，兼顾表达能力和训练成本，适合作为第一版采样引导模型。

## 4. 离线数据集构建

### 4.1 数据来源

训练数据采用混合生成方式，来源包括：

- 本地已有地图 `map2D1 ~ map2D5`
- 地图自由空间内随机采样的起点与终点
- 在统一模板基础上随机扰动得到的二维风场

### 4.2 教师规划器

教师样本由当前项目中的 `WindAwareRRTStar2D` 自动生成，固定使用以下策略：

- `use_wind_aware_sample=True`
- `use_nn_guided_sample=False`
- `use_adaptive_wind_sampling=True`
- `post_optimize=False`

也就是说，教师数据来自现有启发式风场感知规划器，而不是来自神经网络本身。

### 4.3 标签构造

教师规划器输出成功路径后，将路径投影到栅格上，并通过高斯扩散生成软标签热力图。这样可以避免标签过于尖锐，有利于网络学习“优先采样区域”而不是死记一条单像素路径。

### 4.4 数据集格式

离线数据集采用分片 NPZ 格式，默认目录结构如下：

```text
datasets/rrt2d_sampling_v1/
  train/shard-0000.npz
  train/shard-0001.npz
  val/shard-0000.npz
  metadata.json
  generation_summary.json
  README.md
```

每个分片包含以下字段：

- `features`
- `targets`
- `masks`
- `starts`
- `goals`
- `map_names`
- `teacher_costs`
- `teacher_lengths`
- `teacher_steps`
- `sample_ids`
- `wind_params`

其中 `features` 为 `float32`，`targets` 为 `float32`，`masks` 为 `uint8`。

## 5. 自动化造数脚本

数据集生成脚本为：

[`scripts/generate_sampling_dataset_2d.py`](/d:/UAV/PathPlanning-2/scripts/generate_sampling_dataset_2d.py)

示例命令：

```bash
python scripts/generate_sampling_dataset_2d.py ^
  --maps map2D1 map2D2 map2D3 map2D4 map2D5 ^
  --samples-per-map 256 ^
  --output-root datasets/rrt2d_sampling_v1 ^
  --shard-size 256 ^
  --seed 0
```

脚本会自动完成：

- 地图加载
- 起终点随机采样
- 风场扰动随机化
- 教师路径生成
- 特征与标签编码
- train/val 分片写入
- `metadata.json` 与 `generation_summary.json` 输出

## 6. 训练脚本

训练脚本为：

[`scripts/train_sampling_network_2d.py`](/d:/UAV/PathPlanning-2/scripts/train_sampling_network_2d.py)

该脚本已改为只读取离线数据集，不再在线生成教师样本。

示例命令：

```bash
python scripts/train_sampling_network_2d.py ^
  --dataset-root datasets/rrt2d_sampling_v1 ^
  --epochs 40 ^
  --batch-size 8 ^
  --device cuda ^
  --output models/rrt2d_sampling_cnn.pt
```

若暂时仅使用 CPU，可改为：

```bash
python scripts/train_sampling_network_2d.py --device cpu
```

## 7. 损失函数与优化

训练时采用两部分损失组合：

- 掩码约束下的 KL 散度损失
- 掩码约束下的 MSE 辅助损失

总损失形式为：

```text
loss = KL + 0.25 * MSE
```

优化器采用 `AdamW`，默认学习率为 `1e-3`，权重衰减为 `1e-4`。

## 8. 推理接入

训练完成后，模型保存为 `.pt` 或 `.pth` 文件。推理阶段由 `NeuralSamplingHeatmap2D` 读取模型，并在 `WindAwareRRTStar2D` 中作为采样分支使用。当前调用方式仍保留：

- 目标点采样
- 神经网络引导采样
- 均匀随机采样

因此即使网络输出存在偏差，也不会完全破坏 `RRT*` 的探索能力。

## 9. 建议实验指标

建议重点对比以下指标：

- 首次找到可行路径的平均采样步数
- 总规划时间
- 总采样节点数
- 最终路径总代价
- 风场相关代价分量
- 不同随机种子下的均值与方差

推荐的对比组包括：

1. 原始 `RRT*`
2. 启发式风场偏置 `RRT*`
3. CNN 引导采样 `RRT*`
4. CNN 引导采样 + 自适应风查询 `RRT*`

## 10. 当前注意事项

当前环境下若未安装 PyTorch，训练脚本将无法运行，但数据集生成脚本不依赖 PyTorch，可先独立完成离线造数。建议先批量生成数据集，再安装 PyTorch 并启动训练，这样后续调参会更顺畅。

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概览

基于 `python_motion_planning-2.0` 的 UAV 路径规划实验仓库。研究重点为**复杂风场环境下的 2D/3D RRT\* 变体算法**，包括风场感知采样、CNN 引导采样、多目标点路径规划等创新。顶层是入口脚本 + 地图定义，底层库源码在 `python_motion_planning-2.0/src/` 中。

## 运行方式

所有脚本通过 `sys.path.insert` 直接加载本地源码，**不需要** `pip install`：

```bash
# 2D 基础规划
python demo-2D.py --planner astar --map map2D1

# 2D 风场感知规划
python demo-2D-wind.py --map map2D2
python demo-2D-wind-multi.py --map map2D2 --goals 80 80 20 80

# 3D 基础规划
python demo-3D.py --planner rrt_star_uav3d --map map3D1 --start 5 5 5 --goal 95 95 5

# 3D 风场规划
python demo-3D-wind.py --planner rrt_star_uav3d_wind --map map3DWind1
python demo-3D-wind-enhanced.py --map map3DWind1

# LBM 流体风场生成与可视化
python demo_lbm_wind.py
python demo_wind_multi_source.py
```

## 目录结构

```
├── maps/                          # 地图文件
│   ├── 2D/                        # 二维地图 (100×100)
│   │   ├── map2D-1.py ~ map2D-6.py
│   │   ├── map2D-2-wind.py        # map2D-2 + 解析风场
│   │   └── map2D-2-wind-corridor.py
│   └── 3D/                        # 三维地图
│       ├── map3D-1.py, map3D-wind-1.py, map3D-complex-1.py, map3D-cbd-1.py
├── demo-*.py                      # 实验入口脚本 (8个)
├── demo_lbm_wind.py               # LBM 风场生成测试
├── demo_wind_multi_source.py      # LBM 风场可视化
├── demo_map2D2_wind.py            # map2D-2 上的 LBM 风场
├── scripts/                       # CNN 训练脚本
├── datasets/                      # PatchCNN 训练数据集
├── models/                        # 训练好的 CNN 模型
├── paper/                         # 论文 LaTeX 源文件
├── _archive_demos/                # 归档的过时脚本 (12个)
└── python_motion_planning-2.0/    # 底层规划库源码
```

## 核心架构

### 导入机制

所有顶层脚本在文件头注入 `python_motion_planning-2.0/src` 到 `sys.path`，然后从 `python_motion_planning` 导入。修改 `src/` 下的源码后直接生效，无需重装。

### 规划器层次

```
BasePathPlanner
├── graph_search/     — A*, Dijkstra, GBFS, JPS, Theta*, LazyTheta*
├── sample_search/    — RRT, RRTConnect, RRT*, 及其 16 个扩展文件
└── hybrid_search/    — VoronoiPlanner
```

### 继承体系 (sample_search/)

```
BasePathPlanner
  └─ RRT
      ├─ RRTConnect
      │   ├─ RRTConnectTANGENT        (2D 切线后处理)
      │   └─ RRTConnectTANGENT3D      (3D 切线后处理)
      └─ RRTStar
          ├─ RRTStarTangent           (2D 切线后处理)
          ├─ RRTStarTangent3D         (3D 切线后处理)
          ├─ UAVRRTStar3D             (3D UAV 爬升/高度代价)
          │   └─ RRTStarUAV3DWind     (3D 风场扰动代价)
          │       └─ RRTStarUAV3DWindEnhanced (3D 风场三创新)
          └─ WindAwareRRTStar2D       (2D 风场感知 + NN 采样)

独立包装器 (非 BasePathPlanner 子类):
  ComplexUAVRRTStar3D       — 包装 RRTStar, 多目标点路径复用
  WindAwareRRTStar2DMulti   — 包装 WindAwareRRTStar2D, 贪心 TSP 序
  RRTStarUAV3DWindMulti     — 包装 RRTStarUAV3DWindEnhanced, 贪心 TSP 序
```

### 完整规划器表

| 文件 | 类名 | 维度 | 风场 | NN | 多目标 |
|---|---|---|---|---|---|
| `rrt.py` | `RRT` | N-D | - | - | - |
| `rrt_connect.py` | `RRTConnect` | N-D | - | - | - |
| `rrt_star.py` | `RRTStar` | N-D | - | - | - |
| `rrt_star_tangent.py` | `RRTStarTangent` | 2D | - | - | - |
| `rrt_connect_tangent.py` | `RRTConnectTANGENT` | 2D | - | - | - |
| `rrt_star_tangent3D.py` | `RRTStarTangent3D` | 3D | - | - | - |
| `rrt_connect_tangent3D.py` | `RRTConnectTANGENT3D` | 3D | - | - | - |
| `rrt_star_uav3d.py` | `UAVRRTStar3D` | 3D | - | - | - |
| `rrt_star_uav3d_wind.py` | `RRTStarUAV3DWind` | 3D | 逆风/侧风/垂风 | - | - |
| `rrt_star_uav3d_wind_enhanced.py` | `RRTStarUAV3DWindEnhanced` | 3D | +采样偏置+自适应+横向调整 | - | - |
| `rrt_star_uav3d_complex.py` | `ComplexUAVRRTStar3D` | 3D | +风险区+安全惩罚 | - | 多目标复用 |
| `rrt_star_uav3d_wind_multi.py` | `RRTStarUAV3DWindMulti` | 3D | (委托Enhanced) | - | 贪心 TSP |
| `rrt_star_2d_wind.py` | `WindAwareRRTStar2D` | 2D | 逆风/侧风/顺风+三创新 | PatchCNN | - |
| `rrt_star_2d_wind_multi.py` | `WindAwareRRTStar2DMulti` | 2D | (委托2D) | (委托2D) | 贪心 TSP |
| `nn_sampling_patch.py` | `PatchCNN` / `PatchCNNSampler` | 2D | - | 25×25 PatchCNN (5-6ch) | - |

**`__init__.py` 导出状态**: 仅导出 10 个模块 (`rrt`, `rrt_star`, `rrt_star_uav3d`, `rrt_star_tangent`, `rrt_star_tangent3D`, `rrt_connect`, `rrt_connect_tangent`, `rrt_connect_tangent3D`, `rrt_star_2d_wind`, `rrt_star_2d_wind_multi`)。其余 5 个 (`rrt_star_uav3d_wind`, `rrt_star_uav3d_wind_enhanced`, `rrt_star_uav3d_complex`, `rrt_star_uav3d_wind_multi`, `nn_sampling_patch`) 未导出，demo 中使用全路径导入。

### WindAwareRRTStar2D 创新开关

`WindAwareRRTStar2D` 支持多种采样和优化创新，通过构造参数控制：

| 参数 | 功能 |
|---|---|
| `use_wind_aware_sample` | 风场感知偏置采样 (favorability grid) |
| `use_adaptive_wind_sampling` | 自适应风场采样 (梯度细分) |
| `use_nn_patch_sample` | PatchCNN 25×25 patch 引导采样 |
| `nn_patch_sample_rate` | PatchCNN 采样占比 (0~1) |
| `nn_patch_model_path` | PatchCNN 模型路径 (.pt) |
| `nn_patch_num_candidates` | 候选点数量 (默认 20) |
| `post_optimize` | 风场感知后处理优化 (横向调整) |
| `optimize_after_first_success_factor` | 首次成功后继续优化倍数 |
| `min_optimize_steps` | 最小优化步数 |

### RRTStarUAV3DWindEnhanced 创新开关

3D 风场增强版，继承 `RRTStarUAV3DWind`，三重创新：

| 参数 | 功能 |
|---|---|
| `use_wind_aware_sample` | 3D 风场有利性网格采样偏置 |
| `wind_aware_sample_rate` | 偏置采样比例 (默认 0.35) |
| `favorability_stride` | 有利性网格步长 (默认 (8,8,6)) |
| `use_adaptive_wind_sampling` | 自适应风场采样 (二叉细分) |
| `wind_base_step` | 基础采样步长 (默认 2.0) |
| `wind_gradient_threshold` | 梯度阈值 (默认 0.40) |
| `wind_max_refine_depth` | 最大细分深度 (默认 4) |
| `wind_post_optimize` | 风场感知横向调整后处理 |
| `lateral_adjust_radius` | 横向调整半径 (默认 3.0) |
| `lateral_adjust_samples` | Fibonacci 球面采样数 (默认 12) |

### PatchCNN 通道架构 (5-6 通道)

轻量级 25×25 局部 patch CNN，~12K 参数，<0.1ms/patch (CPU)：

| 通道 | 含义 | 类型 |
|---|---|---|
| 0 | `traversable` — 可通行掩码 | 静态 |
| 1 | `wind_alignment` — dot(风, S→G方向) | 静态 |
| 2 | `clearance` — ESDF 归一化距离 | 静态 |
| 3 | `corridor_progress` — 高斯走廊 × 归一化进度 (融合通道) | 动态 |
| 4 | `goal_proximity` — 归一化目标距离 | 静态 |
| 5 | `sampling_history` — 时空衰减采样密度 (可选) | 动态 |

### 风场系统

**2D 密集风场** (通过 `Grid` 类)：
- `Grid.set_dense_wind_2d(wx, wy)` — 设置 2D 密集风场 (W×H 数组)
- `Grid.has_dense_wind_2d()` — 检查是否已设置 2D 风场
- `Grid.wind_at_point(point, map_frame)` — 查询指定点风矢量 (2D O(1), 3D 分层)
- `Grid.average_wind_along_segment(p1, p2, sample_step)` — 沿线段平均风场
- `Grid.sample_wind_field(stride, z_levels, bounds)` — 采样风场用于可视化

**3D 分层风场** (通过 `Grid` 类)：
- `Grid.set_wind_field(wind_base, wind_layers, wind_bias, reference_altitude, metadata)` — 设置 3D 分层风场
- `Grid.has_wind_field()` — 检查是否有任何风场 (2D 或 3D)
- `Grid.clear_wind_field()` — 清除所有风场

**风场生成工具** (`common/wind/corridor_wind.py`)：
- `generate_corridor_wind(map_, base_wind, open_threshold, venturi_factor, smooth_sigma)` — ESDF 走廊风场
- `generate_multi_source_wind(map_, sources, blend_width, corridor_strength)` — 多源分区风场
- `generate_lbm_wind(map_, wind_speed, direction, direction_deg, n_steps)` — LBM D2Q9 流体风场（推荐）
- `generate_lbm_wind_for_map(map_, wind_speed, direction, direction_deg)` — 一行生成+存入 Grid
- `generate_wind_batch(maps, wind_speed_range, direction_range, n_steps, seed)` — 批量生成（训练数据集）
- `compute_wind_gradient(wind_x, wind_y)` — 计算风场梯度幅值（归一化 [0,1]）

### 地图脚本

地图文件位于 `maps/` 目录，统一暴露 `build_map(seed=...)` 入口。demo 脚本通过 `PROJECT_ROOT / "maps" / "2D" / "map2D-2.py"` 加载。

**2D 地图** (`maps/2D/`，均 100×100)：

| 文件 | 地图名 | 特点 |
|---|---|---|
| `map2D-1.py` | map2D1 | 水平条状障碍 + 间隙 |
| `map2D-2.py` | map2D2 | 密集随机矩形障碍 (~78个)，主实验地图 |
| `map2D-2-wind.py` | map2D2Wind | map2D-2 + 解析风场 (旋涡/射流/剪切) |
| `map2D-2-wind-corridor.py` | map2D2WindCorridor | map2D-2 + `generate_corridor_wind()` 走廊风场 |
| `map2D-3.py` | map2D3 | 随机矩形障碍变体 |
| `map2D-4.py` | map2D4 | 中心块+对角簇障碍 (~62个)，强制绕行 |
| `map2D-5.py` | map2D5 | 随机矩形障碍变体 |
| `map2D-6.py` | map2D6 | 随机矩形障碍变体 |

**3D 地图** (`maps/3D/`)：

| 文件 | 地图名 | 大小 | 特点 |
|---|---|---|---|
| `map3D-1.py` | map3D1 | 100×100×100 | 双核城市，十字走廊，地标塔，起降区 |
| `map3D-wind-1.py` | map3DWind1 | 110×110×90 | 城市 + 3 层风场 (中心逆风/侧面上升/北部助攻) |
| `map3D-complex-1.py` | map3DComplex1 | 120×120×100 | 复杂城市 + 4 层风场 + 风险区 + uav_context |
| `map3D-cbd-1.py` | map3DCBD1 | 100×100×100 | CBD 风格径向城市 + 3 层风场 |

### 公共模块 (`common/`)

- `env/map/grid.py` — `Grid` 类，栅格地图核心，支持障碍物膨胀、ESDF、2D/3D 风场
- `env/map/base_map.py` — `BaseMap` 抽象基类
- `env/node.py` — `Node` 类，规划节点
- `utils/geometry.py` — `Geometry` 静态工具 (碰撞检测、路径可见性)
- `utils/child_tree.py` — `ChildTree` 父子树结构 (RRT* cost propagation)
- `utils/frame_transformer.py` — `FrameTransformer` 坐标变换
- `wind/corridor_wind.py` — 风场生成（ESDF走廊 + 多源分区 + LBM流体）
- `visualizer/visualizer_2d.py` — `Visualizer2D` (matplotlib, 含风场 quiver)
- `visualizer/visualizer_3d.py` — `Visualizer3D` (pyvista, 含风场箭头/层框)

## CNN 训练流程

### PatchCNN (25×25 patch, 5-6 通道)

```bash
# 方式一: scripts/ 目录下的正式脚本 (推荐)
python scripts/generate_sampling_patch_dataset.py -n 200 -o datasets/sampling_patch_v6
python scripts/train_patch_cnn.py -d datasets/sampling_patch_v6 -e 40 -o models/patch_cnn_v6.pt

# 方式二: 顶层快速脚本
python generate_nn_dataset.py --num_maps 50 --num_samples 500
python train_patchcnn.py --dataset dataset/ --epochs 30 --batch_size 64
```

数据集格式: `datasets/sampling_patch_v6/{train,val}/shard-*.npz`，每个 shard 含 `features: (N, C, 25, 25)` + `labels: (N,)`。

### 在规划器中使用 NN

```python
WindAwareRRTStar2D(..., use_nn_patch_sample=True, nn_patch_model_path="models/patch_cnn_v6.pt")
```

## scripts/ 目录

| 脚本 | 用途 |
|---|---|
| `generate_sampling_patch_dataset.py` | 生成 PatchCNN v6 NPZ shard 数据集 |
| `train_patch_cnn.py` | 训练 PatchCNN (sharded NPZ) |

## 新增规划器注意事项

若新增规划器，需要改三处：
1. `sample_search/` 下的实现文件
2. `sample_search/__init__.py` 的导出 (如需通过包路径导入)
3. 对应 demo 的 `PLANNER_REGISTRY`

若新增地图，需保持 `build_map()` 入口并在 demo 的 `MAP_FILES` 中注册。

## 依赖

核心: `numpy`, `scipy`, `matplotlib`, `faiss-cpu`, `pyvista`, `pyvistaqt`

CNN 相关: `torch` (PyTorch)

`UAVRRTStar3D` 强依赖 `faiss` 做近邻索引。3D 可视化依赖 `pyvistaqt`。PatchCNN 训练和推理依赖 `torch`。

## LBM 风场开发注意事项

### 数组布局

**必须统一使用 `[x, y]` 布局**（axis 0 = x, axis 1 = y），与 `Grid.type_map[x, y]` 一致。

D2Q9 速度向量 `E[i] = (dx, dy)`：
- `E[i,0]` 沿 axis 0（x 方向）移位
- `E[i,1]` 沿 axis 1（y 方向）移位

编解码必须一致：
```python
# 编码
cu = E[i,0] * ux + E[i,1] * uy
# 解码
ux = sum(f * E[:,0]) / rho   # E[:,0] 对应 ux
uy = sum(f * E[:,1]) / rho   # E[:,1] 对应 uy
```

**曾犯错误**：使用 `[y, x]` 布局导致 `E[1]=(1,0)` 被解释为 y 方向而非 x 方向，风向旋转 90°，入口 BC 设在错误的边界。

### 入口边界条件

入口 BC 必须设置在**正确的边界**：
- 水平流（right/left）：入口在 x=0 或 x=W-1（axis 0 的首/末列）
- 垂直流（up/down）：入口在 y=0 或 y=H-1（axis 1 的首/末行）

```python
# 水平右风：入口在 x=0
eq = _lbm_equilibrium(col_ones, ux_col, uy_zero)  # shape (9, 1, H)
for i in range(9):
    f[i, 0, :] = eq[i, 0, :]   # 注意：不是 f[:, 0, :]
```

**曾犯错误**：入口 BC 用 `f[:, 0, :] = ...` 赋值，但 `f` 的 shape 是 `(9, W, H)`，`f[:, 0, :]` 是 `(9, H)` 而 equilibrium 返回 `(9, 1, H)`，需要逐方向赋值。

### 边界条件选择

- **自由滑移（free-slip）**：镜像切向分量，会产生**向内汇聚**的效果，不适合左→右均匀风场
- **开放边界（零梯度）**：`f_new[:, :, 0] = f_new[:, :, 1]`，风可自由穿过，适合均匀风场
- **反弹边界（bounce-back）**：用于障碍物表面，产生无滑移条件

**曾犯错误**：顶部/底部用 free-slip 导致风从四周向中间汇聚。改为开放边界后风向正确。

### 障碍物处理

- **边界围墙**：`fill_boundary_with_obstacles()` 会阻止风从入口进入，生成 LBM 风场前必须清除
- **入口通道**：入口附近需要一段无障碍物的区域让风充分发展，否则风速极低
- **密集障碍物**：LBM 气流无法穿透密集迷宫（如 map2D-2 的 78 个障碍物），这是物理特性不是 bug

### 风速衰减与驱动力

LBM 中流体经过障碍物后动量自然衰减（数值粘性）。加入微小**水平驱动力**可维持风速：

```python
g_force = 0.15e-4  # 需要根据地图调整
for i in range(9):
    f_post[i][~obs] += W[i] * 3.0 * E[i, 0] * g_force  # x方向
```

驱动力过大 → 风速持续增加；过小 → 衰减明显。需要针对具体地图调参。

### 可视化坐标系

`imshow` 期望 `[row=y, col=x]`，而 LBM 输出是 `[x, y]`，需要转置：

```python
# 背景图
bg = np.ones((H, W, 3))          # shape [y, x]
for x in range(W):
    for y in range(H):
        bg[y, x] = ...            # 注意索引顺序

# quiver 箭头
ax.quiver(qx, qy, qu, qv, ...)   # qx, qy 是物理坐标，直接使用
```

**曾犯错误**：`bg[x, y]` 填充但 `imshow` 把 axis 0 当 y 轴，导致障碍物被转置 90°。

### Python 缓存

修改 `corridor_wind.py` 后必须清除 `__pycache__`，否则 Python 加载旧的编译字节码：

```bash
rm -rf python_motion_planning-2.0/src/python_motion_planning/common/wind/__pycache__
```

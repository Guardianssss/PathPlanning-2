# CLAUDE.md

UAV 路径规划实验仓库，基于 `python_motion_planning-2.0` 底层库。研究重点：**复杂风场环境下 2D/3D RRT\* 变体算法**（风场感知采样、CNN 引导采样、多目标路径规划）。

## 运行方式

所有脚本通过 `sys.path.insert` 加载本地源码，**无需 pip install**。修改 `src/` 下的源码后直接生效。

```bash
python demo-2D.py --planner astar --map map2D1
python demo-2D-wind.py --map map2D2
python demo-2D-wind-multi.py --map map2D2 --goals 80 80 20 80
python demo-3D.py --planner rrt_star_uav3d --map map3D1 --start 5 5 5 --goal 95 95 5
python demo-3D-wind.py --planner rrt_star_uav3d_wind --map map3DWind1
python demo-3D-wind-enhanced.py --map map3DWind1
python demo_lbm_map.py                          # LBM 风场生成与可视化
```

## 目录结构

```
├── maps/{2D,3D}/                   # 地图文件 (build_map() 入口)
├── demo-*.py                       # 实验入口 (6个)
├── demo_lbm_map.py                 # LBM 风场测试
├── demo_wind_multi_source.py       # LBM 风场可视化
├── scripts/                        # CNN/GNN 训练脚本
├── datasets/                       # PatchCNN 训练数据集
├── models/                         # 训练好的模型 (.pt)
├── paper/                          # 论文 LaTeX 源文件
├── _archive_demos/                 # 归档的过时脚本 (12个)
└── python_motion_planning-2.0/src/ # 底层规划库源码
```

## 核心架构

### 规划器继承体系 (`sample_search/`)

```
BasePathPlanner
  └─ RRT
      ├─ RRTConnect → RRTConnectTANGENT (2D) / RRTConnectTANGENT3D (3D)
      └─ RRTStar
          ├─ RRTStarTangent (2D) / RRTStarTangent3D (3D)
          ├─ UAVRRTStar3D (3D UAV 代价)
          │   └─ RRTStarUAV3DWind (3D 风场)
          │       └─ RRTStarUAV3DWindEnhanced (+采样偏置+自适应+横向调整)
          └─ WindAwareRRTStar2D (2D 风场+NN)

独立包装器 (非继承):
  ComplexUAVRRTStar3D         — 多目标点路径复用
  WindAwareRRTStar2DMulti     — 2D 贪心 TSP
  RRTStarUAV3DWindMulti       — 3D 贪心 TSP
```

`__init__.py` 仅导出 10 个模块；`rrt_star_uav3d_wind`、`rrt_star_uav3d_wind_enhanced`、`rrt_star_uav3d_complex`、`rrt_star_uav3d_wind_multi`、`nn_sampling_patch` 未导出，demo 中用全路径导入。

### WindAwareRRTStar2D 创新开关

| 参数 | 功能 |
|---|---|
| `use_wind_aware_sample` | 风场感知偏置采样 (favorability grid) |
| `use_adaptive_wind_sampling` | 自适应风场采样 (梯度细分) |
| `use_nn_patch_sample` | PatchCNN 25×25 patch 引导采样 |
| `nn_patch_sample_rate` / `nn_patch_model_path` / `nn_patch_num_candidates` | CNN 采样配置 |
| `post_optimize` / `optimize_after_first_success_factor` / `min_optimize_steps` | 风场后处理优化 |

### RRTStarUAV3DWindEnhanced 创新开关

| 参数 | 功能 |
|---|---|
| `use_wind_aware_sample` / `wind_aware_sample_rate` / `favorability_stride` | 3D 有利性网格偏置 |
| `use_adaptive_wind_sampling` / `wind_base_step` / `wind_gradient_threshold` / `wind_max_refine_depth` | 自适应采样 (二叉细分) |
| `wind_post_optimize` / `lateral_adjust_radius` / `lateral_adjust_samples` | 横向调整后处理 |

### PatchCNN 通道架构 (25×25, 5-6 通道, ~12K 参数)

| 通道 | 含义 | 类型 |
|---|---|---|
| 0 | `traversable` 可通行掩码 | 静态 |
| 1 | `wind_alignment` dot(风, S→G) | 静态 |
| 2 | `clearance` ESDF 归一化距离 | 静态 |
| 3 | `corridor_progress` 高斯走廊×进度 | 动态 |
| 4 | `goal_proximity` 目标距离 | 静态 |
| 5 | `sampling_history` 采样密度 (可选) | 动态 |

### 风场系统

**Grid API** (`env/map/grid.py`):
- 2D: `set_dense_wind_2d(wx, wy)` / `has_dense_wind_2d()` / `wind_at_point(point)` / `average_wind_along_segment(p1, p2)`
- 3D: `set_wind_field(wind_base, wind_layers, ...)` / `has_wind_field()` / `clear_wind_field()`

**风场生成** (`common/wind/corridor_wind.py`):
- `generate_lbm_wind()` — LBM D2Q9 流体风场（推荐）
- `generate_lbm_wind_for_map()` — 一行生成+存入 Grid
- `generate_corridor_wind()` — ESDF 走廊风场
- `generate_multi_source_wind()` — 多源分区风场
- `generate_wind_batch()` — 批量生成（训练数据集）
- `compute_wind_gradient()` — 风场梯度幅值 [0,1]

## 地图

地图文件统一暴露 `build_map(seed=...)` 入口。

**2D** (`maps/2D/`, 均 100×100): `map2D-1`~`map2D-7`，其中 **map2D-2** 为密集随机矩形障碍 (~78个) 的主实验地图。

**3D** (`maps/3D/`):

| 地图名 | 大小 | 特点 |
|---|---|---|
| map3D1 | 100³ | 双核城市，十字走廊 |
| map3DWind1 | 110×110×90 | 城市 + 3 层风场 |
| map3DComplex1 | 120×120×100 | 复杂城市 + 风险区 |
| map3DCBD1 | 100³ | CBD 径向城市 + 3 层风场 |

## CNN/GNN 训练

```bash
# PatchCNN (推荐)
python scripts/generate_sampling_patch_dataset.py -n 200 -o datasets/sampling_patch_v6
python scripts/train_patch_cnn.py -d datasets/sampling_patch_v6 -e 40 -o models/patch_cnn_v6.pt

# GNN
python scripts/generate_gnn_dataset.py
python scripts/train_gnn.py
```

数据集格式: `datasets/sampling_patch_v6/{train,val}/shard-*.npz`，含 `features: (N, C, 25, 25)` + `labels: (N,)`。

使用: `WindAwareRRTStar2D(..., use_nn_patch_sample=True, nn_patch_model_path="models/patch_cnn_v6.pt")`

## 开发注意事项

**新增规划器**需改三处: ①`sample_search/` 实现文件 ②`__init__.py` 导出 ③demo 的 `PLANNER_REGISTRY`。新增地图需保持 `build_map()` 并在 demo 的 `MAP_FILES` 注册。

**依赖**: `numpy`, `scipy`, `matplotlib`, `faiss-cpu`, `pyvista`, `pyvistaqt`, `torch`

**清除缓存**: 修改 `corridor_wind.py` 后 `rm -rf python_motion_planning-2.0/src/python_motion_planning/common/wind/__pycache__`

## LBM 开发备忘

| 陷阱 | 要点 |
|---|---|
| 数组布局 | 统一 `[x, y]`（axis 0=x），`E[i,0]` 对应 ux |
| 入口 BC | 水平流入口在 x=0/W-1，垂直流在 y=0/H-1；逐方向赋值 `f[i, 0, :] = eq[i, 0, :]` |
| 边界条件 | 均匀风场用**开放边界**（零梯度），free-slip 会向内汇聚 |
| 障碍物 | 生成 LBM 前**清除边界围墙**；入口附近留无障碍通道 |
| 风速衰减 | 加微小水平驱动力维持风速，过大持续增长，过小衰减明显 |
| 可视化 | `imshow` 期望 `[y,x]`，LBM 输出 `[x,y]` 需转置: `bg[y, x]` |

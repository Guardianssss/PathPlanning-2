# AGENTS.md

> 最后通读确认时间：2026-06-19
>
> 本文档基于当前工作区实际文件状态编写，所有内容均可在仓库中直接验证。

---

## 1. 项目概览

基于 `python_motion_planning-2.0` 的 UAV 路径规划本地实验仓库。研究重点为**复杂风场环境下的 2D/3D RRT\* 变体算法**，涵盖风场感知采样、CNN/GNN 引导采样、多目标点路径规划等方向。

仓库顶层并非上游库的原样镜像，而是"上游库源码副本 + 本地实验入口脚本 + 地图定义 + 训练管线 + 论文辅助材料"的组合。

当前已确认的实验线索包括：

- 2D 基础图搜索与采样规划对比
- 2D 切线剪枝后处理（tangent 系列）
- 2D 风场感知 RRT*（单目标 / 多目标 / 顺序对比）
- 2D PatchCNN 引导采样
- 3D 基础 UAV RRT*（爬升/高度代价）
- 3D 风场感知 + 风场增强采样
- 3D 复杂城市场景（风险区 + 安全惩罚 + 多目标复用）
- 3D 多目标风场顺序对比
- LBM 流体风场实验
- 离线数据集生成与 CNN/GNN 训练管线
- 论文分析笔记（`kms/`）与 LaTeX 论文模板（`pic/`）

---

## 2. 运行方式

所有顶层脚本通过 `sys.path.insert` 直接加载本地源码，**不需要** `pip install`：

- 计算仓库根目录下的 `python_motion_planning-2.0/src`
- 将该路径插入 `sys.path`
- 修改 `src/` 下的源码后直接生效

地图脚本位于 `maps/2D/` 和 `maps/3D/` 子目录中，同样通过动态加载（`importlib.util`）被 demo 读取，不依赖安装。

---

## 3. 目录结构

### 3.1 仓库根目录

| 路径 | 说明 |
|---|---|
| `demo-2D.py` | 2D 基础路径规划演示入口（12 种规划器） |
| `demo-3D.py` | 3D 基础路径规划演示入口（11 种规划器） |
| `demo-2D-wind.py` | 2D 单目标风场感知 RRT*（完整可视化） |
| `demo-2D-wind-multi.py` | 2D 多目标风场感知 RRT*（贪心 TSP 顺序） |
| `demo-2D-wind-single.py` | 2D 单目标风场感知 RRT*（精简版） |
| `demo-2D-wind-compare.py` | 2D 基线 vs 风场感知 RRT* 对比 |
| `demo-2D-wind-v2.py` | 2D 三路对比（基线 / 均匀步长 / 创新版） |
| `demo-2D-wind-order-compare.py` | 2D 多目标访问顺序策略对比 |
| `demo-2D-wind-nn-compare.py` | 2D 启发式风场偏置 vs PatchCNN 学习采样对比 |
| `demo-3D-wind.py` | 3D 风场感知 UAV RRT* |
| `demo-3D-wind-enhanced.py` | 3D 风场增强采样 RRT* |
| `demo-3D-wind-multi-compare.py` | 3D 多目标风场顺序对比 |
| `demo-3D-complex.py` | 3D 复杂城市场景 UAV RRT*（风险区 + 多目标复用） |
| `demo_lbm_wind.py` | LBM 流体风场实验入口 |
| `demo_map2D2_lbm_wind.py` | map2D2 + LBM 风场的集成实验 |
| `demo_wind_multi_source.py` | 多源风场可视化与生成 |
| `generate_nn_dataset.py` | 顶层 NN 数据集生成快速脚本 |
| `README.md` | 面向使用者的命令示例说明 |
| `AGENTS.md` | 面向协作代理的仓库快照（本文件） |
| `CLAUDE.md` | 面向 Claude Code 的协作说明 |
| `.gitignore` | 忽略规则 |
| `MDPI_template_ACS.zip` | 论文模板压缩包 |
| `python_motion_planning-2.0/` | 上游库源码本地副本 |
| `maps/` | 2D / 3D 地图脚本 |
| `datasets/` | 训练数据集产物（已 gitignore） |
| `models/` | 训练好的模型权重（.pt） |
| `scripts/` | 正式数据生成与训练脚本 |
| `docs/` | 文档资料 |
| `kms/` | 论文分析笔记 |
| `paper/` | LaTeX 论文模板与编译产物 |
| `pic/` | 论文插图、LaTeX 定义文件、实验对比图 |
| `_archive_demos/` | 归档的旧版 demo 脚本 |
| `.claude/` | Claude Code 配置 |
| `.vscode/` | VS Code 配置 |

### 3.2 `python_motion_planning-2.0/`

主要关注路径：

- `src/python_motion_planning/common/`：环境、地图、节点、可视化、风场、工具函数
- `src/python_motion_planning/path_planner/`：路径规划器实现与导出入口
- `src/python_motion_planning/controller/`：路径跟踪控制器
- `src/python_motion_planning/traj_optimizer/`：曲线/轨迹生成器
- `tutorials/`：上游教程文档
- `assets/`：效果图和示意图
- `pyproject.toml`、`requirements.txt`：依赖声明

### 3.3 `scripts/`

| 脚本 | 用途 |
|---|---|
| `generate_sampling_patch_dataset.py` | 生成 PatchCNN NPZ shard 数据集 |
| `train_patch_cnn.py` | 训练 PatchCNN |
| `generate_gnn_dataset.py` | 生成 GNN 路径评分数据集 |
| `train_gnn.py` | 训练 GNN 路径评分模型 |

### 3.4 `_archive_demos/`

归档的旧版 demo 脚本（12 个文件），不再作为主入口使用，改动前先确认是否仍有实验链路依赖。

### 3.5 `kms/`

论文分析笔记，当前包含 13 篇参考论文的结构化拆解，覆盖 RRT 变体、风场感知、跨尺度采样等主题。

### 3.6 `pic/`

论文插图与实验对比图，包括 LBM 风场图、采样偏置对比图（23 张迭代版本）、风场梯度图、GNN 对比图、LaTeX 论文 `main.tex` 及编译产物 `main.pdf`、`paper.md` 改写稿、`Definitions/` 目录。

### 3.7 `docs/`

当前包含开题答辩 PPT 制作指南与答辩 PPT 提示词。

---

## 4. Demo 入口现状

### 4.1 `demo-2D.py`（基础 2D 规划）

当前 `MAP_FILES`：`map2D1` ~ `map2D6`（6 张地图）

当前 `PLANNER_REGISTRY`（12 种）：`astar`、`dijkstra`、`gbfs`、`jps`、`theta_star`、`lazy_theta_star`、`rrt`、`rrt_connect`、`rrt_connect_tangent`、`rrt_star`、`rrt_star_tangent`、`voronoi`

实现细节：

- `voronoi` 默认通过 `base_planner=AStar` 构造
- 支持 `--inflate-radius`、`--no-tree`、`--no-show`
- 规划完成后统计"冗余中间点"（前后两点可直接无碰撞连通的路径点）
- 输出摘要包含：`Tangent points`、`Redundant points`、`Voronoi anchors`（Voronoi 时）

### 4.2 `demo-3D.py`（基础 3D 规划）

当前 `MAP_FILES`：`map3D1`

当前 `PLANNER_REGISTRY`（11 种）：`astar`、`dijkstra`、`gbfs`、`theta_star`、`lazy_theta_star`、`rrt`、`rrt_connect`、`rrt_connect_tangent3d`、`rrt_star`、`rrt_star_tangent3d`、`rrt_star_uav3d`

已确认的 CLI 参数：

- 通用：`--seed`、`--start`、`--goal`、`--inflate-radius`、`--no-tree`、`--no-show`
- 采样规划：`--max-dist`、`--max-sample-step`、`--goal-sample-rate`
- 空间模式：`--continuous`（默认离散，传入后切换连续空间）
- UAV 专用：`--climb-weight`、`--altitude-weight`、`--z-variation-weight`、`--reference-altitude`、`--altitude-band`、`--post-optimize` / `--no-post-optimize`

3D demo 摘要输出包含：`Raw path points`、`First success step`、`Best step`、`Total step`、`Path cost`、`Total climb`、`Max altitude`、`Final z profile`、`Raw z profile`、`Post optimized`、`Tangent pruned`、`Tangent points`

3D 可视化：灰色 `raw_path`、绿色最终路径、红点 `tangent_points`、采样扩展树

### 4.3 `demo-3D-wind.py`（3D 风场规划）

`PLANNER_REGISTRY`：`rrt_star`、`rrt_star_uav3d`、`rrt_star_uav3d_wind`

`MAP_FILES`：`map3D1`、`map3DWind1`

默认规划器：`rrt_star_uav3d_wind`，默认地图：`map3DWind1`

通过全路径导入 `rrt_star_uav3d_wind.py`（未走 `__init__.py` 导出）

### 4.4 `demo-3D-wind-enhanced.py`（3D 风场增强）

使用 `RRTStarUAV3DWindEnhanced`，通过全路径导入

### 4.5 `demo-3D-complex.py`（3D 复杂场景）

`PLANNER_REGISTRY`：`astar`、`theta_star`、`rrt_star`、`rrt_star_uav3d`、`complex_uav_rrt_star3d`

`MAP_FILES`：`map3DComplex1`

### 4.6 `demo-2D-wind.py`（2D 风场单目标）

使用 `WindAwareRRTStar2D`，通过全路径导入 `rrt_star_2d_wind.py`

### 4.7 `demo-2D-wind-multi.py`（2D 多目标风场）

使用 `WindAwareRRTStar2DMulti`，通过全路径导入 `rrt_star_2d_wind_multi.py`

支持 `--goals x1 y1 x2 y2 ...`、`--no-wind`、`--no-wind-sample`、`--no-adaptive`

### 4.8 LBM 风场实验

`demo_lbm_wind.py` 和 `demo_map2D2_lbm_wind.py` 为 LBM 流体风场实验入口，后者当前为工作区新增未跟踪文件。

---

## 5. 地图脚本现状

地图脚本已从仓库根目录迁移到 `maps/` 子目录。所有地图统一暴露 `build_map()` 入口。

### 5.1 2D 地图（`maps/2D/`）

| 文件 | 地图名 | 特点 |
|---|---|---|
| `map2D-1.py` | `map2D1` | 水平条状障碍 + 间隙 |
| `map2D-2.py` | `map2D2` | 密集随机矩形障碍（约 78 个），主实验地图 |
| `map2D-2-wind.py` | `map2D2Wind` | map2D-2 + 解析风场（旋涡/射流/剪切） |
| `map2D-2-wind-corridor.py` | `map2D2WindCorridor` | map2D-2 + `generate_corridor_wind()` 走廊风场 |
| `map2D-3.py` | `map2D3` | 随机矩形障碍变体 |
| `map2D-4.py` | `map2D4` | 中心块 + 对角簇障碍（约 62 个），强制绕行 |
| `map2D-5.py` | `map2D5` | 随机矩形障碍变体 |
| `map2D-6.py` | `map2D6` | 新增 2D 地图 |

### 5.2 3D 地图（`maps/3D/`）

| 文件 | 地图名 | 大小 | 特点 |
|---|---|---|---|
| `map3D-1.py` | `map3D1` | 100x100x100 | 双核城市，十字走廊，地标塔，起降区 |
| `map3D-wind-1.py` | `map3DWind1` | 110x110x90 | 城市 + 3 层风场 |
| `map3D-complex-1.py` | `map3DComplex1` | 120x120x100 | 复杂城市 + 4 层风场 + 风险区 |
| `map3D-cbd-1.py` | `map3DCBD1` | 100x100x100 | CBD 风格径向城市 + 3 层风场 |

### 5.3 地图脚本注意事项

- 地图脚本已不在仓库根目录，而是在 `maps/2D/` 和 `maps/3D/` 下
- 各 demo 的 `MAP_FILES` 注册表中路径指向这些子目录
- 新增地图时保持 `build_map()` 入口，并同步更新对应 demo 的 `MAP_FILES`
- 3D 地图的 `build_map(seed=0)` 接受随机种子，在函数内设置 `random.seed` 和 `np.random.seed`

---

## 6. 规划器体系

### 6.1 规划器层次

`BasePathPlanner`
  `graph_search/` — A*, Dijkstra, GBFS, JPS, Theta*, LazyTheta*
  `sample_search/` — RRT, RRTConnect, RRT*, 及其 16 个扩展文件
  `hybrid_search/` — VoronoiPlanner

### 6.2 sample_search/ 继承体系

`BasePathPlanner`
  `RRT`
    `RRTConnect`
      `RRTConnectTANGENT` (2D 切线后处理)
      `RRTConnectTANGENT3D` (3D 切线后处理)
    `RRTStar`
      `RRTStarTangent` (2D 切线后处理)
      `RRTStarTangent3D` (3D 切线后处理)
      `UAVRRTStar3D` (3D UAV 爬升/高度代价)
        `RRTStarUAV3DWind` (3D 风场扰动代价)
          `RRTStarUAV3DWindEnhanced` (3D 风场三创新)
      `WindAwareRRTStar2D` (2D 风场感知 + NN 采样)

独立包装器（非 BasePathPlanner 子类）：
  `ComplexUAVRRTStar3D` — 包装 RRTStar，多目标点路径复用
  `WindAwareRRTStar2DMulti` — 包装 WindAwareRRTStar2D，贪心 TSP 顺序
  `RRTStarUAV3DWindMulti` — 包装 RRTStarUAV3DWindEnhanced，贪心 TSP 顺序

### 6.3 完整规划器文件表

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
| `rrt_star_uav3d_wind_multi.py` | `RRTStarUAV3DWindMulti` | 3D | (委托 Enhanced) | - | 贪心 TSP |
| `rrt_star_2d_wind.py` | `WindAwareRRTStar2D` | 2D | 逆风/侧风/顺风+三创新 | PatchCNN | - |
| `rrt_star_2d_wind_multi.py` | `WindAwareRRTStar2DMulti` | 2D | (委托 2D) | (委托 2D) | 贪心 TSP |
| `nn_sampling_patch.py` | `PatchCNN` / `PatchCNNSampler` | 2D | - | 25x25 PatchCNN (5-6ch) | - |
| `nn_sampling_gnn.py` | - | - | - | GNN 路径评分 | - |

### 6.4 `__init__.py` 导出状态

`sample_search/__init__.py` 当前导出 10 个模块：

`rrt`、`rrt_star`、`rrt_star_uav3d`、`rrt_star_tangent`、`rrt_star_tangent3D`、`rrt_connect`、`rrt_connect_tangent`、`rrt_connect_tangent3D`、`rrt_star_2d_wind`、`rrt_star_2d_wind_multi`

以下 **未导出**，demo 中使用全路径导入：

`rrt_star_uav3d_wind`、`rrt_star_uav3d_wind_enhanced`、`rrt_star_uav3d_complex`、`rrt_star_uav3d_wind_multi`、`nn_sampling_patch`、`nn_sampling_gnn`

### 6.5 `UAVRRTStar3D` 核心特点

- 继承自 `RRTStar`，仅适用于 3D Grid
- 使用 `faiss` 做近邻索引
- 默认在首次找到可行路径后继续优化一段预算
- 边代价函数额外惩罚：爬升量 `abs(dz)`、超出参考巡航高度的平均高度、z 方向局部波动
- 随机采样混合：目标点采样、低空带采样、起终点走廊采样、全局均匀采样
- 可选低空后处理：去重 -> shortcut -> flatten -> shortcut
- 维护 `_segment_visibility_cache` 减少重复碰撞检查

### 6.6 `WindAwareRRTStar2D` 创新开关

| 参数 | 功能 |
|---|---|
| `use_wind_aware_sample` | 风场感知偏置采样（favorability grid） |
| `use_adaptive_wind_sampling` | 自适应风场采样（梯度细分） |
| `use_nn_patch_sample` | PatchCNN 25x25 patch 引导采样 |
| `nn_patch_sample_rate` | PatchCNN 采样占比（0~1） |
| `nn_patch_model_path` | PatchCNN 模型路径（.pt） |
| `nn_patch_num_candidates` | 候选点数量（默认 20） |
| `post_optimize` | 风场感知后处理优化（横向调整） |
| `optimize_after_first_success_factor` | 首次成功后继续优化倍数 |
| `min_optimize_steps` | 最小优化步数 |

### 6.7 `RRTStarUAV3DWindEnhanced` 创新开关

| 参数 | 功能 |
|---|---|
| `use_wind_aware_sample` | 3D 风场有利性网格采样偏置 |
| `wind_aware_sample_rate` | 偏置采样比例（默认 0.35） |
| `favorability_stride` | 有利性网格步长（默认 (8,8,6)） |
| `use_adaptive_wind_sampling` | 自适应风场采样（二叉细分） |
| `wind_base_step` | 基础采样步长（默认 2.0） |
| `wind_gradient_threshold` | 梯度阈值（默认 0.40） |
| `wind_max_refine_depth` | 最大细分深度（默认 4） |
| `wind_post_optimize` | 风场感知横向调整后处理 |
| `lateral_adjust_radius` | 横向调整半径（默认 3.0） |
| `lateral_adjust_samples` | Fibonacci 球面采样数（默认 12） |

---

## 7. 风场系统

### 7.1 2D 风场

2D 风场存在两套并行约定：

**正式接口**（`Grid` 类方法）：

- `Grid.set_dense_wind_2d(wx, wy)` — 设置 2D 密集风场（WxH 数组）
- `Grid.has_dense_wind_2d()` — 检查是否已设置 2D 风场
- `Grid.wind_at_point(point, map_frame)` — 查询指定点风矢量（2D O(1)）
- `Grid.average_wind_along_segment(p1, p2, sample_step)` — 沿线段平均风场
- `Grid.sample_wind_field(stride, z_levels, bounds)` — 采样风场用于可视化

**早期脚本侧约定**（鸭子类型挂在 `Grid` 对象上）：

常见字段：`wind2d_enabled`、`wind2d_base`、`wind2d_layers`、`wind2d_metadata`

存在于：`demo-2D-wind.py`、`demo-2D-wind-multi.py`、`demo-2D-wind-compare.py` 等

修改 2D 风场逻辑时需同时检查正式接口与早期脚本侧辅助函数。

### 7.2 3D 风场

**`Grid` 类正式接口**：

- `Grid.set_wind_field(...)` — 设置 3D 分层风场
- `Grid.has_wind_field()` — 检查是否有任何风场（2D 或 3D）
- `Grid.clear_wind_field()` — 清除所有风场
- `Grid.wind_at_point(point, map_frame)` — 查询指定点风矢量（3D 分层）
- `Grid.average_wind_along_segment(p1, p2, sample_step)` — 沿线段平均风场
- `Grid.sample_wind_field(stride, z_levels, bounds)` — 采样风场用于可视化

3D 可视化配套能力在 `common/visualizer/visualizer_3d.py`，支持风场箭头与层框绘制。

### 7.3 风场生成工具（`common/wind/corridor_wind.py`）

- `generate_corridor_wind(map_, base_wind, open_threshold, venturi_factor, smooth_sigma)` — ESDF 走廊风场
- `generate_multi_source_wind(map_, sources, blend_width, corridor_strength)` — 多源分区风场

### 7.4 可视化辅助

- `common/visualizer/wind_quiver.py` — 风场 quiver 绘制工具

---

## 8. PatchCNN 通道架构

轻量级 25x25 局部 patch CNN，约 12K 参数，单 patch 推理 <0.1ms（CPU）：

| 通道 | 含义 | 类型 |
|---|---|---|
| 0 | `traversable` — 可通行掩码 | 静态 |
| 1 | `wind_alignment` — dot(风, S->G 方向) | 静态 |
| 2 | `clearance` — ESDF 归一化距离 | 静态 |
| 3 | `corridor_progress` — 高斯走廊 x 归一化进度（融合通道） | 动态 |
| 4 | `goal_proximity` — 归一化目标距离 | 静态 |
| 5 | `sampling_history` — 时空衰减采样密度（可选） | 动态 |

### CNN 训练流程

`ash
# 正式管线（推荐）
python scripts/generate_sampling_patch_dataset.py -n 200 -o datasets/sampling_patch_v6
python scripts/train_patch_cnn.py -d datasets/sampling_patch_v6 -e 40 -o models/patch_cnn_v6.pt

# 顶层快速脚本
python generate_nn_dataset.py --num_maps 50 --num_samples 500
`

数据集格式：`datasets/sampling_patch_v6/{train,val}/shard-*.npz`，每个 shard 含 `features: (N, C, 25, 25)` + `labels: (N,)`。

在规划器中使用：`WindAwareRRTStar2D(..., use_nn_patch_sample=True, nn_patch_model_path="models/patch_cnn_v6.pt")`

---

## 9. 论文与研究材料

### 9.1 `kms/`（论文分析笔记）

13 篇参考论文的结构化拆解，覆盖 RRT 变体、风场感知、跨尺度采样等主题。文件列表：`paper-bacs.md`、`paper-betarrt.md`、`paper-biapfrrt.md`、`paper-ccrrt.md`、`paper-crossscale.md`、`paper-errt.md`、`paper-fcrrt.md`、`paper-frrt.md`、`paper-ocrrt.md`、`paper-rrtline.md`、`paper-tig.md`、`paper-urbanwind.md`、`paper-vpfrrt.md`

### 9.2 `pic/`（论文插图）

- LBM 风场可视化图（`lbm_wind_*.png`）
- 采样偏置对比图（`sampling_bias_comparison*.png`，23 张迭代版本）
- 风场梯度演示图（`wind_gradient_*.png`）
- GNN 对比图、自适应采样对比图、变步长对比图
- LaTeX 论文 `main.tex` 及编译产物 `main.pdf`
- `paper.md` 改写稿

### 9.3 `paper/`

LaTeX 论文模板目录，含 `main.tex`、`template.tex`、编译中间产物。

---

## 10. 依赖与环境

根据 `pyproject.toml` 与源码引用，当前仓库至少和这些依赖强相关：

**核心**：`numpy`、`scipy`、`matplotlib`、`faiss-cpu`、`pyvista`、`pyvistaqt`

**CNN / GNN**：`torch`（PyTorch）

**上游库额外依赖**：`osqp`、`gymnasium`

结合当前代码可进一步确认：

- 2D demo 依赖 `numpy` 和 `matplotlib`
- 3D 可视化依赖 `pyvista` / `pyvistaqt`
- `UAVRRTStar3D` 直接 `import faiss`
- PatchCNN 训练和推理依赖 `torch`

---

## 11. 当前工作区状态

本次通读时，`git status --short` 可见：

- `M maps/2D/map2D-2.py` — 已修改
- `M maps/2D/map2D-3.py` — 已修改
- `M python_motion_planning-2.0/src/python_motion_planning/common/wind/corridor_wind.py` — 已修改
- `?? demo_map2D2_lbm_wind.py` — 新增未跟踪文件

工作区是脏的，协作时不要假设文件处于已提交状态。

---

## 12. 生成物与忽略规则

`.gitignore` 当前忽略：`__pycache__/`、`*.py[cod]`、`.vendor_docx/`、`*.png`、`*.docx`、`datasets/`

仓库中存在的离线数据与模型产物目录：

- `datasets/` — 训练数据集（已 gitignore）
- `models/` — 训练好的模型权重（.pt 文件，**未 gitignore**）

如果某类新生成物不应纳入版本控制，优先补充 `.gitignore`。

修改数据生成、训练或评估脚本前，先确认这些目录是"已生成产物"还是"需要保留的输入"，避免误删或误改实验链路。

---

## 13. 协作注意事项

- 工作区不是干净状态，操作前先看 `git status`
- 不要假设顶层 demo 只服务于"基础版"路径规划；很多脚本是论文实验入口
- 2D 风场、多目标、3D 风场增强、NN 引导采样、LBM 流体风场这几条线并行存在，改动前要先确认影响的是哪条实验链路
- 地图脚本已迁移到 `maps/` 子目录，不再在仓库根目录
- 部分 demo 通过全路径导入规划器（如 `rrt_star_uav3d_wind.py`），不走 `__init__.py` 导出
- 部分旧 demo 已归档到 `_archive_demos/`，改动前先确认是否仍有实验链路依赖
- 新增 planner 时至少检查三处：实现文件本身、`sample_search/__init__.py`（如需通过包路径导入）、对应 demo 的 `PLANNER_REGISTRY`
- 新增地图时至少检查两处：地图脚本是否暴露 `build_map()`、对应 demo 的 `MAP_FILES`
- 若修改 CLI 参数、默认值或示例命令，记得同步更新 `README.md`
- 若新增风场字段或路径信息字段，注意 demo 的摘要打印和可视化是否也需要跟进
- `CLAUDE.md` 和 `AGENTS.md` 应尽量保持一致，更新其中一份时考虑同步更新另一份

---

## 14. 给后续代理的建议

- 想快速理解 2D 基础入口，先看 `demo-2D.py`
- 想看 2D 风场单目标/多目标，先看 `demo-2D-wind.py`、`demo-2D-wind-multi.py`、`rrt_star_2d_wind.py`、`rrt_star_2d_wind_multi.py`
- 想看 3D UAV 主线，先看 `demo-3D.py`、`rrt_star_uav3d.py`
- 想看 3D 风场主线，先看 `demo-3D-wind.py`、`rrt_star_uav3d_wind.py`
- 想看 3D 风场增强实验，先看 `demo-3D-wind-enhanced.py`、`rrt_star_uav3d_wind_enhanced.py`
- 想看 3D 复杂场景，先看 `demo-3D-complex.py`、`rrt_star_uav3d_complex.py`
- 想看多目标顺序比较，先看 `demo-2D-wind-order-compare.py`、`demo-3D-wind-multi-compare.py`、`rrt_star_uav3d_wind_multi.py`
- 想看 2D 风场数据与可视化，先看 `map2D-2-wind-corridor.py`、`demo_wind_multi_source.py`
- 想看 NN 引导采样，先看 `demo-2D-wind-nn-compare.py`、`nn_sampling_patch.py`
- 想看离线数据集与训练流程，先看 `scripts/generate_sampling_patch_dataset.py`、`scripts/train_patch_cnn.py`
- 想看论文分析笔记，先看 `kms/`
- 想看 LaTeX 论文进度，先看 `pic/main.tex` 和 `pic/main.pdf`

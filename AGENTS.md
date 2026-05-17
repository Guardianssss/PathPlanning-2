# AGENTS.md

## 项目概览

这是一个围绕 `python_motion_planning-2.0` 搭建的本地实验仓库，主题是二维/三维栅格地图上的路径规划。仓库顶层并不是上游项目的原样镜像，而是“上游库源码副本 + 本地实验入口脚本 + 本地地图脚本”的组合。

当前代码状态下，可以确认这个仓库已经做了几类本地扩展：

- 增加了顶层 `demo-2D.py`、`demo-3D.py` 作为实验入口。
- 增加了顶层 `map2D-1.py` ~ `map2D-5.py`、`map3D-1.py` 作为本地测试地图。
- 在采样规划器里加入了 tangent 系列后处理版本。
- 在 3D 采样规划器里新增了一个偏 UAV 低爬升航线的 `UAVRRTStar3D`。

## 目录结构

### 仓库根目录

- `demo-2D.py`：2D 路径规划演示入口。
- `demo-3D.py`：3D 路径规划演示入口。
- `map2D-1.py` ~ `map2D-5.py`：2D 地图定义脚本。
- `map3D-1.py`：3D 城市场景地图定义脚本。
- `README.md`：当前仓库自己的命令示例说明，内容以 demo 用法为主。
- `AGENTS.md`：面向后续代理/协作者的项目速览。
- `python_motion_planning-2.0/`：上游 `python_motion_planning` 项目的本地副本。
- `__pycache__/`：缓存产物，通常可忽略。

### `python_motion_planning-2.0/`

主要关注这些路径：

- `src/python_motion_planning/common/`：环境、地图、节点、可视化、工具函数。
- `src/python_motion_planning/path_planner/`：路径规划器实现与导出入口。
- `src/python_motion_planning/controller/`：路径跟踪控制器。
- `src/python_motion_planning/traj_optimizer/`：曲线/轨迹生成器。
- `tutorials/`：上游教程文档。
- `assets/`：README 与教程中的效果图和示意图。
- `pyproject.toml`、`requirements.txt`：依赖声明。

## 当前已确认的运行方式

顶层 demo 和地图脚本都不是依赖已安装包来运行，而是直接把本地源码路径插入 `sys.path`：

- 计算仓库根目录下的 `python_motion_planning-2.0/src`
- 把这个目录插入 `sys.path`

这意味着：

- 直接运行顶层脚本即可加载本地源码版本。
- 修改 `python_motion_planning-2.0/src` 下的实现后，demo 会直接看到最新改动。
- 一般不需要先执行 `pip install -e .` 才能调试。

## Demo 入口现状

### `demo-2D.py`

用途：

- 从注册表选择 2D planner
- 从注册表选择 2D map
- 执行规划
- 输出规划摘要
- 可选显示 2D 可视化

当前 `MAP_FILES`：

- `map2D1` ~ `map2D5`

当前 `PLANNER_REGISTRY`：

- `astar`
- `dijkstra`
- `gbfs`
- `jps`
- `theta_star`
- `lazy_theta_star`
- `rrt`
- `rrt_connect`
- `rrt_connect_tangent`
- `rrt_star`
- `rrt_star_tangent`
- `voronoi`

实现细节上还确认到：

- `voronoi` 默认通过 `base_planner=AStar` 构造。
- 支持 `--inflate-radius`、`--no-tree`、`--no-show`。
- 规划完成后会额外统计“冗余中间点”，定义是前后两点可直接无碰撞连通的路径点。
- 输出摘要里除了常规长度/时间外，还会打印：
  - `Tangent points`
  - `Redundant points`
  - `Voronoi anchors`（若是 Voronoi 规划器）

### `demo-3D.py`

用途：

- 从注册表选择 3D planner
- 加载 3D 地图脚本
- 执行规划
- 输出规划摘要
- 可选显示 3D 可视化

当前 `MAP_FILES`：

- `map3D1`

当前 `PLANNER_REGISTRY`：

- `astar`
- `dijkstra`
- `gbfs`
- `theta_star`
- `lazy_theta_star`
- `rrt`
- `rrt_connect`
- `rrt_connect_tangent3d`
- `rrt_star`
- `rrt_star_tangent3d`
- `rrt_star_uav3d`

和旧状态相比，最新且重要的一点是：`demo-3D.py` 已经正式接入 `UAVRRTStar3D`，命令名为 `rrt_star_uav3d`。

已确认的 3D demo 参数包括：

- 通用参数：`--seed`、`--start`、`--goal`、`--inflate-radius`、`--no-tree`、`--no-show`
- 采样规划参数：`--max-dist`、`--max-sample-step`、`--goal-sample-rate`
- 采样空间模式：`--continuous`（默认仍是离散模式，传入该参数后切换为连续空间）
- UAV 专用参数：
  - `--climb-weight`
  - `--altitude-weight`
  - `--z-variation-weight`
  - `--reference-altitude`
  - `--altitude-band`
  - `--post-optimize`
  - `--no-post-optimize`

3D demo 的摘要输出除了常规长度/时间外，还可能包含：

- `Raw path points`
- `First success step`
- `Best step`
- `Total step`
- `Path cost`
- `Total climb`
- `Max altitude`
- `Final z profile`
- `Raw z profile`
- `Post optimized`
- `Tangent pruned`
- `Tangent points`

可视化上，3D demo 会：

- 用灰色绘制 `raw_path`
- 用绿色绘制最终路径
- 用红点绘制 `tangent_points`
- 在未关闭时绘制采样扩展树

## 地图脚本现状

### 通用模式

顶层地图脚本目前基本遵循同一套路：

- 在文件顶部注入 `python_motion_planning-2.0/src`
- 从 `python_motion_planning.common` 导入 `Grid`、`TYPES`、可视化器
- 暴露统一的 `build_map()` 入口
- 在 `main()` 中提供单独预览地图的能力

### 2D 地图

从命名和 demo 注册方式可以确认：当前 2D 实验地图共有 5 张，统一通过 `build_map()` 被 `demo-2D.py` 动态加载。

### 3D 地图：`map3D-1.py`

当前 3D 地图的可确认事实：

- 地图大小为 `100 x 100 x 100`
- 分辨率为 `1.0`
- 用规则街区 + 随机楼体宽高 + 局部楼顶塔芯构造城市天际线
- 额外加入 4 个超高地标塔
- 保留两条宽走廊：
  - `x in [46, 54)` 的纵向空域走廊
  - `y in [46, 54)` 的横向空域走廊
- 在起点和终点常用角落附近预留低空净空区：
  - `x,y in [0,18)`、`z in [0,24)`
  - `x,y in [82,100)`、`z in [0,24)`
- `build_map(seed=0)` 接受随机种子，并在函数内同时设置 `random.seed` 和 `numpy` 随机种子
- 最后固定执行 `inflate_obstacles(radius=1)`

## 规划器接入现状

### 顶层导出链

当前导出链已经打通到：

- `python_motion_planning.path_planner.__init__.py`
  - `from .sample_search import *`
- `python_motion_planning.path_planner.sample_search.__init__.py`
  - `rrt.py`
  - `rrt_star.py`
  - `rrt_star_uav3d.py`
  - `rrt_star_tangent.py`
  - `rrt_star_tangent3D.py`
  - `rrt_connect.py`
  - `rrt_connect_tangent.py`
  - `rrt_connect_tangent3D.py`

因此，`demo-3D.py` 中 `from python_motion_planning.path_planner import UAVRRTStar3D` 这一用法已经是当前仓库的正式接入方式之一。

### tangent 系列

当前仓库可见的 tangent 相关实现包括：

- `rrt_connect_tangent.py`
- `rrt_connect_tangent3D.py`
- `rrt_star_tangent.py`
- `rrt_star_tangent3D.py`

从 demo 和已有接口约定看，这一类规划器的共同特征是：

- 会保留原始采样路径 `raw_path`
- 会输出切线候选点 `tangent_points`
- 会在后处理中尝试做路径裁剪
- 某些 3D 版本会额外标记 `tangent_pruned`

这些字段已经被顶层 demo 当作可视化/摘要的一部分消费，因此它们虽然更像本地实验接口，但实际上已经影响到了当前仓库对外的 demo 行为。

### `UAVRRTStar3D`

当前活动文件 `rrt_star_uav3d.py` 已确认实现了一个新的 3D RRT* 变体 `UAVRRTStar3D`，核心特点如下：

- 继承自 `RRTStar`
- 仅适用于 `Grid` 且维度必须为 3
- 使用 `faiss` 做近邻索引时会沿用父类能力
- 默认不会在第一次找到可行路径后立刻停止，而是继续优化一段预算
- 边代价函数不仅考虑欧氏长度，还额外惩罚：
  - 爬升量 `abs(dz)`
  - 超出参考巡航高度的平均高度
  - z 方向局部波动
- 随机采样不再只是纯均匀采样，而是混合了：
  - 目标点采样
  - 低空带采样
  - 起终点走廊采样
  - 全局均匀采样
- 可选执行低空偏好的后处理优化，包括：
  - 去重
  - shortcut
  - flatten
  - 再次 shortcut
- 维护了一份线段可见性缓存 `_segment_visibility_cache`，减少重复碰撞检查

`UAVRRTStar3DPathInfoType` 当前会返回的扩展信息包括：

- `raw_path`
- `optimized_path`
- `z_profile_raw`
- `z_profile_final`
- `total_climb`
- `raw_total_climb`
- `max_altitude`
- `raw_max_altitude`
- `climb_cost`
- `altitude_cost`
- `variation_cost`
- `post_optimized`

这说明 `rrt_star_uav3d` 不是简单换名的 RRT*，而是一个已经有自己代价函数、采样策略和后处理逻辑的本地实验规划器。

## README 当前反映出的对外用法

根目录 `README.md` 当前已经明确列出：

- 2D planner 命令示例
- 3D planner 命令示例
- `rrt_star_uav3d` 的示例命令
- `--continuous`、`--no-tree`、`--no-show` 等常用参数示例

因此，若后续再改 demo CLI，最好同步更新根目录 `README.md`，否则文档会先于代码或落后于代码。

## 依赖与环境

根据 `python_motion_planning-2.0/pyproject.toml` 与源码引用，当前仓库至少和这些依赖强相关：

- `numpy`
- `scipy`
- `matplotlib`
- `osqp`
- `gymnasium`
- `faiss-cpu`
- `pyvista`
- `pyvistaqt`

结合当前代码可进一步确认：

- 2D demo 依赖 `numpy` 和 `matplotlib`
- 3D 可视化依赖 `pyvista` / `pyvistaqt`
- `UAVRRTStar3D` 直接 `import faiss`

如果运行 `rrt_star_uav3d` 时环境里没有 `faiss-cpu`，需要优先怀疑这里。

## 当前工作区状态

本次阅读时，`git status --short` 可见未提交改动为：

- `M demo-3D.py`
- `M __pycache__/demo-3D.cpython-312.pyc`

这说明：

- `demo-3D.py` 当前是活跃修改点
- 工作区确实是脏的，协作时不要默认文件处于上游原始状态
- `__pycache__` 里也有变动，但通常不属于需要人工维护的核心源码

## 协作注意事项

- 顶层 demo 和地图脚本采用动态加载，本地改动会直接生效；排查问题时优先看工作区源码，而不是假设已安装包版本。
- 如果新增地图脚本，建议继续保持 `build_map()` 作为统一入口，并同步更新 demo 中的 `MAP_FILES`。
- 如果新增规划器，至少检查三处：
  - 实现文件本身
  - `path_planner/.../__init__.py` 的导出
  - `demo-2D.py` 或 `demo-3D.py` 的注册表
- 若 CLI 参数变化，记得同步更新根目录 `README.md`。
- tangent 系列和 `UAVRRTStar3D` 都属于本地实验增强，调用方不应把这些额外字段默认当成上游稳定 API。

## 给后续代理/协作者的建议

- 想快速看入口，先读 `demo-2D.py`、`demo-3D.py`、`README.md`。
- 想理解 3D 实验重点，优先读 `map3D-1.py` 和 `rrt_star_uav3d.py`。
- 想确认规划器如何被顶层导入，读 `path_planner/__init__.py` 与 `path_planner/sample_search/__init__.py`。
- 想确认当前本地改动范围，先看 `git status`，尤其关注 `demo-3D.py`。

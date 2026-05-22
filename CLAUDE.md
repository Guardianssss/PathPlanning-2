# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概览

基于 `python_motion_planning-2.0` 的 UAV 路径规划实验仓库。研究重点为风场扰动下的 3D RRT* 变体算法。顶层是入口脚本 + 地图定义，底层库源码在 `python_motion_planning-2.0/src/` 中。

## 运行方式

所有脚本通过 `sys.path.insert` 直接加载本地源码，**不需要** `pip install`：

```bash
# 2D 路径规划
python demo-2D.py --planner astar --map map2D1
python demo-2D.py --planner rrt_star_tangent --map map2D3 --inflate-radius 1

# 3D 路径规划
python demo-3D.py --planner rrt_star_uav3d --map map3D1 --start 5 5 5 --goal 95 95 5
python demo-3D.py --planner rrt_star_tangent3d --map map3D1 --max-dist 4.0

# 风场扰动 3D 规划
python demo-3D-wind.py --planner rrt_star_uav3d_wind --map map3DWind1

# 复杂场景 3D 规划
python demo-3D-complex.py --planner complex_uav_rrt_star3d --map map3DComplex1

# 2D 风场对比实验
python demo-2D-wind-compare.py --map map2D2
```

## 核心架构

### 导入机制

所有顶层脚本在文件头注入 `python_motion_planning-2.0/src` 到 `sys.path`，然后从 `python_motion_planning` 导入。修改 `src/` 下的源码后直接生效，无需重装。

### 规划器层次

```
BasePathPlanner
├── graph_search/     — A*, Dijkstra, GBFS, JPS, Theta*, LazyTheta*
├── sample_search/    — RRT, RRTConnect, RRT*, 及其本地变体
└── hybrid_search/    — VoronoiPlanner
```

### 本地扩展规划器 (在 `sample_search/` 中)

| 文件 | 类名 | 用途 |
|---|---|---|
| `rrt_star_tangent.py` | `RRTStarTangent` | 2D RRT* + 切线后处理 |
| `rrt_star_tangent3D.py` | `RRTStarTangent3D` | 3D RRT* + 切线后处理 |
| `rrt_connect_tangent.py` | `RRTConnectTangent` | 2D RRT-Connect + 切线后处理 |
| `rrt_connect_tangent3D.py` | `RRTConnectTangent3D` | 3D RRT-Connect + 切线后处理 |
| `rrt_star_uav3d.py` | `UAVRRTStar3D` | 3D RRT* + 爬升/高度代价 + 低空偏好后处理 |
| `rrt_star_uav3d_complex.py` | `ComplexUAVRRTStar3D` | UAVRRTStar3D + 多目标点路径复用 |
| `rrt_star_uav3d_wind.py` | `RRTStarUAV3DWind` | UAVRRTStar3D + 3D 风场扰动代价 |

**注意**: `rrt_star_uav3d_wind` 和 `rrt_star_uav3d_complex` 尚未在 `__init__.py` 中导出，demo 使用全路径导入。

### 地图脚本

顶层 `map2D-*.py` / `map3D-*.py` 统一暴露 `build_map(seed=...)` 入口。`map3D-1.py` 是 100×100×100 城市场景，包含十字走廊、地标塔和起终点净空区。

### 公共模块 (`common/`)

- `env/map/grid.py` — `Grid` 类，栅格地图核心，支持障碍物膨胀
- `env/node.py` — `Node` 类，规划节点
- `utils/geometry.py` — 线段碰撞检测、路径可见性判断
- `visualizer/` — 2D (`matplotlib`) 和 3D (`pyvista`) 可视化

## 新增规划器注意事项

若新增规划器，需要改三处：
1. `sample_search/` 下的实现文件
2. `sample_search/__init__.py` 的导出
3. 对应 demo 的 `PLANNER_REGISTRY`

若新增地图，需保持 `build_map()` 入口并在 demo 的 `MAP_FILES` 中注册。

## 依赖

核心: `numpy`, `scipy`, `matplotlib`, `faiss-cpu`, `pyvista`, `pyvistaqt`

`UAVRRTStar3D` 强依赖 `faiss` 做近邻索引。3D 可视化依赖 `pyvistaqt`。

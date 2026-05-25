# AGENTS.md

本文件面向后续协作代理，说明当前仓库的真实结构、运行方式和改动注意事项。  
仓库不是上游 `python_motion_planning-2.0` 的纯镜像，而是：

- 上游源码副本：`python_motion_planning-2.0/`
- 顶层实验入口脚本：`demo-*.py`
- 本地地图脚本：`map2D-*.py`、`map3D-*.py`
- 风场、多目标、采样偏置等本地扩展实验

---

## 1. 项目概览

当前项目已经从基础 2D/3D 路径规划实验，扩展为一个围绕无人机路径规划的本地研究仓库，重点包括：

- 2D 基础路径规划对比
- 2D 切线剪枝后处理
- 2D 风场扰动 RRT*
- 2D 多目标风场路径规划
- 3D UAV RRT* 低空/爬升代价规划
- 3D 风场感知路径规划
- 3D 风场增强采样与自适应查询
- 3D 多目标风场顺序对比
- 辅助绘图与实验分析脚本

---

## 2. 运行方式

所有顶层脚本都通过：

- 计算 `PROJECT_ROOT / "python_motion_planning-2.0" / "src"`
- 将该目录插入 `sys.path`

来直接加载本地源码。

这意味着：

- 一般不需要先 `pip install -e .`
- 修改 `python_motion_planning-2.0/src/` 下的实现后，顶层 demo 会直接看到最新代码
- 排查行为差异时，应优先看仓库内源码，而不是假设系统里安装了某个包版本

---

## 3. 顶层入口脚本

### 3.1 基础 demo

- `demo-2D.py`  
  2D 基础路径规划对比入口。当前注册了：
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

- `demo-3D.py`  
  3D 基础路径规划入口。当前注册了：
  - `dijkstra`
  - `astar`
  - `gbfs`
  - `theta_star`
  - `lazy_theta_star`
  - `rrt`
  - `rrt_connect`
  - `rrt_connect_tangent3d`
  - `rrt_star`
  - `rrt_star_tangent3d`
  - `rrt_star_uav3d`

### 3.2 2D 风场 / 多目标实验

- `demo-2D-wind.py`  
  2D 单目标风场感知 RRT* 实验，使用正式模块 `rrt_star_2d_wind.py`

- `demo-2D-wind-multi.py`  
  2D 多目标风场感知 RRT* 实验，使用正式模块 `rrt_star_2d_wind_multi.py`

- `demo-2D-wind-compare.py`  
  2D 原始 RRT* 与风场感知 RRT* 对比，可视化风场

- `demo-2D-wind-order-compare.py`  
  用于比较多目标访问顺序策略的实验脚本

- `demo-2D-wind-single.py`
- `demo-2D-wind-v2.py`  
  这两个也是 2D 风场实验入口，改动前先确认其是否仍被 README 或文档引用

### 3.3 3D 风场 / 复杂场景实验

- `demo-3D-wind.py`  
  单目标静态风场 3D UAV 规划入口，使用 `rrt_star_uav3d_wind.py`

- `demo-3D-wind-enhanced.py`  
  对比原始 3D 风场规划器与增强版规划器，重点验证：
  - 风场偏置采样
  - 自适应风场查询
  - 横向修正 / 后处理

- `demo-3D-complex.py`  
  复杂场景 3D UAV 规划入口，使用 `rrt_star_uav3d_complex.py`

- `demo-3D-wind-multi-compare.py`  
  3D 多目标风场顺序对比实验，使用 `rrt_star_uav3d_wind_multi.py`

---

## 4. 地图脚本

### 4.1 2D 地图

当前主要地图脚本：

- `map2D-1.py`
- `map2D-2.py`
- `map2D-3.py`
- `map2D-4.py`
- `map2D-5.py`
- `map2D-2-wind.py`

这些脚本通常都提供统一入口：

- `build_map()`

新增地图时，建议保持这个约定，并同步更新对应 demo 的 `MAP_FILES`。

### 4.2 3D 地图

当前主要地图脚本：

- `map3D-1.py`
- `map3D-cbd-1.py`
- `map3D-complex-1.py`
- `map3D-wind-1.py`

其中：

- `map3D-wind-1.py` 用于 3D 风场实验
- `map3D-complex-1.py` 用于复杂场景 UAV 规划
- `map3D-cbd-1.py` 是当前本地实验中活跃的 3D 城市场景脚本之一

---

## 5. 正式规划器实现位置

核心规划器实现位于：

- `python_motion_planning-2.0/src/python_motion_planning/path_planner/sample_search/`

当前仓库里与本地研究强相关的文件包括：

- `rrt_star_tangent.py`
- `rrt_connect_tangent.py`
- `rrt_star_tangent3D.py`
- `rrt_connect_tangent3D.py`
- `rrt_star_uav3d.py`
- `rrt_star_uav3d_complex.py`
- `rrt_star_uav3d_wind.py`
- `rrt_star_uav3d_wind_enhanced.py`
- `rrt_star_uav3d_wind_multi.py`
- `rrt_star_2d_wind.py`
- `rrt_star_2d_wind_multi.py`

### 5.1 当前已经通过 `sample_search/__init__.py` 导出的本地扩展

已导出：

- `rrt_star_2d_wind`
- `rrt_star_2d_wind_multi`
- `rrt_star_tangent`
- `rrt_star_tangent3D`
- `rrt_connect_tangent`
- `rrt_connect_tangent3D`
- `rrt_star_uav3d`

### 5.2 当前尚未在 `sample_search/__init__.py` 导出的本地扩展

目前仍主要通过“显式文件路径导入”使用：

- `rrt_star_uav3d_wind.py`
- `rrt_star_uav3d_wind_enhanced.py`
- `rrt_star_uav3d_wind_multi.py`
- `rrt_star_uav3d_complex.py`

如果要把这些规划器接入统一导出链路，需要同步检查：

1. `sample_search/__init__.py`
2. `path_planner/__init__.py` 是否已通过 `from .sample_search import *` 间接覆盖
3. 顶层 demo 的 `PLANNER_REGISTRY`

---

## 6. 风场相关现状

### 6.1 2D 风场

2D 风场目前主要是“鸭子类型”挂在 `Grid` 对象上的本地约定，常见字段包括：

- `wind2d_enabled`
- `wind2d_base`
- `wind2d_layers`
- `wind2d_metadata`

这些字段常见于：

- `demo-2D-wind.py`
- `demo-2D-wind-multi.py`
- `demo-2D-wind-compare.py`

2D 风场尚未像 3D 一样完全沉入 `Grid` 的正式统一接口，因此修改 2D 风场逻辑时，需同时检查脚本侧辅助函数。

### 6.2 3D 风场

3D 风场已经在 `Grid` 中提供正式接口，相关能力位于：

- `common/env/map/grid.py`

已存在的关键接口包括：

- `set_wind_field(...)`
- `clear_wind_field()`
- `has_wind_field()`
- `wind_at_point(...)`
- `average_wind_along_segment(...)`
- `sample_wind_field(...)`

3D 可视化配套能力在：

- `common/visualizer/visualizer_3d.py`

包括：

- `plot_wind_field(...)`
- `plot_wind_layer_boxes(...)`

---

## 7. 文档、脚本与辅助分析文件

### 7.1 文档目录

- `README.md`  
  面向使用者的主说明文档，若 CLI 或 demo 注册表有变化，最好同步更新

- `AGENTS.md`  
  面向协作代理的仓库快照

- `CLAUDE.md`  
  也是协作说明文件，内容应尽量与 `AGENTS.md` 保持一致

- `docs/`  
  当前已存在，修改前先确认是否有实验记录、论文材料或图表说明依赖它

### 7.2 辅助脚本

- `plot_adaptive_sampling.py`
- `plot_sampling_bias.py`
- `quick_test_wind.py`
- `test_visualization.py`

这些脚本更偏实验分析和快速验证，不属于统一 demo 主入口，但它们经常反映最近的研究方向。

---

## 8. 生成物与忽略规则

仓库根目录存在不少实验输出图片和文档，例如：

- `*.png`
- `*.docx`

当前 `.gitignore` 已包含对这类生成物的忽略规则。  
如果某类新生成物不应纳入版本控制，优先补充 `.gitignore`，而不是默认提交。

---

## 9. 当前协作注意事项

- 工作区不是干净状态，操作前先看 `git status`
- 不要假设顶层 demo 只服务于“基础版”路径规划；现在很多脚本是论文实验入口
- 2D 风场、多目标、3D 风场增强这几条线并行存在，改动前要先确认你影响的是哪条实验链路
- 新增 planner 时至少检查三处：
  1. 实现文件本身
  2. `sample_search/__init__.py`
  3. 对应 demo 的 `PLANNER_REGISTRY`
- 新增地图时至少检查两处：
  1. 地图脚本是否暴露 `build_map()`
  2. 对应 demo 的 `MAP_FILES`
- 若修改 CLI 参数、默认值或示例命令，记得同步更新 `README.md`
- 若新增风场字段或路径信息字段，注意 demo 的摘要打印和可视化是否也需要跟进

---

## 10. 给后续代理的建议

- 想快速理解 2D 基础入口，先看 `demo-2D.py`
- 想看 2D 风场单目标/多目标，先看：
  - `demo-2D-wind.py`
  - `demo-2D-wind-multi.py`
  - `rrt_star_2d_wind.py`
  - `rrt_star_2d_wind_multi.py`
- 想看 3D UAV 主线，先看：
  - `demo-3D.py`
  - `rrt_star_uav3d.py`
- 想看 3D 风场主线，先看：
  - `demo-3D-wind.py`
  - `rrt_star_uav3d_wind.py`
- 想看 3D 风场增强实验，先看：
  - `demo-3D-wind-enhanced.py`
  - `rrt_star_uav3d_wind_enhanced.py`
- 想看多目标顺序比较，先看：
  - `demo-2D-wind-order-compare.py`
  - `demo-3D-wind-multi-compare.py`
  - `rrt_star_uav3d_wind_multi.py`


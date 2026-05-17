# AGENTS.md

## 项目概览

这是一个基于 `python_motion_planning-2.0` 的本地实验仓库，主题是二维/三维栅格地图上的路径规划。

仓库顶层不是一个纯净的上游镜像，而是“上游库源码副本 + 本地实验脚本”的组合：

- 顶层 `demo-2D.py`、`demo-3D.py` 用于切换不同规划算法并运行演示。
- 顶层 `map2D-1.py` 到 `map2D-5.py`、`map3D-1.py` 用于定义实验地图。
- `python_motion_planning-2.0/` 保存上游库源码、教程和资源文件。

从当前代码状态看，这个仓库已经围绕上游库做了一些本地扩展，尤其集中在 3D demo 和 tangent 后处理相关采样规划器上。

## 目录结构

### 仓库根目录

- `demo-2D.py`：2D 路径规划演示入口。通过命令行参数选择 planner 和 map。
- `demo-3D.py`：3D 路径规划演示入口。结构与 2D demo 类似，但适配 3D 地图与 3D 可视化。
- `map2D-1.py` ~ `map2D-5.py`：2D 地图定义脚本。
- `map3D-1.py`：3D 地图定义脚本，当前是“城市高楼 + 航路走廊”风格场景。
- `README.md`：当前仓库自定义说明，主要记录 demo 命令示例，不等同于上游项目完整文档。
- `__pycache__/`：Python 缓存目录，可忽略。

### `python_motion_planning-2.0/`

这是上游 `python_motion_planning` 项目的本地副本，主要包含：

- `src/python_motion_planning/`：核心源码。
  - `common/`：环境、地图、类型、可视化、通用工具。
  - `path_planner/`：路径规划算法实现。
  - `controller/`：路径跟踪控制相关实现。
  - `traj_optimizer/`：轨迹/曲线生成相关实现。
- `tutorials/`：上游教程文档。
- `assets/`：README 与教程使用的示意图、效果图。
- `pyproject.toml`、`requirements.txt`：依赖与打包配置。

## 运行方式

### 本地源码加载方式

顶层 demo 和地图脚本都没有要求先把本地库安装到环境里，而是通过如下方式直接注入源码路径：

- 计算仓库根目录下的 `python_motion_planning-2.0/src`
- 将该路径插入 `sys.path`

这意味着：

- 在当前仓库里直接运行脚本即可使用本地源码版本。
- 修改 `python_motion_planning-2.0/src` 下的代码后，demo 会直接加载最新改动。
- 不依赖先执行一次本地 `pip install -e .` 才能调试。

### Demo 入口

#### `demo-2D.py`

用途：

- 从注册表选择 2D planner
- 从注册表选择 2D map
- 执行规划
- 输出规划摘要
- 可选显示 2D 可视化结果

当前 2D demo 通过注册表选择内容：

- 地图注册：`map2D1` ~ `map2D5`
- 规划器注册：`astar`、`dijkstra`、`gbfs`、`jps`、`theta_star`、`lazy_theta_star`、`rrt`、`rrt_connect`、`rrt_connect_tangent`、`rrt_star`、`rrt_star_tangent`、`voronoi`

常见命令示例：

```bash
python demo-2D.py --planner astar --map map2D1
python demo-2D.py --planner rrt_connect_tangent --map map2D3
python demo-2D.py --planner voronoi --map map2D5 --start 5 5 --goal 95 95
```

#### `demo-3D.py`

用途：

- 从注册表选择 3D planner
- 加载 3D 地图脚本
- 执行规划
- 输出规划摘要
- 可选显示 3D 可视化结果

当前 3D demo 通过注册表选择内容：

- 地图注册：`map3D1`
- 规划器注册：`astar`、`dijkstra`、`gbfs`、`theta_star`、`lazy_theta_star`、`rrt`、`rrt_connect`、`rrt_connect_tangent3d`、`rrt_star`、`rrt_star_tangent3d`

常见命令示例：

```bash
python demo-3D.py --planner astar --map map3D1
python demo-3D.py --planner rrt_connect_tangent3d --map map3D1 --max-dist 4.0 --max-sample-step 5000
python demo-3D.py --planner rrt_star_tangent3d --map map3D1 --start 8 8 6 --goal 92 92 20
```

## 地图说明

所有地图脚本目前都遵循同一模式：

- 在文件顶部把 `python_motion_planning-2.0/src` 注入 `sys.path`
- 从 `python_motion_planning.common` 导入 `Grid`、`TYPES`、可视化器
- 提供 `build_map()` 作为统一地图构造入口
- 在 `main()` 中单独显示地图，便于直接预览

### 2D 地图

- `map2D-1.py`：规则条带障碍，适合观察图搜索和采样搜索在狭长通道中的行为。
- `map2D-2.py` ~ `map2D-5.py`：不同障碍分布密度与布局的离散 2D 栅格场景，适合横向比较算法。

### 3D 地图

- `map3D-1.py`：100 x 100 x 100 的三维栅格地图。
- 通过规则街区、随机高楼、少量超高地标塔构造城市天际线。
- 中间保留两条较宽的空中走廊，并在起点/终点附近预留较清晰的起降区域。
- 最后会调用 `inflate_obstacles(radius=1)`，因此障碍体会被膨胀一圈。

## 本地定制点

相对上游库，当前仓库已经可以确认的本地定制包括：

- 新增或接入了顶层 `demo-3D.py`，用于 3D 规划实验。
- 新增顶层 `map3D-1.py`，提供城市风格 3D 测试地图。
- 在 `demo-2D.py` 中接入了 `RRTConnectTANGENT`，命令名为 `rrt_connect_tangent`。
- 在 `python_motion_planning-2.0/src/python_motion_planning/path_planner/sample_search/__init__.py` 中额外导出了：
  - `RRTConnectTANGENT`
  - `RRTConnectTANGENT3D`
  - `RRTStarTangent3D`
- 当前工作区中可见新增的 tangent 相关实现文件：
  - `rrt_connect_tangent.py`
  - `rrt_connect_tangent3D.py`
  - `rrt_star_tangent3D.py`

从代码实现上看，这些 tangent 相关扩展的核心思路是：

- 先用原始采样搜索得到可行路径
- 再做基于可见性与切线候选点的后处理裁剪
- 输出 `raw_path`、`tangent_points`、`tangent_pruned` 等额外路径信息

这部分属于本地实验增强，不应默认视为上游库原生稳定接口。

## 依赖与环境

根据 `python_motion_planning-2.0/pyproject.toml`，上游项目主要依赖包括：

- `numpy`
- `scipy`
- `matplotlib`
- `osqp`
- `gymnasium`
- `faiss-cpu`
- `pyvista`
- `pyvistaqt`

结合当前仓库用法，可做如下理解：

- 2D demo 主要依赖 `numpy` 与 `matplotlib`。
- 3D 可视化相关能力更可能依赖 `pyvista` / `pyvistaqt`。
- 当前仓库脚本是直接加载本地源码，不要求先把本地包正式安装到环境中。

## 协作注意事项

- 这是一个带未提交改动的工作区。处理问题时应默认“工作区可能脏”，不要轻易覆盖现有修改。
- 根目录 `README.md` 是当前仓库的命令说明，重点是 demo 用法；更完整的算法/项目背景在 `python_motion_planning-2.0/README.md`。
- `__pycache__/` 是缓存产物，通常不需要纳入协作重点。
- 如果新增地图脚本，建议继续保持 `build_map()` 作为统一入口，并同步更新对应 demo 中的 `MAP_FILES` 注册表。
- 如果新增规划器，除了实现类本身，还需要检查：
  - `path_planner/.../__init__.py` 是否导出
  - `demo-2D.py` 或 `demo-3D.py` 是否注册命令名
  - README/说明文档是否补充示例命令
- 当前文档只记录已从仓库现状中确认的事实；未逐项验证上游全部算法与教程是否都能在本地环境直接运行。

## 给后续代理/协作者的建议

- 想快速理解仓库，优先读根目录的 `demo-2D.py`、`demo-3D.py`、`map3D-1.py`。
- 想看算法接入方式，优先读 `python_motion_planning-2.0/src/python_motion_planning/path_planner/`。
- 想确认本地改动范围，先看 `git status` 和新增的 tangent 相关文件。
- 想验证地图或可视化是否正常，可先单独运行对应 `map*.py`，再运行 demo。

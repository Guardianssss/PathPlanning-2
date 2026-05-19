当路径规划器返回一系列路径点后，这条路径通常是分段折线，往往不能被真实机器人直接执行。轨迹优化器会对这些路径点进行平滑或重塑，将其转换为几何上连续、更加便于路径跟踪控制器跟随的曲线。在本库中，曲线生成器接收世界坐标系下的路径点，并返回世界坐标系下的平滑路径，以及一个包含曲线信息（如是否成功、路径长度）的字典。

根据输入路径点的格式不同，曲线生成器分为两类：

- **基于点的** 生成器（例如 `BSpline`、`CubicSpline`）只接收二维位置 $(x, y)$。它们通常用于平滑像 Theta\* 这类基于栅格路径规划器的输出，因为这些路径点本身不带朝向信息。
- **基于位姿的** 生成器（例如 `ReedsShepp`、`Dubins`、`Bezier`、`Polynomial`）接收带朝向的二维位姿 $(x, y, \theta)$。它们通常用于连接具备曲率约束的车式机器人关键位姿。

导入轨迹优化模块以及其他所需模块。

```python
from python_motion_planning.common import *
from python_motion_planning.path_planner import *
from python_motion_planning.controller import *
from python_motion_planning.traj_optimizer import *
```

## 基于点的曲线生成器（B-Spline）

对于基于点的生成器，我们先使用任意全局路径规划器规划一条路径，然后像将路径传给控制器之前那样，把路径点从地图坐标系转换到世界坐标系。

```python
planner = ThetaStar(map_=map_, start=start, goal=goal)
path, path_info = planner.plan()
map_.fill_expands(path_info["expand"])  # 用于可视化扩展节点

path_world = map_.path_map_to_world(path)
```

创建曲线生成器并生成平滑曲线。这里以 B-Spline 曲线为例。你可以通过 `step` 参数控制沿曲线的采样密度，通过 `k` 参数控制 B-Spline 的阶数。`param_mode` 和 `spline_mode` 参数分别控制参数化方式和 B-Spline 的构建模式。更多细节请参考 API Reference。

```python
generator = BSpline(step=0.01, k=3, param_mode="centripetal", spline_mode="interpolation")
smooth_path, curve_info = generator.generate(path_world)
print(curve_info)
```

输出结果：

```
{'success': True, 'length': 59.68077764623435}
```

可视化结果。原始 Theta\* 路径使用虚线绘制，便于对比；平滑后的 B-Spline 曲线使用实线绘制。注意这里将 `map_frame` 设为 `False`，因为曲线生成器返回的是世界坐标系下的路径点。

```python
vis = Visualizer2D()
vis.plot_grid_map(map_)
vis.plot_path(path, style="--", color="C4")
vis.plot_path(smooth_path, style="-", color="C1", map_frame=False)
vis.show()
vis.close()
```

![bspline_2d.svg](../../../assets/bspline_2d.svg)

可运行的完整代码：

```python
import random
random.seed(0)

import numpy as np
np.random.seed(0)

from python_motion_planning.common import *
from python_motion_planning.path_planner import *
from python_motion_planning.controller import *
from python_motion_planning.traj_optimizer import *

map_ = Grid(bounds=[[0, 51], [0, 31]])

map_.fill_boundary_with_obstacles()
map_.type_map[10:21, 15] = TYPES.OBSTACLE
map_.type_map[20, :15] = TYPES.OBSTACLE
map_.type_map[30, 15:] = TYPES.OBSTACLE
map_.type_map[40, :16] = TYPES.OBSTACLE

map_.inflate_obstacles(radius=3)

start = (5, 5)
goal = (45, 25)

map_.type_map[start] = TYPES.START
map_.type_map[goal] = TYPES.GOAL

planner = ThetaStar(map_=map_, start=start, goal=goal)
path, path_info = planner.plan()
map_.fill_expands(path_info["expand"])

path_world = map_.path_map_to_world(path)

generator = BSpline(step=0.01, k=3, param_mode="centripetal", spline_mode="interpolation")
smooth_path, curve_info = generator.generate(path_world)
print(curve_info)

vis = Visualizer2D()
vis.plot_grid_map(map_)
vis.plot_path(path, style="--", color="C4")
vis.plot_path(smooth_path, style="-", color="C1", map_frame=False)
vis.show()
vis.close()
```

## 基于位姿的曲线生成器（Reeds-Shepp）

基于位姿的生成器接收的是世界坐标系下的一组位姿 $(x, y, \theta)$，而不是简单的二维位置点，因为曲线的形状依赖于每个路径点的朝向。这种方式适用于关键位姿由用户给定，或者由支持位姿的规划器产生的场景。

如果你手头只有二维位置点，也可以使用 `Geometry.add_orient_to_2d_path` 自动为每个路径点分配一个指向下一个路径点的朝向，而不需要手动构造位姿列表。

```python
path_with_orient = Geometry.add_orient_to_2d_path(path_world)
print(path_with_orient[:3])
```

输出结果：

```
[(5.5, 5.5, 1.4711276743037347), (6.5, 15.5, 0.982793723247329), (8.5, 18.5, 0.3217505543966422)]
```

创建 Reeds-Shepp 曲线生成器并生成曲线。`max_curv` 参数表示车式机器人所能执行的最大曲率，一般设置为最小转弯半径的倒数 $\frac{1}{r_\text{min}}$。生成器会自动在所有 Reeds-Shepp 运动模式（前进与倒车）中搜索，并为每一段选择最短的可行组合。更多细节请参考 API Reference。

```python
generator = ReedsShepp(step=0.01, max_curv=1.0)
smooth_path, curve_info = generator.generate(path_with_orient)
print(curve_info)
```

输出结果：

```
{'success': True, 'length': 59.75446987444724}
```

可视化结果。原始 Theta\* 路径使用虚线绘制，生成的 Reeds-Shepp 曲线使用实线绘制。同样地，这里也将 `map_frame` 设为 `False`，因为曲线位于世界坐标系下。

```python
vis = Visualizer2D()
vis.plot_grid_map(map_)
vis.plot_path(path, style="--", color="C4")
vis.plot_path(smooth_path, style="-", color="C1", map_frame=False)
vis.show()
vis.close()
```

![reeds_shepp_2d.svg](../../../assets/reeds_shepp_2d.svg)

可运行的完整代码：

```python
import random
random.seed(0)

import numpy as np
np.random.seed(0)

from python_motion_planning.common import *
from python_motion_planning.path_planner import *
from python_motion_planning.controller import *
from python_motion_planning.traj_optimizer import *

map_ = Grid(bounds=[[0, 51], [0, 31]])

map_.fill_boundary_with_obstacles()
map_.type_map[10:21, 15] = TYPES.OBSTACLE
map_.type_map[20, :15] = TYPES.OBSTACLE
map_.type_map[30, 15:] = TYPES.OBSTACLE
map_.type_map[40, :16] = TYPES.OBSTACLE

map_.inflate_obstacles(radius=3)

start = (5, 5)
goal = (45, 25)

map_.type_map[start] = TYPES.START
map_.type_map[goal] = TYPES.GOAL

planner = ThetaStar(map_=map_, start=start, goal=goal)
path, path_info = planner.plan()
map_.fill_expands(path_info["expand"])

path_world = map_.path_map_to_world(path)
path_with_orient = Geometry.add_orient_to_2d_path(path_world)

generator = ReedsShepp(step=0.01, max_curv=1.0)
smooth_path, curve_info = generator.generate(path_with_orient)
print(curve_info)

vis = Visualizer2D()
vis.plot_grid_map(map_)
vis.plot_path(path, style="--", color="C4")
vis.plot_path(smooth_path, style="-", color="C1", map_frame=False)
vis.show()
vis.close()
```

更多曲线生成器及其参数说明，请参考 API Reference。

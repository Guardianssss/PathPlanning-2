创建路径规划器并执行路径规划。这里以 RRT 算法为例。规划函数会返回地图坐标系下的路径，以及包含详细规划信息的字典，例如是否成功、路径长度、路径代价、扩展节点等。

```python
planner = RRT(map_=map_, start=start, goal=goal)
path, path_info = planner.plan()
print(path)
print(path_info)
```

输出结果：
```
[(5, 5), (4.771426907962659, 9.994772701694892), (4.146819953608962, 14.95560591322025), (7.595267976529573, 18.57613159787088), (8.140654910970852, 20.351857470764628), (11.710213969483886, 19.259381435008308), (16.5716134378916, 20.42848160546643), (21.474677851991277, 19.448706452082046), (25.521418626996706, 16.5120605592464), (26.18397115095867, 11.556152554350462), (28.275306073720905, 7.01453189198388), (33.2635891537154, 7.3566311668159745), (34.94476916317723, 12.065519971596348), (36.536019764598414, 16.805553887453566), (36.26977232128116, 21.798460085143148), (40.964074570672786, 23.519949670170227), (45, 25)]
{'success': True, 'start': (5, 5), 'goal': (45, 25), 'length': 74.88933689304858, 'cost': 74.88933689304858, 'expand': {(5, 5): Node((5, 5), None, 0, 0), ...}}
```

可视化结果。
```python
vis = Visualizer2D()
vis.plot_grid_map(map_)
vis.plot_path(path, style="--", color="C4")
vis.plot_expand_tree(path_info["expand"])   # 采样搜索特有的扩展树
vis.show()
vis.close()
```

![rrt_2d.svg](../../../assets/rrt_2d.svg)

可运行的完整代码：

```python
import random
random.seed(0)

import numpy as np
np.random.seed(0)

from python_motion_planning.common import *
from python_motion_planning.path_planner import *
from python_motion_planning.controller import *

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

planner = RRT(map_=map_, start=start, goal=goal)
path, path_info = planner.plan()
print(path)
print(path_info)

vis = Visualizer2D()
vis.plot_grid_map(map_)
vis.plot_path(path, style="--", color="C4")
vis.plot_expand_tree(path_info["expand"])
vis.show()
vis.close()
```

采样搜索类规划器默认在连续空间中进行规划。如果你希望在离散栅格地图中规划，只需将参数 `discrete` 设为 `True`。例如：

```python
planner = RRT(map_=map_, start=start, goal=goal, discrete=True)
```

输出结果：
```
[(5, 5), (5, 10), (4, 15), (7, 19), (8, 20), (12, 19), (17, 20), (22, 18), (26, 15), (28, 10), (33, 10), (36, 14), (35, 19), (40, 19), (40, 22), (44, 25), (45, 25)]
{'success': True, 'start': (5, 5), 'goal': (45, 25), 'length': 70.60470734303811, 'cost': 70.60470734303811, 'expand': {(5, 5): Node((5, 5), None, 0, 0), ...}}
```

![rrt_2d_discrete.svg](../../../assets/rrt_2d_discrete.svg)

对于像 **RRT\*** 这样具有渐近最优性质的采样搜索规划器，你可以向 `stop_func` 参数传入一个可调用函数，用于决定何时停止采样。例如：

```python
planner = RRTStar(map_=map_, start=start, goal=goal, stop_func=lambda cur, fss, mss: (cur >= fss * 10 if fss is not None else False) or (cur >= mss))
```

`stop_func` 的参数含义如下：`cur` 表示当前迭代步数，`fss` 表示首次成功找到可行路径时的步数，`mss` 表示由 `max_sample_step` 参数决定的最大采样步数。这个 lambda 函数的含义是：当采样步数达到首次找到可行路径时步数的 10 倍，或者达到最大采样步数时，就停止采样。

![rrt_star_2d.svg](../../../assets/rrt_star_2d.svg)

更多采样搜索规划器及其参数说明，请参考 API Reference。

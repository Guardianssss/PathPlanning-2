固定随机种子，以确保结果可复现。

```python
import random
random.seed(0)

import numpy as np
np.random.seed(0)
```

导入所需模块。

```python
from python_motion_planning.common import *
from python_motion_planning.path_planner import *
from python_motion_planning.controller import *
```

定义栅格地图并添加障碍物。

栅格地图是路径规划领域中最常用的地图格式。世界坐标系是用于表示真实世界中机器人与环境的全局坐标系，而栅格地图坐标系则是用于基于栅格地图的局部或离散坐标系，通常与地图分辨率和网格索引相关。

`bounds` 参数定义了栅格地图在世界坐标系下的范围。随后，离散栅格地图的尺寸会根据 `resolution` 参数自动计算。`Grid` 类的默认分辨率为 1，因此这里计算得到的离散栅格地图大小为 `51*31`。

创建栅格地图后，我们向其中添加一些障碍物，用于测试路径规划器。

```python
map_ = Grid(bounds=[[0, 51], [0, 31]])
map_.fill_boundary_with_obstacles()
map_.type_map[10:21, 15] = TYPES.OBSTACLE
map_.type_map[20, :15] = TYPES.OBSTACLE
map_.type_map[30, 15:] = TYPES.OBSTACLE
map_.type_map[40, :16] = TYPES.OBSTACLE
```

可视化查看地图是否正确。

```python
vis = Visualizer2D()
vis.plot_grid_map(map_)
vis.show()
```

![grid_map_2d_1.svg](../../../assets/grid_map_2d_1.svg)

对障碍物进行膨胀，避免路径规划器规划出的路径过于贴近障碍物。这里的膨胀半径设置为 3 个栅格单元，你也可以按需调整。

```python
map_.inflate_obstacles(radius=3)
```

可视化查看地图是否正确。

```python
vis = Visualizer2D()
vis.plot_grid_map(map_)
vis.show()
vis.close()
```

![grid_map_2d_2.svg](../../../assets/grid_map_2d_2.svg)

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

vis = Visualizer2D()
vis.plot_grid_map(map_)
vis.show()
vis.close()
```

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

定义栅格地图，并添加障碍物及其膨胀区域。

栅格地图是路径规划领域中最常用的地图格式。世界坐标系是用于表示真实世界中机器人与环境的全局坐标系，而栅格地图坐标系则是用于基于栅格地图的局部或离散坐标系，通常与地图分辨率和网格索引相关。

`bounds` 参数定义了栅格地图在世界坐标系下的范围。随后，离散栅格地图的尺寸会根据 `resolution` 参数自动计算。`Grid` 类的默认分辨率为 1，因此这里计算得到的离散地图大小为 `31*31*31`。

创建栅格地图后，我们向其中添加一些障碍物，用于测试路径规划器。

```python
map_ = Grid(bounds=[[0, 31], [0, 31], [0, 31]], resolution=1.0)
for i in range(75):     # 75 random obstacles
    rd_p = tuple(np.random.randint(0, 30, size=3))
    map_.type_map[rd_p[0], rd_p[1], :rd_p[2]] = TYPES.OBSTACLE
map_.inflate_obstacles(radius=3)
```

可视化查看地图是否正确。

```python
vis = Visualizer3D()
vis.plot_grid_map(map_)
vis.show()
vis.close()
```

![grid_map_3d.png](../../../assets/grid_map_3d.png)

可运行的完整代码：

```python
import random
random.seed(0)

import numpy as np
np.random.seed(0)

from python_motion_planning.common import *
from python_motion_planning.path_planner import *
from python_motion_planning.controller import *

map_ = Grid(bounds=[[0, 31], [0, 31], [0, 31]], resolution=1.0)
for i in range(75):
    rd_p = tuple(np.random.randint(0, 30, size=3))
    map_.type_map[rd_p[0], rd_p[1], :rd_p[2]] = TYPES.OBSTACLE
map_.inflate_obstacles(radius=3)

vis = Visualizer3D()
vis.plot_grid_map(map_)
vis.show()
vis.close()
```

3D 可视化基于 PyVista 实现。如果你想保存图像，需要将参数 `off_screen` 设为 `True`，并注释掉 `vis.show()`。下面给出一个保存图像的示例：

```python
vis = Visualizer3D(show_axes=False, off_screen=True)
vis.plot_grid_map(map_)
# vis.show()
vis.savefig("../assets/rrt_3d_discrete.png")
vis.close()
```

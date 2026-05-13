import random
import sys
from pathlib import Path

random.seed(0)

import numpy as np
np.random.seed(0)

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import *
from python_motion_planning.path_planner import *
from python_motion_planning.controller import *

map_ = Grid(bounds=[[0, 100], [0, 100]])

map_.fill_boundary_with_obstacles()
map_.type_map[10:15, 60:100] = TYPES.OBSTACLE
map_.type_map[10:15, 0:55] = TYPES.OBSTACLE

map_.type_map[25:30, 45:100] = TYPES.OBSTACLE
map_.type_map[25:30, 0:40] = TYPES.OBSTACLE

map_.type_map[40:45, 75:100] = TYPES.OBSTACLE
map_.type_map[40:45, 0:70] = TYPES.OBSTACLE

map_.type_map[55:60, 55:100] = TYPES.OBSTACLE
map_.type_map[55:60, 0:50] = TYPES.OBSTACLE

map_.type_map[70:75, 25:100] = TYPES.OBSTACLE
map_.type_map[70:75, 0:20] = TYPES.OBSTACLE

map_.type_map[85:90, 85:100] = TYPES.OBSTACLE
map_.type_map[85:90, 0:80] = TYPES.OBSTACLE

vis = Visualizer2D()
vis.plot_grid_map(map_)
vis.show()
vis.close()

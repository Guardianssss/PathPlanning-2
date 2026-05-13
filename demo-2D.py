import random
import sys
import time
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


# map_.inflate_obstacles(radius=3)

start = (5, 5)
goal = (95, 95)

map_.type_map[start] = TYPES.START
map_.type_map[goal] = TYPES.GOAL

planner = RRTStarTangent(map_=map_, start=start, goal=goal)
plan_start_time = time.perf_counter()
path, path_info = planner.plan()
plan_elapsed = time.perf_counter() - plan_start_time

path_length = sum(map_.get_distance(path[i], path[i + 1]) for i in range(len(path) - 1))
redundant_points = []
for i in range(1, len(path) - 1):
    if not map_.in_collision(
        map_.point_float_to_int(path[i - 1]),
        map_.point_float_to_int(path[i + 1]),
    ):
        redundant_points.append((i, path[i]))

print(f"Planning time: {plan_elapsed:.3f} s")
print(f"Path length: {path_length:.3f}")
print(f"Path points: {len(path)}")
print(f"Tangent points: {len(path_info.get('tangent_points', []))}")
print(f"Redundant points: {len(redundant_points)}")
if redundant_points:
    print(f"Redundant point list: {redundant_points}")

vis = Visualizer2D()
vis.plot_grid_map(map_)
vis.plot_path(path, style="-", color="green", linewidth=2)
path_world = [map_.map_to_world(point) for point in path]
path_x, path_y = zip(*path_world)
vis.ax.scatter(path_x, path_y, c="black", s=10, zorder=55)
tangent_points = path_info.get("tangent_points", [])
if tangent_points:
    tangent_world = [map_.map_to_world(point) for point in tangent_points]
    tangent_x, tangent_y = zip(*tangent_world)
    vis.ax.scatter(tangent_x, tangent_y, c="red", s=22, zorder=56)
vis.plot_expand_tree(path_info.get("expand", {}))
vis.show()
vis.close()

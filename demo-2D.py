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

obstacles = [
    (6, 14, 34, 42), (52, 62, 39, 48), (75, 84, 28, 35), (37, 47, 18, 22),
    (69, 72, 91, 97), (13, 17, 10, 16), (72, 79, 13, 22), (41, 48, 79, 87),
    (62, 67, 57, 67), (8, 18, 71, 77), (93, 95, 52, 55), (43, 45, 32, 41),
    (25, 32, 73, 76), (27, 34, 78, 88), (57, 67, 12, 18), (25, 31, 24, 28),
    (20, 23, 5, 9), (85, 94, 83, 92), (76, 79, 81, 90), (32, 39, 3, 8),
    (91, 97, 29, 32), (43, 50, 55, 59), (19, 21, 90, 93), (24, 26, 92, 97),
    (55, 57, 80, 90), (46, 51, 61, 67), (8, 12, 87, 92), (77, 83, 57, 60),
    (61, 65, 88, 90), (89, 93, 2, 12), (43, 52, 95, 98), (22, 30, 58, 60),
    (63, 72, 72, 82), (64, 66, 42, 44), (7, 13, 54, 63), (87, 89, 68, 70),
    (61, 65, 51, 54), (36, 39, 58, 60), (72, 77, 41, 47), (90, 97, 78, 80),
    (2, 10, 18, 24), (43, 47, 44, 50), (51, 53, 72, 75), (14, 19, 26, 30),
    (77, 81, 63, 66), (91, 93, 41, 48), (38, 46, 69, 74), (61, 63, 20, 23),
    (8, 17, 79, 82), (84, 93, 16, 23), (25, 28, 5, 15), (48, 56, 25, 34),
    (63, 65, 33, 35), (46, 52, 10, 13), (4, 10, 27, 31), (82, 88, 42, 52),
    (24, 29, 38, 43), (54, 62, 94, 96), (33, 35, 51, 53), (5, 10, 10, 13),
    (1, 4, 47, 55), (80, 82, 1, 4), (21, 23, 45, 47), (84, 86, 1, 7),
    (50, 52, 83, 86), (53, 55, 50, 53), (35, 37, 95, 97), (33, 40, 27, 35),
    (17, 19, 18, 22), (67, 76, 6, 8), (34, 40, 42, 47), (23, 30, 52, 54),
    (71, 73, 56, 62), (1, 5, 75, 79), (30, 32, 64, 69), (60, 65, 26, 29),
    (18, 20, 32, 34), (3, 9, 2, 4), (57, 61, 2, 6), (91, 93, 68, 72),
]

for x0, x1, y0, y1 in obstacles:
    map_.type_map[x0:x1, y0:y1] = TYPES.OBSTACLE


# map_.inflate_obstacles(radius=3)

start = (5, 5)
goal = (95, 95)

map_.type_map[start] = TYPES.START
map_.type_map[goal] = TYPES.GOAL

planner = RRTStarTangent(map_=map_, start=start, goal=goal)
plan_start_time = time.perf_counter()
path, path_info = planner.plan()
plan_elapsed = time.perf_counter() - plan_start_time

path_length = sum(np.linalg.norm(np.asarray(path[i + 1]) - np.asarray(path[i])) for i in range(len(path) - 1))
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

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer2D

MAP_NAME = "map2D1"


def build_map() -> Grid:
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    # map_.fill_boundary_with_obstacles()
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
    return map_


def main() -> None:
    vis = Visualizer2D()
    vis.plot_grid_map(build_map())
    vis.show()
    vis.close()


if __name__ == "__main__":
    main()

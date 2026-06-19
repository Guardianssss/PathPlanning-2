import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer2D

MAP_NAME = "map2D6"


def build_map() -> Grid:
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    # map_.fill_boundary_with_obstacles()
    # Center square obstacle, side=10
    cx, cy = 50, 50
    half = 10
    map_.type_map[cx - half : cx + half, cy - half : cy + half] = TYPES.OBSTACLE
    return map_


def main() -> None:
    vis = Visualizer2D()
    vis.plot_grid_map(build_map())
    vis.show()
    vis.close()


if __name__ == "__main__":
    main()

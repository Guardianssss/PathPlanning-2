import random
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer3D

MAP_NAME = "map3D1"


def _place_building(
    map_: Grid,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    height: int,
) -> None:
    map_.type_map[x0:x1, y0:y1, 0:height] = TYPES.OBSTACLE


def build_map(seed: int = 0) -> Grid:
    random.seed(seed)
    np.random.seed(seed)

    map_ = Grid(bounds=[[0, 100], [0, 100], [0, 100]], resolution=1.0)

    # Main city blocks: regular street grid with varied tower footprints and heights.
    block_origins = range(10, 90, 16)
    for x_base in block_origins:
        for y_base in block_origins:
            width_x = random.randint(8, 12)
            width_y = random.randint(8, 12)
            x_offset = random.randint(-1, 1)
            y_offset = random.randint(-1, 1)
            x0 = max(4, x_base + x_offset)
            y0 = max(4, y_base + y_offset)
            x1 = min(96, x0 + width_x)
            y1 = min(96, y0 + width_y)
            height = random.randint(32, 88)
            _place_building(map_, x0, x1, y0, y1, height)

            # Add rooftop tower cores on some buildings to create taller landmarks.
            if random.random() < 0.45 and x1 - x0 >= 6 and y1 - y0 >= 6:
                core_wx = random.randint(3, 5)
                core_wy = random.randint(3, 5)
                core_x0 = random.randint(x0 + 1, x1 - core_wx - 1)
                core_y0 = random.randint(y0 + 1, y1 - core_wy - 1)
                core_height = min(99, height + random.randint(8, 18))
                _place_building(
                    map_,
                    core_x0,
                    core_x0 + core_wx,
                    core_y0,
                    core_y0 + core_wy,
                    core_height,
                )

    # A few super-tall signature towers for a stronger skyline.
    landmark_towers = [
        (18, 24, 70, 76, 96),
        (42, 49, 18, 25, 92),
        (58, 65, 56, 63, 98),
        (76, 83, 34, 41, 94),
    ]
    for x0, x1, y0, y1, height in landmark_towers:
        _place_building(map_, x0, x1, y0, y1, height)

    # Keep a couple of broader aerial corridors open through the city.
    map_.type_map[46:54, :, :] = TYPES.FREE
    map_.type_map[:, 46:54, :] = TYPES.FREE

    # Preserve clear launch / destination pockets near two corners.
    map_.type_map[0:18, 0:18, 0:24] = TYPES.FREE
    map_.type_map[82:100, 82:100, 0:24] = TYPES.FREE

    map_.inflate_obstacles(radius=1)
    return map_


def main() -> None:
    vis = Visualizer3D()
    vis.plot_grid_map(build_map())
    vis.show()
    vis.close()


if __name__ == "__main__":
    main()

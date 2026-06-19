import random
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer3D

MAP_NAME = "map3DWind1"


def _place_building(map_: Grid, x0: int, x1: int, y0: int, y1: int, height: int) -> None:
    map_.type_map[x0:x1, y0:y1, 0:height] = TYPES.OBSTACLE


def build_map(seed: int = 0) -> Grid:
    random.seed(seed)
    np.random.seed(seed)

    map_ = Grid(bounds=[[0, 110], [0, 110], [0, 90]], resolution=1.0)

    for x_base in range(8, 96, 16):
        for y_base in range(8, 96, 16):
            width_x = random.randint(8, 12)
            width_y = random.randint(8, 12)
            x0 = max(3, x_base + random.randint(-1, 1))
            y0 = max(3, y_base + random.randint(-1, 1))
            x1 = min(106, x0 + width_x)
            y1 = min(106, y0 + width_y)
            height = random.randint(24, 68)
            _place_building(map_, x0, x1, y0, y1, height)

            if random.random() < 0.35 and x1 - x0 >= 6 and y1 - y0 >= 6:
                core_x0 = random.randint(x0 + 1, x1 - 4)
                core_y0 = random.randint(y0 + 1, y1 - 4)
                _place_building(map_, core_x0, core_x0 + 3, core_y0, core_y0 + 3, min(88, height + 12))

    # Main corridors to preserve baseline reachability.
    map_.type_map[46:58, :, 0:32] = TYPES.FREE
    map_.type_map[:, 46:58, 0:32] = TYPES.FREE
    map_.type_map[0:18, 0:18, 0:24] = TYPES.FREE
    map_.type_map[88:110, 88:110, 0:24] = TYPES.FREE
    map_.type_map[18:38, 82:102, 0:26] = TYPES.FREE

    # A few strong towers near the short center route to make wind-aware avoidance visible.
    landmark_towers = [
        (28, 36, 50, 58, 76),
        (60, 68, 28, 36, 74),
        (70, 78, 62, 70, 78),
    ]
    for tower in landmark_towers:
        _place_building(map_, *tower)

    map_.set_wind_field(
        wind_base=(0.0, 0.0, 0.0),
        reference_altitude=16.0,
        wind_layers=[
            {"bounds": ((40.0, 72.0), (42.0, 64.0), (8.0, 34.0)), "vector": (-4.8, 0.0, 0.0), "label": "Central headwind"},
            {"bounds": ((58.0, 90.0), (28.0, 52.0), (10.0, 38.0)), "vector": (0.0, 3.8, 1.4), "label": "Side/updraft"},
            {"bounds": ((18.0, 40.0), (80.0, 102.0), (8.0, 28.0)), "vector": (1.8, 0.6, 0.0), "label": "Northern assist"},
        ],
        metadata={"default_stride": (10, 10, 8), "default_z_levels": [10, 18, 26], "speed_unit": "m/s"},
    )

    map_.inflate_obstacles(radius=1)
    return map_


def main() -> None:
    vis = Visualizer3D()
    map_ = build_map()
    vis.plot_grid_map(map_)
    vis.plot_wind_field(
        map_,
        stride=tuple(map_.wind_metadata.get("default_stride", (10, 10, 8))),
        z_levels=map_.wind_metadata.get("default_z_levels"),
        scale=4.0,
        map_frame=False,
    )
    vis.plot_wind_layer_boxes(map_)
    vis.show()
    vis.close()


if __name__ == "__main__":
    main()

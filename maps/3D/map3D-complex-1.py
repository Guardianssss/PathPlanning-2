import random
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer3D

MAP_NAME = "map3DComplex1"


def _place_building(map_: Grid, x0: int, x1: int, y0: int, y1: int, height: int) -> None:
    map_.type_map[x0:x1, y0:y1, 0:height] = TYPES.OBSTACLE


def build_map(seed: int = 0) -> Grid:
    random.seed(seed)
    np.random.seed(seed)

    map_ = Grid(bounds=[[0, 120], [0, 120], [0, 100]], resolution=1.0)

    block_origins = range(8, 108, 14)
    for x_base in block_origins:
        for y_base in block_origins:
            width_x = random.randint(7, 11)
            width_y = random.randint(7, 11)
            x0 = max(3, x_base + random.randint(-1, 1))
            y0 = max(3, y_base + random.randint(-1, 1))
            x1 = min(116, x0 + width_x)
            y1 = min(116, y0 + width_y)
            height = random.randint(30, 84)
            _place_building(map_, x0, x1, y0, y1, height)

            if random.random() < 0.55 and x1 - x0 >= 6 and y1 - y0 >= 6:
                tower_x0 = random.randint(x0 + 1, x1 - 4)
                tower_y0 = random.randint(y0 + 1, y1 - 4)
                tower_h = min(99, height + random.randint(10, 20))
                _place_building(map_, tower_x0, tower_x0 + 3, tower_y0, tower_y0 + 3, tower_h)

    landmark_towers = [
        (26, 34, 78, 86, 96),
        (58, 67, 24, 32, 98),
        (80, 88, 58, 66, 94),
        (94, 102, 92, 100, 92),
    ]
    for tower in landmark_towers:
        _place_building(map_, *tower)

    map_.type_map[54:66, :, 0:36] = TYPES.FREE
    map_.type_map[:, 54:66, 0:36] = TYPES.FREE
    map_.type_map[0:20, 0:20, 0:26] = TYPES.FREE
    map_.type_map[96:120, 96:120, 0:26] = TYPES.FREE
    map_.type_map[18:36, 94:112, 0:30] = TYPES.FREE

    map_.set_wind_field(
        wind_base=(1.2, 0.3, 0.0),
        wind_bias=(0.0, 0.0, 0.0),
        reference_altitude=18.0,
        wind_layers=[
            {"bounds": ((54.0, 66.0), (0.0, 119.0), (0.0, 99.0)), "vector": (1.1, -0.2, -0.2), "label": "North-south canyon"},
            {"bounds": ((0.0, 119.0), (54.0, 66.0), (0.0, 99.0)), "vector": (0.2, 1.0, -0.2), "label": "East-west canyon"},
            {"bounds": ((20.0, 44.0), (70.0, 94.0), (12.0, 80.0)), "vector": (-0.6, 0.8, 0.5), "label": "Updraft pocket"},
            {"bounds": ((74.0, 104.0), (40.0, 72.0), (16.0, 84.0)), "vector": (0.5, -0.9, 0.7), "label": "Wake shear"},
        ],
        metadata={"default_stride": (10, 10, 8), "default_z_levels": [12, 22, 32], "speed_unit": "m/s"},
    )

    map_.uav_context = {
        "preferred_corridors": [
            {"bounds": ((54.0, 66.0), (0.0, 119.0), (8.0, 30.0))},
            {"bounds": ((0.0, 119.0), (54.0, 66.0), (8.0, 30.0))},
            {"bounds": ((18.0, 36.0), (94.0, 112.0), (8.0, 28.0))},
        ],
        "safe_regions": [
            {"bounds": ((0.0, 20.0), (0.0, 20.0), (5.0, 24.0))},
            {"bounds": ((96.0, 119.0), (96.0, 119.0), (5.0, 24.0))},
            {"bounds": ((18.0, 36.0), (94.0, 112.0), (8.0, 28.0))},
        ],
        "risk_boxes": [
            {"bounds": ((18.0, 42.0), (70.0, 94.0), (14.0, 86.0)), "risk": 2.4, "kind": "soft"},
            {"bounds": ((72.0, 106.0), (38.0, 74.0), (18.0, 90.0)), "risk": 2.8, "kind": "soft"},
            {"bounds": ((44.0, 52.0), (44.0, 52.0), (0.0, 99.0)), "risk": 0.0, "kind": "hard"},
            {"bounds": ((68.0, 76.0), (68.0, 76.0), (0.0, 99.0)), "risk": 0.0, "kind": "hard"},
        ],
        "dynamic_events": [
            {"trigger_progress": 0.33, "wind_delta": (0.8, 0.5, 0.4), "label": "Approaching frontal gust"},
            {"trigger_progress": 0.66, "wind_delta": (-0.4, 1.0, 0.2), "label": "Street canyon wake shift"},
        ],
    }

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

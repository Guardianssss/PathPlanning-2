import random
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer3D

MAP_NAME = "map3DCBD1"
CBD_CENTER = np.array([50.0, 50.0], dtype=float)
CBD_RADIUS = 38.0


def _place_building(
    map_: Grid,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    height: int,
) -> None:
    map_.type_map[x0:x1, y0:y1, 0:height] = TYPES.OBSTACLE


def _height_from_cbd(x0: int, x1: int, y0: int, y1: int, base_low: int = 14, peak_high: int = 92) -> int:
    center = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5], dtype=float)
    radial_ratio = min(1.0, float(np.linalg.norm(center - CBD_CENTER)) / CBD_RADIUS)
    intensity = (1.0 - radial_ratio) ** 1.4
    height = base_low + intensity * (peak_high - base_low)
    jitter = random.randint(-7, 7)
    return int(np.clip(round(height + jitter), 10, 99))


def build_map(seed: int = 0) -> Grid:
    random.seed(seed)
    np.random.seed(seed)

    map_ = Grid(bounds=[[0, 100], [0, 100], [0, 100]], resolution=1.0)

    block_origins = range(8, 92, 14)
    for x_base in block_origins:
        for y_base in block_origins:
            width_x = random.randint(8, 12)
            width_y = random.randint(8, 12)
            x0 = max(4, x_base + random.randint(-1, 1))
            y0 = max(4, y_base + random.randint(-1, 1))
            x1 = min(96, x0 + width_x)
            y1 = min(96, y0 + width_y)

            height = _height_from_cbd(x0, x1, y0, y1)
            _place_building(map_, x0, x1, y0, y1, height)

            center = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5], dtype=float)
            cbd_strength = (1.0 - min(1.0, float(np.linalg.norm(center - CBD_CENTER)) / CBD_RADIUS)) ** 1.2
            if random.random() < (0.12 + 0.6 * cbd_strength) and x1 - x0 >= 6 and y1 - y0 >= 6:
                core_wx = random.randint(3, 5)
                core_wy = random.randint(3, 5)
                core_x0 = random.randint(x0 + 1, x1 - core_wx - 1)
                core_y0 = random.randint(y0 + 1, y1 - core_wy - 1)
                core_height = min(99, height + random.randint(10, 24))
                _place_building(map_, core_x0, core_x0 + core_wx, core_y0, core_y0 + core_wy, core_height)

    landmark_towers = [
        (45, 52, 44, 51, 99),
        (52, 58, 49, 56, 97),
        (39, 45, 52, 58, 94),
        (56, 62, 40, 46, 95),
    ]
    for x0, x1, y0, y1, height in landmark_towers:
        _place_building(map_, x0, x1, y0, y1, height)

    map_.type_map[46:54, :, :] = TYPES.FREE
    map_.type_map[:, 46:54, :] = TYPES.FREE
    map_.type_map[0:18, 0:18, 0:24] = TYPES.FREE
    map_.type_map[82:100, 82:100, 0:24] = TYPES.FREE

    map_.set_wind_field(
        wind_base=(1.6, 0.5, 0.0),
        reference_altitude=18.0,
        wind_layers=[
            {
                "bounds": ((18.0, 86.0), (18.0, 86.0), (8.0, 34.0)),
                "vector": (0.8, 0.4, 0.0),
                "label": "Broad urban prevailing wind",
            },
            {
                "bounds": ((28.0, 72.0), (22.0, 78.0), (10.0, 38.0)),
                "vector": (-1.2, 0.8, 0.5),
                "label": "CBD gentle deflection",
            },
            {
                "bounds": ((8.0, 92.0), (42.0, 58.0), (8.0, 28.0)),
                "vector": (1.0, 0.0, 0.0),
                "label": "East-west corridor assist",
            },
        ],
        metadata={"default_stride": (14, 14, 10), "default_z_levels": [10, 22, 34], "speed_unit": "m/s"},
    )

    # map_.inflate_obstacles(radius=1)
    return map_


def main() -> None:
    map_ = build_map()
    vis = Visualizer3D(
        cmap_dict={
            TYPES.FREE: "#ffffff",
            TYPES.OBSTACLE: "#808080",
            TYPES.START: "#ff0000",
            TYPES.GOAL: "#1155cc",
            TYPES.INFLATION: "#f6b26b",
            TYPES.EXPAND: "#eeeeee",
            TYPES.CUSTOM: "#bbbbbb",
        }
    )
    vis.plot_grid_map(
        map_,
        alpha_3d={
            TYPES.FREE: 0.0,
            TYPES.OBSTACLE: 1.0,
            TYPES.START: 0.8,
            TYPES.GOAL: 0.8,
            TYPES.INFLATION: 1.0,
            TYPES.EXPAND: 0.01,
            TYPES.CUSTOM: 1.0,
        },
    )
    vis.plot_wind_field(
        map_,
        stride=tuple(map_.wind_metadata.get("default_stride", (10, 10, 8))),
        z_levels=map_.wind_metadata.get("default_z_levels"),
        scale=5.5,
        min_magnitude=0.35,
        opacity=0.58,
        map_frame=False,
    )
    vis.plot_wind_layer_boxes(map_, opacity=0.08, show_labels=False)
    vis.show()
    vis.close()


if __name__ == "__main__":
    main()

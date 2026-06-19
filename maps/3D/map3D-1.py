import random
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer3D

MAP_NAME = "map3D1"
CITY_CORES = (
    np.array([34.0, 58.0], dtype=float),
    np.array([66.0, 38.0], dtype=float),
)
CITY_MAX_RADIUS = 34.0


def _place_building(
    map_: Grid,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    height: int,
) -> None:
    map_.type_map[x0:x1, y0:y1, 0:height] = TYPES.OBSTACLE


def _height_from_center(x0: int, x1: int, y0: int, y1: int, base_low: int = 18, peak_high: int = 88) -> int:
    center = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5], dtype=float)
    core_strengths = [1.0 - min(1.0, float(np.linalg.norm(center - core)) / CITY_MAX_RADIUS) for core in CITY_CORES]
    primary_strength = max(core_strengths)
    secondary_strength = min(core_strengths)
    transition_boost = 0.18 * secondary_strength
    intensity = min(1.0, primary_strength + transition_boost)
    height = base_low + intensity * (peak_high - base_low)
    jitter = random.randint(-8, 8)
    return int(np.clip(round(height + jitter), 12, 98))


def build_map(seed: int = 0) -> Grid:
    random.seed(seed)
    np.random.seed(seed)

    map_ = Grid(bounds=[[0, 100], [0, 100], [0, 100]], resolution=1.0)

    # Main city blocks: dual-core skyline with a transition band between the two centers.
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
            height = _height_from_center(x0, x1, y0, y1)
            _place_building(map_, x0, x1, y0, y1, height)

            # Add more rooftop cores near either core, while keeping a softer transition band.
            center = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5], dtype=float)
            core_strengths = [1.0 - min(1.0, float(np.linalg.norm(center - core)) / CITY_MAX_RADIUS) for core in CITY_CORES]
            center_strength = min(1.0, max(core_strengths) + 0.15 * min(core_strengths))
            if random.random() < (0.18 + 0.42 * center_strength) and x1 - x0 >= 6 and y1 - y0 >= 6:
                core_wx = random.randint(3, 5)
                core_wy = random.randint(3, 5)
                core_x0 = random.randint(x0 + 1, x1 - core_wx - 1)
                core_y0 = random.randint(y0 + 1, y1 - core_wy - 1)
                core_height = min(99, height + random.randint(8, 20))
                _place_building(
                    map_,
                    core_x0,
                    core_x0 + core_wx,
                    core_y0,
                    core_y0 + core_wy,
                    core_height,
                )

    # Signature towers distributed around the two city cores.
    landmark_towers = [
        (28, 35, 62, 69, 95),
        (38, 45, 48, 55, 92),
        (56, 63, 44, 51, 94),
        (66, 73, 30, 37, 97),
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
    vis = Visualizer3D(
        cmap_dict={
            TYPES.FREE: "#ffffff",
            TYPES.OBSTACLE: "#808080",
            TYPES.START: "#ff0000",
            TYPES.GOAL: "#1155cc",
            TYPES.INFLATION: "#d9d9d9",
            TYPES.EXPAND: "#eeeeee",
            TYPES.CUSTOM: "#bbbbbb",
        }
    )
    vis.plot_grid_map(
        build_map(),
        alpha_3d={
            TYPES.FREE: 0.0,
            TYPES.OBSTACLE: 1.0,
            TYPES.START: 0.8,
            TYPES.GOAL: 0.8,
            TYPES.INFLATION: 0.0,
            TYPES.EXPAND: 0.01,
            TYPES.CUSTOM: 1.0,
        },
    )
    vis.show()
    vis.close()


if __name__ == "__main__":
    main()

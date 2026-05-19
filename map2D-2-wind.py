import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer2D

MAP_NAME = "map2D2Wind"


def build_map() -> Grid:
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
    map_.inflate_obstacles(radius=1)
    return map_


def sample_wind_field_2d(grid_map: Grid, stride: int = 8, min_speed: float = 0.15):
    xs = np.arange(4, int(grid_map.bounds[0, 1]) - 3, stride, dtype=float)
    ys = np.arange(4, int(grid_map.bounds[1, 1]) - 3, stride, dtype=float)

    points = []
    vectors = []
    speeds = []

    for x in xs:
        for y in ys:
            point_map = grid_map.world_to_map((x, y), discrete=True)
            if not grid_map.within_bounds(point_map):
                continue
            if grid_map.type_map[point_map] != TYPES.FREE:
                continue

            base = np.array([1.6, 0.2], dtype=float)
            swirl = 1.35 * np.array(
                [
                    np.sin((y - 50.0) / 12.0),
                    np.cos((x - 50.0) / 14.0),
                ],
                dtype=float,
            )
            jet = 1.1 * np.exp(-((x - 52.0) ** 2) / 260.0) * np.array([0.0, 1.0], dtype=float)
            shear = 0.7 * np.exp(-((y - 30.0) ** 2) / 180.0) * np.array([1.0, -0.35], dtype=float)
            vector = base + swirl + jet + shear
            speed = float(np.linalg.norm(vector))
            if speed < min_speed:
                continue

            points.append((x, y))
            vectors.append(vector)
            speeds.append(speed)

    return np.asarray(points, dtype=float), np.asarray(vectors, dtype=float), np.asarray(speeds, dtype=float)


def plot_wind_field_2d(vis: Visualizer2D, grid_map: Grid, stride: int = 8) -> None:
    points, vectors, speeds = sample_wind_field_2d(grid_map, stride=stride)
    if len(points) == 0:
        return

    q = vis.ax.quiver(
        points[:, 0],
        points[:, 1],
        vectors[:, 0],
        vectors[:, 1],
        speeds,
        cmap="viridis",
        angles="xy",
        scale_units="xy",
        scale=0.75,
        width=0.004,
        alpha=0.9,
        zorder=85,
    )
    cbar = vis.fig.colorbar(q, ax=vis.ax, fraction=0.035, pad=0.02)
    cbar.set_label("Wind Speed")


def main() -> None:
    map_ = build_map()
    vis = Visualizer2D()
    vis.plot_grid_map(map_)
    plot_wind_field_2d(vis, map_, stride=8)
    vis.ax.set_title("map2D2 with Wind Disturbance")
    vis.savefig("map2D-2-wind.png", dpi=300, bbox_inches="tight")
    vis.show()
    vis.close()


if __name__ == "__main__":
    main()

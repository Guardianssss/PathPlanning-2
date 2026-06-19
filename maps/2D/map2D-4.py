import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer2D

MAP_NAME = "map2D4"


def build_map() -> Grid:
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    # map_.fill_boundary_with_obstacles()
    obstacles = [
        # Common base (shared with map2D-2/3/5)
        (6, 14, 34, 42), (52, 62, 39, 48), (75, 84, 28, 35), (37, 47, 18, 22),
        (69, 72, 91, 97), (13, 17, 10, 16), (72, 79, 13, 22), (41, 48, 79, 87),
        (62, 67, 57, 67), (8, 18, 71, 77), (93, 95, 52, 55), (43, 45, 32, 41),
        (25, 32, 73, 76), (57, 67, 12, 18), (25, 31, 24, 28), (85, 94, 83, 92),
        (76, 79, 81, 90), (32, 39, 3, 8), (91, 97, 29, 32), (43, 50, 55, 59),
        (19, 21, 90, 93), (55, 57, 80, 90), (8, 12, 87, 92), (44, 48, 68, 72),
        (77, 83, 57, 60), (61, 65, 88, 90), (89, 93, 2, 12), (43, 52, 95, 98),
        (22, 30, 58, 60), (63, 72, 72, 82), (7, 13, 54, 63), (87, 89, 68, 70),
        (36, 39, 58, 60), (72, 77, 41, 47), (14, 19, 26, 30), (91, 93, 41, 48),
        (84, 93, 16, 23), (25, 28, 5, 15), (63, 65, 33, 35), (46, 52, 10, 13),
        (24, 29, 38, 43), (80, 82, 1, 4), (35, 37, 95, 97), (34, 40, 42, 47),
        (23, 30, 52, 54), (71, 73, 56, 62), (30, 32, 64, 69), (60, 65, 26, 29),
        (3, 9, 2, 4), (57, 61, 2, 6),
        # Unique to map2D-4: diagonal corridor blockers and mid-field clusters
        (48, 52, 42, 52),   # center block — forces detour around middle
        (18, 22, 42, 48),   # left-mid cluster
        (78, 84, 48, 55),   # right-mid cluster
        (33, 38, 60, 65),   # mid-left corridor wall
        (58, 63, 68, 74),   # mid-right corridor wall
        (10, 16, 45, 50),   # left passage partial block
        (86, 92, 55, 62),   # right passage partial block
        (42, 46, 12, 16),   # lower mid cluster
        (68, 74, 78, 84),   # upper right cluster
        (15, 20, 82, 86),   # upper left cluster
        (50, 54, 75, 80),   # top center
        (30, 34, 45, 48),   # left-center thin wall
    ]
    for x0, x1, y0, y1 in obstacles:
        map_.type_map[x0:x1, y0:y1] = TYPES.OBSTACLE
    return map_


def main() -> None:
    vis = Visualizer2D()
    vis.plot_grid_map(build_map())
    vis.show()
    vis.close()


if __name__ == "__main__":
    main()

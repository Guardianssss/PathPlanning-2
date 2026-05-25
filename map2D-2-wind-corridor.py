"""
@file: map2D-2-wind-corridor.py
@brief: map2D-2 with obstacle-aware corridor wind field.

Usage:
  python map2D-2-wind-corridor.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, Visualizer2D
from python_motion_planning.common.wind.corridor_wind import generate_corridor_wind

MAP_NAME = "map2D2WindCorridor"


def build_map() -> Grid:
    """Load map2D-2 obstacles, attach obstacle-aware dense wind via Grid API."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("map2D2src", PROJECT_ROOT / "map2D-2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    map_ = mod.build_map()

    wx, wy = generate_corridor_wind(map_, base_wind=(5.0, 0.0))
    map_.set_dense_wind_2d(wx, wy)
    return map_


def main() -> None:
    vis = Visualizer2D()
    map_ = build_map()
    vis.plot_grid_map(map_)

    # Wind quiver
    stride = 5
    pts, vecs, spds = [], [], []
    for y in range(stride // 2, 100, stride):
        for x in range(stride // 2, 100, stride):
            if not map_.is_expandable((x, y)):
                continue
            w = map_.wind_at_point((x, y), map_frame=True)
            s = float(np.linalg.norm(w))
            if s > 0.3:
                world = map_.map_to_world((x, y))
                pts.append(world)
                vecs.append((w[0] / s * 5, w[1] / s * 5))
                spds.append(s)

    import matplotlib.pyplot as plt
    ax = vis.ax
    if pts:
        px = [p[0] for p in pts]; py = [p[1] for p in pts]
        vx = [v[0] for v in vecs]; vy = [v[1] for v in vecs]
        ax.quiver(px, py, vx, vy, spds, cmap="YlOrRd", angles="xy",
                  scale_units="xy", scale=0.15, width=0.004, alpha=0.82, zorder=3,
                  pivot="middle")

    vis.set_title(f"{MAP_NAME} — obstacle-aware corridor wind field")
    vis.savefig(f"{MAP_NAME}.png", dpi=300, bbox_inches="tight")
    vis.show()
    vis.close()


if __name__ == "__main__":
    main()

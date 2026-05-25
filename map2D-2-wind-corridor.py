"""
@file: map2D-2-wind-corridor.py
@brief: map2D-2 with obstacle-aware wind field — corridors get
        channeled, accelerated wind; open areas get uniform base wind.

Usage:
  python map2D-2-wind-corridor.py
"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, sobel

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer2D

MAP_NAME = "map2D2WindCorridor"


def build_map() -> Grid:
    """Load map2D-2 obstacles, attach obstacle-aware wind field."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("map2D2src", PROJECT_ROOT / "map2D-2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    map_ = mod.build_map()

    # Compute wind field
    wx, wy = _compute_corridor_wind(map_)
    _attach_wind(map_, wx, wy)
    return map_


def _compute_corridor_wind(map_, base_wind=(3.0, 1.5), open_threshold=12.0):
    W, H = int(map_.shape[0]), int(map_.shape[1])
    wind_x = np.full((W, H), base_wind[0], dtype=float)
    wind_y = np.full((W, H), base_wind[1], dtype=float)

    obs_mask = np.zeros((W, H), dtype=bool)
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                obs_mask[x, y] = True
    esdf = distance_transform_edt(~obs_mask).astype(float)

    esdf_gx = sobel(esdf, axis=0)
    esdf_gy = sobel(esdf, axis=1)
    esdf_grad_mag = np.sqrt(esdf_gx ** 2 + esdf_gy ** 2) + 1e-6
    corridor_dx = -esdf_gy / esdf_grad_mag
    corridor_dy = esdf_gx / esdf_grad_mag

    base_dir = np.array(base_wind) / (np.linalg.norm(base_wind) + 1e-6)

    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                wind_x[x, y] = 0.0
                wind_y[x, y] = 0.0
                continue
            d = esdf[x, y]
            if d < open_threshold:
                alpha = max(0.0, 1.0 - d / open_threshold)
                speed_boost = 1.0 + 2.0 * alpha
                cdir = np.array([corridor_dx[x, y], corridor_dy[x, y]])
                cdir /= (np.linalg.norm(cdir) + 1e-6)
                if np.dot(cdir, base_dir) < 0:
                    cdir = -cdir
                blended = alpha * cdir + (1.0 - alpha) * base_dir
                blended /= (np.linalg.norm(blended) + 1e-6)
                wind_x[x, y] = blended[0] * np.linalg.norm(base_wind) * speed_boost
                wind_y[x, y] = blended[1] * np.linalg.norm(base_wind) * speed_boost

    wind_x = gaussian_filter(wind_x, sigma=0.8)
    wind_y = gaussian_filter(wind_y, sigma=0.8)
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                wind_x[x, y] = 0.0
                wind_y[x, y] = 0.0
    return wind_x, wind_y


def _attach_wind(map_, wx, wy):
    """Attach wind field as duck-typed attributes + store arrays for fast lookup."""
    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray((0.0, 0.0), dtype=float)
    map_.wind2d_layers = []  # not used; fast lookup via _wind_x/_wind_y
    map_.wind2d_metadata = {"default_stride": 10, "speed_unit": "m/s"}
    # Store dense arrays for O(1) wind query
    map_._wind_x = wx
    map_._wind_y = wy


def main() -> None:
    vis = Visualizer2D()
    map_ = build_map()
    vis.plot_grid_map(map_)

    # Wind quiver
    wx, wy = map_._wind_x, map_._wind_y
    stride = 5
    pts, vecs, spds = [], [], []
    for y in range(stride // 2, 100, stride):
        for x in range(stride // 2, 100, stride):
            if not map_.is_expandable((x, y)):
                continue
            s = np.sqrt(wx[x, y] ** 2 + wy[x, y] ** 2)
            if s > 0.3:
                world = map_.map_to_world((x, y))
                pts.append(world)
                vecs.append((wx[x, y] / s * 5, wy[x, y] / s * 5))
                spds.append(s)
    # Simple quiver via matplotlib overlay
    import matplotlib.pyplot as plt
    ax = vis.ax
    if pts:
        px = [p[0] for p in pts]; py = [p[1] for p in pts]
        vx = [v[0] for v in vecs]; vy = [v[1] for v in vecs]
        ax.quiver(px, py, vx, vy, spds, cmap="YlOrRd", angles="xy",
                  scale_units="xy", scale=0.15, width=0.004, alpha=0.82, zorder=3,
                  pivot="middle")

    vis.set_title(f"{MAP_NAME} — obstacle-aware wind field")
    vis.savefig(f"{MAP_NAME}.png", dpi=300, bbox_inches="tight")
    vis.show()
    vis.close()


if __name__ == "__main__":
    main()

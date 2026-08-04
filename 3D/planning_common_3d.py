"""Shared map construction and evaluation helpers for 3D experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.uav_energy_3d import DEFAULT_UAV_ENERGY_MODEL_3D

GRID_BOUNDS = [[155.0, 255.0], [155.0, 255.0], [0.0, 100.0]]
GRID_RESOLUTION = 1.0


def build_cfd_grid_map(buildings: list, wind_npy_path: Path) -> Grid:
    """Build the canonical 100 m CFD grid used by datasets and benchmarks.

    Fluent wind fields may contain NaNs inside solid building cells.  The
    geometry mask is therefore constructed before the wind field is loaded,
    non-finite values outside that exact mask are rejected, and solid-cell
    values are replaced by zero before the field is attached to the map.
    """
    map_ = Grid(bounds=GRID_BOUNDS, resolution=GRID_RESOLUTION)
    width, depth, height = map_.shape
    model_x = GRID_BOUNDS[0][0] + np.arange(width) * GRID_RESOLUTION
    model_z = GRID_BOUNDS[1][0] + np.arange(depth) * GRID_RESOLUTION
    model_y = GRID_BOUNDS[2][0] + np.arange(height) * GRID_RESOLUTION
    x_col = model_x[:, None, None]
    z_col = model_z[None, :, None]
    y_col = model_y[None, None, :]
    obstacle_mask = np.zeros(map_.shape, dtype=bool)
    for building in buildings:
        center_x, center_z = float(building["x"]), float(building["z"])
        building_width = float(building["width"])
        building_depth = float(building["depth"])
        building_height = float(building["height"])
        obstacle_mask |= (
            (np.abs(x_col - center_x) <= building_width / 2.0)
            & (np.abs(z_col - center_z) <= building_depth / 2.0)
            & (y_col >= 0.0)
            & (y_col <= building_height)
        )
    map_.type_map.data[obstacle_mask] = TYPES.OBSTACLE
    map_.inflate_obstacles(radius=1)

    wind_model = np.load(wind_npy_path)
    expected_shape = (width, depth, height, 3)
    if wind_model.shape != expected_shape:
        raise ValueError(
            f"Wind field shape mismatch for {Path(wind_npy_path).name}: "
            f"{wind_model.shape} != {expected_shape}"
        )
    wind_model = np.asarray(wind_model, dtype=np.float32)
    wind_grid = wind_model.transpose(0, 2, 1, 3).copy()
    wind_grid[..., [0, 1, 2]] = wind_grid[..., [0, 2, 1]]
    nonfinite = ~np.isfinite(wind_grid).all(axis=-1)
    unexpected = nonfinite & ~obstacle_mask
    if np.any(unexpected):
        raise ValueError(
            f"{Path(wind_npy_path).name} contains {int(unexpected.sum())} "
            "non-finite cells outside the building mask"
        )
    wind_grid = np.where(np.isfinite(wind_grid), wind_grid, 0.0)
    wind_grid[obstacle_mask] = 0.0
    map_.set_dense_wind_3d(wind_grid)
    return map_


def compute_energy_3d(path, map_) -> float:
    return DEFAULT_UAV_ENERGY_MODEL_3D.path_energy(path, map_)


__all__ = [
    "GRID_BOUNDS",
    "GRID_RESOLUTION",
    "build_cfd_grid_map",
    "compute_energy_3d",
]

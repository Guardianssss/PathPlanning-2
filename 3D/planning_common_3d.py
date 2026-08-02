"""Shared constants and independent evaluation helpers for 3D experiments."""

from python_motion_planning.common.wind.uav_energy_3d import DEFAULT_UAV_ENERGY_MODEL_3D

GRID_BOUNDS = [[155.0, 255.0], [155.0, 255.0], [0.0, 100.0]]
GRID_RESOLUTION = 1.0


def compute_energy_3d(path, map_) -> float:
    return DEFAULT_UAV_ENERGY_MODEL_3D.path_energy(path, map_)


__all__ = ["GRID_BOUNDS", "GRID_RESOLUTION", "compute_energy_3d"]

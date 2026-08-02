"""Shared constants and evaluation helpers for 3D planning experiments."""

from python_motion_planning.common.wind.uav_energy_3d import (
    DEFAULT_UAV_ENERGY_MODEL_3D,
)


GRID_BOUNDS = [[155.0, 255.0], [155.0, 255.0], [0.0, 100.0]]
GRID_RESOLUTION = 1.0


def compute_energy_3d(path, map_) -> float:
    """Evaluate a start-to-goal path with the shared UAV energy model."""
    return DEFAULT_UAV_ENERGY_MODEL_3D.path_energy(path, map_)


def simplify_path_3d(path, map_=None):
    """Remove collinear points; retained only as a diagnostic helper."""
    if len(path) <= 2:
        return path
    result = [path[0]]
    for index in range(1, len(path) - 1):
        previous = tuple(path[index][axis] - path[index - 1][axis] for axis in range(3))
        following = tuple(path[index + 1][axis] - path[index][axis] for axis in range(3))
        if previous != following:
            result.append(path[index])
    result.append(path[-1])
    return result


__all__ = ["GRID_BOUNDS", "GRID_RESOLUTION", "compute_energy_3d", "simplify_path_3d"]

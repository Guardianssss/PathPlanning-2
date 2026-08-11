"""Shared I/O, map construction and evaluation helpers for the 2D pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from python_motion_planning.common import Grid, TYPES  # noqa: E402
from python_motion_planning.common.wind.uav_energy_2d import (  # noqa: E402
    DEFAULT_UAV_ENERGY_MODEL_2D,
)

SLICE_FORMAT_VERSION = "fluent_fixed_altitude_2d_v1"
AXIS_MAPPING = {
    "coordinates": "Fluent(X,Y,Z)->Grid(X,Z,Y)",
    "vectors": "Fluent(vx,vy,vz)->Grid(vx,vz,vy)",
    "horizontal_wind": ["fluent_vx", "fluent_vz"],
}


def scalar_value(array, default=None):
    value = np.asarray(array)
    if value.size == 0:
        return default
    item = value.reshape(-1)[0]
    return item.item() if hasattr(item, "item") else item


def load_slice(path: str | Path) -> dict:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        required = {"obstacle_map", "wind_x", "wind_y", "valid_mask"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{path} is missing required arrays: {sorted(missing)}")
        result = {name: np.asarray(data[name]).copy() for name in data.files}
    shape = result["obstacle_map"].shape
    for name in ("wind_x", "wind_y", "valid_mask"):
        if result[name].shape != shape:
            raise ValueError(f"{path}: {name} shape does not match obstacle_map.")
    valid = result["valid_mask"].astype(bool)
    if not np.isfinite(result["wind_x"][valid]).all() or not np.isfinite(result["wind_y"][valid]).all():
        raise ValueError(f"{path}: non-finite wind exists in valid fluid cells.")
    return result


def build_grid_from_slice(slice_or_path, inflation_radius: float = 1.0) -> Grid:
    data = load_slice(slice_or_path) if isinstance(slice_or_path, (str, Path)) else slice_or_path
    obstacle = np.asarray(data["obstacle_map"], dtype=bool) | ~np.asarray(data["valid_mask"], dtype=bool)
    resolution = float(scalar_value(data.get("resolution_m", 1.0), 1.0))
    width, height = obstacle.shape
    bounds = np.asarray(data.get("bounds", [[0.0, width * resolution], [0.0, height * resolution]]), dtype=float)
    if bounds.shape != (2, 2):
        raise ValueError("Slice bounds must have shape (2, 2).")
    type_map = np.zeros(obstacle.shape, dtype=np.int8)
    type_map[obstacle] = TYPES.OBSTACLE
    map_ = Grid(bounds=bounds, resolution=resolution, type_map=type_map)
    if inflation_radius > 0:
        map_.inflate_obstacles(inflation_radius)
    else:
        map_.update_esdf()
    wind_x = np.where(obstacle, 0.0, np.asarray(data["wind_x"], dtype=float))
    wind_y = np.where(obstacle, 0.0, np.asarray(data["wind_y"], dtype=float))
    map_.set_dense_wind_2d(wind_x, wind_y)
    map_.wind_metadata = {
        "geometry_id": str(scalar_value(data.get("geometry_id", "unknown"))),
        "case_id": str(scalar_value(data.get("case_id", "unknown"))),
        "slice_altitude_m": float(scalar_value(data.get("slice_altitude_m", 0.0), 0.0)),
        "axis_mapping": AXIS_MAPPING,
    }
    return map_


def save_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def compute_energy_2d(path, map_) -> float:
    return DEFAULT_UAV_ENERGY_MODEL_2D.path_energy(path, map_)


def path_length_2d(path, map_) -> float:
    points = list(path)
    return float(sum(
        np.linalg.norm(np.asarray(points[index + 1], dtype=float) - points[index])
        * map_.resolution
        for index in range(len(points) - 1)
    ))


def free_cells(map_: Grid, clearance: float = 0.0) -> np.ndarray:
    mask = (
        (map_.type_map.data != TYPES.OBSTACLE)
        & (map_.type_map.data != TYPES.INFLATION)
    )
    if clearance > 0:
        mask &= map_.esdf >= clearance
    return np.argwhere(mask)


__all__ = [
    "PROJECT_ROOT",
    "SRC_ROOT",
    "SLICE_FORMAT_VERSION",
    "AXIS_MAPPING",
    "load_slice",
    "build_grid_from_slice",
    "compute_energy_2d",
    "path_length_2d",
    "free_cells",
    "save_json",
    "scalar_value",
]

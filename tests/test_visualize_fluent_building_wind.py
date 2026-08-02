"""Tests for the Fluent wind visualization input adapter."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


MODULE_PATH = Path(__file__).parents[1] / "3D" / "visualize_fluent_building_wind.py"
SPEC = importlib.util.spec_from_file_location("visualize_fluent_building_wind", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
visualizer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = visualizer
SPEC.loader.exec_module(visualizer)


def test_parse_tagged_wind_case() -> None:
    case = visualizer.parse_wind_case(Path("building_dense_0012__u8.npy"))
    assert case.geometry_id == "building_dense_0012"
    assert case.family == "dense"
    assert case.index == 12
    assert case.wind_speed == 8.0


def test_resolve_wind_directory_and_prefer_npy(tmp_path: Path) -> None:
    npy = tmp_path / "building_sparse_0003__u5.npy"
    npz = tmp_path / "building_sparse_0003__u5.npz"
    npy.touch()
    npz.touch()

    assert visualizer.resolve_wind_path(
        str(tmp_path), None, "sparse", 3, 5.0
    ) == npy
    assert visualizer.resolve_wind_path(
        str(tmp_path), "building_sparse_0003__u5", None, None, None
    ) == npy


def test_resolve_tagged_metadata_automatically(tmp_path: Path) -> None:
    metadata = tmp_path / "geometry_normal" / "building_normal_0007.json"
    metadata.parent.mkdir()
    metadata.write_text(json.dumps({"buildings": []}), encoding="utf-8")
    case = visualizer.parse_wind_case(Path("building_normal_0007__u2.npy"))

    assert visualizer.resolve_metadata_path(case, None, tmp_path, None) == metadata


def test_building_mask_matches_model_axis_nan_mask() -> None:
    building = visualizer.Building(x=156.0, z=156.0, width=2.0, depth=2.0, height=2.0)
    grid = visualizer.build_grid_from_buildings([building])
    grid_mask = grid.type_map.data == visualizer.TYPES.OBSTACLE

    model_mask = np.zeros((100, 100, 100), dtype=bool)
    model_mask[0:3, 0:3, 0:3] = True  # model axes X, Y(up), Z
    np.testing.assert_array_equal(grid_mask, model_mask.transpose(0, 2, 1))


def test_load_new_npz_validates_axes_and_preserves_nan(tmp_path: Path) -> None:
    wind = np.ones((100, 100, 100, 3), dtype=np.float32)
    wind[0, 0, 0] = np.nan
    path = tmp_path / "building_sparse_0000__u5.npz"
    np.savez(
        path,
        wind=wind,
        mask=np.isnan(wind[..., 0]),
        xi=np.arange(155.0, 255.0),
        yi=np.arange(0.0, 100.0),
        zi=np.arange(155.0, 255.0),
    )

    loaded = visualizer.load_wind_npy(path)
    assert loaded.shape == (100, 100, 100, 3)
    assert loaded.dtype == np.float32
    assert np.isnan(loaded[0, 0, 0]).all()


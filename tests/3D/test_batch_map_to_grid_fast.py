"""Tests for 3D/batch_map_to_grid_fast.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from batch_map_to_grid_fast import (
    Building,
    DomainBounds,
    InterpolationConfig,
    _build_config_from_args,
    _build_obstacle_mask,
    _build_target_grid,
    _compute_grid_dimensions,
    _detect_csv_format,
    _linear_interpolate_velocity,
    _load_metadata_buildings,
    _read_csv_velocity,
    _worker,
    map_velocity_to_grid,
)


@pytest.fixture
def tmp_workdir(tmp_path: Path) -> Path:
    """Return a temporary working directory."""
    return tmp_path


@pytest.fixture
def sample_csv(tmp_workdir: Path) -> Path:
    """Create a sample Fluent-style CSV with a simple wind field."""
    rng = np.random.default_rng(42)
    n = 500
    df = pd.DataFrame(
        {
            "x-coordinate": rng.uniform(150.0, 260.0, n),
            "y-coordinate": rng.uniform(-5.0, 105.0, n),
            "z-coordinate": rng.uniform(150.0, 260.0, n),
            "x-velocity": rng.uniform(-1.0, 1.0, n),
            "y-velocity": rng.uniform(0.0, 3.0, n),
            "z-velocity": rng.uniform(-1.0, 1.0, n),
        }
    )
    csv_path = tmp_workdir / "building_0000.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def metadata_json(tmp_workdir: Path) -> Path:
    """Create a sample metadata.json with two buildings."""
    meta = {
        "buildings": [
            {"x": 200.0, "z": 200.0, "width": 10.0, "depth": 10.0, "height": 30.0},
            {"x": 220.0, "z": 220.0, "width": 8.0, "depth": 8.0, "height": 50.0},
        ]
    }
    json_path = tmp_workdir / "building_0000.json"
    json_path.write_text(json.dumps(meta), encoding="utf-8")
    return json_path


class TestDomainBounds:
    """Tests for DomainBounds dataclass."""

    def test_as_tuple(self) -> None:
        bounds = DomainBounds(0.0, 10.0, 0.0, 20.0, 0.0, 30.0)
        assert bounds.as_tuple() == ((0.0, 10.0), (0.0, 20.0), (0.0, 30.0))


class TestInterpolationConfig:
    """Tests for InterpolationConfig dataclass."""

    def test_bounds_properties(self) -> None:
        bounds = DomainBounds(155.0, 255.0, 0.0, 100.0, 155.0, 255.0)
        config = InterpolationConfig(bounds=bounds)
        assert config.x_bounds == (155.0, 255.0)
        assert config.y_bounds == (0.0, 100.0)
        assert config.z_bounds == (155.0, 255.0)


class TestCsvFormatDetection:
    """Tests for CSV format auto-detection."""

    def test_standard_format(self) -> None:
        df = pd.DataFrame(
            {"x": [1.0], "y": [2.0], "z": [3.0], "vx": [0.1], "vy": [0.2], "vz": [0.3]}
        )
        coord_cols, velocity_cols = _detect_csv_format(df)
        assert coord_cols == ["x", "y", "z"]
        assert velocity_cols == ["vx", "vy", "vz"]

    def test_fluent_format(self) -> None:
        df = pd.DataFrame(
            {
                "x-coordinate": [1.0],
                "y-coordinate": [2.0],
                "z-coordinate": [3.0],
                "x-velocity": [0.1],
                "y-velocity": [0.2],
                "z-velocity": [0.3],
            }
        )
        coord_cols, velocity_cols = _detect_csv_format(df)
        assert coord_cols == ["x-coordinate", "y-coordinate", "z-coordinate"]
        assert velocity_cols == ["x-velocity", "y-velocity", "z-velocity"]

    def test_fluent_with_cellnumber(self) -> None:
        df = pd.DataFrame(
            {
                "cellnumber": [1],
                "x-coordinate": [1.0],
                "y-coordinate": [2.0],
                "z-coordinate": [3.0],
                "x-velocity": [0.1],
                "y-velocity": [0.2],
                "z-velocity": [0.3],
            }
        )
        coord_cols, velocity_cols = _detect_csv_format(df)
        assert coord_cols == ["x-coordinate", "y-coordinate", "z-coordinate"]
        assert velocity_cols == ["x-velocity", "y-velocity", "z-velocity"]

    def test_unknown_columns_raises(self) -> None:
        df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
        with pytest.raises(ValueError, match="无法识别的 CSV 列"):
            _detect_csv_format(df)


class TestReadCsvVelocity:
    """Tests for CSV velocity reading."""

    def test_read_standard_csv(self, tmp_workdir: Path) -> None:
        df = pd.DataFrame(
            {
                "x": [1.0, 2.0],
                "y": [2.0, 3.0],
                "z": [3.0, 4.0],
                "vx": [0.1, 0.2],
                "vy": [0.2, 0.3],
                "vz": [0.3, 0.4],
            }
        )
        csv_path = tmp_workdir / "standard.csv"
        df.to_csv(csv_path, index=False)

        coords, velocities = _read_csv_velocity(csv_path)
        assert coords.shape == (2, 3)
        assert velocities.shape == (2, 3)
        np.testing.assert_array_equal(coords[:, 0], np.array([1.0, 2.0]))
        np.testing.assert_array_equal(velocities[:, 0], np.array([0.1, 0.2]))


class TestGridDimensions:
    """Tests for grid dimension computation."""

    def test_grid_size_overrides_resolution(self) -> None:
        bounds = DomainBounds(0.0, 10.0, 0.0, 10.0, 0.0, 10.0)
        nx, ny, nz = _compute_grid_dimensions(bounds, grid_size=20, resolution=None)
        assert (nx, ny, nz) == (20, 20, 20)

    def test_resolution_based(self) -> None:
        bounds = DomainBounds(0.0, 10.0, 0.0, 20.0, 0.0, 30.0)
        nx, ny, nz = _compute_grid_dimensions(bounds, grid_size=None, resolution=1.0)
        assert (nx, ny, nz) == (10, 20, 30)

    def test_missing_both_raises(self) -> None:
        bounds = DomainBounds(0.0, 10.0, 0.0, 10.0, 0.0, 10.0)
        with pytest.raises(ValueError, match="必须指定 grid_size 或 resolution"):
            _compute_grid_dimensions(bounds, grid_size=None, resolution=None)


class TestTargetGrid:
    """Tests for target grid construction."""

    def test_default_cube_grid(self) -> None:
        bounds = DomainBounds(155.0, 255.0, 0.0, 100.0, 155.0, 255.0)
        xi, yi, zi, xi_grid, yi_grid, zi_grid = _build_target_grid(
            bounds, grid_size=100, resolution=None
        )
        assert len(xi) == len(yi) == len(zi) == 100
        assert xi_grid.shape == (100, 100, 100)
        assert xi[0] == pytest.approx(155.0)
        assert xi[-1] == pytest.approx(255.0)


class TestLinearInterpolation:
    """Tests for linear velocity interpolation."""

    def test_constant_field(self) -> None:
        coords = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
        velocities = np.array([[1.0, 2.0, 3.0]] * 4)

        x = np.linspace(0.0, 10.0, 5)
        y = np.linspace(0.0, 10.0, 5)
        z = np.linspace(0.0, 10.0, 5)
        xi_grid, yi_grid, zi_grid = np.meshgrid(x, y, z, indexing="ij")

        wind = _linear_interpolate_velocity(coords, velocities, xi_grid, yi_grid, zi_grid)
        assert wind.shape == (5, 5, 5, 3)
        np.testing.assert_allclose(wind[..., 0], 1.0, atol=1e-10)
        np.testing.assert_allclose(wind[..., 1], 2.0, atol=1e-10)
        np.testing.assert_allclose(wind[..., 2], 3.0, atol=1e-10)


class TestBuilding:
    """Tests for Building dataclass."""

    def test_contains(self) -> None:
        building = Building(x=200.0, z=200.0, width=10.0, depth=10.0, height=30.0)
        assert building.contains(200.0, 15.0, 200.0)
        assert not building.contains(200.0, 35.0, 200.0)
        assert not building.contains(210.0, 15.0, 200.0)


class TestObstacleMask:
    """Tests for obstacle mask generation."""

    def test_single_building_mask(self) -> None:
        building = Building(x=5.0, z=5.0, width=2.0, depth=2.0, height=3.0)
        xi = np.arange(0.0, 10.0, 1.0)
        yi = np.arange(0.0, 10.0, 1.0)
        zi = np.arange(0.0, 10.0, 1.0)

        mask = _build_obstacle_mask([building], xi, yi, zi)
        assert mask is not None
        assert mask.dtype == bool
        assert mask.shape == (len(xi), len(yi), len(zi))
        # Building occupies x in [4,6], z in [4,6], y in [0,3]
        assert mask[4, 0, 4]
        assert mask[5, 2, 5]
        assert not mask[0, 0, 0]
        assert not mask[4, 5, 4]

    def test_empty_buildings_returns_none(self) -> None:
        xi = yi = zi = np.linspace(0.0, 10.0, 5)
        assert _build_obstacle_mask([], xi, yi, zi) is None
        assert _build_obstacle_mask(None, xi, yi, zi) is None


class TestMetadataLoading:
    """Tests for metadata.json loading."""

    def test_load_buildings(self, tmp_workdir: Path, metadata_json: Path) -> None:
        csv_path = tmp_workdir / "building_0000.csv"
        buildings = _load_metadata_buildings(csv_path, tmp_workdir)
        assert buildings is not None
        assert len(buildings) == 2
        assert buildings[0].x == 200.0

    def test_missing_metadata(self, tmp_workdir: Path) -> None:
        csv_path = tmp_workdir / "missing.csv"
        csv_path.write_text("x,y,z,vx,vy,vz\n1,2,3,0,0,0\n")
        assert _load_metadata_buildings(csv_path, None) is None


class TestMapVelocityToGrid:
    """Integration tests for the full mapping pipeline."""

    def test_full_pipeline(self, tmp_workdir: Path, sample_csv: Path, metadata_json: Path) -> None:
        bounds = DomainBounds(155.0, 255.0, 0.0, 100.0, 155.0, 255.0)
        config = InterpolationConfig(bounds=bounds, grid_size=20, metadata_dir=tmp_workdir)
        output_npy = tmp_workdir / "out.npy"

        success = map_velocity_to_grid(sample_csv, output_npy, config)
        assert success
        assert output_npy.exists()

        wind = np.load(output_npy)
        assert wind.shape == (20, 20, 20, 3)

        npz_path = tmp_workdir / "out.npz"
        assert npz_path.exists()
        data = np.load(npz_path)
        assert "wind" in data
        assert "mask" in data
        assert data["mask"].shape == (20, 20, 20)

    def test_no_metadata_still_saves(self, tmp_workdir: Path, sample_csv: Path) -> None:
        bounds = DomainBounds(155.0, 255.0, 0.0, 100.0, 155.0, 255.0)
        config = InterpolationConfig(bounds=bounds, grid_size=10, save_npz=False)
        output_npy = tmp_workdir / "out2.npy"

        success = map_velocity_to_grid(sample_csv, output_npy, config)
        assert success
        assert output_npy.exists()
        npz_path = tmp_workdir / "out2.npz"
        assert not npz_path.exists()

    def test_invalid_csv(self, tmp_workdir: Path) -> None:
        bad_csv = tmp_workdir / "bad.csv"
        bad_csv.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
        bounds = DomainBounds(0.0, 10.0, 0.0, 10.0, 0.0, 10.0)
        config = InterpolationConfig(bounds=bounds, grid_size=5)
        output_npy = tmp_workdir / "out3.npy"

        success = map_velocity_to_grid(bad_csv, output_npy, config)
        assert not success


class TestWorker:
    """Tests for multiprocessing worker wrapper."""

    def test_worker_success(self, tmp_workdir: Path, sample_csv: Path, metadata_json: Path) -> None:
        bounds = DomainBounds(155.0, 255.0, 0.0, 100.0, 155.0, 255.0)
        config = InterpolationConfig(bounds=bounds, grid_size=10, metadata_dir=tmp_workdir)
        output_npy = tmp_workdir / "worker_out.npy"
        name, success, err = _worker((sample_csv, output_npy, config))
        assert name == sample_csv.name
        assert success
        assert err is None
        assert output_npy.exists()

    def test_worker_failure(self, tmp_workdir: Path) -> None:
        bad_csv = tmp_workdir / "bad.csv"
        bad_csv.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
        bounds = DomainBounds(0.0, 10.0, 0.0, 10.0, 0.0, 10.0)
        config = InterpolationConfig(bounds=bounds, grid_size=5)
        output_npy = tmp_workdir / "worker_fail.npy"
        name, success, err = _worker((bad_csv, output_npy, config))
        assert name == bad_csv.name
        assert not success
        assert err is None  # map_velocity_to_grid catches and returns False


class TestBuildConfigFromArgs:
    """Tests for _build_config_from_args."""

    def test_config_from_args(self) -> None:
        class Args:
            x_bounds = [155.0, 255.0]
            y_bounds = [0.0, 100.0]
            z_bounds = [155.0, 255.0]
            grid_size = 100
            resolution = None
            metadata_dir = None
            no_npz = False

        config = _build_config_from_args(Args())
        assert config.grid_size == 100
        assert config.save_npz
        assert config.bounds.x_min == 155.0

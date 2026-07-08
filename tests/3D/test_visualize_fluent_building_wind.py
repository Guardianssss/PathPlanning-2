"""Tests for 3D/visualize_fluent_building_wind.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from visualize_fluent_building_wind import (
    GRID_BOUNDS,
    Building,
    GenerationParams,
    _build_generation_params,
    _parse_args,
    build_grid_from_buildings,
    generate_buildings,
    load_buildings_for_dsco,
    load_buildings_from_json,
    load_wind_npy,
    transform_wind_to_grid,
)


@pytest.fixture
def rng() -> np.random.Generator:
    """Return a fixed random number generator."""
    return np.random.default_rng(42)


class TestGridBounds:
    """Tests for grid bounds constants."""

    def test_bounds(self) -> None:
        assert GRID_BOUNDS == [[155.0, 255.0], [155.0, 255.0], [0.0, 100.0]]


class TestGenerationParams:
    """Tests for GenerationParams dataclass."""

    def test_defaults(self) -> None:
        params = GenerationParams()
        assert params.seed == 42
        assert params.count_range == (20, 50)
        assert params.area_size == 90.0
        assert params.min_gap == 6.0
        assert params.domain_x == 410.0
        assert params.upstream == 160.0


class TestGenerateBuildings:
    """Tests for generate_buildings."""

    def test_count_in_range(self, rng: np.random.Generator) -> None:
        params = GenerationParams(count_range=(5, 5), domain_x=100.0, upstream=10.0, area_size=80.0)
        buildings = generate_buildings(rng, params)
        assert len(buildings) == 5

    def test_buildings_within_area(self, rng: np.random.Generator) -> None:
        params = GenerationParams(count_range=(5, 5), domain_x=100.0, upstream=10.0, area_size=80.0)
        buildings = generate_buildings(rng, params)
        for b in buildings:
            assert 10.0 <= b.x <= 90.0
            assert 10.0 <= b.z <= 90.0
            assert 2.0 <= b.width <= 20.0
            assert 2.0 <= b.depth <= 20.0
            assert 5.0 <= b.height <= 80.0


class TestLoadBuildingsFromJson:
    """Tests for load_buildings_from_json."""

    def test_load_existing(self, tmp_path: Path) -> None:
        dsco_path = tmp_path / "building_0000.dsco"
        meta = {
            "buildings": [{"x": 200.0, "z": 200.0, "width": 10.0, "depth": 10.0, "height": 30.0}]
        }
        json_path = tmp_path / "building_0000.json"
        json_path.write_text(json.dumps(meta), encoding="utf-8")

        buildings = load_buildings_from_json(dsco_path)
        assert buildings is not None
        assert len(buildings) == 1
        assert buildings[0].x == 200.0

    def test_missing_returns_none(self, tmp_path: Path) -> None:
        dsco_path = tmp_path / "missing.dsco"
        assert load_buildings_from_json(dsco_path) is None


class TestLoadBuildingsForDsco:
    """Tests for load_buildings_for_dsco."""

    def test_valid_filename(self, tmp_path: Path) -> None:
        dsco_path = tmp_path / "building_0000.dsco"
        params = GenerationParams(count_range=(3, 3), area_size=80.0)
        buildings = load_buildings_for_dsco(dsco_path, params)
        assert len(buildings) == 3

    def test_invalid_filename(self, tmp_path: Path) -> None:
        dsco_path = tmp_path / "invalid.dsco"
        params = GenerationParams()
        with pytest.raises(ValueError, match="无法从文件名"):
            load_buildings_for_dsco(dsco_path, params)


class TestTransformWindToGrid:
    """Tests for transform_wind_to_grid."""

    def test_axis_permutation(self) -> None:
        wind_model = np.zeros((3, 4, 5, 3), dtype=np.float32)
        wind_model[1, 2, 3, 0] = 1.0  # vx
        wind_model[1, 2, 3, 1] = 2.0  # vy
        wind_model[1, 2, 3, 2] = 3.0  # vz

        wind_grid = transform_wind_to_grid(wind_model)
        assert wind_grid.shape == (3, 5, 4, 3)

        # model(X=1, Y=2, Z=3) -> grid(X=1, Z=2, Y=3)
        # grid index [1, 3, 2]
        np.testing.assert_allclose(wind_grid[1, 3, 2], [1.0, 3.0, 2.0])

    def test_constant_field(self) -> None:
        wind_model = np.ones((10, 10, 10, 3), dtype=np.float32)
        wind_grid = transform_wind_to_grid(wind_model)
        np.testing.assert_array_equal(wind_grid, wind_model)


class TestBuilding:
    """Tests for Building dataclass."""

    def test_creation(self) -> None:
        b = Building(x=1.0, z=2.0, width=3.0, depth=4.0, height=5.0)
        assert b.x == 1.0
        assert b.z == 2.0


class TestParseArgs:
    """Tests for CLI argument parsing."""

    def test_parse_args_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "sys.argv",
            [
                "visualize_fluent_building_wind.py",
                "--dsco",
                "foo.dsco",
                "--wind-npy",
                "wind.npy",
            ],
        )
        args = _parse_args()
        assert args.dsco == "foo.dsco"
        assert args.wind_npy == "wind.npy"
        assert args.seed == 42

    def test_parse_args_custom(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "sys.argv",
            [
                "visualize_fluent_building_wind.py",
                "--dsco",
                "foo.dsco",
                "--wind-npy",
                "wind.npy",
                "--seed",
                "123",
                "--slice-z",
                "50",
            ],
        )
        args = _parse_args()
        assert args.seed == 123
        assert args.slice_z == 50.0


class TestBuildGenerationParams:
    """Tests for _build_generation_params."""

    def test_from_args(self) -> None:
        class Args:
            seed = 123
            buildings = [10, 20]
            area_size = 80.0
            min_gap = 5.0
            domain_x = 500.0
            upstream = 200.0

        params = _build_generation_params(Args())
        assert params.seed == 123
        assert params.count_range == (10, 20)
        assert params.area_size == 80.0
        assert params.domain_x == 500.0


class TestBuildGridFromBuildings:
    """Tests for build_grid_from_buildings."""

    def test_build_grid_marks_obstacles(self, rng: np.random.Generator) -> None:
        params = GenerationParams(
            count_range=(3, 3), area_size=80.0, domain_x=410.0, upstream=160.0
        )
        buildings = generate_buildings(rng, params)
        grid_map = build_grid_from_buildings(buildings)
        assert grid_map.shape == (100, 100, 100)
        assert np.any(grid_map.type_map.data == 1)  # at least some obstacles


class TestLoadWindNpy:
    """Tests for load_wind_npy."""

    def test_load_and_transform(self, tmp_path: Path) -> None:
        wind_model = np.ones((100, 100, 100, 3), dtype=np.float32)
        npy_path = tmp_path / "wind.npy"
        np.save(npy_path, wind_model)

        wind_grid = load_wind_npy(npy_path)
        assert wind_grid.shape == (100, 100, 100, 3)
        np.testing.assert_allclose(wind_grid[..., 0], 1.0, atol=1e-6)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_wind_npy(tmp_path / "missing.npy")

    def test_shape_mismatch(self, tmp_path: Path) -> None:
        wind_model = np.ones((10, 10, 10, 3), dtype=np.float32)
        npy_path = tmp_path / "wind.npy"
        np.save(npy_path, wind_model)

        with pytest.raises(ValueError, match="风场 shape 不匹配"):
            load_wind_npy(npy_path)

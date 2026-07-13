"""Tests for 3D/batch_generate_geometry.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from batch_generate_geometry import (
    Building,
    BuildingDistribution,
    DomainConfig,
    _distance_between_buildings,
    _generate_building_candidate,
    _parse_args,
    generate_buildings,
    save_buildings_metadata,
)


@pytest.fixture
def rng() -> np.random.Generator:
    """Return a fixed random number generator."""
    return np.random.default_rng(42)


class TestDomainConfig:
    """Tests for DomainConfig dataclass."""

    def test_default_values(self) -> None:
        domain = DomainConfig()
        assert domain.domain_x == 410.0
        assert domain.domain_y == 240.0
        assert domain.domain_z == 490.0
        assert domain.upstream == 160.0

    def test_validation_negative_dimension(self) -> None:
        with pytest.raises(ValueError, match="Domain dimensions must be positive"):
            DomainConfig(domain_x=-1.0)

    def test_validation_upstream_out_of_range(self) -> None:
        with pytest.raises(ValueError, match="upstream must be in"):
            DomainConfig(upstream=700.0)


class TestBuildingDistribution:
    """Tests for BuildingDistribution dataclass."""

    def test_default_values(self) -> None:
        dist = BuildingDistribution()
        assert dist.count_range == (20, 50)
        assert dist.area_size == 90.0
        assert dist.min_gap == 6.0

    def test_validation_count_range(self) -> None:
        with pytest.raises(ValueError, match=r"count_range\[0\] must not exceed"):
            BuildingDistribution(count_range=(50, 20))

    def test_validation_area_size(self) -> None:
        with pytest.raises(ValueError, match="area_size must be positive"):
            BuildingDistribution(area_size=0.0)

    def test_validation_min_gap(self) -> None:
        with pytest.raises(ValueError, match="min_gap must be non-negative"):
            BuildingDistribution(min_gap=-1.0)


class TestBuilding:
    """Tests for Building dataclass."""

    def test_to_dict(self) -> None:
        building = Building(x=1.0, z=2.0, width=3.0, depth=4.0, height=5.0)
        assert building.to_dict() == {
            "x": 1.0,
            "z": 2.0,
            "width": 3.0,
            "depth": 4.0,
            "height": 5.0,
        }


class TestDistanceBetweenBuildings:
    """Tests for _distance_between_buildings."""

    def test_overlapping(self) -> None:
        a = Building(x=0.0, z=0.0, width=4.0, depth=4.0, height=10.0)
        b = Building(x=0.0, z=0.0, width=4.0, depth=4.0, height=10.0)
        assert _distance_between_buildings(a, b) == pytest.approx(0.0)

    def test_separated(self) -> None:
        a = Building(x=0.0, z=0.0, width=4.0, depth=4.0, height=10.0)
        b = Building(x=10.0, z=0.0, width=4.0, depth=4.0, height=10.0)
        # dx = 10 - (4+4)/2 = 6, dz = 0 -> distance = 6
        assert _distance_between_buildings(a, b) == pytest.approx(6.0)

    def test_diagonal(self) -> None:
        a = Building(x=0.0, z=0.0, width=4.0, depth=4.0, height=10.0)
        b = Building(x=10.0, z=10.0, width=4.0, depth=4.0, height=10.0)
        # dx = 6, dz = 6 -> distance = sqrt(72)
        assert _distance_between_buildings(a, b) == pytest.approx(np.sqrt(72.0))


class TestGenerateBuildingCandidate:
    """Tests for _generate_building_candidate."""

    def test_candidate_in_bounds(self, rng: np.random.Generator) -> None:
        building = _generate_building_candidate(rng, 0.0, 100.0, 0.0, 100.0)
        assert 0.0 <= building.x <= 100.0
        assert 0.0 <= building.z <= 100.0
        assert 2.0 <= building.width <= 20.0
        assert 2.0 <= building.depth <= 20.0
        assert 5.0 <= building.height <= 80.0


class TestGenerateBuildings:
    """Tests for generate_buildings."""

    def test_count_in_range(self, rng: np.random.Generator) -> None:
        domain = DomainConfig(domain_x=100.0, domain_y=50.0, domain_z=200.0, upstream=10.0)
        distribution = BuildingDistribution(count_range=(5, 5), area_size=80.0, min_gap=2.0)
        buildings = generate_buildings(rng, distribution, domain)
        assert len(buildings) == 5

    def test_min_gap_respected(self, rng: np.random.Generator) -> None:
        domain = DomainConfig(domain_x=100.0, domain_y=50.0, domain_z=200.0, upstream=10.0)
        distribution = BuildingDistribution(count_range=(10, 10), area_size=80.0, min_gap=5.0)
        buildings = generate_buildings(rng, distribution, domain)
        for i in range(len(buildings)):
            for j in range(i + 1, len(buildings)):
                assert _distance_between_buildings(buildings[i], buildings[j]) >= 5.0

    def test_buildings_within_area(self, rng: np.random.Generator) -> None:
        domain = DomainConfig(domain_x=100.0, domain_y=50.0, domain_z=200.0, upstream=10.0)
        distribution = BuildingDistribution(count_range=(5, 5), area_size=80.0, min_gap=2.0)
        buildings = generate_buildings(rng, distribution, domain)
        for b in buildings:
            assert 10.0 <= b.x <= 90.0
            assert 10.0 <= b.z <= 90.0


class TestSaveBuildingsMetadata:
    """Tests for save_buildings_metadata."""

    def test_save_and_load(self, tmp_path: Path, rng: np.random.Generator) -> None:
        domain = DomainConfig()
        distribution = BuildingDistribution(count_range=(1, 1), area_size=90.0)
        buildings = generate_buildings(rng, distribution, domain)
        dsco_path = tmp_path / "building_0000.dsco"

        save_buildings_metadata(buildings, dsco_path, 0, 42, distribution, domain)

        json_path = tmp_path / "building_0000.json"
        assert json_path.exists()
        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert data["index"] == 0
        assert data["generation_params"]["seed"] == 42
        assert len(data["buildings"]) == len(buildings)

    def test_save_failure_prints_warning(
        self, tmp_path: Path, rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        domain = DomainConfig()
        distribution = BuildingDistribution(count_range=(1, 1), area_size=90.0)
        buildings = generate_buildings(rng, distribution, domain)
        dsco_path = tmp_path / "building_0000.dsco"

        def _raise(*args, **kwargs):
            raise OSError("write failed")

        monkeypatch.setattr(Path, "write_text", _raise)
        save_buildings_metadata(buildings, dsco_path, 0, 42, distribution, domain)


class TestParseArgs:
    """Tests for CLI argument parsing."""

    def test_parse_args_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "sys.argv",
            ["batch_generate_geometry.py"],
        )
        args = _parse_args()
        assert args.count == 30
        assert args.domain_x == 410.0
        assert args.upstream == 160.0

    def test_parse_args_custom(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "sys.argv",
            [
                "batch_generate_geometry.py",
                "--count",
                "10",
                "--domain-x",
                "500",
                "--upstream",
                "200",
            ],
        )
        args = _parse_args()
        assert args.count == 10
        assert args.domain_x == 500.0
        assert args.upstream == 200.0

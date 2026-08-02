"""Tests for the Fluent-to-grid mapper."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


MODULE_PATH = Path(__file__).parents[1] / "3D" / "batch_map_to_grid_fast.py"
SPEC = importlib.util.spec_from_file_location("batch_map_to_grid_fast", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
mapper = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = mapper
SPEC.loader.exec_module(mapper)


def test_default_grid_is_exactly_one_metre_and_upper_exclusive() -> None:
    bounds = mapper.DomainBounds(155.0, 255.0, 0.0, 100.0, 155.0, 255.0)
    xi, yi, zi, targets = mapper._build_target_grid(bounds, 100, None)

    assert targets.shape == (1_000_000, 3)
    np.testing.assert_array_equal(xi, np.arange(155.0, 255.0))
    np.testing.assert_array_equal(yi, np.arange(0.0, 100.0))
    np.testing.assert_array_equal(zi, np.arange(155.0, 255.0))


def test_resolution_takes_priority_and_requires_exact_division() -> None:
    bounds = mapper.DomainBounds(0.0, 4.0, 0.0, 2.0, 0.0, 6.0)
    assert mapper._compute_grid_dimensions(bounds, 100, 0.5) == (8, 4, 12)

    bad_bounds = mapper.DomainBounds(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    try:
        mapper._compute_grid_dimensions(bad_bounds, None, 0.3)
    except ValueError as exc:
        assert "不能被分辨率" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("non-divisible resolution should fail")


def test_linear_spatial_plan_reproduces_affine_velocity() -> None:
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )
    targets = np.array([[0.25, 0.5, 0.75], [0.8, 0.2, 0.4]])
    velocities = np.column_stack(
        (coords[:, 0] + 2 * coords[:, 1], coords[:, 2] - coords[:, 0], coords.sum(axis=1))
    )
    plan = mapper._build_linear_plan(coords, targets, (1, 1, 2), 10, 1)
    actual = plan.apply(velocities, "float64").reshape(2, 3)
    expected = np.column_stack(
        (
            targets[:, 0] + 2 * targets[:, 1],
            targets[:, 2] - targets[:, 0],
            targets.sum(axis=1),
        )
    )
    np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_idw_returns_exact_source_values_at_matching_points() -> None:
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    velocities = np.arange(12, dtype=float).reshape(4, 3)
    plan = mapper._build_tree_plan(coords, coords, (1, 1, 4), "idw", 4, 2.0, 2, 1)
    actual = plan.apply(velocities, "float64").reshape(4, 3)
    np.testing.assert_array_equal(actual, velocities)


def test_tagged_metadata_is_discovered_automatically(tmp_path: Path) -> None:
    batch_dir = tmp_path / "fluent_batch"
    results_dir = batch_dir / "results"
    metadata_dir = batch_dir / "geometry_sparse"
    results_dir.mkdir(parents=True)
    metadata_dir.mkdir()
    csv_path = results_dir / "building_sparse_0011__u8.csv"
    csv_path.touch()
    metadata_path = metadata_dir / "building_sparse_0011.json"
    metadata_path.write_text(
        json.dumps(
            {"buildings": [{"x": 10, "z": 20, "width": 4, "depth": 6, "height": 8}]}
        ),
        encoding="utf-8",
    )

    case = mapper._parse_case(csv_path)
    assert case is not None
    buildings, found_path = mapper._load_metadata_buildings(
        case,
        mapper.InterpolationConfig(mapper.DomainBounds(0, 100, 0, 100, 0, 100)),
    )
    assert found_path == metadata_path
    assert buildings == [mapper.Building(10, 20, 4, 6, 8)]


def test_case_selector_supports_family_index_speed_and_velocity_qc(tmp_path: Path) -> None:
    results = tmp_path / "results"
    qc_dir = results / "qc"
    qc_dir.mkdir(parents=True)
    selected_csv = results / "building_dense_0003__u5.csv"
    rejected_csv = results / "building_sparse_0003__u5.csv"
    selected_csv.touch()
    rejected_csv.touch()
    qc = {
        "export": {"row_count": 10, "finite_fraction": 1.0},
        "mass_balance": {"available": True, "relative_error": 0.0001},
        "residual_history": {
            "available": True,
            "threshold": 0.001,
            "final": {
                "residuals": {
                    "x_velocity": 1e-5,
                    "y_velocity": 1e-5,
                    "z_velocity": 1e-5,
                }
            },
        },
        "quality_control": {"thresholds": {"max_relative_mass_imbalance": 0.01}},
    }
    (qc_dir / f"{selected_csv.stem}.json").write_text(json.dumps(qc), encoding="utf-8")

    cases, counters = mapper._select_cases(
        results, ["dense"], 3, 3, [5.0], "velocity-usable"
    )
    assert [case.path for case in cases] == [selected_csv]
    assert counters["selected"] == 1

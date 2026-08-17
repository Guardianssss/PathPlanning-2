"""Input discovery and reproducibility tests for the 3D dataset generator."""

from __future__ import annotations

import importlib.util
import csv
import json
from pathlib import Path
import sys

import numpy as np


MODULE_PATH = Path(__file__).parents[1] / "3D" / "generate_dataset_3d.py"
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location("generate_dataset_3d", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
generator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = generator
SPEC.loader.exec_module(generator)


def _write_usable_qc(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "export": {"row_count": 10, "finite_fraction": 1.0},
                "mass_balance": {"available": True, "relative_error": 1e-4},
                "residual_history": {
                    "available": True,
                    "threshold": 1e-3,
                    "final": {
                        "residuals": {
                            "x_velocity": 1e-5,
                            "y_velocity": 1e-5,
                            "z_velocity": 1e-5,
                        }
                    },
                },
                "quality_control": {
                    "thresholds": {"max_relative_mass_imbalance": 0.01}
                },
            }
        ),
        encoding="utf-8",
    )


def test_stable_case_seed_is_repeatable_and_case_specific() -> None:
    first = generator._stable_case_seed(42, "building_sparse_0001__u2")
    assert first == generator._stable_case_seed(42, "building_sparse_0001__u2")
    assert first != generator._stable_case_seed(42, "building_sparse_0001__u5")


def test_discovery_matches_tagged_geometry_and_velocity_qc(tmp_path: Path) -> None:
    wind_dir = tmp_path / "wind_fields"
    geometry_dir = tmp_path / "geometry_sparse"
    qc_dir = tmp_path / "results" / "qc"
    wind_dir.mkdir()
    geometry_dir.mkdir()
    geometry = geometry_dir / "building_sparse_0004.json"
    geometry.write_text(json.dumps({"buildings": [{"x": 1}]}), encoding="utf-8")
    for speed in (2, 5, 8):
        wind = wind_dir / f"building_sparse_0004__u{speed}.npy"
        wind.touch()
        _write_usable_qc(qc_dir / f"{wind.stem}.json")

    cases, counters = generator.discover_dataset_cases(
        tmp_path,
        wind_dir,
        (),
        ["sparse"],
        [2.0, 5.0, 8.0],
        4,
        4,
        "velocity-usable",
    )
    assert len(cases) == 3
    assert {case.wind_speed for case in cases} == {2.0, 5.0, 8.0}
    assert all(case.geometry_path == geometry for case in cases)
    assert counters["selected"] == 3


def test_geometry_selection_preserves_all_winds_and_balances_families() -> None:
    cases = []
    for family in ("sparse", "normal", "dense"):
        for index in range(2):
            geometry_id = f"building_{family}_{index:04d}"
            for speed in (2.0, 5.0, 8.0):
                cases.append(
                    generator.DatasetCase(
                        Path(f"{geometry_id}.json"),
                        Path(f"{geometry_id}__u{speed:g}.npy"),
                        f"{geometry_id}__u{speed:g}",
                        geometry_id,
                        family,
                        index,
                        speed,
                    )
                )
    selected = generator.select_geometry_groups(cases, 3)
    assert len(selected) == 9
    assert {case.family for case in selected} == {"sparse", "normal", "dense"}
    assert all(
        len([case for case in selected if case.geometry_id == geometry_id]) == 3
        for geometry_id in {case.geometry_id for case in selected}
    )


def test_incomplete_wind_groups_are_removed_as_a_unit() -> None:
    geometry_id = "building_sparse_0000"
    cases = [
        generator.DatasetCase(
            Path(), Path(), f"{geometry_id}__u{speed:g}", geometry_id,
            "sparse", 0, speed,
        )
        for speed in (2.0, 5.0)
    ]
    filtered, incomplete = generator.filter_complete_wind_groups(
        cases, [2.0, 5.0, 8.0]
    )
    assert filtered == []
    assert incomplete == {geometry_id}


def test_validation_split_never_separates_winds_of_same_geometry() -> None:
    cases = []
    for index in range(10):
        geometry_id = f"building_dense_{index:04d}"
        for speed in (2.0, 5.0, 8.0):
            cases.append(
                generator.DatasetCase(
                    Path(), Path(), f"{geometry_id}__u{speed:g}", geometry_id,
                    "dense", index, speed,
                )
            )
    validation = generator.validation_geometry_ids(cases, 0.2, 42)
    assert len(validation) == 2
    assert all(
        all((case.geometry_id in validation) == (other.geometry_id in validation)
            for other in cases if other.geometry_id == case.geometry_id)
        for case in cases
    )


def test_build_map_accepts_new_float32_nan_obstacle_field(tmp_path: Path) -> None:
    building = {"x": 156.0, "z": 156.0, "width": 2.0, "depth": 2.0, "height": 2.0}
    wind = np.ones((100, 100, 100, 3), dtype=np.float32)
    wind[0:3, 0:3, 0:3] = np.nan
    wind_path = tmp_path / "building_sparse_0000__u5.npy"
    np.save(wind_path, wind)

    grid = generator.build_map([building], wind_path)
    assert np.isfinite(grid._dense_wind_3d).all()
    assert np.count_nonzero(grid.type_map.data == generator.TYPES.OBSTACLE) == 27


def test_quality_thresholds_and_ratio_rounding() -> None:
    assert generator.classify_quality(0.0049, 0.005, 0.02) == "neutral"
    assert generator.classify_quality(0.005, 0.005, 0.02) == "weak"
    assert generator.classify_quality(0.02, 0.005, 0.02) == "strong"
    assert generator.ratio_targets(8, (0.25, 0.30, 0.45)) == {
        "neutral": 2,
        "weak": 2,
        "strong": 4,
    }
    totals = {quality: 0 for quality in generator.QUALITY_CLASSES}
    for index in range(1000):
        targets = generator.ratio_targets(
            8, (0.25, 0.30, 0.45), allocation_key=f"case-{index}"
        )
        for quality, count in targets.items():
            totals[quality] += count
    assert totals["neutral"] == 2000
    assert abs(totals["weak"] / 8000 - 0.30) < 0.02
    assert abs(totals["strong"] / 8000 - 0.45) < 0.02


def test_quality_selector_keeps_endpoint_pairs_across_winds() -> None:
    case_ids = ["building_sparse_0000__u2", "building_sparse_0000__u5"]
    candidates = []
    for index, quality in enumerate(
        ["neutral", "neutral", "weak", "weak", "strong", "strong", "strong", "strong"]
    ):
        candidates.append({
            case_id: {
                "pair_id": f"pair-{index}",
                "quality_class": quality,
                "energy_saving_ratio": index / 100,
            }
            for case_id in case_ids
        })
    selected = generator.select_paired_candidates(
        candidates, case_ids, 8, (0.25, 0.30, 0.45), "stratified"
    )
    assert len(selected) == 8
    assert all(
        candidate[case_ids[0]]["pair_id"] == candidate[case_ids[1]]["pair_id"]
        for candidate in selected
    )
    for case_id in case_ids:
        counts = {
            quality: sum(
                candidate[case_id]["quality_class"] == quality
                for candidate in selected
            )
            for quality in generator.QUALITY_CLASSES
        }
        assert counts == {"neutral": 2, "weak": 2, "strong": 4}


def _minimal_scenario(case_id: str, pair_id: str = "pair-0") -> dict:
    return {
        "map_name": case_id,
        "geometry_id": "building_dense_0001",
        "mesh_family": "dense",
        "wind_speed_mps": 5.0,
        "pair_id": pair_id,
        "label": "diag",
        "start": [1, 2, 3],
        "goal": [4, 5, 6],
        "teacher_energy": 12.3456789,
        "distance_path_energy": 13.456789,
        "energy_saving_ratio": 0.082568,
        "path_identical": False,
        "path_jaccard": 0.25,
        "path_max_deviation": 4.5,
        "quality_class": "strong",
        "split": "train",
    }


def test_summary_is_rebuilt_from_existing_scenario_payload(tmp_path: Path) -> None:
    scenario_path = tmp_path / "building_dense_0001__u5.npz"
    np.savez_compressed(
        scenario_path,
        scenarios=np.asarray(
            [_minimal_scenario(scenario_path.stem)], dtype=object
        ),
    )

    rows = generator._summary_rows_from_scenario_file(
        scenario_path, expected_case_id=scenario_path.stem
    )

    assert rows[0]["map"] == scenario_path.stem
    assert rows[0]["mesh_family"] == "dense"
    assert rows[0]["teacher_energy"] == "12.345679"


def test_summary_writer_replaces_stale_csv_atomically(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.csv"
    summary_path.write_text("map,mesh_family\nstale,sparse\n", encoding="utf-8")
    rows = [
        generator._scenario_summary_row(
            _minimal_scenario("building_dense_0001__u5", pair_id)
        )
        for pair_id in ("pair-1", "pair-0")
    ]

    generator._write_summary_csv(summary_path, rows)

    with summary_path.open(newline="", encoding="utf-8-sig") as stream:
        saved = list(csv.DictReader(stream))
    assert [row["pair_id"] for row in saved] == ["pair-0", "pair-1"]
    assert {row["mesh_family"] for row in saved} == {"dense"}
    assert not summary_path.with_suffix(".csv.tmp").exists()

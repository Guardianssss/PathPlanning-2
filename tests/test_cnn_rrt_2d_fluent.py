from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "2D"))
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from extract_fluent_slices_2d import (  # noqa: E402
    extract_case,
    fluent_array_to_grid,
    interpolate_height_slice,
    obstacle_slice_from_buildings,
)
from energy_dijkstra_teacher_2d import EnergyAStarTeacher2D  # noqa: E402
from python_motion_planning.common import Grid  # noqa: E402
from python_motion_planning.common.wind.uav_energy_2d import UAV2DEnergyModel  # noqa: E402
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_2d import (  # noqa: E402
    CHANNEL_NAMES,
    FEATURE_VERSION,
    PatchFeatureExtractor2D,
)


def make_open_map(size=30, wind=(0.0, 0.0)):
    map_ = Grid(bounds=[[0, size], [0, size]], resolution=1.0)
    map_.set_dense_wind_2d(
        np.full(map_.shape, wind[0], dtype=float),
        np.full(map_.shape, wind[1], dtype=float),
    )
    map_.update_esdf()
    return map_


def test_fluent_axis_mapping_and_height_interpolation():
    model = np.zeros((4, 3, 5, 3), dtype=float)
    model[..., 0] = 1.0
    model[..., 1] = 2.0
    model[..., 2] = 3.0
    grid = fluent_array_to_grid(model)
    assert grid.shape == (4, 5, 3, 3)
    assert np.all(grid[..., 0] == 1.0)  # Fluent +X -> Grid +x
    assert np.all(grid[..., 1] == 3.0)  # Fluent +Z -> Grid +y
    assert np.all(grid[..., 2] == 2.0)  # Fluent +Y remains vertical

    ramp = np.zeros((2, 2, 3, 1), dtype=float)
    ramp[:, :, 1] = 10.0
    ramp[:, :, 2] = 20.0
    assert np.allclose(interpolate_height_slice(ramp, 1.5, 0.0, 1.0), 15.0)


def test_building_is_free_only_above_roof():
    buildings = [{"x": 5, "z": 5, "width": 4, "depth": 4, "height": 10}]
    below = obstacle_slice_from_buildings(buildings, (12, 12), 9.0, (0, 12), (0, 12), 1.0)
    above = obstacle_slice_from_buildings(buildings, (12, 12), 11.0, (0, 12), (0, 12), 1.0)
    assert below[5, 5]
    assert not above.any()


def test_extraction_masks_solids_before_replacing_nan(tmp_path):
    wind = np.zeros((6, 5, 3, 3), dtype=np.float32)
    wind[..., 0] = 1.0
    occupancy = np.zeros(wind.shape[:3], dtype=np.uint8)
    occupancy[2, 2, :] = 1
    wind[2, 2, :, :] = np.nan
    source = tmp_path / "city__u1.npz"
    np.savez_compressed(
        source,
        wind_grid=wind,
        occupancy_3d=occupancy,
        geometry_id=np.asarray("city"),
        case_id=np.asarray("city__u1"),
        resolution_m=np.asarray(1.0),
    )
    written = extract_case(
        source,
        [1.0],
        tmp_path / "slices",
        [],
        1.0,
        (0.0, 6.0),
        (0.0, 5.0),
        0.0,
    )
    with np.load(written[0], allow_pickle=False) as data:
        assert data["obstacle_map"][2, 2] == 1
        assert data["valid_mask"][2, 2] == 0
        assert data["wind_x"][2, 2] == 0.0
        assert np.isfinite(data["wind_x"]).all()


def test_batch_map_npz_sidecar_is_supported(tmp_path):
    wind = np.zeros((4, 3, 5, 3), dtype=np.float32)  # Fluent X,Y,Z
    wind[..., 0], wind[..., 1], wind[..., 2] = 1.0, 2.0, 3.0
    mask = np.zeros(wind.shape[:3], dtype=np.uint8)
    mask[1, :, 2] = 1
    wind[mask.astype(bool)] = np.nan
    source = tmp_path / "city__u2.npz"
    np.savez_compressed(
        source,
        wind=wind,
        mask=mask,
        xi=np.arange(4.0),
        yi=np.arange(3.0),
        zi=np.arange(5.0),
    )
    destination = extract_case(
        source, [1.0], tmp_path / "out", [], 99.0,
        (99.0, 100.0), (99.0, 100.0), 99.0,
    )[0]
    with np.load(destination, allow_pickle=False) as data:
        assert data["wind_x"].shape == (4, 5)
        assert np.all(data["wind_x"][data["valid_mask"].astype(bool)] == 1.0)
        assert np.all(data["wind_y"][data["valid_mask"].astype(bool)] == 3.0)
        assert data["vertical_wind"][0, 0] == 2.0
        assert data["obstacle_map"][1, 2] == 1
        assert np.allclose(data["bounds"], ((0.0, 4.0), (0.0, 5.0)))


def test_family_geometry_directory_is_discovered_for_npy(tmp_path):
    batch = tmp_path / "fluent_batch"
    wind_dir = batch / "wind_fields"
    metadata_dir = batch / "geometry_dense"
    wind_dir.mkdir(parents=True)
    metadata_dir.mkdir()
    wind = np.zeros((8, 4, 8, 3), dtype=np.float32)
    wind[..., 0] = 2.0
    # Building covers x/z 2..4 and all tested heights; mirror Fluent solid NaNs.
    wind[2:5, :, 2:5, :] = np.nan
    source = wind_dir / "building_dense_0000__u2.npy"
    np.save(source, wind)
    (metadata_dir / "building_dense_0000.json").write_text(
        '{"buildings":[{"x":3,"z":3,"width":2,"depth":2,"height":10}]}',
        encoding="utf-8",
    )
    destination = extract_case(
        source, [2.0], tmp_path / "out", [], 1.0,
        (0.0, 8.0), (0.0, 8.0), 0.0,
    )[0]
    with np.load(destination, allow_pickle=False) as data:
        assert data["obstacle_map"][3, 3] == 1
        assert data["valid_mask"][3, 3] == 0
        assert data["valid_mask"][0, 0] == 1


def test_tailwind_energy_order_and_teacher_consistency():
    model = UAV2DEnergyModel()
    calm_map = make_open_map()
    tail_map = make_open_map(wind=(3.0, 0.0))
    start, goal = (2, 2), (25, 2)
    calm = model.edge_energy(start, goal, calm_map)
    tail = model.edge_energy(start, goal, tail_map)
    head = model.edge_energy(goal, start, tail_map)
    assert tail < calm < head

    path, info = EnergyAStarTeacher2D(map_=tail_map, start=(2, 2), goal=(25, 25)).plan()
    assert info["success"]
    assert info["cost"] == pytest.approx(model.path_energy(path, tail_map), rel=1e-10)


def test_energy_uses_physical_grid_resolution():
    coarse = Grid(bounds=[[0, 20], [0, 20]], resolution=2.0)
    coarse.set_dense_wind_2d(np.zeros(coarse.shape), np.zeros(coarse.shape))
    fine = make_open_map(size=20)
    model = UAV2DEnergyModel()
    assert model.edge_energy((0, 0), (5, 0), coarse) == pytest.approx(
        model.edge_energy((0, 0), (10, 0), fine)
    )


def test_feature_contract_is_finite_in_zero_wind():
    map_ = make_open_map()
    extractor = PatchFeatureExtractor2D(patch_size=9, wind_reference_speed=15.0)
    features = extractor.build_full_features(map_, (2, 2), (25, 25))
    assert features.shape == (len(CHANNEL_NAMES), *map_.shape)
    assert np.isfinite(features).all()
    assert np.all(features[2:5] == 0.0)
    assert extractor.feature_config["feature_version"] == FEATURE_VERSION


def test_checkpoint_contract_and_seeded_planner_are_reproducible(tmp_path):
    torch = pytest.importorskip("torch")
    from python_motion_planning.path_planner.sample_search.nn_sampling_patch_2d import (
        PatchCNN2D,
        load_patch_cnn_checkpoint,
    )
    from python_motion_planning.path_planner.sample_search.rrt_star_cnn_2d_fluent import (
        CNNRRTStar2DFluent,
        GlobalNeuralRRTStar2D,
    )

    map_ = make_open_map()
    extractor = PatchFeatureExtractor2D(9, 15.0)
    checkpoint = tmp_path / "model.pt"
    model = PatchCNN2D(len(CHANNEL_NAMES), 9)
    torch.save({"state_dict": model.state_dict(), "model_config": extractor.feature_config}, checkpoint)
    _, _, config = load_patch_cnn_checkpoint(checkpoint)
    assert config["feature_version"] == FEATURE_VERSION

    kwargs = dict(
        model_path=checkpoint,
        map_=map_,
        start=(2, 2),
        goal=(25, 25),
        max_dist=5,
        max_sample_step=300,
        use_faiss=False,
        seed=17,
    )
    path_a, info_a = CNNRRTStar2DFluent(**kwargs).plan()
    path_b, info_b = CNNRRTStar2DFluent(**kwargs).plan()
    assert info_a["success"] and info_b["success"]
    assert path_a == path_b
    assert info_a["first_success_step"] == info_b["first_success_step"]

    global_baseline = GlobalNeuralRRTStar2D(**kwargs, n_candidates=8)
    assert global_baseline.goal_sample_rate == 0.0
    assert global_baseline.cnn_rate == global_baseline.global_rate == 0.5
    assert global_baseline.frontier_rate == 0.0
    assert global_baseline.candidate_queue_size == 1
    assert len(global_baseline._build_candidate_pool()) == 8

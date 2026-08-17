from __future__ import annotations

import sys
import importlib.util
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(ROOT / "3D"))

from energy_dijkstra_teacher_3d import EnergyDijkstraTeacher3D
from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.uav_energy_3d import DEFAULT_UAV_ENERGY_MODEL_3D
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    ARCHITECTURE_NAMES,
    CHANNEL_NAMES,
    FEATURE_VERSION,
    NO_WIND_CHANNELS,
    N_CHANNELS,
    PatchCNN3D,
    PatchFeatureExtractor3D,
    build_patch_cnn_3d,
    load_patch_cnn_checkpoint,
)
from python_motion_planning.path_planner.sample_search.rrt_star_cnn_3d import CNNRRTStar3D

TRAIN_SPEC = importlib.util.spec_from_file_location(
    "train_patch_cnn_3d", ROOT / "3D" / "train_patch_cnn_3d.py"
)
TRAIN_MODULE = importlib.util.module_from_spec(TRAIN_SPEC)
TRAIN_SPEC.loader.exec_module(TRAIN_MODULE)


def make_map(size=9, wind=(0.0, 0.0, 0.0)):
    map_ = Grid(bounds=[[0, size], [0, size], [0, size]], resolution=1)
    dense = np.zeros((*map_.shape, 3), dtype=np.float64)
    dense[...] = wind
    map_.set_dense_wind_3d(dense)
    map_.update_esdf()
    return map_


def test_climb_energy_is_physical_and_directional():
    map_ = make_map()
    model = DEFAULT_UAV_ENERGY_MODEL_3D
    climb = model.edge_components((1, 1, 1), (2, 1, 2), map_)
    descent = model.edge_components((2, 1, 2), (1, 1, 1), map_)
    assert climb["climb_energy"] == pytest.approx(
        model.mass_kg * model.gravity_m_s2 / model.climb_efficiency
    )
    assert descent["climb_energy"] == 0.0
    assert climb["energy"] > descent["energy"]


def test_dijkstra_reports_exact_reconstructed_energy_and_avoids_corner_cutting():
    map_ = make_map(6)
    map_.type_map[1, 0, 0] = TYPES.OBSTACLE
    map_.update_esdf()
    planner = EnergyDijkstraTeacher3D(
        map_=map_, start=(0, 0, 0), goal=(2, 2, 2), diagonal=True
    )
    path, info = planner.plan()
    assert info["success"]
    assert path[1] != (1, 1, 1)
    assert info["cost"] == pytest.approx(
        DEFAULT_UAV_ENERGY_MODEL_3D.path_energy(path, map_), rel=1e-10
    )
    assert info["optimality_scope"] == "finite_directed_26_neighbor_grid_graph"


def test_12_channel_semantics_and_patch_shape():
    map_ = make_map(9, wind=(15.0, 0.0, 0.0))
    extractor = PatchFeatureExtractor3D(patch_size=9, wind_reference_speed=15.0)
    features = extractor.build_full_features(map_, (1, 4, 4), (8, 4, 4))
    assert features.shape == (N_CHANNELS, *map_.shape)
    assert len(CHANNEL_NAMES) == 12
    point = (4, 4, 4)
    assert features[0][point] == 1.0
    assert features[2][point] == pytest.approx(1.0)
    assert features[3][point] == 0.0
    assert features[5][point] == pytest.approx(1.0)
    assert features[6][point] > 0.0
    assert features[7][point] == 0.0
    assert features[8][point] == 0.0
    assert extractor.extract_patch(*point).shape == (12, 9, 9, 9)


def test_no_wind_extractor_masks_only_wind_channels():
    map_ = make_map(9, wind=(15.0, 5.0, -2.0))
    extractor = PatchFeatureExtractor3D(
        patch_size=9,
        wind_reference_speed=15.0,
        masked_channels=NO_WIND_CHANNELS,
    )
    features = extractor.build_full_features(map_, (1, 4, 4), (8, 4, 4))
    masked_indices = [CHANNEL_NAMES.index(name) for name in NO_WIND_CHANNELS]
    assert np.all(features[masked_indices] == 0.0)
    assert features[CHANNEL_NAMES.index("traversable"), 4, 4, 4] == 1.0
    assert features[CHANNEL_NAMES.index("goal_dx"), 4, 4, 4] > 0.0
    assert extractor.feature_config["masked_channels"] == list(NO_WIND_CHANNELS)


@pytest.mark.parametrize("patch_size", [3, 6, 9, 12, 15])
def test_model_accepts_all_supported_patch_sizes(patch_size):
    torch = pytest.importorskip("torch")
    model = PatchCNN3D(N_CHANNELS, patch_size).eval()
    with torch.inference_mode():
        output = model(torch.zeros(2, N_CHANNELS, patch_size, patch_size, patch_size))
    assert tuple(output.shape) == (2, 1)


@pytest.mark.parametrize("architecture", ARCHITECTURE_NAMES)
def test_architecture_ablation_models_accept_shared_p9_input(architecture):
    torch = pytest.importorskip("torch")
    model = build_patch_cnn_3d(architecture, N_CHANNELS, 9).eval()
    with torch.inference_mode():
        output = model(torch.zeros(2, N_CHANNELS, 9, 9, 9))
    assert tuple(output.shape) == (2, 1)
    assert model.architecture == architecture


def test_v0_v1_match_parameter_budget_and_modern_models_are_lightweight():
    pytest.importorskip("torch")
    counts = {
        name: sum(parameter.numel() for parameter in build_patch_cnn_3d(name).parameters())
        for name in ARCHITECTURE_NAMES
    }
    assert counts["v0"] == counts["v1"]
    assert all(count < 100_000 for count in counts.values())


def test_odd_aligned_ablation_rejects_non_p9_input():
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="P9"):
        build_patch_cnn_3d("v1", N_CHANNELS, 12)


def test_v4_true_dual_input_matches_automatic_12_channel_adapter():
    torch = pytest.importorskip("torch")
    model = build_patch_cnn_3d("v4", N_CHANNELS, 9).eval()
    patch = torch.randn(2, N_CHANNELS, 9, 9, 9)
    environment, condition = model.split_patch(patch)
    assert tuple(environment.shape) == (2, 8, 9, 9, 9)
    assert tuple(condition.shape) == (2, 4)
    assert model.features.stem[0].in_channels == 8
    with torch.inference_mode():
        automatic = model(patch)
        explicit = model(environment, condition)
    assert torch.equal(automatic, explicit)


@pytest.mark.parametrize("architecture", ARCHITECTURE_NAMES)
def test_architecture_checkpoints_round_trip(tmp_path, architecture):
    torch = pytest.importorskip("torch")
    model = build_patch_cnn_3d(architecture, N_CHANNELS, 9)
    path = tmp_path / f"{architecture}.pt"
    config = {
        "feature_version": FEATURE_VERSION,
        "channel_names": list(CHANNEL_NAMES),
        "in_channels": N_CHANNELS,
        "patch_size": 9,
        "wind_reference_speed": 15.0,
        "architecture": architecture,
    }
    torch.save({"state_dict": model.state_dict(), "model_config": config}, path)
    loaded, extractor, loaded_config = load_patch_cnn_checkpoint(path)
    assert loaded.architecture == architecture
    assert extractor.patch_size == 9
    assert loaded_config == config


@pytest.mark.parametrize("patch_size", [3, 6])
def test_small_patch_extractors_preserve_requested_shape(patch_size):
    map_ = make_map(9)
    extractor = PatchFeatureExtractor3D(patch_size=patch_size)
    extractor.build_full_features(map_, (1, 1, 1), (7, 7, 7))
    assert extractor.extract_patch(0, 0, 0).shape == (
        N_CHANNELS,
        patch_size,
        patch_size,
        patch_size,
    )


def test_rotation_augmentation_transforms_vector_channels(monkeypatch):
    patch = np.zeros((N_CHANNELS, 9, 9, 9), dtype=np.float32)
    patch[2], patch[3], patch[6], patch[7] = 2.0, 3.0, 6.0, 7.0
    monkeypatch.setattr(np.random, "randint", lambda *_args, **_kwargs: 1)
    monkeypatch.setattr(np.random, "random", lambda: 1.0)
    augmented = TRAIN_MODULE.augment_patch(patch)
    assert np.all(augmented[2] == -3.0)
    assert np.all(augmented[3] == 2.0)
    assert np.all(augmented[6] == -7.0)
    assert np.all(augmented[7] == 6.0)


def test_checkpoint_contract_rejects_legacy_and_round_trips(tmp_path):
    torch = pytest.importorskip("torch")
    legacy_path = tmp_path / "legacy.pt"
    torch.save({"state_dict": {}}, legacy_path)
    with pytest.raises(ValueError, match="incompatible"):
        load_patch_cnn_checkpoint(legacy_path)

    model = PatchCNN3D(N_CHANNELS, 12)
    valid_path = tmp_path / "valid.pt"
    config = {
        "feature_version": FEATURE_VERSION,
        "channel_names": list(CHANNEL_NAMES),
        "in_channels": N_CHANNELS,
        "patch_size": 12,
        "wind_reference_speed": 15.0,
    }
    torch.save({"state_dict": model.state_dict(), "model_config": config}, valid_path)
    loaded, extractor, loaded_config = load_patch_cnn_checkpoint(valid_path)
    assert loaded.training is False
    assert extractor.patch_size == 12
    assert loaded_config == config


def test_checkpoint_initializes_energy_cnn_rrt_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    model = PatchCNN3D(N_CHANNELS, 9)
    checkpoint = tmp_path / "model.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "model_config": {
            "feature_version": FEATURE_VERSION,
            "channel_names": list(CHANNEL_NAMES), "in_channels": N_CHANNELS,
            "patch_size": 9, "wind_reference_speed": 15.0,
        },
    }, checkpoint)
    map_ = make_map(9, wind=(2.0, 0.0, 0.0))
    np.random.seed(4)
    planner = CNNRRTStar3D(
        model_path=checkpoint, map_=map_, start=(1, 1, 1), goal=(7, 7, 7),
        goal_sample_rate=0.50, cnn_rate=0.20, frontier_rate=0.10,
        global_rate=0.10, max_sample_step=40, max_dist=5.0, use_faiss=False,
    )
    path, info = planner.plan()
    assert info["success"]
    assert info["cost"] == pytest.approx(
        DEFAULT_UAV_ENERGY_MODEL_3D.path_energy(path, map_), rel=1e-9
    )


def test_candidate_ranking_ablation_is_seeded_and_preserves_cnn_order(tmp_path):
    torch = pytest.importorskip("torch")
    model = PatchCNN3D(N_CHANNELS, 9)
    checkpoint = tmp_path / "model.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "model_config": {
            "feature_version": FEATURE_VERSION,
            "channel_names": list(CHANNEL_NAMES), "in_channels": N_CHANNELS,
            "patch_size": 9, "wind_reference_speed": 15.0,
        },
    }, checkpoint)
    common = {
        "model_path": checkpoint, "map_": make_map(9),
        "start": (1, 1, 1), "goal": (7, 7, 7),
        "max_sample_step": 2, "use_faiss": False,
    }
    logits = np.asarray([0.1, 0.9, 0.2, 0.4])
    cnn = CNNRRTStar3D(**common, ranking_mode="cnn")
    random_a = CNNRRTStar3D(**common, ranking_mode="random", ranking_seed=17)
    random_b = CNNRRTStar3D(**common, ranking_mode="random", ranking_seed=17)
    assert cnn._rank_candidate_indices(logits).tolist() == [1, 3, 2, 0]
    assert random_a._rank_candidate_indices(logits).tolist() == random_b._rank_candidate_indices(logits).tolist()

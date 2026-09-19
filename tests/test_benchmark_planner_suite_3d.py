from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(ROOT / "3D"))

SPEC = importlib.util.spec_from_file_location(
    "benchmark_planner_suite_3d",
    ROOT / "3D" / "benchmark_planner_suite_3d.py",
)
SUITE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SUITE
SPEC.loader.exec_module(SUITE)

FINAL_TREE_SPEC = importlib.util.spec_from_file_location(
    "run_final_tree_ablation_3d",
    ROOT / "3D" / "run_final_tree_ablation_3d.py",
)
FINAL_TREE = importlib.util.module_from_spec(FINAL_TREE_SPEC)
sys.modules[FINAL_TREE_SPEC.name] = FINAL_TREE
FINAL_TREE_SPEC.loader.exec_module(FINAL_TREE)

COMPLETE_SPEC = importlib.util.spec_from_file_location(
    "run_complete_component_ablation_3d",
    ROOT / "3D" / "run_complete_component_ablation_3d.py",
)
COMPLETE = importlib.util.module_from_spec(COMPLETE_SPEC)
sys.modules[COMPLETE_SPEC.name] = COMPLETE
COMPLETE_SPEC.loader.exec_module(COMPLETE)

FINAL_PAPER_COMPONENT_SPEC = importlib.util.spec_from_file_location(
    "run_final_paper_component_ablation_3d",
    ROOT / "3D" / "run_final_paper_component_ablation_3d.py",
)
FINAL_PAPER_COMPONENT = importlib.util.module_from_spec(FINAL_PAPER_COMPONENT_SPEC)
sys.modules[FINAL_PAPER_COMPONENT_SPEC.name] = FINAL_PAPER_COMPONENT
FINAL_PAPER_COMPONENT_SPEC.loader.exec_module(FINAL_PAPER_COMPONENT)

from python_motion_planning.common import Grid  # noqa: E402
from python_motion_planning.common.wind.uav_energy_3d import (  # noqa: E402
    DEFAULT_UAV_ENERGY_MODEL_3D,
)
from model_3d import build_model as build_rrtformer_model  # noqa: E402
from pointnet_pointnet2.models.pointnet2_utils import (  # noqa: E402
    farthest_point_sample,
    query_ball_point,
    square_distance,
)


def make_map(size: int = 9, wind=(2.0, 0.0, 0.0)) -> Grid:
    map_ = Grid(bounds=[[0, size], [0, size], [0, size]], resolution=1)
    dense = np.zeros((*map_.shape, 3), dtype=np.float64)
    dense[...] = wind
    map_.set_dense_wind_3d(dense)
    map_.update_esdf()
    return map_


def test_corrected_rrtformer_forward_and_cached_environment_match():
    torch = pytest.importorskip("torch")
    torch.manual_seed(3)
    model = build_rrtformer_model({
        "grid_size": 8,
        "d_model": 16,
        "nhead": 4,
        "num_encoder_layers": 1,
        "dim_feedforward": 32,
        "dropout": 0.0,
    }).eval()
    nodes = torch.rand(2, 5, 3)
    occupancy = torch.zeros(2, 8, 8, 8)
    goals = torch.rand(2, 3)
    padding_mask = torch.tensor([
        [False, False, False, False, False],
        [False, False, False, True, True],
    ])
    with torch.inference_mode():
        direct = model(nodes, occupancy, goals, padding_mask)
        encoded = model.encode_environment(occupancy)
        cached = model.predict_from_features(nodes, encoded, goals, padding_mask)
    assert direct.shape == (2, 3)
    assert torch.all((0.0 <= direct) & (direct <= 1.0))
    assert torch.allclose(direct, cached, atol=1e-7)


def test_accelerated_nrrt_neighborhood_matches_original_full_sort():
    torch = pytest.importorskip("torch")
    torch.manual_seed(7)
    xyz = torch.rand(2, 40, 3)
    sampled = farthest_point_sample(xyz, 16)
    assert sampled.shape == (2, 16)
    new_xyz = xyz[:, :5]
    distances = square_distance(new_xyz, xyz)
    accelerated = query_ball_point(
        0.5, 8, xyz, new_xyz, sqrdists=distances
    )
    point_count = xyz.shape[1]
    original = torch.arange(point_count).view(1, 1, point_count).repeat(2, 5, 1)
    original[distances > 0.5 ** 2] = point_count
    original = original.sort(dim=-1)[0][:, :, :8]
    first = original[:, :, 0].view(2, 5, 1).repeat(1, 1, 8)
    original[original == point_count] = first[original == point_count]
    assert torch.equal(accelerated, original)


def test_registry_contains_geometric_physics_and_learned_controls():
    expected = {
        "distance_astar",
        "theta_star",
        "lazy_theta_star",
        "rrt",
        "rrt_connect",
        "rrt_star",
        "informed_rrt_star",
        "bidirectional_rrt_star",
        "heuristic_bidirectional_rrt_star",
        "rrt_star_smart",
        "rrt_sharp",
        "sorrt_star",
        "bit_star",
        "vfrrt",
        "vfrrt_legacy",
        "trrt",
        "apf_rrt_star",
        "rrt_star_tangent",
        "energy_rrt_star",
        "energy_frontier_rrt_star",
        "wind_cone_rrt_star",
        "nrrt_star_3d",
        "rrtformer_3d",
        "cnn_rrt_star",
        "cnn_rrt_star_random_rank",
        "cnn_rrt_star_no_queue",
        "cnn_rrt_star_no_frontier",
        "cnn_rrt_star_global_pool",
        "cnn_rrt_star_length_tree",
        "cnn_rrt_star_no_stagnation",
        "cnn_rrt_star_no_wind",
        "cnn_rrt_star_mask_local_wind",
        "cnn_rrt_star_no_energy_parent",
        "cnn_rrt_star_no_rewire",
        "cnn_rrt_star_no_parent_no_rewire",
        "energy_astar",
    }
    assert set(SUITE.PLANNERS) == expected


def test_final_tree_ablation_is_paired_2x2_and_first_solution_only():
    assert FINAL_TREE.PLANNERS == (
        "cnn_rrt_star",
        "cnn_rrt_star_no_energy_parent",
        "cnn_rrt_star_no_rewire",
        "cnn_rrt_star_no_parent_no_rewire",
    )
    args = FINAL_TREE.parse_args([])
    command = [str(item) for item in FINAL_TREE.benchmark_command(args, audit_only=False)]
    assert command[command.index("--stop-policy") + 1] == "first"
    assert command[command.index("--sample-steps") + 1] == "600"
    assert command[command.index("--cnn-rate") + 1] == "0.80"
    assert command[command.index("--global-rate") + 1] == "0.15"
    assert "--first-snapshot-output" not in command
    assert command[command.index("--wind-speeds") + 1:command.index("--wind-speeds") + 4] == ["2", "5", "8"]


def test_production_uses_only_the_v5a0_candidate_ranker(monkeypatch):
    captured = []

    def fake_cnn(**kwargs):
        captured.append(kwargs)
        return kwargs

    monkeypatch.setattr(SUITE, "CNNRRTStar3D", fake_cnn)
    args = SUITE.parse_args([])
    args.cnn_prefilter_model = "prefilter.pt"
    SUITE.make_planner(
        "cnn_rrt_star", make_map(),
        (1, 1, 1), (7, 7, 7), args, run_seed=42,
    )
    planner_args = captured[0]
    assert planner_args["model_path"] == "prefilter.pt"
    assert planner_args["n_candidates"] == 30
    assert planner_args["two_stage_top_k"] == 8
    assert planner_args["candidate_queue_size"] == 6
    assert planner_args["candidate_execution"] == "requested"
    assert planner_args["cnn_rate"] == pytest.approx(0.80)
    assert planner_args["frontier_rate"] == pytest.approx(0.0)
    assert planner_args["global_rate"] == pytest.approx(0.15)
    assert planner_args["stagnation_steps"] == 100
    assert planner_args["stagnation_global_rate"] == pytest.approx(0.30)
    assert planner_args["frontier_mode"] == "euclidean"
    assert planner_args["candidate_pool_mode"] == "frontier_mixed"
    assert planner_args["admissible_neighbor_prefilter"] is True
    assert planner_args["collision_cache_size"] == 100_000
    assert planner_args["edge_energy_cache_size"] == 100_000
    assert planner_args["energy_parent_selection"] is True
    assert planner_args["energy_rewiring"] is True
    assert SUITE.PLANNERS["energy_rrt_star"].objective == "energy"
    assert SUITE.PLANNERS["cnn_rrt_star"].requires_model


def test_complete_ablation_covers_old_and_new_controls_with_one_dual_snapshot():
    expected = {
        "cnn_rrt_star", "energy_rrt_star", "energy_frontier_rrt_star",
        "cnn_rrt_star_random_rank", "cnn_rrt_star_no_stagnation",
        "cnn_rrt_star_no_queue", "cnn_rrt_star_no_wind",
        "cnn_rrt_star_no_energy_parent",
        "cnn_rrt_star_no_rewire", "cnn_rrt_star_no_parent_no_rewire",
    }
    assert set(COMPLETE.PLANNERS) == expected
    args = COMPLETE.parse_args([])
    _, _, selected = COMPLETE.model_paths(args)
    command = [str(item) for item in COMPLETE.formal_command(args, selected)]
    assert command[command.index("--stop-policy") + 1] == "first"
    assert command[command.index("--runs") + 1] == "3"
    assert command[command.index("--wind-speeds") + 1:command.index("--wind-speeds") + 4] == ["2", "5", "8"]
    assert "--one-wind-per-map" not in command
    assert command[command.index("--sample-steps") + 1] == "600"
    assert "--first-snapshot-output" not in command


def test_paper_component_uses_full_270_scene_three_seed_protocol():
    assert FINAL_PAPER_COMPONENT.CNN_PLANNERS == (
        "cnn_rrt_star",
        "cnn_rrt_star_random_rank",
        "cnn_rrt_star_no_queue",
        "cnn_rrt_star_no_energy_parent",
        "cnn_rrt_star_no_rewire",
        "cnn_rrt_star_no_parent_no_rewire",
    )
    args = FINAL_PAPER_COMPONENT.parse_args([])
    command = [
        str(item)
        for item in FINAL_PAPER_COMPONENT.benchmark_command(args)
    ]
    assert FINAL_PAPER_COMPONENT.CONTROL_PLANNERS == (
        "energy_rrt_star", "energy_frontier_rrt_star",
    )
    planners = command[
        command.index("--planners") + 1:command.index("--reference")
    ]
    assert planners == list(FINAL_PAPER_COMPONENT.PLANNERS)
    assert command[command.index("--runs") + 1] == "3"
    assert command[command.index("--wind-speeds") + 1:command.index("--wind-speeds") + 4] == ["2", "5", "8"]
    assert "--one-wind-per-map" not in command
    assert command[command.index("--sample-steps") + 1] == "600"
    assert command[command.index("--stop-policy") + 1] == "first"
    assert "--first-snapshot-output" not in command


def test_auto_model_resolution_selects_current_12_channel_checkpoint():
    resolved = SUITE.resolve_model_path(
        "auto", ROOT / "models", required_masked_channels=()
    )
    assert resolved == (
        ROOT / "3D" / "models" / "final_cnn_rrt_star" / "prefilter_v5a0.pt"
    )


def test_fast_ablation_defaults_use_one_random_run():
    args = SUITE.parse_args([])
    assert args.runs == 1
    assert args.workers == 1
    assert args.torch_threads == 1
    assert args.progress_interval == 30.0


def test_one_wind_per_map_balances_three_speeds(tmp_path):
    geometry = tmp_path / "geometry"
    wind = tmp_path / "wind"
    geometry.mkdir()
    wind.mkdir()
    names = [f"building_test_{index:04d}" for index in range(3)]
    for name in names:
        (geometry / f"{name}.json").write_text("{}", encoding="utf-8")
        for speed in (2, 5, 8):
            (wind / f"{name}__u{speed}.npy").touch()
    map_list = tmp_path / "maps.txt"
    map_list.write_text("\n".join(names), encoding="utf-8")
    args = SUITE.parse_args([])
    args.geometry = [str(geometry)]
    args.wind = str(wind)
    args.map_list = str(map_list)
    args.num_maps = 3
    args.one_wind_per_map = True
    cases = SUITE._load_cases(args)
    assert len(cases) == 3
    assert [wind_path.stem.rsplit("__", 1)[1] for _, wind_path in cases] == [
        "u2", "u5", "u8"
    ]


def test_wind_stress_transform_scales_rotates_and_is_seeded():
    wind = np.zeros((5, 5, 5, 3), dtype=float)
    wind[..., 0] = 2.0
    rotated = SUITE.transform_wind_field(wind, scale=2.0, rotation_deg=90.0)
    assert np.max(np.abs(rotated[..., 0])) < 1e-12
    assert np.allclose(rotated[..., 1], 4.0)
    noisy_a = SUITE.transform_wind_field(
        wind, noise_fraction=0.1, noise_correlation=1.0, seed=17
    )
    noisy_b = SUITE.transform_wind_field(
        wind, noise_fraction=0.1, noise_correlation=1.0, seed=17
    )
    assert np.array_equal(noisy_a, noisy_b)
    assert not np.array_equal(noisy_a, wind)


def test_stress_endpoint_generator_respects_distance_and_height_limits():
    map_ = make_map(size=100, wind=(0.0, 0.0, 0.0))
    args = SUITE.parse_args([])
    args.endpoint_min_distance = 100.0
    args.endpoint_max_distance = 150.0
    args.endpoint_min_height_delta = 20.0
    args.endpoint_max_height_delta = 40.0
    endpoints = SUITE.generate_stress_sg_pair(
        map_, np.random.RandomState(42), args
    )
    assert endpoints is not None
    start, goal = endpoints
    assert 100.0 <= np.linalg.norm(np.asarray(start) - np.asarray(goal)) <= 150.0
    assert 20.0 <= abs(start[2] - goal[2]) <= 40.0


def test_ablation_factory_changes_one_mechanism_at_a_time(monkeypatch):
    captured = []

    def fake_cnn(**kwargs):
        captured.append(kwargs)
        return kwargs

    monkeypatch.setattr(SUITE, "CNNRRTStar3D", fake_cnn)
    args = SUITE.parse_args([])
    args.cnn_prefilter_model = "full.pt"
    args.no_wind_prefilter_model = "no_wind.pt"
    map_ = make_map()
    variants = (
        "cnn_rrt_star_random_rank",
        "cnn_rrt_star_no_queue",
        "cnn_rrt_star_no_frontier",
        "cnn_rrt_star_global_pool",
        "cnn_rrt_star_no_stagnation",
        "cnn_rrt_star_no_wind",
        "cnn_rrt_star_mask_local_wind",
    )
    for name in variants:
        SUITE.make_planner(name, map_, (1, 1, 1), (7, 7, 7), args, run_seed=23)

    (
        random_rank, no_queue, no_frontier, global_pool,
        no_stagnation, no_wind, masked_local_wind,
    ) = captured
    assert random_rank["ranking_mode"] == "random"
    assert random_rank["ranking_seed"] == 23
    assert no_queue["candidate_queue_size"] == 1
    assert no_frontier["frontier_rate"] == 0.0
    assert no_frontier["cnn_rate"] == pytest.approx(
        args.cnn_rate + args.cnn_direct_frontier_rate
    )
    assert no_frontier["global_rate"] == args.global_rate
    assert no_frontier["stagnation_global_rate"] == args.stagnation_global_rate
    assert (
        args.goal_rate
        + no_frontier["cnn_rate"]
        + no_frontier["frontier_rate"]
        + no_frontier["global_rate"]
    ) == pytest.approx(1.0)
    assert no_stagnation["stagnation_global_rate"] == args.global_rate
    assert no_wind["model_path"] == "no_wind.pt"
    assert set(no_wind["runtime_masked_channels"]) == set(SUITE.NO_WIND_CHANNELS)
    assert global_pool["candidate_pool_mode"] == "global"
    assert set(masked_local_wind["runtime_masked_channels"]) == {
        "wind_x", "wind_y", "wind_z", "wind_goal_alignment",
    }


def test_tree_factory_isolates_parent_selection_and_rewiring(monkeypatch):
    captured = []

    def fake_cnn(**kwargs):
        captured.append(kwargs)
        return kwargs

    monkeypatch.setattr(SUITE, "CNNRRTStar3D", fake_cnn)
    args = SUITE.parse_args([])
    args.cnn_prefilter_model = "full.pt"
    map_ = make_map()
    variants = (
        "cnn_rrt_star",
        "cnn_rrt_star_no_energy_parent",
        "cnn_rrt_star_no_rewire",
        "cnn_rrt_star_no_parent_no_rewire",
    )
    for name in variants:
        SUITE.make_planner(name, map_, (1, 1, 1), (7, 7, 7), args, run_seed=23)

    production, no_parent, no_rewire, neither = captured
    assert production["model_path"] == "full.pt"
    assert not no_parent["energy_parent_selection"]
    assert no_parent["energy_rewiring"]
    assert no_rewire["energy_parent_selection"]
    assert not no_rewire["energy_rewiring"]
    assert not neither["energy_parent_selection"]
    assert not neither["energy_rewiring"]


def test_length_tree_keeps_updates_and_all_sampler_settings(monkeypatch):
    monkeypatch.setattr(SUITE, "CNNRRTStar3D", lambda **kwargs: kwargs)
    args = SUITE.parse_args([])
    baseline = SUITE.make_planner("cnn_rrt_star", make_map(), (1, 1, 1), (7, 7, 7), args)
    variant = SUITE.make_planner("cnn_rrt_star_length_tree", make_map(), (1, 1, 1), (7, 7, 7), args)
    assert variant["energy_parent_selection"] and variant["energy_rewiring"]
    assert variant.pop("tree_objective") == "length"
    assert baseline.pop("tree_objective") == "energy"
    baseline.pop("map_")
    variant.pop("map_")
    for state in ((1, None, 600), (10, 10, 600), (600, None, 600)):
        assert baseline["stop_func"](*state) == variant["stop_func"](*state)
    baseline.pop("stop_func")
    variant.pop("stop_func")
    assert baseline == variant


def test_length_tree_cost_and_pruning_use_same_units():
    from python_motion_planning.path_planner.sample_search.rrt_star_cnn_3d import CNNRRTStar3D
    planner = object.__new__(CNNRRTStar3D)
    planner.tree_objective = "length"
    planner.admissible_neighbor_prefilter = True
    a, b = (0, 0, 0), (3, 4, 12)
    assert planner._wind_cost(a, b) == 13
    assert planner._wind_cost(b, a) == 13
    assert planner._wind_cost_lower_bound(a, b) == 13
    assert planner._wind_cost(a, a) == 0
    planner.admissible_neighbor_prefilter = False
    assert planner._wind_cost_lower_bound(a, b) == 0


def test_production_cnn_sampling_defaults_are_true_5_80_15():
    args = SUITE.parse_args([])
    assert args.goal_rate == pytest.approx(0.05)
    assert args.cnn_rate == pytest.approx(0.80)
    assert args.cnn_direct_frontier_rate == pytest.approx(0.0)
    assert args.global_rate == pytest.approx(0.15)
    assert args.cnn_context_window_size == 9
    assert (
        args.goal_rate
        + args.cnn_rate
        + args.cnn_direct_frontier_rate
        + args.global_rate
    ) == pytest.approx(1.0)


def test_context_window_cli_is_forwarded_without_changing_cnn_checkpoint(monkeypatch):
    captured = {}

    def fake_cnn(**kwargs):
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(SUITE, "CNNRRTStar3D", fake_cnn)
    args = SUITE.parse_args(["--cnn-context-window-size", "15"])
    args.cnn_prefilter_model = "final-v5a0.pt"
    SUITE.make_planner(
        "cnn_rrt_star", make_map(), (1, 1, 1), (7, 7, 7), args, run_seed=23,
    )
    assert captured["model_path"] == "final-v5a0.pt"
    assert captured["context_window_size"] == 15


def test_energy_rrt_star_uses_shared_directed_edge_cost():
    map_ = make_map()
    planner = SUITE.EnergyRRTStar3D(
        map_=map_,
        start=(1, 1, 1),
        goal=(7, 1, 1),
        max_sample_step=10,
        use_faiss=False,
    )
    forward = planner._edge_cost((1, 1, 1), (7, 1, 1))
    backward = planner._edge_cost((7, 1, 1), (1, 1, 1))
    model = DEFAULT_UAV_ENERGY_MODEL_3D
    assert forward == pytest.approx(
        model.edge_energy((1, 1, 1), (7, 1, 1), map_)
    )
    assert backward == pytest.approx(
        model.edge_energy((7, 1, 1), (1, 1, 1), map_)
    )
    assert forward < backward


def test_informed_sampler_stays_inside_prolate_hyperspheroid():
    map_ = make_map(size=30, wind=(0.0, 0.0, 0.0))
    planner = SUITE.InformedRRTStar3D(
        map_=map_, start=(2, 4, 6), goal=(22, 14, 16), use_faiss=False
    )
    c_best = 35.0
    np.random.seed(9)
    for _ in range(50):
        sample = planner._informed_candidate(c_best)
        assert sample is not None
        lhs = np.linalg.norm(np.asarray(sample) - planner.start)
        lhs += np.linalg.norm(np.asarray(sample) - planner.goal)
        assert lhs <= c_best + 1e-9


def test_apf_repulsion_moves_sample_toward_higher_clearance():
    map_ = make_map(size=20, wind=(0.0, 0.0, 0.0))
    map_.type_map.data[5:8, :, :] = SUITE.TYPES.OBSTACLE
    map_.update_esdf()
    planner = SUITE.APFRRTStar3D(
        map_=map_, start=(2, 10, 10), goal=(18, 10, 10), use_faiss=False,
        attraction_gain=0.0, repulsion_gain=100.0, influence_radius=8.0,
        apf_step=2.0,
    )
    point = np.asarray((3.0, 10.0, 10.0))
    moved = np.asarray(planner._apf_candidate(point))
    assert moved[0] < point[0]


@pytest.mark.parametrize(
    "name", ["informed_rrt_star", "apf_rrt_star", "wind_cone_rrt_star"]
)
def test_new_non_neural_baselines_find_open_map_path(name):
    map_ = make_map(size=9, wind=(0.0, 0.0, 0.0))
    args = SUITE.parse_args([])
    args.goal_rate = 0.2
    args.sample_steps = 200
    args.max_dist = 5.0
    args.stop_policy = "first"
    args.no_faiss = True
    random.seed(13)
    np.random.seed(13)
    planner = SUITE.make_planner(name, map_, (1, 1, 1), (7, 7, 7), args)
    _path, info = planner.plan()
    assert info["success"]


@pytest.mark.parametrize(
    "planner_class",
    [
        SUITE.EnergyRRTStar3D,
        SUITE.EnergyFrontierRRTStar3D,
        SUITE.WindConeRRTStar3D,
    ],
)
def test_energy_controls_find_path_and_report_physical_cost(planner_class):
    map_ = make_map(wind=(0.0, 0.0, 0.0))
    np.random.seed(4)
    extra = {"cone_rate": 0.4} if planner_class is SUITE.WindConeRRTStar3D else {}
    planner = planner_class(
        map_=map_,
        start=(1, 1, 1),
        goal=(7, 7, 7),
        goal_sample_rate=0.5,
        max_sample_step=40,
        max_dist=5.0,
        use_faiss=False,
        **extra,
    )
    path, info = planner.plan()
    assert info["success"]
    assert info["cost"] == pytest.approx(
        DEFAULT_UAV_ENERGY_MODEL_3D.path_energy(path, map_), rel=1e-9
    )


def test_nested_expansion_count_handles_bidirectional_trees():
    assert SUITE._expanded_node_count({1: object(), 2: object()}) == 2
    assert SUITE._expanded_node_count([{1: object()}, {2: object(), 3: object()}]) == 3


@pytest.mark.parametrize("planner_class", [SUITE.RRT, SUITE.RRTConnect, SUITE.RRTStar])
def test_classic_sampling_planners_support_bruteforce_nearest_neighbor(planner_class):
    map_ = make_map(wind=(0.0, 0.0, 0.0))
    planner = planner_class(
        map_=map_,
        start=(1, 1, 1),
        goal=(7, 7, 7),
        goal_sample_rate=1.0,
        max_sample_step=5,
        max_dist=20.0,
        use_faiss=False,
    )
    _path, info = planner.plan()
    assert "success" in info
    assert info.get("expand")


def test_pairwise_table_uses_pairwise_not_global_complete_cases():
    rows = [
        {
            "map": "m1",
            "rrt_star_attempts": 3,
            "rrt_star_successes": 2,
            "cnn_rrt_star_attempts": 3,
            "cnn_rrt_star_successes": 3,
            "rrt_star_ok": True,
            "cnn_rrt_star_ok": True,
            "rrt_star_energy": 12.0,
            "cnn_rrt_star_energy": 10.0,
            "rrt_star_length": 12.0,
            "cnn_rrt_star_length": 10.0,
            "rrt_star_search_time": 1.0,
            "cnn_rrt_star_search_time": 2.0,
            "rrt_star_expanded_nodes": 30.0,
            "cnn_rrt_star_expanded_nodes": 20.0,
            "rrt_star_min_clearance": 2.0,
            "cnn_rrt_star_min_clearance": 2.0,
        },
        {
            "map": "m2",
            "rrt_star_attempts": 3,
            "rrt_star_successes": 0,
            "cnn_rrt_star_attempts": 3,
            "cnn_rrt_star_successes": 3,
            "rrt_star_ok": False,
            "cnn_rrt_star_ok": True,
        },
    ]
    table = SUITE.build_pairwise_table(
        rows,
        ["rrt_star", "cnn_rrt_star"],
        "cnn_rrt_star",
        bootstrap_samples=500,
        bootstrap_seed=7,
    )
    rrt = next(row for row in table if row["planner"] == "rrt_star")
    assert rrt["n_paired_scenarios"] == 1
    assert rrt["energy_paired_relative_change"] == pytest.approx(0.2)
    assert rrt["energy_difference_ci95_low"] == pytest.approx(2.0)
    assert rrt["energy_difference_ci95_high"] == pytest.approx(2.0)
    assert rrt["success_rate_difference"] == pytest.approx(-2.0 / 3.0)
    assert (
        rrt["success_rate_difference_ci95_low"]
        <= rrt["success_rate_difference"]
        <= rrt["success_rate_difference_ci95_high"]
    )


def test_pairwise_bootstrap_rejects_nonpositive_sample_count():
    with pytest.raises(ValueError, match="positive"):
        SUITE.build_pairwise_table(
            [], ["cnn_rrt_star"], "cnn_rrt_star", bootstrap_samples=0
        )

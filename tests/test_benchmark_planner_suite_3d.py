from __future__ import annotations

import importlib.util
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

from python_motion_planning.common import Grid  # noqa: E402
from python_motion_planning.common.wind.uav_energy_3d import (  # noqa: E402
    DEFAULT_UAV_ENERGY_MODEL_3D,
)


def make_map(size: int = 9, wind=(2.0, 0.0, 0.0)) -> Grid:
    map_ = Grid(bounds=[[0, size], [0, size], [0, size]], resolution=1)
    dense = np.zeros((*map_.shape, 3), dtype=np.float64)
    dense[...] = wind
    map_.set_dense_wind_3d(dense)
    map_.update_esdf()
    return map_


def test_registry_contains_geometric_physics_and_learned_controls():
    expected = {
        "distance_astar",
        "theta_star",
        "lazy_theta_star",
        "rrt",
        "rrt_connect",
        "rrt_star",
        "rrt_star_tangent",
        "energy_rrt_star",
        "energy_frontier_rrt_star",
        "cnn_rrt_star",
        "energy_astar",
    }
    assert set(SUITE.PLANNERS) == expected
    assert SUITE.PLANNERS["energy_rrt_star"].objective == "energy"
    assert SUITE.PLANNERS["cnn_rrt_star"].requires_model


def test_auto_model_resolution_selects_current_12_channel_checkpoint():
    resolved = SUITE.resolve_model_path("auto", ROOT / "models")
    assert resolved.name == "patch_cnn_3d_u258_quality_p9_seed42.pt"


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


@pytest.mark.parametrize(
    "planner_class",
    [SUITE.EnergyRRTStar3D, SUITE.EnergyFrontierRRTStar3D],
)
def test_energy_controls_find_path_and_report_physical_cost(planner_class):
    map_ = make_map(wind=(0.0, 0.0, 0.0))
    np.random.seed(4)
    planner = planner_class(
        map_=map_,
        start=(1, 1, 1),
        goal=(7, 7, 7),
        goal_sample_rate=0.5,
        max_sample_step=40,
        max_dist=5.0,
        use_faiss=False,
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
            "rrt_star_ok": False,
            "cnn_rrt_star_ok": True,
        },
    ]
    table = SUITE.build_pairwise_table(
        rows, ["rrt_star", "cnn_rrt_star"], "cnn_rrt_star"
    )
    rrt = next(row for row in table if row["planner"] == "rrt_star")
    assert rrt["n_paired_scenarios"] == 1
    assert rrt["energy_paired_relative_change"] == pytest.approx(0.2)

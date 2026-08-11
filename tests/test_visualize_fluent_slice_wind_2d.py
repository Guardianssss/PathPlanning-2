from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import matplotlib
from matplotlib.collections import LineCollection
import numpy as np
import pytest


matplotlib.use("Agg")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TWO_D_ROOT = PROJECT_ROOT / "2D"
sys.path.insert(0, str(TWO_D_ROOT))
spec = importlib.util.spec_from_file_location(
    "visualize_fluent_slice_wind_2d",
    TWO_D_ROOT / "visualize_fluent_slice_wind.py",
)
visualizer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = visualizer
spec.loader.exec_module(visualizer)


def make_data():
    obstacle = np.zeros((4, 3), dtype=np.uint8)
    obstacle[1, 1] = 1
    valid = np.ones_like(obstacle)
    wind_x = np.ones_like(obstacle, dtype=np.float32) * 3.0
    wind_y = np.ones_like(obstacle, dtype=np.float32) * 4.0
    vertical = np.zeros_like(obstacle, dtype=np.float32)
    vertical[0, 0] = 12.0
    wind_x[2, 2] = 0.0
    wind_y[2, 2] = 0.0
    return {
        "obstacle_map": obstacle,
        "valid_mask": valid,
        "wind_x": wind_x,
        "wind_y": wind_y,
        "vertical_wind": vertical,
        "resolution_m": np.asarray(2.0),
        "bounds": np.asarray(((10.0, 18.0), (20.0, 26.0))),
        "slice_altitude_m": np.asarray(30.0),
    }


def test_plot_matches_uniform_arrow_and_speed_color_logic():
    figure, axis, diagnostics = visualizer.plot_fluent_slice(make_data())
    try:
        assert diagnostics["arrow_count"] == 10  # 12 cells - obstacle - calm cell
        assert diagnostics["arrow_length_m"] == pytest.approx(1.4)
        quiver = axis.collections[0]
        np.testing.assert_allclose(np.hypot(quiver.U, quiver.V), 1.4)
        assert np.max(quiver.get_array()) == pytest.approx(13.0)
        assert axis.get_xlabel() == "model X (m)"
        assert axis.get_ylabel() == "model Z (m)"
    finally:
        visualizer.plt.close(figure)


def test_stride_changes_only_arrow_sampling_count():
    figure, _, diagnostics = visualizer.plot_fluent_slice(make_data(), stride=2)
    try:
        assert diagnostics["arrow_count"] == 3
        assert diagnostics["obstacle_cells"] == 1
    finally:
        visualizer.plt.close(figure)


def test_export_bundle_writes_vector_and_high_resolution_raster(tmp_path):
    figure, _ = visualizer.plt.subplots(figsize=(0.5, 0.5))
    try:
        exported = visualizer.save_export_bundle(figure, tmp_path / "slice")
        assert [path.suffix for path in exported] == [".svg", ".pdf", ".tiff"]
        assert all(path.is_file() and path.stat().st_size > 0 for path in exported)
    finally:
        visualizer.plt.close(figure)


def test_tree_edges_support_single_and_bidirectional_rrt_trees():
    tree_a = {
        (0, 0): SimpleNamespace(current=(0, 0), parent=None),
        (1, 0): SimpleNamespace(current=(1, 0), parent=(0, 0)),
    }
    tree_b = {
        (3, 2): SimpleNamespace(current=(3, 2), parent=None),
        (2, 2): SimpleNamespace(current=(2, 2), parent=(3, 2)),
    }
    edges = visualizer._tree_edges_from_expand([tree_a, tree_b])
    assert edges.shape == (2, 2, 2)
    np.testing.assert_allclose(edges[0], ((1, 0), (0, 0)))


def test_multiple_planners_have_distinct_paths_legend_and_optional_tree():
    overlays = [
        visualizer.PlanningOverlay(
            name="rrt_star",
            path=np.asarray(((0, 0), (1, 0), (2, 1))),
            success=True,
            energy=12.0,
            tree_edges=np.asarray((((1, 0), (0, 0)), ((2, 1), (1, 0)))),
        ),
        visualizer.PlanningOverlay(
            name="energy_rrt_star",
            path=np.asarray(((0, 0), (1, 1), (2, 1))),
            success=True,
            energy=9.0,
        ),
        visualizer.PlanningOverlay(
            name="cnn_rrt_star",
            path=None,
            success=False,
            tree_edges=np.asarray((((1, 1), (0, 0)),)),
        ),
    ]
    figure, axis, diagnostics = visualizer.plot_fluent_slice(
        make_data(),
        show_wind=False,
        planning_overlays=overlays,
        start=(0, 0),
        goal=(2, 1),
        show_tree=True,
    )
    try:
        path_lines = [line for line in axis.lines if line.get_label() in {item.label for item in overlays}]
        assert len(path_lines) == 2
        assert path_lines[0].get_color() != path_lines[1].get_color()
        assert sum(isinstance(item, LineCollection) for item in axis.collections) == 2
        assert diagnostics["successful_paths"] == 2
        assert diagnostics["tree_edges"] == 3
        assert axis.get_legend() is not None
    finally:
        visualizer.plt.close(figure)


def test_scenario_loader_reads_both_teacher_paths(tmp_path):
    scenario = tmp_path / "scenario.npz"
    np.savez_compressed(
        scenario,
        start=np.asarray((0, 0)),
        goal=np.asarray((3, 2)),
        distance_path=np.asarray(((0, 0), (1, 1), (3, 2))),
        energy_path=np.asarray(((0, 0), (1, 0), (3, 2))),
        distance_path_energy=np.asarray(10.0),
        energy_path_energy=np.asarray(8.0),
    )
    overlays, start, goal = visualizer._scenario_overlays(scenario)
    assert [overlay.name for overlay in overlays] == ["distance_astar", "energy_astar"]
    assert [overlay.energy for overlay in overlays] == [10.0, 8.0]
    np.testing.assert_array_equal(start, (0, 0))
    np.testing.assert_array_equal(goal, (3, 2))

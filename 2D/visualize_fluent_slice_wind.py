"""Visualize a validated Fluent 2D slice using the 3D visualizer's slice logic."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import time

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
import numpy as np

from planning_common_2d import (
    build_grid_from_slice,
    compute_energy_2d,
    load_slice,
    path_length_2d,
    scalar_value,
)


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "legend.frameon": False,
})


PLANNER_LABELS = {
    "distance_astar": "Distance A*",
    "energy_astar": "Energy A*",
    "rrt_star": "RRT*",
    "informed_rrt_star": "Informed RRT*",
    "energy_rrt_star": "Energy RRT*",
    "global_neural_rrt_star": "Global Neural RRT* (adapted)",
    "neural_rrt_star": "CNN RRT* no queue (legacy)",
    "cnn_rrt_star_no_queue": "CNN RRT* no queue",
    "cnn_rrt_star": "CNN RRT*",
}
PLANNER_COLORS = {
    "distance_astar": "#0072B2",
    "energy_astar": "#D55E00",
    "rrt_star": "#009E73",
    "informed_rrt_star": "#6A3D9A",
    "energy_rrt_star": "#CC79A7",
    "global_neural_rrt_star": "#E69F00",
    "neural_rrt_star": "#E69F00",
    "cnn_rrt_star_no_queue": "#8C564B",
    "cnn_rrt_star": "#56B4E9",
}
PLANNER_LINESTYLES = {
    "distance_astar": "--",
    "energy_astar": "-.",
    "rrt_star": "-",
    "informed_rrt_star": (0, (7, 2, 1, 2)),
    "energy_rrt_star": (0, (5, 2)),
    "global_neural_rrt_star": (0, (4, 1, 1, 1)),
    "neural_rrt_star": (0, (3, 1, 1, 1)),
    "cnn_rrt_star_no_queue": (0, (2, 1)),
    "cnn_rrt_star": (0, (1, 1)),
}


@dataclass
class PlanningOverlay:
    name: str
    path: np.ndarray | None
    success: bool
    elapsed_s: float | None = None
    energy: float | None = None
    length_m: float | None = None
    tree_edges: np.ndarray | None = None

    @property
    def label(self) -> str:
        base = PLANNER_LABELS.get(self.name, self.name)
        metrics = []
        if self.energy is not None and np.isfinite(self.energy):
            metrics.append(f"E={self.energy:.1f}")
        if self.elapsed_s is not None and np.isfinite(self.elapsed_s):
            metrics.append(f"t={self.elapsed_s:.2f}s")
        return f"{base} | {', '.join(metrics)}" if metrics else base


def _world_cell_centers(size: int, lower: float, resolution: float) -> np.ndarray:
    return lower + (np.arange(size, dtype=float) + 0.5) * resolution


def _path_map_to_world(path: np.ndarray, bounds: np.ndarray, resolution: float) -> np.ndarray:
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Path must have shape (N, 2), got {points.shape}.")
    return bounds[:, 0] + (points + 0.5) * resolution


def _tree_edges_from_expand(expand) -> np.ndarray:
    """Convert one or multiple planner tree dictionaries to ``(E, 2, 2)``."""
    edges = []
    if isinstance(expand, dict):
        for point, node in expand.items():
            parent = getattr(node, "parent", None)
            current = getattr(node, "current", point)
            if parent is not None:
                edges.append((current, parent))
    elif isinstance(expand, (list, tuple)):
        for item in expand:
            nested = _tree_edges_from_expand(item)
            if nested.size:
                edges.extend(nested.tolist())
    if not edges:
        return np.empty((0, 2, 2), dtype=float)
    result = np.asarray(edges, dtype=float)
    if result.ndim != 3 or result.shape[1:] != (2, 2):
        raise ValueError(f"Exploration tree edges must have shape (E, 2, 2), got {result.shape}.")
    return result


def _scenario_overlays(path: str | Path) -> tuple[list[PlanningOverlay], np.ndarray, np.ndarray]:
    """Load all available teacher paths from a generated scenario NPZ."""
    overlays = []
    with np.load(path, allow_pickle=False) as scenario:
        start = np.asarray(scenario["start"], dtype=float)
        goal = np.asarray(scenario["goal"], dtype=float)
        for name, key, energy_key, length_key in (
            ("distance_astar", "distance_path", "distance_path_energy", "distance_length"),
            ("energy_astar", "energy_path", "energy_path_energy", "energy_length"),
        ):
            if key not in scenario.files:
                continue
            overlays.append(
                PlanningOverlay(
                    name=name,
                    path=np.asarray(scenario[key], dtype=float),
                    success=True,
                    energy=(
                        float(scalar_value(scenario[energy_key]))
                        if energy_key in scenario.files
                        else None
                    ),
                    length_m=(
                        float(scalar_value(scenario[length_key]))
                        if length_key in scenario.files
                        else None
                    ),
                )
            )
    if not overlays:
        raise ValueError(f"{path} contains neither distance_path nor energy_path.")
    return overlays, start, goal


def run_planners(
    data: dict,
    planner_names: list[str],
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    cnn_checkpoint: str | Path | None = None,
    device: str = "cpu",
    rrt_steps: int = 3000,
    max_dist: float = 5.0,
    stop_policy: str = "first_solution",
    seed: int = 42,
) -> list[PlanningOverlay]:
    """Run selected planners fairly on one slice and retain RRT exploration trees."""
    from energy_dijkstra_teacher_2d import DistanceAStarTeacher2D, EnergyAStarTeacher2D
    from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
    from python_motion_planning.path_planner.sample_search.rrt_star_guided_2d import (
        InformedRRTStar2D,
    )
    from python_motion_planning.path_planner.sample_search.rrt_star_cnn_2d_fluent import (
        CNNRRTStar2DFluent,
        EnergyRRTStar2D,
        GlobalNeuralRRTStar2D,
        first_solution_stop,
        fixed_budget_stop,
    )

    if not planner_names:
        return []
    if any(name in {"neural_rrt_star", "cnn_rrt_star"} for name in planner_names):
        if cnn_checkpoint is None:
            raise ValueError("--cnn-checkpoint is required for neural/cnn RRT*.")
        if not Path(cnn_checkpoint).is_file():
            raise FileNotFoundError(f"CNN checkpoint not found: {cnn_checkpoint}")
    map_ = build_grid_from_slice(data)
    if not map_.is_expandable(start) or not map_.is_expandable(goal):
        raise ValueError("Start and goal must be free, expandable map cells.")
    stop_func = first_solution_stop if stop_policy == "first_solution" else fixed_budget_stop
    overlays = []
    for name in planner_names:
        random.seed(seed)
        np.random.seed(seed)
        common = {"map_": map_, "start": start, "goal": goal}
        if name == "distance_astar":
            planner = DistanceAStarTeacher2D(**common)
        elif name == "energy_astar":
            planner = EnergyAStarTeacher2D(**common)
        else:
            rrt_common = {
                **common,
                "max_sample_step": rrt_steps,
                "max_dist": max_dist,
                "stop_func": stop_func,
                "use_faiss": False,
            }
            if name == "rrt_star":
                planner = RRTStar(**rrt_common)
            elif name == "informed_rrt_star":
                planner = InformedRRTStar2D(**rrt_common)
            elif name == "energy_rrt_star":
                planner = EnergyRRTStar2D(**rrt_common)
            elif name == "global_neural_rrt_star":
                planner = GlobalNeuralRRTStar2D(
                    model_path=cnn_checkpoint,
                    device=device,
                    seed=seed,
                    **rrt_common,
                )
            elif name in {
                "neural_rrt_star",
                "cnn_rrt_star_no_queue",
                "cnn_rrt_star",
            }:
                planner = CNNRRTStar2DFluent(
                    model_path=cnn_checkpoint,
                    device=device,
                    seed=seed,
                    candidate_queue_size=(
                        1
                        if name in {"neural_rrt_star", "cnn_rrt_star_no_queue"}
                        else 6
                    ),
                    **rrt_common,
                )
            else:
                raise ValueError(f"Unknown planner: {name}")
        started = time.perf_counter()
        raw_path, info = planner.plan()
        elapsed = time.perf_counter() - started
        success = bool(info.get("success"))
        path = np.asarray(raw_path, dtype=float) if success else None
        tree_edges = (
            _tree_edges_from_expand(info.get("expand", {}))
            if "rrt" in name
            else np.empty((0, 2, 2), dtype=float)
        )
        overlay = PlanningOverlay(
            name=name,
            path=path,
            success=success,
            elapsed_s=elapsed,
            energy=compute_energy_2d(raw_path, map_) if success else None,
            length_m=path_length_2d(raw_path, map_) if success else None,
            tree_edges=tree_edges,
        )
        overlays.append(overlay)
        status = "success" if success else "FAILED"
        print(
            f"[planner] {PLANNER_LABELS[name]}: {status}, "
            f"time={elapsed:.2f}s, tree_edges={len(tree_edges)}"
        )
    return overlays


def save_export_bundle(figure, output_stem: str | Path) -> tuple[Path, Path, Path]:
    """Save editable vector outputs and a 600 dpi archival raster preview."""
    stem = Path(output_stem)
    if stem.suffix:
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    svg_path = stem.with_suffix(".svg")
    pdf_path = stem.with_suffix(".pdf")
    tiff_path = stem.with_suffix(".tiff")
    figure.savefig(svg_path, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    figure.savefig(tiff_path, dpi=600, bbox_inches="tight")
    return svg_path, pdf_path, tiff_path


def plot_fluent_slice(
    data: dict,
    *,
    arrow_scale: float = 0.7,
    cmap: str = "YlOrRd",
    stride: int = 1,
    title: str | None = None,
    title_font_size: float = 10.0,
    show_wind: bool = True,
    planning_overlays: list[PlanningOverlay] | None = None,
    start: np.ndarray | tuple[float, float] | None = None,
    goal: np.ndarray | tuple[float, float] | None = None,
    show_tree: bool = False,
    tree_alpha: float = 0.20,
):
    """Build the fixed-altitude plot and return ``(figure, axis, diagnostics)``.

    Arrow direction uses normalized horizontal wind, every arrow has the same
    physical length, and color represents total speed when ``vertical_wind``
    is present.  This matches ``plot_2d_slice`` in the 3D visualizer.
    """
    if not 0.0 < arrow_scale < 1.0:
        raise ValueError("arrow_scale must lie in the open interval (0, 1).")
    if stride < 1:
        raise ValueError("stride must be at least 1.")
    if not 0.0 <= tree_alpha <= 1.0:
        raise ValueError("tree_alpha must lie in [0, 1].")

    obstacle = (
        np.asarray(data["obstacle_map"], dtype=bool)
        | ~np.asarray(data["valid_mask"], dtype=bool)
    )
    vx = np.asarray(data["wind_x"], dtype=float).copy()
    vy = np.asarray(data["wind_y"], dtype=float).copy()
    if vx.shape != obstacle.shape or vy.shape != obstacle.shape:
        raise ValueError("Wind and obstacle arrays must have identical shapes.")
    vertical = np.asarray(data.get("vertical_wind", np.zeros_like(vx)), dtype=float)
    if vertical.shape != obstacle.shape:
        raise ValueError("vertical_wind shape must match obstacle_map.")

    speed = np.sqrt(vx**2 + vy**2 + vertical**2)
    vx = np.where(obstacle, np.nan, vx)
    vy = np.where(obstacle, np.nan, vy)
    speed = np.where(obstacle, np.nan, speed)
    horizontal_speed = np.hypot(vx, vy)
    horizontal_safe = np.where(horizontal_speed > 1e-6, horizontal_speed, 1.0)
    unit_x = np.where(horizontal_speed > 1e-6, vx / horizontal_safe, 0.0)
    unit_y = np.where(horizontal_speed > 1e-6, vy / horizontal_safe, 0.0)

    resolution = float(scalar_value(data.get("resolution_m", 1.0), 1.0))
    bounds = np.asarray(
        data.get(
            "bounds",
            ((0.0, obstacle.shape[0] * resolution), (0.0, obstacle.shape[1] * resolution)),
        ),
        dtype=float,
    )
    if bounds.shape != (2, 2):
        raise ValueError(f"bounds must have shape (2, 2), got {bounds.shape}.")
    width, height = obstacle.shape
    xs = _world_cell_centers(width, bounds[0, 0], resolution)
    ys = _world_cell_centers(height, bounds[1, 0], resolution)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    extent = (bounds[0, 0], bounds[0, 1], bounds[1, 0], bounds[1, 1])

    figure, axis = plt.subplots(figsize=(10, 10), constrained_layout=True)
    axis.set_facecolor("#f7f7f7")
    obstacle_overlay = np.ma.masked_where(~obstacle, obstacle)
    axis.imshow(
        obstacle_overlay.T,
        origin="lower",
        extent=extent,
        cmap=ListedColormap(["#555555"]),
        interpolation="nearest",
        alpha=0.9,
    )

    arrow_count = 0
    arrow_length = arrow_scale * resolution
    if show_wind:
        sampled = np.zeros(obstacle.shape, dtype=bool)
        sampled[::stride, ::stride] = True
        valid = (
            sampled
            & np.isfinite(speed)
            & np.isfinite(unit_x)
            & np.isfinite(unit_y)
            & (horizontal_speed > 1e-6)
        )
        arrows = axis.quiver(
            grid_x[valid],
            grid_y[valid],
            unit_x[valid] * arrow_length,
            unit_y[valid] * arrow_length,
            speed[valid],
            cmap=cmap,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.0022,
            edgecolors="#222222",
            linewidths=0.08,
            headwidth=3,
            headlength=4,
            headaxislength=3.5,
            minlength=0,
            pivot="mid",
        )
        figure.colorbar(arrows, ax=axis, label="Wind Speed (m/s)")
        arrow_count = int(valid.sum())

    overlays = planning_overlays or []
    successful_paths = 0
    tree_edge_count = 0
    for overlay in overlays:
        color = PLANNER_COLORS.get(overlay.name, "#333333")
        if show_tree and overlay.tree_edges is not None and len(overlay.tree_edges):
            world_edges = _path_map_to_world(
                np.asarray(overlay.tree_edges, dtype=float).reshape(-1, 2),
                bounds,
                resolution,
            ).reshape(-1, 2, 2)
            axis.add_collection(
                LineCollection(
                    world_edges,
                    colors=color,
                    linewidths=0.55,
                    alpha=tree_alpha,
                    zorder=3,
                    rasterized=True,
                )
            )
            tree_edge_count += len(world_edges)
        if not overlay.success or overlay.path is None or len(overlay.path) < 2:
            continue
        path_world = _path_map_to_world(overlay.path, bounds, resolution)
        (line,) = axis.plot(
            path_world[:, 0],
            path_world[:, 1],
            color=color,
            linestyle=PLANNER_LINESTYLES.get(overlay.name, "-"),
            linewidth=2.4,
            label=overlay.label,
            zorder=5,
        )
        line.set_path_effects(
            [patheffects.Stroke(linewidth=3.8, foreground="white"), patheffects.Normal()]
        )
        successful_paths += 1

    if start is not None and goal is not None:
        start_world = _path_map_to_world(np.asarray([start]), bounds, resolution)[0]
        goal_world = _path_map_to_world(np.asarray([goal]), bounds, resolution)[0]
        axis.scatter(
            *start_world,
            marker="o",
            color="#00C853",
            edgecolor="#111111",
            linewidth=0.8,
            s=55,
            label="Start",
            zorder=7,
        )
        axis.scatter(
            *goal_world,
            marker="*",
            color="#E53935",
            edgecolor="#111111",
            linewidth=0.8,
            s=130,
            label="Goal",
            zorder=7,
        )
    if successful_paths:
        axis.legend(loc="best", fontsize=7, framealpha=0.92, facecolor="white")

    altitude = float(scalar_value(data.get("slice_altitude_m", 0.0), 0.0))
    axis.set_xlabel("model X (m)")
    axis.set_ylabel("model Z (m)")
    axis.set_title(
        title
        or f"Fluent Wind 2D Slice | model Y={altitude:.1f}m | X=model X, Y=model Z",
        fontsize=title_font_size,
    )
    axis.set_aspect("equal")
    diagnostics = {
        "altitude_m": altitude,
        "arrow_count": arrow_count,
        "arrow_length_m": arrow_length,
        "stride": stride,
        "obstacle_cells": int(obstacle.sum()),
        "total_cells": int(obstacle.size),
        "speed_min_mps": float(np.nanmin(speed)) if np.isfinite(speed).any() else None,
        "speed_max_mps": float(np.nanmax(speed)) if np.isfinite(speed).any() else None,
        "successful_paths": successful_paths,
        "tree_edges": tree_edge_count,
    }
    return figure, axis, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", required=True)
    parser.add_argument(
        "--path",
        help="Optional scenario NPZ; overlays every available distance_path/energy_path.",
    )
    parser.add_argument(
        "--planners",
        nargs="+",
        choices=tuple(PLANNER_LABELS),
        help="Run and overlay one or more path planners on this slice.",
    )
    parser.add_argument("--start", nargs=2, type=int, metavar=("X", "Y"))
    parser.add_argument("--goal", nargs=2, type=int, metavar=("X", "Y"))
    parser.add_argument("--rrt-steps", type=int, default=3000)
    parser.add_argument("--max-dist", type=float, default=5.0)
    parser.add_argument(
        "--stop-policy",
        choices=("first_solution", "fixed_budget"),
        default="first_solution",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn-checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--show-tree",
        action="store_true",
        help="Show RRT-family exploration edges behind successful paths.",
    )
    parser.add_argument("--tree-alpha", type=float, default=0.20)
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Arrow sampling stride; 1 matches the 3D slice logic (one arrow per eligible cell).",
    )
    parser.add_argument(
        "--arrow-scale",
        type=float,
        default=0.7,
        help="Uniform arrow length as a fraction of one grid cell; must be in (0, 1).",
    )
    parser.add_argument("--cmap", default="YlOrRd", help="Wind-speed color map.")
    parser.add_argument("--title")
    parser.add_argument("--title-font-size", type=float, default=10.0)
    wind_group = parser.add_mutually_exclusive_group()
    wind_group.add_argument("--show-wind", dest="show_wind", action="store_true")
    wind_group.add_argument("--no-wind", dest="show_wind", action="store_false")
    parser.set_defaults(show_wind=True)
    parser.add_argument("--output")
    parser.add_argument(
        "--export-bundle",
        metavar="PATH_STEM",
        help="Also save PATH_STEM.svg, PATH_STEM.pdf and a 600 dpi PATH_STEM.tiff.",
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.dpi < 72:
        raise ValueError("--dpi must be at least 72.")

    data = load_slice(args.slice)
    planning_overlays = []
    start = np.asarray(args.start, dtype=float) if args.start is not None else None
    goal = np.asarray(args.goal, dtype=float) if args.goal is not None else None
    if args.path:
        scenario_overlays, scenario_start, scenario_goal = _scenario_overlays(args.path)
        planning_overlays.extend(scenario_overlays)
        if start is None:
            start = scenario_start
        if goal is None:
            goal = scenario_goal
    if args.planners:
        if start is None or goal is None:
            raise ValueError("--start and --goal are required unless --path supplies them.")
        planning_overlays.extend(
            run_planners(
                data,
                args.planners,
                tuple(map(int, start)),
                tuple(map(int, goal)),
                cnn_checkpoint=args.cnn_checkpoint,
                device=args.device,
                rrt_steps=args.rrt_steps,
                max_dist=args.max_dist,
                stop_policy=args.stop_policy,
                seed=args.seed,
            )
        )
    figure, _, diagnostics = plot_fluent_slice(
        data,
        arrow_scale=args.arrow_scale,
        cmap=args.cmap,
        stride=args.stride,
        title=args.title,
        title_font_size=args.title_font_size,
        show_wind=args.show_wind,
        planning_overlays=planning_overlays,
        start=start,
        goal=goal,
        show_tree=args.show_tree,
        tree_alpha=args.tree_alpha,
    )
    if args.show_wind:
        sampling_text = (
            "每个非障碍且非静风栅格一个箭头"
            if args.stride == 1
            else f"箭头采样步长={args.stride}"
        )
        print(
            f"[2D slice] z={diagnostics['altitude_m']:.1f}m, {sampling_text}, "
            f"长度={diagnostics['arrow_length_m']:.2f}m，"
            f"箭头数={diagnostics['arrow_count']}"
        )
    else:
        print(f"[2D slice] z={diagnostics['altitude_m']:.1f}m, 风场箭头已关闭")
    if planning_overlays:
        print(
            f"[paths] 成功路径={diagnostics['successful_paths']}，"
            f"显示探索树边={diagnostics['tree_edges']}"
        )
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=args.dpi, bbox_inches="tight")
        print(f"2D 切片已保存: {destination.resolve()}")
    if args.export_bundle:
        exported = save_export_bundle(figure, args.export_bundle)
        print("导出组合已保存: " + ", ".join(str(path.resolve()) for path in exported))
    if args.show:
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()

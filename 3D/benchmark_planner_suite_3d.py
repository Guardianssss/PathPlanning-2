"""Unified 3D planner comparison for the CFD wind-field benchmark.

The suite separates three kinds of evidence:

1. geometric baselines (A*, Theta*, RRT family),
2. physics-objective controls (Energy-RRT* and Energy-Frontier-RRT*), and
3. the complete learned planner (CNN-RRT*).

Every planner receives the same map, endpoints, seed schedule, collision model,
and sampling budget.  Successful paths are re-evaluated with one shared metric
implementation, independent of the planner's internal objective.

Examples
--------
Core paper comparison::

    python 3D/benchmark_planner_suite_3d.py ^
      --map-list 3D/benchmark_results/test_maps_30.txt ^
      --planners distance_astar rrt_connect rrt_star energy_rrt_star ^
                 energy_frontier_rrt_star cnn_rrt_star ^
      --num-maps 10 --pairs-per-map 3 --runs 3 --sample-steps 3000 ^
      -o 3D/benchmark_results/planner_suite.csv

All implemented planners (slow because grid teachers are included)::

    python 3D/benchmark_planner_suite_3d.py ^
      --map-list 3D/benchmark_results/test_maps_30.txt --planners all
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import rankdata, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "3D"))

from benchmark_rrt_vs_cnn import (  # noqa: E402
    PATH_METRICS,
    _aggregate_runs,
    _path_metrics,
    _write_csv_records,
    build_map,
    generate_sg_pair,
)
from energy_dijkstra_teacher_3d import (  # noqa: E402
    DistanceAStarTeacher3D,
    EnergyAStarTeacher3D,
)
from python_motion_planning.common import Grid, Node, TYPES  # noqa: E402
from python_motion_planning.common.wind.uav_energy_3d import (  # noqa: E402
    DEFAULT_UAV_ENERGY_MODEL_3D,
    UAV3DEnergyModel,
)
from python_motion_planning.path_planner.graph_search.lazy_theta_star import (  # noqa: E402
    LazyThetaStar,
)
from python_motion_planning.path_planner.graph_search.theta_star import (  # noqa: E402
    ThetaStar,
)
from python_motion_planning.path_planner.sample_search.rrt import RRT  # noqa: E402
from python_motion_planning.path_planner.sample_search.rrt_connect import (  # noqa: E402
    RRTConnect,
)
from python_motion_planning.path_planner.sample_search.rrt_star import (  # noqa: E402
    RRTStar,
)
from python_motion_planning.path_planner.sample_search.rrt_star_cnn_3d import (  # noqa: E402
    CNNRRTStar3D,
)
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (  # noqa: E402
    load_patch_cnn_checkpoint,
)
from python_motion_planning.path_planner.sample_search.rrt_star_tangent3D import (  # noqa: E402
    RRTStarTangent3D,
)


class EnergyRRTStar3D(RRTStar):
    """RRT* with uniform/goal sampling and the manuscript energy objective."""

    def __init__(
        self,
        *args,
        energy_model: UAV3DEnergyModel | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.map_.dim != 3:
            raise ValueError("EnergyRRTStar3D requires a 3D Grid map.")
        self.energy_model = energy_model or DEFAULT_UAV_ENERGY_MODEL_3D

    def __str__(self) -> str:
        return "Energy-RRT* 3D"

    def _edge_cost(self, p1, p2) -> float:
        return self.energy_model.edge_energy(p1, p2, self.map_)


class EnergyFrontierRRTStar3D(EnergyRRTStar3D):
    """Energy-RRT* with unlearned goal/frontier/global mixed sampling.

    This is the hand-crafted-guidance control for CNN-RRT*.  The default rates
    are 5% goal, 20% frontier ellipsoid, and 75% global exploration.
    """

    def __init__(
        self,
        *args,
        frontier_rate: float = 0.20,
        longitudinal_sigma: float = 15.0,
        lateral_sigma: float = 6.0,
        vertical_sigma: float = 4.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not 0.0 <= frontier_rate <= 1.0 - self.goal_sample_rate:
            raise ValueError("frontier_rate and goal_sample_rate must sum to at most 1.")
        self.frontier_rate = float(frontier_rate)
        self.longitudinal_sigma = float(longitudinal_sigma)
        self.lateral_sigma = float(lateral_sigma)
        self.vertical_sigma = float(vertical_sigma)

    def __str__(self) -> str:
        return "Energy-Frontier-RRT* 3D"

    @staticmethod
    def _euclidean(p1, p2) -> float:
        return float(
            np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float))
        )

    def _frontier_points(self) -> list[tuple[float, ...]]:
        if not self._tree:
            return [self.start]
        parents = {
            node.parent for node in self._tree.values() if node.parent is not None
        }
        leaves = [
            point
            for point in self._tree
            if point not in parents and point != self.goal
        ]
        return leaves or list(self._tree)

    def _select_frontier(self) -> np.ndarray:
        frontiers = self._frontier_points()
        distances = np.asarray(
            [self._euclidean(point, self.goal) for point in frontiers], dtype=float
        )
        scale = max(self.max_dist * 4.0, 1.0)
        weights = np.exp(-(distances - distances.min()) / scale) + 0.05
        weights /= weights.sum()
        return np.asarray(
            frontiers[int(np.random.choice(len(frontiers), p=weights))], dtype=float
        )

    def _direction_basis(
        self, anchor: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        direction = np.asarray(self.goal, dtype=float) - anchor
        norm = float(np.linalg.norm(direction))
        forward = (
            direction / norm if norm > 1e-9 else np.asarray([1.0, 0.0, 0.0])
        )
        reference = np.asarray([0.0, 0.0, 1.0])
        if abs(float(np.dot(forward, reference))) > 0.9:
            reference = np.asarray([0.0, 1.0, 0.0])
        lateral = np.cross(forward, reference)
        lateral /= np.linalg.norm(lateral)
        vertical = np.cross(lateral, forward)
        return forward, lateral, vertical

    def _frontier_candidate(self) -> tuple[float, ...]:
        anchor = self._select_frontier()
        forward, lateral, vertical = self._direction_basis(anchor)
        longitudinal = np.random.normal(
            self.longitudinal_sigma * 0.65,
            self.longitudinal_sigma * 0.45,
        )
        point = (
            anchor
            + longitudinal * forward
            + np.random.normal(0.0, self.lateral_sigma) * lateral
            + np.random.normal(0.0, self.vertical_sigma) * vertical
        )
        upper = np.asarray(self.map_.shape, dtype=float) - 0.01
        return tuple(float(value) for value in np.clip(point, 0.0, upper))

    def _global_candidate(self) -> tuple[float, ...]:
        return tuple(
            random.uniform(-0.5, self.map_.shape[dimension] - 0.5)
            for dimension in range(self.dim)
        )

    def _generate_random_node(self) -> Node:
        draw = random.random()
        if draw < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)
        if draw < self.goal_sample_rate + self.frontier_rate:
            return Node(self._frontier_candidate(), None, 0, 0)
        return Node(self._global_candidate(), None, 0, 0)


@dataclass(frozen=True)
class PlannerDefinition:
    label: str
    family: str
    objective: str
    guidance: str
    deterministic: bool = False
    requires_model: bool = False


PLANNERS: dict[str, PlannerDefinition] = {
    "distance_astar": PlannerDefinition(
        "Distance A*", "grid", "length", "admissible heuristic", True
    ),
    "theta_star": PlannerDefinition(
        "Theta*", "grid any-angle", "length", "line-of-sight relaxation", True
    ),
    "lazy_theta_star": PlannerDefinition(
        "Lazy Theta*", "grid any-angle", "length", "lazy line-of-sight", True
    ),
    "rrt": PlannerDefinition("RRT", "sampling", "length", "uniform + goal"),
    "rrt_connect": PlannerDefinition(
        "RRT-Connect", "sampling", "length", "bidirectional uniform + goal"
    ),
    "rrt_star": PlannerDefinition(
        "RRT*", "sampling optimal", "length", "uniform + goal"
    ),
    "rrt_star_tangent": PlannerDefinition(
        "Tangent-RRT* 3D",
        "sampling optimal",
        "length",
        "uniform + goal + tangent pruning",
    ),
    "energy_rrt_star": PlannerDefinition(
        "Energy-RRT*", "sampling optimal", "energy", "uniform + goal"
    ),
    "energy_frontier_rrt_star": PlannerDefinition(
        "Energy-Frontier-RRT*",
        "sampling optimal",
        "energy",
        "goal + frontier + global",
    ),
    "cnn_rrt_star": PlannerDefinition(
        "CNN-RRT*",
        "sampling optimal",
        "energy",
        "CNN + goal + frontier + global",
        requires_model=True,
    ),
    "energy_astar": PlannerDefinition(
        "Energy A* teacher",
        "grid",
        "energy",
        "admissible energy heuristic",
        True,
    ),
}

DEFAULT_PLANNERS = [
    "distance_astar",
    "rrt",
    "rrt_connect",
    "rrt_star",
    "energy_rrt_star",
    "energy_frontier_rrt_star",
    "cnn_rrt_star",
]


def _star_stop_func(policy: str) -> Callable[[int, int | None, int], bool]:
    if policy == "first":
        return lambda current, first_success, maximum: (
            first_success is not None or current >= maximum
        )
    if policy == "budget":
        return lambda current, _first_success, maximum: current >= maximum
    raise ValueError(f"Unsupported stop policy: {policy}")


def make_planner(name: str, map_, start, goal, args):
    common = {
        "map_": map_,
        "start": start,
        "goal": goal,
    }
    sampling = {
        **common,
        "max_sample_step": args.sample_steps,
        "max_dist": args.max_dist,
        "goal_sample_rate": args.goal_rate,
        "use_faiss": not args.no_faiss,
    }
    star = {
        **sampling,
        "gamma": args.gamma,
        "stop_func": _star_stop_func(args.stop_policy),
    }
    if name == "distance_astar":
        return DistanceAStarTeacher3D(**common, diagonal=True)
    if name == "theta_star":
        return ThetaStar(**common, diagonal=True)
    if name == "lazy_theta_star":
        return LazyThetaStar(**common, diagonal=True)
    if name == "rrt":
        return RRT(**sampling)
    if name == "rrt_connect":
        return RRTConnect(**sampling)
    if name == "rrt_star":
        return RRTStar(**star)
    if name == "rrt_star_tangent":
        return RRTStarTangent3D(**star)
    if name == "energy_rrt_star":
        return EnergyRRTStar3D(**star)
    if name == "energy_frontier_rrt_star":
        return EnergyFrontierRRTStar3D(
            **star,
            frontier_rate=args.frontier_rate,
        )
    if name == "cnn_rrt_star":
        return CNNRRTStar3D(
            **star,
            model_path=args.model,
            device=args.device,
            n_candidates=args.candidates,
            candidate_queue_size=args.queue_size,
            cnn_rate=args.cnn_rate,
            frontier_rate=args.frontier_rate,
            global_rate=args.global_rate,
            stagnation_steps=args.stagnation_steps,
            stagnation_global_rate=args.stagnation_global_rate,
        )
    if name == "energy_astar":
        return EnergyAStarTeacher3D(**common, diagonal=True)
    raise KeyError(f"Unknown planner: {name}")


def _expanded_node_count(expand) -> int:
    if isinstance(expand, dict):
        return len(expand)
    if isinstance(expand, (list, tuple)):
        return sum(_expanded_node_count(item) for item in expand)
    return 0


def run_planner(
    planner_name: str,
    planner_factory: Callable[[], object],
    map_,
    clearance_field: np.ndarray,
    run_index: int,
    run_seed: int,
    fail_fast: bool = False,
) -> dict:
    """Run one planner once and return a schema-stable record."""
    random.seed(run_seed)
    np.random.seed(run_seed)
    init_start = time.perf_counter()
    try:
        planner = planner_factory()
        init_time = time.perf_counter() - init_start
        search_start = time.perf_counter()
        path, info = planner.plan()
        search_time = time.perf_counter() - search_start
        info = dict(info)
        record = {
            "planner": planner_name,
            "planner_label": PLANNERS[planner_name].label,
            "run": run_index,
            "seed": run_seed,
            "success": bool(info.get("success")),
            "error": "",
            "init_time": init_time,
            "search_time": search_time,
            "total_time": init_time + search_time,
            "expanded_nodes": _expanded_node_count(info.get("expand", {})),
            "first_success_step": info.get("first_success_step", float("nan")),
            "total_steps": info.get("total_step", float("nan")),
            "cnn_inference_calls": getattr(planner, "cnn_inference_calls", 0),
            "cnn_inference_time": getattr(planner, "cnn_inference_time", 0.0),
            "feature_extraction_time": getattr(
                planner, "feature_extraction_time", 0.0
            ),
        }
        if record["success"]:
            record.update(_path_metrics(path, map_, clearance_field))
        return record
    except Exception as error:  # keep a long batch alive and expose the failure
        if fail_fast:
            raise
        return {
            "planner": planner_name,
            "planner_label": PLANNERS[planner_name].label,
            "run": run_index,
            "seed": run_seed,
            "success": False,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(limit=8),
            "init_time": time.perf_counter() - init_start,
            "search_time": float("nan"),
            "total_time": float("nan"),
            "expanded_nodes": 0,
        }


def _finite(value) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def build_summary(rows: list[dict], planners: list[str]) -> list[dict]:
    summary = []
    for planner in planners:
        attempts = sum(int(row.get(f"{planner}_attempts", 0)) for row in rows)
        successes = sum(int(row.get(f"{planner}_successes", 0)) for row in rows)
        entry = {
            "planner": planner,
            "algorithm": PLANNERS[planner].label,
            "family": PLANNERS[planner].family,
            "objective": PLANNERS[planner].objective,
            "guidance": PLANNERS[planner].guidance,
            "n_scenarios": len(rows),
            "attempts": attempts,
            "successes": successes,
            "success_rate": successes / max(1, attempts),
        }
        for metric in PATH_METRICS:
            values = np.asarray(
                [
                    float(row[f"{planner}_{metric}"])
                    for row in rows
                    if row.get(f"{planner}_ok")
                    and _finite(row.get(f"{planner}_{metric}"))
                ],
                dtype=float,
            )
            if values.size:
                entry[f"{metric}_n"] = int(values.size)
                entry[f"{metric}_mean"] = float(values.mean())
                entry[f"{metric}_sd"] = (
                    float(values.std(ddof=1)) if values.size > 1 else 0.0
                )
                entry[f"{metric}_median"] = float(np.median(values))
        summary.append(entry)
    return summary


def build_pairwise_table(
    rows: list[dict], planners: list[str], reference: str
) -> list[dict]:
    output = []
    metrics = ("energy", "length", "search_time", "expanded_nodes", "min_clearance")
    for planner in planners:
        common = [
            row
            for row in rows
            if row.get(f"{planner}_ok")
            and row.get(f"{reference}_ok")
            and all(
                _finite(row.get(f"{planner}_{metric}"))
                and _finite(row.get(f"{reference}_{metric}"))
                for metric in metrics
            )
        ]
        entry = {
            "planner": planner,
            "algorithm": PLANNERS[planner].label,
            "reference": PLANNERS[reference].label,
            "n_paired_scenarios": len(common),
        }
        for metric in metrics:
            if not common:
                continue
            values = np.asarray([float(row[f"{planner}_{metric}"]) for row in common])
            reference_values = np.asarray(
                [float(row[f"{reference}_{metric}"]) for row in common]
            )
            relative = np.divide(
                values - reference_values,
                reference_values,
                out=np.full_like(values, np.nan),
                where=np.abs(reference_values) > 1e-12,
            )
            entry[f"{metric}_mean"] = float(values.mean())
            entry[f"{metric}_reference_mean"] = float(reference_values.mean())
            entry[f"{metric}_paired_difference"] = float(
                (values - reference_values).mean()
            )
            entry[f"{metric}_paired_relative_change"] = float(
                np.nanmean(relative)
            )
        output.append(entry)
    return output


def _holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[int(index)])
        adjusted[int(index)] = min(1.0, running)
    return adjusted.tolist()


def build_paired_tests(
    rows: list[dict], planners: list[str], reference: str
) -> list[dict]:
    tests: list[dict] = []
    for metric in ("energy", "length", "search_time"):
        family = []
        for planner in planners:
            if planner == reference:
                continue
            common = [
                row
                for row in rows
                if row.get(f"{planner}_ok")
                and row.get(f"{reference}_ok")
                and _finite(row.get(f"{planner}_{metric}"))
                and _finite(row.get(f"{reference}_{metric}"))
            ]
            by_map: dict[str, list[dict]] = defaultdict(list)
            for row in common:
                by_map[row["map"]].append(row)
            map_names = sorted(by_map)
            planner_values = np.asarray(
                [
                    np.mean(
                        [float(row[f"{planner}_{metric}"]) for row in by_map[name]]
                    )
                    for name in map_names
                ]
            )
            reference_values = np.asarray(
                [
                    np.mean(
                        [float(row[f"{reference}_{metric}"]) for row in by_map[name]]
                    )
                    for name in map_names
                ]
            )
            differences = planner_values - reference_values
            nonzero = differences[np.abs(differences) > 1e-12]
            if nonzero.size:
                ranks = rankdata(np.abs(nonzero))
                rank_biserial = float(
                    (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum())
                    / ranks.sum()
                )
                statistic, p_value = wilcoxon(
                    planner_values, reference_values, method="auto"
                )
            else:
                rank_biserial, statistic, p_value = 0.0, 0.0, 1.0
            family.append(
                {
                    "metric": metric,
                    "planner": PLANNERS[planner].label,
                    "reference": PLANNERS[reference].label,
                    "n_maps": len(map_names),
                    "n_scenarios": len(common),
                    "analysis_unit": "map mean (paired)",
                    "mean_paired_difference": (
                        float(differences.mean()) if differences.size else float("nan")
                    ),
                    "matched_rank_biserial": rank_biserial,
                    "wilcoxon_statistic": float(statistic),
                    "p_raw": float(p_value),
                }
            )
        for entry, adjusted in zip(
            family, _holm_adjust([item["p_raw"] for item in family]), strict=True
        ):
            entry["p_holm"] = adjusted
        tests.extend(family)
    return tests


def _resolve_planners(values: list[str]) -> list[str]:
    if values == ["all"]:
        return list(PLANNERS)
    unknown = sorted(set(values) - set(PLANNERS))
    if unknown:
        raise ValueError(
            f"Unknown planners: {', '.join(unknown)}. Choices: {', '.join(PLANNERS)}"
        )
    return list(dict.fromkeys(values))


def resolve_model_path(value: str, models_dir: str | Path = "models") -> Path:
    """Resolve and validate a checkpoint for the current 12-channel contract.

    ``auto`` scans newest-first and accepts only checkpoints that pass the same
    strict loader used by CNNRRTStar3D.  A missing explicit path reports the
    compatible candidates instead of failing with an obsolete default name.
    """
    models_dir = Path(models_dir)

    def compatible(path: Path) -> bool:
        try:
            load_patch_cnn_checkpoint(path, device="cpu")
            return True
        except (KeyError, RuntimeError, TypeError, ValueError):
            return False

    candidates = sorted(
        models_dir.glob("patch_cnn_3d*.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if value == "auto":
        for candidate in candidates:
            if compatible(candidate):
                return candidate
        raise FileNotFoundError(
            f"No checkpoint compatible with the current 12-channel PatchCNN was "
            f"found in {models_dir}. Train one with 3D/train_patch_cnn_3d.py."
        )

    requested = Path(value)
    if not requested.exists():
        compatible_candidates = [path for path in candidates if compatible(path)]
        suggestions = ", ".join(str(path) for path in compatible_candidates) or "none"
        raise FileNotFoundError(
            f"CNN checkpoint does not exist: {requested}. Compatible candidates: "
            f"{suggestions}. Use --model auto to select the newest one."
        )
    if not compatible(requested):
        compatible_candidates = [path for path in candidates if compatible(path)]
        suggestions = ", ".join(str(path) for path in compatible_candidates) or "none"
        raise ValueError(
            f"CNN checkpoint is incompatible with the current 12-channel model: "
            f"{requested}. Compatible candidates: {suggestions}."
        )
    return requested


def _load_cases(args) -> list[tuple[Path, Path]]:
    allowed_maps = {
        line.strip()
        for line in Path(args.map_list).read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if not allowed_maps:
        raise ValueError("--map-list is empty; an explicit held-out split is required.")
    geometry_candidates = {
        path.resolve(): path
        for directory in args.geometry
        for path in Path(directory).glob("building_*json")
        if path.stem in allowed_maps
    }
    geometries = sorted(
        geometry_candidates.values(), key=lambda path: path.stem
    )[: args.num_maps]
    cases: list[tuple[Path, Path]] = []
    for geometry in geometries:
        exact = Path(args.wind) / f"{geometry.stem}.npy"
        winds = ([exact] if exact.exists() else []) + sorted(
            Path(args.wind).glob(f"{geometry.stem}__*.npy")
        )
        cases.extend((geometry, wind) for wind in winds)
    if not cases:
        raise FileNotFoundError("No geometry/wind cases matched the requested split.")
    return cases


def audit_planners(planners: list[str], args) -> int:
    """Run selected planners on a small obstacle-free 3D wind map."""
    audit_args = copy.copy(args)
    audit_args.sample_steps = 300
    audit_args.max_dist = 5.0
    audit_args.goal_rate = 0.05
    audit_args.no_faiss = True
    audit_args.stop_policy = "first"
    map_ = Grid(bounds=[[0, 15], [0, 15], [0, 15]], resolution=1)
    wind = np.zeros((*map_.shape, 3), dtype=float)
    wind[..., 0] = 2.0
    map_.set_dense_wind_3d(wind)
    map_.update_esdf()
    start, goal = (1, 1, 1), (13, 13, 13)
    failures = 0
    print("Planner interface audit (15^3 free grid, 2 m/s x-wind):")
    for name in planners:
        random.seed(7)
        np.random.seed(7)
        try:
            planner = make_planner(name, map_, start, goal, audit_args)
            path, info = planner.plan()
            success = bool(info.get("success"))
            print(
                f"  {name:<27} interface=OK success={success} "
                f"points={len(path)}"
            )
            failures += int(not success)
        except Exception as error:
            failures += 1
            print(f"  {name:<27} ERROR {type(error).__name__}: {error}")
    return failures


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Unified comparison of geometric, energy-aware, and CNN 3D planners."
    )
    parser.add_argument(
        "--geometry",
        nargs="+",
        default=[
            "3D/fluent_batch/geometry_sparse",
            "3D/fluent_batch/geometry_normal",
            "3D/fluent_batch/geometry_dense",
        ],
        help="One or more directories containing held-out building JSON files.",
    )
    parser.add_argument("--wind", default="3D/fluent_batch/wind_fields")
    parser.add_argument(
        "--model",
        default="auto",
        help="12-channel checkpoint path, or 'auto' to select the newest compatible model.",
    )
    parser.add_argument(
        "--map-list",
        help="Explicit held-out map list; required unless --list-planners or --audit-only is used.",
    )
    parser.add_argument("--planners", nargs="+", default=DEFAULT_PLANNERS)
    parser.add_argument("--reference", default="cnn_rrt_star")
    parser.add_argument("--num-maps", type=int, default=30)
    parser.add_argument("--pairs-per-map", type=int, default=3)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--sample-steps", type=int, default=3000)
    parser.add_argument("--stop-policy", choices=("first", "budget"), default="first")
    parser.add_argument("--max-dist", type=float, default=5.0)
    parser.add_argument("--goal-rate", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=50.0)
    parser.add_argument("--cnn-rate", type=float, default=0.60)
    parser.add_argument("--frontier-rate", type=float, default=0.20)
    parser.add_argument("--global-rate", type=float, default=0.15)
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--queue-size", type=int, default=6)
    parser.add_argument("--stagnation-steps", type=int, default=100)
    parser.add_argument("--stagnation-global-rate", type=float, default=0.30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-faiss", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--list-planners", action="store_true", help="Print the planner registry and exit."
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Run a small synthetic end-to-end interface audit and exit.",
    )
    parser.add_argument("-o", "--output", default="3D/benchmark_results/planner_suite.csv")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    planners = _resolve_planners(args.planners)
    if args.list_planners:
        for name in planners:
            definition = PLANNERS[name]
            print(
                f"{name:<27} {definition.label:<24} "
                f"objective={definition.objective:<6} guidance={definition.guidance}"
            )
        return 0
    if any(PLANNERS[name].requires_model for name in planners):
        args.model = str(resolve_model_path(args.model))
        print(f"CNN checkpoint: {args.model}")
    if args.audit_only:
        return int(audit_planners(planners, args) > 0)
    if args.reference not in planners:
        raise ValueError("--reference must also be included in --planners.")
    if not args.map_list:
        raise ValueError("--map-list is required for CFD benchmark runs.")

    cases = _load_cases(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    runs_output = output.with_name(f"{output.stem}_runs{output.suffix}")
    rng = np.random.RandomState(args.seed)
    rows: list[dict] = []
    run_records: list[dict] = []

    print("Algorithms: " + ", ".join(PLANNERS[name].label for name in planners))
    print(
        f"Cases={len(cases)}, endpoint pairs/case={args.pairs_per_map}, "
        f"runs={args.runs}, steps={args.sample_steps}, stop={args.stop_policy}"
    )

    for case_index, (geometry_path, wind_path) in enumerate(cases):
        with geometry_path.open(encoding="utf-8") as file:
            buildings = json.load(file).get("buildings", [])
        map_ = build_map(buildings, wind_path)
        free_mask = map_.type_map.data == TYPES.FREE
        clearance_field = distance_transform_edt(free_mask)
        obstacle_density = float(
            np.count_nonzero(map_.type_map.data == TYPES.OBSTACLE)
            / map_.type_map.data.size
        )
        print(
            f"[{case_index + 1}/{len(cases)}] "
            f"{geometry_path.stem}/{wind_path.stem}"
        )

        for pair_index in range(args.pairs_per_map):
            endpoints = generate_sg_pair(map_, rng)
            if endpoints is None:
                print(f"  pair {pair_index}: endpoint generation failed")
                continue
            start, goal = endpoints
            scenario = (
                f"{geometry_path.stem}__{wind_path.stem}_pair_{pair_index:03d}"
            )
            scenario_seed = args.seed + case_index * 100_000 + pair_index * 100
            row = {
                "map": geometry_path.stem,
                "wind": wind_path.stem,
                "scenario": scenario,
                "start": str(start),
                "goal": str(goal),
                "obstacle_density": obstacle_density,
                "straight_distance": math.dist(start, goal),
                "sample_steps": args.sample_steps,
                "stop_policy": args.stop_policy,
            }

            for planner_name in planners:
                definition = PLANNERS[planner_name]
                repeats = 1 if definition.deterministic else args.runs
                current_records = [
                    run_planner(
                        planner_name,
                        lambda name=planner_name: make_planner(
                            name, map_, start, goal, args
                        ),
                        map_,
                        clearance_field,
                        run_index,
                        scenario_seed + run_index,
                        args.fail_fast,
                    )
                    for run_index in range(repeats)
                ]
                for record in current_records:
                    record.update(
                        {
                            "map": geometry_path.stem,
                            "wind": wind_path.stem,
                            "scenario": scenario,
                            "start": str(start),
                            "goal": str(goal),
                            "obstacle_density": obstacle_density,
                            "straight_distance": math.dist(start, goal),
                        }
                    )
                run_records.extend(current_records)
                aggregate = _aggregate_runs(current_records)
                row.update(
                    {
                        f"{planner_name}_{key}": value
                        for key, value in aggregate.items()
                    }
                )
                status = "OK" if aggregate["ok"] else "FAIL"
                energy = aggregate.get("energy")
                print(
                    f"  pair {pair_index} {definition.label:<23} {status:<4} "
                    + (f"E={energy:.2f}" if energy is not None else "")
                )

            rows.append(row)
            _write_csv_records(output, rows)
            _write_csv_records(runs_output, run_records)

    summary = build_summary(rows, planners)
    pairwise = build_pairwise_table(rows, planners, args.reference)
    tests = build_paired_tests(rows, planners, args.reference)
    outputs = {
        output: rows,
        runs_output: run_records,
        output.with_name(f"{output.stem}_summary{output.suffix}"): summary,
        output.with_name(f"{output.stem}_paired{output.suffix}"): pairwise,
        output.with_name(f"{output.stem}_tests{output.suffix}"): tests,
    }
    for path, records in outputs.items():
        _write_csv_records(path, records)
        print(f"Saved: {path}")

    metadata = {
        "arguments": vars(args),
        "planners": {
            name: PLANNERS[name].__dict__ for name in planners
        },
        "metric_note": (
            "Success uses all attempts; path metrics use successful runs. "
            "Pairwise tables use the per-method intersection with the reference."
        ),
    }
    metadata_path = output.with_name(f"{output.stem}_metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

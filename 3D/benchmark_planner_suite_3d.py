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
import ast
import copy
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.stats import rankdata, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "3D"))
sys.path.insert(0, str(PROJECT_ROOT / "3D" / "external" / "RRTformer" / "3d"))
sys.path.insert(0, str(PROJECT_ROOT / "3D" / "external" / "nirrt_star"))

from final_cnn_rrt_star_config import metadata_contract  # noqa: E402
from benchmark_rrt_vs_cnn import (  # noqa: E402
    DETAILED_TIMING_METRICS,
    PATH_QUALITY_METRICS,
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
from python_motion_planning.path_planner.sample_search.rrt_star_guided_3d import (  # noqa: E402
    APFRRTStar3D,
    InformedRRTStar3D,
)
from python_motion_planning.path_planner.sample_search.rrt_star_p0_3d import (  # noqa: E402
    BITStar3D,
    BidirectionalRRTStar3D,
    HeuristicBidirectionalRRTStar3D,
    LegacyVFRRT3D,
    RRTSharp3D,
    RRTStarSmart3D,
    SORRTStar3D,
    TRRT3D,
    VFRRT3D,
)
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (  # noqa: E402
    NO_WIND_CHANNELS, load_patch_cnn_checkpoint,
)
from python_motion_planning.path_planner.sample_search.rrt_star_tangent3D import (  # noqa: E402
    RRTStarTangent3D,
)
from python_motion_planning.path_planner.sample_search.rrt_star_wind_cone_3d import (  # noqa: E402
    WindConeRRTStar3D,
)
from rrt_star_3d import ProjectRRTFormerRRTStar3D  # noqa: E402
from project_nrrt_star_3d import ProjectNRRTStar3D  # noqa: E402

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
    "informed_rrt_star": PlannerDefinition(
        "Informed RRT*", "sampling optimal", "length", "direct informed ellipsoid"
    ),
    "bidirectional_rrt_star": PlannerDefinition(
        "Bidirectional RRT*", "sampling optimal", "length",
        "alternating RRT* trees + best collision-free bridge",
    ),
    "heuristic_bidirectional_rrt_star": PlannerDefinition(
        "Heuristic Bidirectional RRT*", "sampling optimal", "length",
        "bidirectional RRT* + start-goal prolate corridor",
    ),
    "rrt_star_smart": PlannerDefinition(
        "RRT*-Smart", "sampling optimal", "length",
        "incumbent-path beacon sampling + RRT* rewiring",
    ),
    "rrt_sharp": PlannerDefinition(
        "RRT#", "sampling optimal", "length",
        "one-step lookahead + priority-queue consistency repair",
    ),
    "sorrt_star": PlannerDefinition(
        "SORRT*", "sampling optimal", "length",
        "heuristic sample ordering + informed set",
    ),
    "bit_star": PlannerDefinition(
        "BIT*-ordered RRT*", "sampling optimal", "length",
        "admissible batch ordering + bounded incremental steering",
    ),
    "vfrrt": PlannerDefinition(
        "Energy-Goal VFRRT", "sampling", "length",
        "goal-progress-constrained wind + clearance field + global exploration",
    ),
    "vfrrt_legacy": PlannerDefinition(
        "VFRRT (Legacy)", "sampling", "length",
        "wind-only vector steering + global target mixture",
    ),
    "trrt": PlannerDefinition(
        "TRRT", "sampling", "length",
        "clearance/headwind transition test + RRT* rewiring",
    ),
    "apf_rrt_star": PlannerDefinition(
        "APF-RRT*",
        "sampling optimal",
        "length",
        "goal attraction + ESDF obstacle repulsion + global exploration",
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
    "wind_cone_rrt_star": PlannerDefinition(
        "Wind-Cone-RRT*",
        "sampling optimal",
        "energy",
        "analytical 3D goal + local wind + ESDF directional cone + global",
    ),
    "rrtformer_3d": PlannerDefinition(
        "RRT*former-3D",
        "learning-guided sampling optimal",
        "energy",
        "corrected official occupancy/tree Transformer + global exploration",
        requires_model=True,
    ),
    "nrrt_star_3d": PlannerDefinition(
        "NRRT*-3D",
        "learning-guided sampling optimal",
        "energy",
        "official PointNet++ path-region prediction + global exploration",
        requires_model=True,
    ),
    "cnn_rrt_star": PlannerDefinition(
        "CNN-RRT*",
        "sampling optimal",
        "energy",
        "V5A-0 ranked Top-8 shortlist + Top-6 queue + global fallback",
        requires_model=True,
    ),
    "cnn_rrt_star_random_rank": PlannerDefinition(
        "CNN-RRT* (Random-Rank)",
        "sampling optimal",
        "energy",
        "randomized prefilter shortlist and final ordering + goal + global fallback",
        requires_model=True,
    ),
    "cnn_rrt_star_no_queue": PlannerDefinition(
        "CNN-RRT* (No-Queue)",
        "sampling optimal",
        "energy",
        "CNN top-1 without queue reuse + goal + global fallback",
        requires_model=True,
    ),
    "cnn_rrt_star_no_frontier": PlannerDefinition(
        "CNN-RRT* (No-Frontier, CNN-Reallocated)",
        "sampling optimal",
        "energy",
        "frontier probability reallocated to CNN + goal + global",
        requires_model=True,
    ),
    "cnn_rrt_star_global_pool": PlannerDefinition(
        "CNN-RRT* (No Tree-Frontier Pool)",
        "sampling optimal",
        "energy",
        "CNN-ranked globally uniform candidate pool + goal + global fallback",
        requires_model=True,
    ),
    "cnn_rrt_star_no_stagnation": PlannerDefinition(
        "CNN-RRT* (No-Stagnation)",
        "sampling optimal",
        "energy",
        "fixed 5/80/15 goal/CNN/global sampling",
        requires_model=True,
    ),
    "cnn_rrt_star_no_wind": PlannerDefinition(
        "CNN-RRT* (Strict NoWind)",
        "sampling optimal",
        "energy",
        "matched V5A-0 trained without the four local wind channels",
        requires_model=True,
    ),
    "cnn_rrt_star_mask_local_wind": PlannerDefinition(
        "CNN-RRT* (Masked Local Wind)",
        "sampling optimal",
        "energy",
        "same checkpoints with four local wind-patch channels masked at inference",
        requires_model=True,
    ),
    "cnn_rrt_star_no_energy_parent": PlannerDefinition(
        "CNN-RRT* (No Energy Parent)",
        "sampling optimal", "energy",
        "nearest-node parent + energy rewiring; otherwise full CNN-RRT*",
        requires_model=True,
    ),
    "cnn_rrt_star_no_rewire": PlannerDefinition(
        "CNN-RRT* (No Rewire)",
        "sampling feasible", "energy",
        "energy-aware parent selection without neighborhood rewiring",
        requires_model=True,
    ),
    "cnn_rrt_star_length_tree": PlannerDefinition(
        "WING-RRT* (Length-based Tree Updates)",
        "sampling optimal", "length",
        "full CNN/frontier sampler; length-based parent selection and rewiring",
        requires_model=True,
    ),
    "cnn_rrt_star_no_parent_no_rewire": PlannerDefinition(
        "CNN-RRT* (No Parent/No Rewire)",
        "sampling feasible", "energy",
        "nearest-node parent without neighborhood rewiring",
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


def make_planner(name: str, map_, start, goal, args, run_seed: int = 0):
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
    if name == "informed_rrt_star":
        return InformedRRTStar3D(**star)
    if name == "bidirectional_rrt_star":
        return BidirectionalRRTStar3D(**star)
    if name == "heuristic_bidirectional_rrt_star":
        return HeuristicBidirectionalRRTStar3D(
            **star,
            heuristic_rate=args.heuristic_birrt_rate,
            heuristic_stretch=args.heuristic_birrt_stretch,
        )
    if name == "rrt_star_smart":
        return RRTStarSmart3D(
            **star, beacon_rate=args.smart_beacon_rate,
            beacon_radius=args.smart_beacon_radius,
        )
    if name == "rrt_sharp":
        return RRTSharp3D(**star, repair_limit=args.rrt_sharp_repair_limit)
    if name == "sorrt_star":
        return SORRTStar3D(**star, sample_batch_size=args.sorrt_batch_size)
    if name == "bit_star":
        return BITStar3D(**star, batch_size=args.bit_batch_size)
    if name == "vfrrt":
        return VFRRT3D(
            **star,
            vector_field_weight=args.vfrrt_weight,
            global_sample_rate=args.vfrrt_global_rate,
            goal_weight=args.vfrrt_goal_weight,
            wind_weight=args.vfrrt_wind_weight,
            clearance_weight=args.vfrrt_clearance_weight,
            clearance_radius=args.vfrrt_clearance_radius,
            wind_reference_speed=args.vfrrt_wind_reference_speed,
            min_progress_cos=args.vfrrt_min_progress_cos,
        )
    if name == "vfrrt_legacy":
        return LegacyVFRRT3D(**star, vector_field_weight=0.50)
    if name == "trrt":
        return TRRT3D(
            **star,
            initial_temperature=args.trrt_temperature,
            temperature_factor=args.trrt_temperature_factor,
            max_failures=args.trrt_max_failures,
            clearance_weight=args.trrt_clearance_weight,
            headwind_weight=args.trrt_headwind_weight,
        )
    if name == "apf_rrt_star":
        return APFRRTStar3D(
            **star,
            apf_rate=args.apf_rate,
            apf_step=args.apf_step,
            attraction_gain=args.apf_attraction,
            repulsion_gain=args.apf_repulsion,
            influence_radius=args.apf_radius,
        )
    if name == "rrt_star_tangent":
        return RRTStarTangent3D(**star)
    if name == "energy_rrt_star":
        return EnergyRRTStar3D(**star)
    if name == "energy_frontier_rrt_star":
        return EnergyFrontierRRTStar3D(
            **star,
            frontier_rate=args.frontier_rate,
        )
    if name == "wind_cone_rrt_star":
        return WindConeRRTStar3D(
            **star,
            cone_rate=args.wind_cone_rate,
            cone_half_angle_deg=args.wind_cone_half_angle,
            goal_weight=args.wind_cone_goal_weight,
            wind_weight=args.wind_cone_wind_weight,
            clearance_weight=args.wind_cone_clearance_weight,
        )
    if name == "rrtformer_3d":
        return ProjectRRTFormerRRTStar3D(
            **star,
            model_path=args.rrtformer_model,
            device=args.device,
            rrtformer_rate=args.rrtformer_rate,
            sampling_std=args.rrtformer_sampling_std,
            max_branch_nodes=args.rrtformer_max_branch_nodes,
        )
    if name == "nrrt_star_3d":
        return ProjectNRRTStar3D(
            **star,
            model_path=args.nrrt_model,
            device=args.device,
            neural_rate=args.nrrt_rate,
            score_threshold=args.nrrt_score_threshold,
            min_guidance_points=args.nrrt_min_guidance_points,
            point_seed=run_seed,
        )
    cnn_variants = {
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
    }
    if name in cnn_variants:
        checkpoint = (
            args.no_wind_prefilter_model
            if name == "cnn_rrt_star_no_wind"
            else args.cnn_prefilter_model
        )
        return CNNRRTStar3D(
            **star,
            tree_objective=("length" if name == "cnn_rrt_star_length_tree" else "energy"),
            model_path=checkpoint,
            device=args.device,
            n_candidates=args.candidates,
            candidate_queue_size=(
                1 if name == "cnn_rrt_star_no_queue" else args.queue_size
            ),
            cnn_rate=(
                args.cnn_rate + args.cnn_direct_frontier_rate
                if name == "cnn_rrt_star_no_frontier"
                else args.cnn_rate
            ),
            frontier_rate=(
                0.0 if name == "cnn_rrt_star_no_frontier"
                else args.cnn_direct_frontier_rate
            ),
            global_rate=args.global_rate,
            stagnation_steps=args.stagnation_steps,
            stagnation_global_rate=(
                args.global_rate
                if name == "cnn_rrt_star_no_stagnation"
                else args.stagnation_global_rate
            ),
            ranking_mode=(
                "random" if name == "cnn_rrt_star_random_rank"
                else args.cnn_ranking_mode
            ),
            ranking_seed=run_seed,
            frontier_mode=args.cnn_frontier_mode,
            phase_aware=args.cnn_phase_aware,
            two_stage_top_k=args.cnn_two_stage_top_k,
            candidate_execution=args.cnn_candidate_execution,
            detailed_timing=getattr(args, "cnn_detailed_timing", False),
            admissible_neighbor_prefilter=getattr(
                args, "cnn_admissible_neighbor_prefilter", True,
            ),
            collision_cache_size=getattr(args, "cnn_collision_cache_size", 100_000),
            edge_energy_cache_size=getattr(args, "cnn_edge_energy_cache_size", 100_000),
            candidate_pool_mode=(
                "global" if name == "cnn_rrt_star_global_pool" else "frontier_mixed"
            ),
            runtime_masked_channels=(
                tuple(NO_WIND_CHANNELS)
                if name in {"cnn_rrt_star_mask_local_wind", "cnn_rrt_star_no_wind"}
                else ()
            ),
            context_window_size=args.cnn_context_window_size,
            energy_parent_selection=name not in {
                "cnn_rrt_star_no_energy_parent",
                "cnn_rrt_star_no_parent_no_rewire",
            },
            energy_rewiring=name not in {
                "cnn_rrt_star_no_rewire",
                "cnn_rrt_star_no_parent_no_rewire",
            },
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
    save_path: bool = False,
) -> dict:
    """Run one planner once and return a schema-stable record."""
    random.seed(run_seed)
    np.random.seed(run_seed)
    try:
        import torch

        torch.manual_seed(run_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(run_seed)
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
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
            "first_solution_time": info.get(
                "first_solution_time", float("nan")
            ),
            "total_time": init_time + search_time,
            "expanded_nodes": _expanded_node_count(info.get("expand", {})),
            "first_success_step": info.get("first_success_step", float("nan")),
            "total_steps": info.get("total_step", float("nan")),
            "cnn_inference_calls": getattr(planner, "cnn_inference_calls", 0),
            "cnn_inference_time": getattr(planner, "cnn_inference_time", 0.0),
            "feature_extraction_time": getattr(
                planner, "feature_extraction_time", 0.0
            ),
            "prefilter_inference_time": getattr(
                planner, "prefilter_inference_time", 0.0
            ),
            "candidate_projection_count": getattr(
                planner, "candidate_projection_count", 0
            ),
            "stagnation_event_count": getattr(
                planner, "stagnation_event_count", 0
            ),
            "stagnation_active_steps": getattr(
                planner, "stagnation_active_steps", 0
            ),
        }
        for metric in DETAILED_TIMING_METRICS:
            record[metric] = getattr(planner, metric, 0)
        if record["success"]:
            record.update(_path_metrics(path, map_, clearance_field))
            first_path = info.get("first_solution_path")
            if first_path:
                record.update({
                    f"first_solution_{metric}": value
                    for metric, value in _path_metrics(
                        first_path, map_, clearance_field
                    ).items()
                })
                record["first_solution_expanded_nodes"] = info.get(
                    "first_solution_expanded_nodes", float("nan")
                )
                if save_path:
                    record["first_solution_path_json"] = json.dumps(
                        [list(map(float, point)) for point in first_path],
                        separators=(",", ":"),
                    )
            if save_path:
                record["path_json"] = json.dumps(
                    [list(map(float, point)) for point in path],
                    separators=(",", ":"),
                )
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


def _first_solution_run_records(records: list[dict]) -> list[dict]:
    """Project dual-snapshot run records onto their first feasible solution."""
    projected = []
    for source in records:
        record = dict(source)
        first_ok = _finite(source.get("first_solution_energy"))
        record["success"] = first_ok
        for metric in PATH_QUALITY_METRICS:
            record[metric] = source.get(
                f"first_solution_{metric}", float("nan")
            )
        record["search_time"] = source.get(
            "first_solution_time", float("nan")
        )
        record["expanded_nodes"] = source.get(
            "first_solution_expanded_nodes", float("nan")
        )
        record["total_steps"] = source.get(
            "first_success_step", float("nan")
        )
        init_time = source.get("init_time", float("nan"))
        first_time = record["search_time"]
        record["total_time"] = (
            float(init_time) + float(first_time)
            if _finite(init_time) and _finite(first_time)
            else float("nan")
        )
        if "first_solution_path_json" in source:
            record["path_json"] = source["first_solution_path_json"]
        projected.append(record)
    return projected


def _first_solution_rows(rows: list[dict], planners: list[str]) -> list[dict]:
    """Project scenario aggregates onto the first-solution snapshot."""
    projected = []
    for source in rows:
        row = dict(source)
        row["stop_policy"] = "first_snapshot_from_budget"
        for planner in planners:
            prefix = f"{planner}_"
            first_ok = _finite(source.get(f"{prefix}first_solution_energy"))
            row[f"{prefix}ok"] = first_ok
            for count in ("attempts", "successes", "success_rate"):
                row[f"{prefix}{count}"] = source.get(f"{prefix}{count}")
            for metric in PATH_QUALITY_METRICS:
                source_key = f"{prefix}first_solution_{metric}"
                row[f"{prefix}{metric}"] = source.get(source_key, float("nan"))
                row[f"{prefix}{metric}_sd"] = source.get(
                    f"{source_key}_sd", float("nan")
                )
            row[f"{prefix}search_time"] = source.get(
                f"{prefix}first_solution_time", float("nan")
            )
            row[f"{prefix}first_solution_time"] = row[f"{prefix}search_time"]
            row[f"{prefix}expanded_nodes"] = source.get(
                f"{prefix}first_solution_expanded_nodes", float("nan")
            )
            row[f"{prefix}total_steps"] = source.get(
                f"{prefix}first_success_step", float("nan")
            )
            init_time = source.get(f"{prefix}init_time", float("nan"))
            first_time = row[f"{prefix}search_time"]
            row[f"{prefix}total_time"] = (
                float(init_time) + float(first_time)
                if _finite(init_time) and _finite(first_time)
                else float("nan")
            )
        projected.append(row)
    return projected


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


def _bootstrap_mean_ci(
    values: np.ndarray,
    rng: np.random.RandomState,
    samples: int,
) -> tuple[float, float]:
    """Percentile CI for a mean, resampling independent map clusters."""
    values = np.asarray(values, dtype=float)
    if not values.size:
        return float("nan"), float("nan")
    draws = rng.randint(0, len(values), size=(samples, len(values)))
    bootstrap_means = values[draws].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, (0.025, 0.975))
    return float(lower), float(upper)


def build_pairwise_table(
    rows: list[dict],
    planners: list[str],
    reference: str,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 42,
) -> list[dict]:
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    output = []
    rng = np.random.RandomState(bootstrap_seed)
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
        common_by_map: dict[str, list[dict]] = defaultdict(list)
        for row in common:
            common_by_map[row["map"]].append(row)
        entry["n_paired_maps"] = len(common_by_map)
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
            comparator_denominator = np.divide(
                reference_values - values,
                values,
                out=np.full_like(values, np.nan),
                where=np.abs(values) > 1e-12,
            )
            entry[f"{metric}_reference_change_vs_planner"] = float(
                np.nanmean(comparator_denominator)
            )
            map_differences = np.asarray([
                np.mean([
                    float(row[f"{planner}_{metric}"])
                    - float(row[f"{reference}_{metric}"])
                    for row in common_by_map[map_name]
                ])
                for map_name in sorted(common_by_map)
            ])
            map_relative_changes = np.asarray([
                np.nanmean([
                    (
                        float(row[f"{planner}_{metric}"])
                        - float(row[f"{reference}_{metric}"])
                    ) / float(row[f"{reference}_{metric}"])
                    for row in common_by_map[map_name]
                    if abs(float(row[f"{reference}_{metric}"])) > 1e-12
                ])
                for map_name in sorted(common_by_map)
            ])
            difference_ci = _bootstrap_mean_ci(
                map_differences, rng, bootstrap_samples
            )
            relative_ci = _bootstrap_mean_ci(
                map_relative_changes[np.isfinite(map_relative_changes)],
                rng,
                bootstrap_samples,
            )
            entry[f"{metric}_difference_ci95_low"] = difference_ci[0]
            entry[f"{metric}_difference_ci95_high"] = difference_ci[1]
            entry[f"{metric}_relative_change_ci95_low"] = relative_ci[0]
            entry[f"{metric}_relative_change_ci95_high"] = relative_ci[1]

        success_by_map: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if (
                int(row.get(f"{planner}_attempts", 0)) > 0
                and int(row.get(f"{reference}_attempts", 0)) > 0
            ):
                success_by_map[row["map"]].append(row)
        success_differences = []
        for map_name in sorted(success_by_map):
            map_rows = success_by_map[map_name]
            planner_attempts = sum(
                int(row[f"{planner}_attempts"]) for row in map_rows
            )
            reference_attempts = sum(
                int(row[f"{reference}_attempts"]) for row in map_rows
            )
            planner_rate = sum(
                int(row[f"{planner}_successes"]) for row in map_rows
            ) / planner_attempts
            reference_rate = sum(
                int(row[f"{reference}_successes"]) for row in map_rows
            ) / reference_attempts
            success_differences.append(planner_rate - reference_rate)
        success_ci = _bootstrap_mean_ci(
            np.asarray(success_differences), rng, bootstrap_samples
        )
        entry["success_rate_difference"] = (
            float(np.mean(success_differences))
            if success_differences else float("nan")
        )
        entry["success_rate_difference_ci95_low"] = success_ci[0]
        entry["success_rate_difference_ci95_high"] = success_ci[1]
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reproducibility_metadata() -> dict:
    """Capture enough state to reject cross-version sensitivity comparisons."""
    tracked = [
        Path(__file__).resolve(),
        PROJECT_ROOT / "3D" / "final_cnn_rrt_star_config.py",
        PROJECT_ROOT
        / "python_motion_planning-2.0/src/python_motion_planning/path_planner/"
        "sample_search/rrt_star.py",
        PROJECT_ROOT
        / "python_motion_planning-2.0/src/python_motion_planning/path_planner/"
        "sample_search/rrt_star_cnn_3d.py",
        PROJECT_ROOT
        / "python_motion_planning-2.0/src/python_motion_planning/path_planner/"
        "sample_search/rrt_star_wind_cone_3d.py",
        PROJECT_ROOT
        / "python_motion_planning-2.0/src/python_motion_planning/path_planner/"
        "sample_search/nn_sampling_patch_3d.py",
        PROJECT_ROOT
        / "python_motion_planning-2.0/src/python_motion_planning/common/wind/"
        "uav_energy_3d.py",
    ]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unavailable", None
    packages: dict[str, str] = {"numpy": np.__version__}
    for module_name in ("scipy", "torch", "faiss"):
        try:
            module = __import__(module_name)
            packages[module_name] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            packages[module_name] = "not installed"
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "python": sys.version,
        "platform": platform.platform(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED", "not set"),
        "packages": packages,
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): _sha256(path)
            for path in tracked
            if path.is_file()
        },
    }


def resolve_model_path(
    value: str,
    models_dir: str | Path = "models",
    required_masked_channels: tuple[str, ...] | None = None,
) -> Path:
    """Resolve and validate a V5A-0 checkpoint for the 12-channel contract.

    ``auto`` prefers the frozen final checkpoint, then scans other PatchCNN
    checkpoints newest-first. A V7 groupwise ranker is never accepted here.
    """
    models_dir = Path(models_dir)

    def compatible(path: Path) -> bool:
        try:
            _, _, config = load_patch_cnn_checkpoint(path, device="cpu")
            masked = tuple(config.get("masked_channels", ()))
            return (
                config.get("architecture") == "v5a0"
                and int(config.get("patch_size", 0)) == 9
                and (
                    required_masked_channels is None
                    or masked == required_masked_channels
                )
            )
        except (KeyError, RuntimeError, TypeError, ValueError):
            return False

    production = (
        PROJECT_ROOT / "3D" / "models" / "final_cnn_rrt_star"
        / "prefilter_v5a0.pt"
    )
    candidates = sorted(
        set(models_dir.glob("patch_cnn_3d*.pt"))
        | set((PROJECT_ROOT / "3D" / "models").glob("**/prefilter_v5a0*.pt")),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if value == "auto":
        if production.exists() and compatible(production):
            return production
        preferred = models_dir / "patch_cnn_3d_u258_quality_p9_seed42.pt"
        if preferred in candidates and compatible(preferred):
            return preferred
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
            f"{suggestions}. Use --cnn-prefilter-model auto to select V5A-0."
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
    for geometry_index, geometry in enumerate(geometries):
        exact = Path(args.wind) / f"{geometry.stem}.npy"
        winds = ([exact] if exact.exists() else []) + sorted(
            Path(args.wind).glob(f"{geometry.stem}__*.npy")
        )
        if args.one_wind_per_map:
            target_speed = (2, 5, 8)[geometry_index % 3]
            winds = [
                wind for wind in winds
                if wind.stem.endswith(f"__u{target_speed}")
            ]
            if not winds:
                raise FileNotFoundError(
                    f"No u{target_speed} wind field found for {geometry.stem}"
                )
        elif args.wind_speeds:
            suffixes = {f"__u{speed}" for speed in args.wind_speeds}
            winds = [wind for wind in winds if any(wind.stem.endswith(suffix) for suffix in suffixes)]
        cases.extend((geometry, wind) for wind in winds)
    if not cases:
        raise FileNotFoundError("No geometry/wind cases matched the requested split.")
    return cases


def transform_wind_field(
    wind: np.ndarray,
    *,
    scale: float = 1.0,
    rotation_deg: float = 0.0,
    noise_fraction: float = 0.0,
    noise_correlation: float = 2.0,
    seed: int = 42,
) -> np.ndarray:
    """Apply a reproducible stress transform to a dense vector wind field.

    ``scale`` and ``rotation_deg`` define the physical environment.  A second
    call with ``noise_fraction`` can create the wind estimate visible to the
    planner while retaining the unperturbed field for final energy evaluation.
    Noise magnitude is a fraction of the field RMS speed and is spatially
    smoothed before being normalized.
    """
    transformed = np.asarray(wind, dtype=np.float64).copy()
    transformed *= float(scale)
    angle = math.radians(float(rotation_deg))
    if abs(angle) > 1e-12:
        cosine, sine = math.cos(angle), math.sin(angle)
        x = transformed[..., 0].copy()
        y = transformed[..., 1].copy()
        transformed[..., 0] = cosine * x - sine * y
        transformed[..., 1] = sine * x + cosine * y
    if noise_fraction > 0:
        rng = np.random.RandomState(seed)
        noise = rng.normal(size=transformed.shape)
        if noise_correlation > 0:
            for component in range(3):
                noise[..., component] = gaussian_filter(
                    noise[..., component], sigma=noise_correlation, mode="reflect"
                )
        noise_sd = float(noise.std())
        rms_speed = float(np.sqrt(np.mean(np.sum(transformed**2, axis=-1))))
        if noise_sd > 0 and rms_speed > 0:
            transformed += noise / noise_sd * (noise_fraction * rms_speed)
    return transformed


def generate_stress_sg_pair(map_: Grid, rng: np.random.RandomState, args) -> tuple | None:
    """Generate endpoints under optional distance and altitude-difference limits."""
    default_profile = (
        args.endpoint_min_distance == 80.0
        and args.endpoint_max_distance is None
        and args.endpoint_min_height_delta == 0.0
        and args.endpoint_max_height_delta is None
    )
    if default_profile:
        return generate_sg_pair(map_, rng)

    width, height, depth = map_.shape
    edge = max(1, min(4, width // 10, height // 10))
    x_low, x_high = (0, edge), (max(0, width - 1 - edge), width - 1)
    y_low, y_high = (0, edge), (max(0, height - 1 - edge), height - 1)
    directions = (
        (x_low, (0, height - 1), x_high, (0, height - 1)),
        (x_high, (0, height - 1), x_low, (0, height - 1)),
        ((0, width - 1), y_low, (0, width - 1), y_high),
        (x_low, y_low, x_high, y_high),
        (x_high, y_high, x_low, y_low),
    )
    z_min = min(3, max(0, depth - 1))
    z_max = max(z_min, depth - 2)
    for _ in range(500):
        sx_range, sy_range, gx_range, gy_range = directions[
            rng.randint(0, len(directions))
        ]
        start = (
            rng.randint(sx_range[0], sx_range[1] + 1),
            rng.randint(sy_range[0], sy_range[1] + 1),
            rng.randint(z_min, z_max + 1),
        )
        goal = (
            rng.randint(gx_range[0], gx_range[1] + 1),
            rng.randint(gy_range[0], gy_range[1] + 1),
            rng.randint(z_min, z_max + 1),
        )
        distance = math.dist(start, goal)
        height_delta = abs(start[2] - goal[2])
        if distance < args.endpoint_min_distance:
            continue
        if args.endpoint_max_distance is not None and distance > args.endpoint_max_distance:
            continue
        if height_delta < args.endpoint_min_height_delta:
            continue
        if (
            args.endpoint_max_height_delta is not None
            and height_delta > args.endpoint_max_height_delta
        ):
            continue
        if map_.is_expandable(start) and map_.is_expandable(goal):
            return start, goal
    return None


def audit_planners(planners: list[str], args) -> int:
    """Run selected planners on a small obstacle-free 3D wind map."""
    try:
        import torch
        torch.set_num_threads(args.torch_threads)
    except ImportError:
        pass
    audit_args = copy.copy(args)
    audit_args.sample_steps = 300
    audit_args.max_dist = 5.0
    audit_args.goal_rate = 0.05
    audit_args.no_faiss = True
    # Exercise the dual-snapshot contract: find a path, keep searching to the
    # fixed budget, and require the frozen first path to remain available.
    audit_args.stop_policy = "budget"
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
            first_path = info.get("first_solution_path")
            dual_snapshot_ok = bool(
                success
                and first_path
                and _finite(info.get("first_solution_time"))
                and _finite(info.get("first_solution_expanded_nodes"))
                and info.get("total_step") == audit_args.sample_steps
            )
            print(
                f"  {name:<27} interface=OK success={success} "
                f"points={len(path)} dual_snapshot={dual_snapshot_ok}"
            )
            failures += int(not dual_snapshot_ok)
        except Exception as error:
            failures += 1
            print(f"  {name:<27} ERROR {type(error).__name__}: {error}")
    return failures


def _run_case(
    case_index: int,
    geometry_path: Path,
    wind_path: Path,
    planners: list[str],
    args,
    endpoint_pairs: dict[str, tuple[tuple, tuple]] | None = None,
) -> tuple[int, list[dict], list[dict], list[str]]:
    """Run every endpoint pair and planner for one map in an isolated worker."""
    try:
        import torch

        torch.set_num_threads(args.torch_threads)
    except ImportError:
        pass

    with geometry_path.open(encoding="utf-8") as file:
        buildings = json.load(file).get("buildings", [])
    evaluation_map = build_map(buildings, wind_path)
    base_wind = np.asarray(evaluation_map._dense_wind_3d, dtype=np.float64)
    evaluation_wind = transform_wind_field(
        base_wind,
        scale=args.wind_scale,
        rotation_deg=args.wind_rotation_deg,
    )
    evaluation_map.set_dense_wind_3d(evaluation_wind)
    has_estimation_mismatch = (
        args.wind_estimate_scale != 1.0
        or args.wind_estimate_rotation_deg != 0.0
        or args.wind_estimate_noise > 0.0
    )
    if has_estimation_mismatch:
        planning_map = build_map(buildings, wind_path)
        planning_wind = transform_wind_field(
            evaluation_wind,
            scale=args.wind_estimate_scale,
            rotation_deg=args.wind_estimate_rotation_deg,
            noise_fraction=args.wind_estimate_noise,
            noise_correlation=args.wind_noise_correlation,
            seed=args.seed + case_index * 1_000_003,
        )
        planning_map.set_dense_wind_3d(planning_wind)
    else:
        planning_map = evaluation_map
    free_mask = evaluation_map.type_map.data == TYPES.FREE
    clearance_field = distance_transform_edt(free_mask)
    obstacle_density = float(
        np.count_nonzero(evaluation_map.type_map.data == TYPES.OBSTACLE)
        / evaluation_map.type_map.data.size
    )
    rng = np.random.RandomState(args.seed + case_index * 1_000_003)
    rows: list[dict] = []
    run_records: list[dict] = []
    logs: list[str] = []

    for pair_index in range(args.pairs_per_map):
        scenario = f"{geometry_path.stem}__{wind_path.stem}_pair_{pair_index:03d}"
        endpoints = (
            endpoint_pairs.get(scenario) if endpoint_pairs is not None else
            generate_stress_sg_pair(evaluation_map, rng, args)
        )
        if endpoints is None:
            logs.append(f"  pair {pair_index}: endpoint generation failed")
            continue
        start, goal = endpoints
        if not evaluation_map.is_expandable(start) or not evaluation_map.is_expandable(goal):
            raise ValueError(
                f"Endpoint source contains a blocked endpoint for {scenario}: "
                f"start={start}, goal={goal}"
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
            "wind_scale": args.wind_scale,
            "wind_rotation_deg": args.wind_rotation_deg,
            "wind_estimate_scale": args.wind_estimate_scale,
            "wind_estimate_rotation_deg": args.wind_estimate_rotation_deg,
            "wind_estimate_noise": args.wind_estimate_noise,
            "height_delta": abs(start[2] - goal[2]),
        }

        for planner_name in planners:
            definition = PLANNERS[planner_name]
            repeats = 1 if definition.deterministic else args.runs
            current_records = [
                run_planner(
                    planner_name,
                    lambda name=planner_name, seed=scenario_seed + run_index: make_planner(
                        name, planning_map, start, goal, args, run_seed=seed
                    ),
                    evaluation_map,
                    clearance_field,
                    run_index,
                    scenario_seed + run_index,
                    args.fail_fast,
                    args.save_paths,
                )
                for run_index in range(repeats)
            ]
            for record in current_records:
                record.update({
                    "map": geometry_path.stem,
                    "wind": wind_path.stem,
                    "scenario": scenario,
                    "start": str(start),
                    "goal": str(goal),
                    "obstacle_density": obstacle_density,
                    "straight_distance": math.dist(start, goal),
                })
            run_records.extend(current_records)
            aggregate = _aggregate_runs(current_records)
            row.update({
                f"{planner_name}_{key}": value
                for key, value in aggregate.items()
            })
            status = "OK" if aggregate["ok"] else "FAIL"
            energy = aggregate.get("energy")
            logs.append(
                f"  pair {pair_index} {definition.label:<23} {status:<4} "
                + (f"E={energy:.2f}" if energy is not None else "")
            )
        rows.append(row)
    return case_index, rows, run_records, logs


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
        "--wind-speeds",
        nargs="+",
        type=int,
        choices=(2, 5, 8),
        help=(
            "Restrict CFD cases to selected inlet speeds. Use '--wind-speeds 5' "
            "with 30 geometries to obtain exactly 30 map cases."
        ),
    )
    parser.add_argument(
        "--one-wind-per-map",
        action="store_true",
        help=(
            "Select one CFD wind case per geometry, cycling through u2/u5/u8 "
            "to keep the selected cases balanced across wind speeds."
        ),
    )
    parser.add_argument(
        "--no-wind-prefilter-model",
        default="",
        help="Matched V5A-0 prefilter trained with the four Strict NoWind masks.",
    )
    parser.add_argument(
        "--map-list",
        help="Explicit held-out map list; required unless --list-planners or --audit-only is used.",
    )
    parser.add_argument(
        "--endpoint-source",
        help=(
            "Optional main-table wide CSV whose scenario/start/goal columns are "
            "used verbatim instead of regenerating endpoint pairs."
        ),
    )
    parser.add_argument("--planners", nargs="+", default=DEFAULT_PLANNERS)
    parser.add_argument("--reference", default="cnn_rrt_star")
    parser.add_argument("--num-maps", type=int, default=30)
    parser.add_argument("--pairs-per-map", type=int, default=3)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Map-level worker processes; use 1 for serial execution.",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="PyTorch CPU threads used inside each map worker.",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=30.0,
        help=(
            "Seconds between parent-process heartbeat messages while map workers "
            "are still running (default: 30)."
        ),
    )
    parser.add_argument("--sample-steps", type=int, default=3000)
    parser.add_argument("--stop-policy", choices=("first", "budget"), default="first")
    parser.add_argument("--max-dist", type=float, default=5.0)
    parser.add_argument("--goal-rate", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=50.0)
    parser.add_argument("--heuristic-birrt-rate", type=float, default=0.70)
    parser.add_argument("--heuristic-birrt-stretch", type=float, default=1.50)
    parser.add_argument("--smart-beacon-rate", type=float, default=0.60)
    parser.add_argument("--smart-beacon-radius", type=float)
    parser.add_argument("--rrt-sharp-repair-limit", type=int, default=64)
    parser.add_argument("--sorrt-batch-size", type=int, default=16)
    parser.add_argument("--bit-batch-size", type=int, default=32)
    parser.add_argument("--vfrrt-weight", type=float, default=0.75)
    parser.add_argument("--vfrrt-global-rate", type=float, default=0.20)
    parser.add_argument("--vfrrt-goal-weight", type=float, default=1.0)
    parser.add_argument("--vfrrt-wind-weight", type=float, default=0.35)
    parser.add_argument("--vfrrt-clearance-weight", type=float, default=0.25)
    parser.add_argument("--vfrrt-clearance-radius", type=float, default=8.0)
    parser.add_argument("--vfrrt-wind-reference-speed", type=float, default=5.0)
    parser.add_argument("--vfrrt-min-progress-cos", type=float, default=0.25)
    parser.add_argument("--trrt-temperature", type=float, default=0.10)
    parser.add_argument("--trrt-temperature-factor", type=float, default=2.0)
    parser.add_argument("--trrt-max-failures", type=int, default=10)
    parser.add_argument("--trrt-clearance-weight", type=float, default=1.0)
    parser.add_argument("--trrt-headwind-weight", type=float, default=0.25)
    parser.add_argument("--apf-rate", type=float, default=0.80)
    parser.add_argument("--apf-step", type=float, default=5.0)
    parser.add_argument("--apf-attraction", type=float, default=1.0)
    parser.add_argument("--apf-repulsion", type=float, default=2.0)
    parser.add_argument("--apf-radius", type=float, default=8.0)
    parser.add_argument(
        "--cnn-rate", type=float, default=0.80,
        help="Probability of selecting CNN-ranked candidates (production default: 0.80).",
    )
    parser.add_argument(
        "--cnn-direct-frontier-rate", type=float, default=0.0,
        help=(
            "Optional unscored tree-frontier branch. The production 5/80/15 "
            "protocol disables it because frontier candidates are ranked inside CNN."
        ),
    )
    parser.add_argument(
        "--cnn-frontier-mode", choices=("euclidean", "energy"), default="euclidean",
        help="Select tree-frontier anchors by goal distance or accumulated-plus-tail energy.",
    )
    parser.add_argument(
        "--cnn-phase-aware", action="store_true",
        help="After the first path, shift sampling mass from goal/frontier to energy ranking.",
    )
    parser.add_argument(
        "--cnn-prefilter-model",
        default="3D/models/final_cnn_rrt_star/prefilter_v5a0.pt",
        help="Frozen V5A-0 candidate-ranking checkpoint.",
    )
    parser.add_argument(
        "--cnn-context-window-size",
        type=int,
        choices=(3, 6, 9, 12, 15),
        default=9,
        help=(
            "Physical voxel span resampled to the frozen 9x9x9 V5A-0 input. "
            "Values other than 9 are for context-scale sensitivity only."
        ),
    )
    parser.add_argument(
        "--cnn-two-stage-top-k", type=int, default=8,
        help="Project and collision-check this many V5A-ranked candidates.",
    )
    parser.add_argument(
        "--cnn-candidate-execution", choices=("queue", "requested", "immediate"), default="requested",
        help=(
            "Queue projected points, queue original targets for live re-steering, "
            "or execute only the current winner."
        ),
    )
    parser.add_argument(
        "--cnn-detailed-timing", action="store_true",
        help=(
            "Record mutually exclusive planner phases and nested CNN/collision/energy "
            "hotspots. Disabled by default to avoid profiling overhead."
        ),
    )
    parser.add_argument(
        "--cnn-admissible-neighbor-prefilter",
        action=argparse.BooleanOptionalAction, default=True,
        help="Skip neighbor edges whose admissible energy lower bound cannot improve cost.",
    )
    parser.add_argument(
        "--cnn-collision-cache-size", type=int, default=100_000,
        help="Maximum directed collision results cached per plan; 0 disables the cache.",
    )
    parser.add_argument(
        "--cnn-edge-energy-cache-size", type=int, default=100_000,
        help="Maximum directed edge-energy results cached per plan; 0 disables the cache.",
    )
    parser.add_argument(
        "--cnn-ranking-mode", choices=("cnn", "calibrated"), default="cnn",
        help=(
            "Deterministic score sorting, or calibrated Gumbel-top-k sampling. "
            "Use calibrated only with a temperature-calibrated checkpoint."
        ),
    )
    parser.add_argument("--frontier-rate", type=float, default=0.20)
    parser.add_argument("--wind-cone-rate", type=float, default=0.80)
    parser.add_argument("--wind-cone-half-angle", type=float, default=35.0)
    parser.add_argument("--wind-cone-goal-weight", type=float, default=1.0)
    parser.add_argument("--wind-cone-wind-weight", type=float, default=0.75)
    parser.add_argument("--wind-cone-clearance-weight", type=float, default=0.50)
    parser.add_argument(
        "--rrtformer-model",
        default="3D/models/learning_baselines/rrtformer_3d.pt",
        help="Corrected official RRT*former-3D checkpoint.",
    )
    parser.add_argument(
        "--rrtformer-rate", type=float, default=0.65,
        help="Probability of using a Transformer proposal after the goal branch.",
    )
    parser.add_argument(
        "--rrtformer-sampling-std", type=float, default=0.06,
        help="Normalized Gaussian exploration around each Transformer proposal.",
    )
    parser.add_argument(
        "--rrtformer-max-branch-nodes", type=int, default=128,
        help="Maximum ordered active-branch tokens passed to RRT*former.",
    )
    parser.add_argument(
        "--nrrt-model",
        default="3D/models/learning_baselines/nrrt_star_3d.pt",
        help="Official PointNet++ NRRT*-3D checkpoint trained on project teachers.",
    )
    parser.add_argument(
        "--nrrt-rate", type=float, default=0.50,
        help="Probability of sampling the PointNet++ predicted path region.",
    )
    parser.add_argument(
        "--nrrt-score-threshold", type=float, default=0.50,
        help="Positive-class probability threshold for NRRT guidance points.",
    )
    parser.add_argument(
        "--nrrt-min-guidance-points", type=int, default=64,
        help="Top-score fallback size when the predicted positive region is small.",
    )
    parser.add_argument("--global-rate", type=float, default=0.15)
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--queue-size", type=int, default=6)
    parser.add_argument("--stagnation-steps", type=int, default=100)
    parser.add_argument("--stagnation-global-rate", type=float, default=0.30)
    parser.add_argument(
        "--wind-scale", type=float, default=1.0,
        help="Scale the physical wind used by both planning and evaluation.",
    )
    parser.add_argument(
        "--wind-rotation-deg", type=float, default=0.0,
        help="Rotate the physical horizontal wind vector in degrees.",
    )
    parser.add_argument(
        "--wind-estimate-scale", type=float, default=1.0,
        help="Additional scale applied only to the planner-visible wind estimate.",
    )
    parser.add_argument(
        "--wind-estimate-rotation-deg", type=float, default=0.0,
        help="Additional horizontal rotation applied only to the planner-visible wind.",
    )
    parser.add_argument(
        "--wind-estimate-noise", type=float, default=0.0,
        help="Spatially correlated wind-estimation noise as a fraction of RMS speed.",
    )
    parser.add_argument(
        "--wind-noise-correlation", type=float, default=2.0,
        help="Gaussian smoothing sigma in voxels for wind-estimation noise.",
    )
    parser.add_argument("--endpoint-min-distance", type=float, default=80.0)
    parser.add_argument("--endpoint-max-distance", type=float)
    parser.add_argument("--endpoint-min-height-delta", type=float, default=0.0)
    parser.add_argument("--endpoint-max-height-delta", type=float)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-faiss", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10_000,
        help="Map-cluster bootstrap replicates used for paired 95%% confidence intervals.",
    )
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from a compatible output/_runs.csv checkpoint, skipping "
            "map-wind cases whose endpoint pairs and planner runs are complete."
        ),
    )
    parser.add_argument(
        "--save-paths",
        action="store_true",
        help="Store successful waypoint sequences as path_json in the runs CSV.",
    )
    parser.add_argument(
        "--first-snapshot-output",
        help=(
            "Optional CSV path for a second analysis bundle projected from the "
            "first feasible path captured inside the same fixed-budget run."
        ),
    )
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
    if args.bootstrap_samples < 1:
        raise ValueError("--bootstrap-samples must be positive")
    if args.workers < 1 or args.torch_threads < 1:
        raise ValueError("--workers and --torch-threads must be positive")
    if args.progress_interval <= 0:
        raise ValueError("--progress-interval must be positive")
    if args.runs < 1 or args.pairs_per_map < 1:
        raise ValueError("--runs and --pairs-per-map must be positive")
    if args.wind_scale <= 0 or args.wind_estimate_scale <= 0:
        raise ValueError("wind scale factors must be positive")
    if not 0.0 <= args.wind_cone_rate <= 1.0 - args.goal_rate:
        raise ValueError("--wind-cone-rate and --goal-rate must sum to at most 1")
    if not 0.0 < args.wind_cone_half_angle < 90.0:
        raise ValueError("--wind-cone-half-angle must be in (0, 90)")
    if args.wind_estimate_noise < 0 or args.wind_noise_correlation < 0:
        raise ValueError("wind noise settings must be non-negative")
    if args.cnn_collision_cache_size < 0 or args.cnn_edge_energy_cache_size < 0:
        raise ValueError("CNN cache sizes must be non-negative")
    if not 0.0 <= args.heuristic_birrt_rate <= 1.0:
        raise ValueError("--heuristic-birrt-rate must be in [0, 1]")
    if args.heuristic_birrt_stretch < 1.0:
        raise ValueError("--heuristic-birrt-stretch must be at least 1")
    if not 0.0 <= args.smart_beacon_rate <= 1.0:
        raise ValueError("--smart-beacon-rate must be in [0, 1]")
    if args.smart_beacon_radius is not None and args.smart_beacon_radius <= 0:
        raise ValueError("--smart-beacon-radius must be positive")
    if min(args.rrt_sharp_repair_limit, args.sorrt_batch_size,
           args.bit_batch_size, args.trrt_max_failures) < 1:
        raise ValueError("P0 repair/batch/failure counts must be positive")
    if not 0.0 <= args.vfrrt_weight <= 1.0:
        raise ValueError("--vfrrt-weight must be in [0, 1]")
    if not 0.0 <= args.vfrrt_global_rate <= 1.0 - args.goal_rate:
        raise ValueError("--vfrrt-global-rate plus --goal-rate must not exceed 1")
    if min(args.vfrrt_goal_weight, args.vfrrt_wind_weight,
           args.vfrrt_clearance_weight) < 0:
        raise ValueError("VFRRT component weights must be non-negative")
    if args.vfrrt_clearance_radius <= 0 or args.vfrrt_wind_reference_speed <= 0:
        raise ValueError("VFRRT radius and wind reference speed must be positive")
    if not 0.0 <= args.vfrrt_min_progress_cos < 1.0:
        raise ValueError("--vfrrt-min-progress-cos must be in [0, 1)")
    if args.trrt_temperature <= 0 or args.trrt_temperature_factor <= 1:
        raise ValueError("TRRT temperature must be positive and factor greater than 1")
    if args.endpoint_min_distance < 0 or args.endpoint_min_height_delta < 0:
        raise ValueError("endpoint lower bounds must be non-negative")
    if (
        args.endpoint_max_distance is not None
        and args.endpoint_max_distance < args.endpoint_min_distance
    ):
        raise ValueError("--endpoint-max-distance must not be below the minimum")
    if (
        args.endpoint_max_height_delta is not None
        and args.endpoint_max_height_delta < args.endpoint_min_height_delta
    ):
        raise ValueError("--endpoint-max-height-delta must not be below the minimum")
    if args.one_wind_per_map and args.wind_speeds:
        raise ValueError("--one-wind-per-map and --wind-speeds are mutually exclusive")
    planners = _resolve_planners(args.planners)
    if args.list_planners:
        for name in planners:
            definition = PLANNERS[name]
            print(
                f"{name:<27} {definition.label:<24} "
                f"objective={definition.objective:<6} guidance={definition.guidance}"
            )
        return 0
    full_prefilter_planners = {
        name for name in planners
        if PLANNERS[name].requires_model
        and name not in {"cnn_rrt_star_no_wind", "rrtformer_3d", "nrrt_star_3d"}
    }
    if full_prefilter_planners and args.cnn_prefilter_model:
        args.cnn_prefilter_model = str(resolve_model_path(
            args.cnn_prefilter_model, required_masked_channels=(),
        ))
        print(f"CNN prefilter checkpoint: {args.cnn_prefilter_model}", flush=True)
    if "cnn_rrt_star_no_wind" in planners:
        if not args.no_wind_prefilter_model:
            raise ValueError(
                "--no-wind-prefilter-model is required for cnn_rrt_star_no_wind"
            )
        args.no_wind_prefilter_model = str(resolve_model_path(
            args.no_wind_prefilter_model,
            required_masked_channels=NO_WIND_CHANNELS,
        ))
        print(f"No-wind CNN prefilter: {args.no_wind_prefilter_model}")
    if "rrtformer_3d" in planners:
        rrtformer_model = Path(args.rrtformer_model)
        if not rrtformer_model.exists():
            raise FileNotFoundError(
                f"RRT*former checkpoint not found: {rrtformer_model}. "
                "Train it with 3D/external/RRTformer/3d/project_pipeline_3d.py."
            )
        args.rrtformer_model = str(rrtformer_model.resolve())
        print(f"RRT*former checkpoint: {args.rrtformer_model}", flush=True)
    if "nrrt_star_3d" in planners:
        nrrt_model = Path(args.nrrt_model)
        if not nrrt_model.exists():
            raise FileNotFoundError(
                f"NRRT*-3D checkpoint not found: {nrrt_model}. Train it with "
                "3D/external/nirrt_star/project_pipeline_3d.py."
            )
        args.nrrt_model = str(nrrt_model.resolve())
        print(f"NRRT*-3D checkpoint: {args.nrrt_model}", flush=True)
    if args.audit_only:
        return int(audit_planners(planners, args) > 0)
    if args.reference not in planners:
        raise ValueError("--reference must also be included in --planners.")
    if not args.map_list:
        raise ValueError("--map-list is required for CFD benchmark runs.")

    cases = _load_cases(args)
    endpoint_pairs: dict[str, tuple[tuple, tuple]] | None = None
    if args.endpoint_source:
        source_path = Path(args.endpoint_source)
        with source_path.open("r", newline="", encoding="utf-8-sig") as file:
            source_rows = list(csv.DictReader(file))
        endpoint_pairs = {}
        for row in source_rows:
            scenario = row.get("scenario", "")
            if not scenario or scenario in endpoint_pairs:
                raise ValueError(
                    f"Endpoint source has a missing or duplicate scenario: {scenario!r}"
                )
            try:
                start = tuple(ast.literal_eval(row["start"]))
                goal = tuple(ast.literal_eval(row["goal"]))
            except (KeyError, SyntaxError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid start/goal in endpoint source for {scenario}"
                ) from error
            if len(start) != 3 or len(goal) != 3:
                raise ValueError(f"Endpoint source is not 3D for {scenario}")
            endpoint_pairs[scenario] = (start, goal)
        expected_scenarios = {
            f"{geometry.stem}__{wind.stem}_pair_{pair_index:03d}"
            for geometry, wind in cases
            for pair_index in range(args.pairs_per_map)
        }
        if set(endpoint_pairs) != expected_scenarios:
            missing = sorted(expected_scenarios - set(endpoint_pairs))[:3]
            extra = sorted(set(endpoint_pairs) - expected_scenarios)[:3]
            raise ValueError(
                f"Endpoint source scenario mismatch; missing={missing}, extra={extra}"
            )
        print(
            f"Endpoint source: {source_path} ({len(endpoint_pairs)} fixed pairs)",
            flush=True,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    runs_output = output.with_name(f"{output.stem}_runs{output.suffix}")
    rows: list[dict] = []
    run_records: list[dict] = []

    def read_checkpoint(path: Path) -> list[dict]:
        if not path.exists():
            return []
        with path.open("r", newline="", encoding="utf-8-sig") as file:
            records = list(csv.DictReader(file))
        for record in records:
            for key, value in list(record.items()):
                if key.endswith("_ok") or key == "success":
                    record[key] = str(value).strip().lower() == "true"
        return records

    completed_case_keys: set[tuple[str, str]] = set()
    if args.resume:
        checkpoint_rows = read_checkpoint(output)
        checkpoint_runs = read_checkpoint(runs_output)
        if bool(checkpoint_rows) != bool(checkpoint_runs):
            raise ValueError(
                "--resume requires both the wide output and _runs.csv checkpoint."
            )
        if checkpoint_rows:
            recorded_planners = {row.get("planner") for row in checkpoint_runs}
            if recorded_planners != set(planners):
                raise ValueError(
                    "Resume planner mismatch: checkpoint has "
                    f"{sorted(recorded_planners)}, requested {sorted(planners)}"
                )
            if any(
                int(float(row.get("sample_steps", -1))) != args.sample_steps
                or row.get("stop_policy") != args.stop_policy
                for row in checkpoint_rows
            ):
                raise ValueError(
                    "Resume protocol mismatch: sample_steps or stop_policy differs."
                )
            if endpoint_pairs is not None:
                endpoint_mismatches = [
                    row.get("scenario")
                    for row in checkpoint_rows
                    if row.get("scenario") not in endpoint_pairs
                    or tuple(ast.literal_eval(row.get("start", "()")))
                    != endpoint_pairs[row.get("scenario")][0]
                    or tuple(ast.literal_eval(row.get("goal", "()")))
                    != endpoint_pairs[row.get("scenario")][1]
                ]
                if endpoint_mismatches:
                    raise ValueError(
                        "Resume endpoint mismatch with --endpoint-source; first="
                        f"{endpoint_mismatches[0]}. Use a new output path."
                    )
            rows_by_case: dict[tuple[str, str], list[dict]] = defaultdict(list)
            runs_by_case: dict[tuple[str, str], list[dict]] = defaultdict(list)
            for row in checkpoint_rows:
                rows_by_case[(row.get("map", ""), row.get("wind", ""))].append(row)
            for row in checkpoint_runs:
                runs_by_case[(row.get("map", ""), row.get("wind", ""))].append(row)
            for key, case_rows in rows_by_case.items():
                case_runs = runs_by_case.get(key, [])
                planner_counts = {
                    planner: sum(
                        record.get("planner") == planner for record in case_runs
                    )
                    for planner in planners
                }
                if (
                    len(case_rows) == args.pairs_per_map
                    and len({row.get("scenario") for row in case_rows})
                    == args.pairs_per_map
                    and all(
                        count == args.pairs_per_map * args.runs
                        for count in planner_counts.values()
                    )
                    and len(case_runs)
                    == args.pairs_per_map * args.runs * len(planners)
                ):
                    completed_case_keys.add(key)
                    rows.extend(case_rows)
                    run_records.extend(case_runs)
            print(
                f"Resume checkpoint: {len(completed_case_keys)}/{len(cases)} "
                "map-wind cases complete.",
                flush=True,
            )

    print(
        "Algorithms: " + ", ".join(PLANNERS[name].label for name in planners),
        flush=True,
    )
    print(
        f"Cases={len(cases)}, endpoint pairs/case={args.pairs_per_map}, "
        f"runs={args.runs}, workers={args.workers}, steps={args.sample_steps}, "
        f"stop={args.stop_policy}",
        flush=True,
    )

    def collect_case(result) -> None:
        case_index, case_rows, case_records, logs = result
        geometry_path, wind_path = cases[case_index]
        print(
            f"[{case_index + 1}/{len(cases)}] "
            f"{geometry_path.stem}/{wind_path.stem}"
        )
        for line in logs:
            print(line)
        rows.extend(case_rows)
        run_records.extend(case_records)
        rows.sort(key=lambda row: row["scenario"])
        run_records.sort(
            key=lambda row: (row["scenario"], row["planner"], row["run"])
        )
        _write_csv_records(output, rows)
        _write_csv_records(runs_output, run_records)

    pending_cases = [
        (case_index, geometry_path, wind_path)
        for case_index, (geometry_path, wind_path) in enumerate(cases)
        if (geometry_path.stem, wind_path.stem) not in completed_case_keys
    ]

    if args.workers == 1:
        for case_index, geometry_path, wind_path in pending_cases:
            collect_case(
                _run_case(
                    case_index, geometry_path, wind_path, planners, args,
                    endpoint_pairs,
                )
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(
                    _run_case,
                    case_index,
                    geometry_path,
                    wind_path,
                    planners,
                    args,
                    endpoint_pairs,
                )
                for case_index, geometry_path, wind_path in pending_cases
            ]
            pending = set(futures)
            completed = len(completed_case_keys)
            started_at = time.monotonic()
            print(
                f"Workers started: {min(args.workers, len(pending_cases))} active, "
                f"{len(pending_cases)} maps queued. A map reports only after all of its "
                "planner runs finish.",
                flush=True,
            )
            while pending:
                done, pending = wait(
                    pending,
                    timeout=args.progress_interval,
                    return_when=FIRST_COMPLETED,
                )
                if not done:
                    elapsed = time.monotonic() - started_at
                    active = min(args.workers, len(pending))
                    print(
                        f"[heartbeat {elapsed / 60.0:.1f} min] "
                        f"maps completed={completed}/{len(cases)}, "
                        f"workers active={active}, pending={len(pending)}",
                        flush=True,
                    )
                    continue
                for future in done:
                    collect_case(future.result())
                    completed += 1

    summary = build_summary(rows, planners)
    pairwise = build_pairwise_table(
        rows,
        planners,
        args.reference,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.seed,
    )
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

    if args.first_snapshot_output:
        first_output = Path(args.first_snapshot_output)
        first_output.parent.mkdir(parents=True, exist_ok=True)
        first_rows = _first_solution_rows(rows, planners)
        first_runs = _first_solution_run_records(run_records)
        first_outputs = {
            first_output: first_rows,
            first_output.with_name(
                f"{first_output.stem}_runs{first_output.suffix}"
            ): first_runs,
            first_output.with_name(
                f"{first_output.stem}_summary{first_output.suffix}"
            ): build_summary(first_rows, planners),
            first_output.with_name(
                f"{first_output.stem}_paired{first_output.suffix}"
            ): build_pairwise_table(
                first_rows,
                planners,
                args.reference,
                bootstrap_samples=args.bootstrap_samples,
                bootstrap_seed=args.seed,
            ),
            first_output.with_name(
                f"{first_output.stem}_tests{first_output.suffix}"
            ): build_paired_tests(first_rows, planners, args.reference),
        }
        for path, records in first_outputs.items():
            _write_csv_records(path, records)
            print(f"Saved first-solution snapshot: {path}")

    metadata = {
        "arguments": vars(args),
        "planners": {
            name: PLANNERS[name].__dict__ for name in planners
        },
        "metric_note": (
            "Success uses all attempts; path metrics use successful runs. "
            "Pairwise tables use each method's intersection with the reference. "
            "Paired 95% confidence intervals resample maps as independent clusters. "
            "When --first-snapshot-output is set, first and final metrics come "
            "from the same fixed-budget search trajectory."
        ),
        "reproducibility": _reproducibility_metadata(),
    }
    if any(name.startswith("cnn_rrt_star") for name in planners):
        metadata["cnn_algorithm"] = metadata_contract(vars(args), PROJECT_ROOT)
        metadata["cnn_variant_overrides"] = {
            name: {
                "tree_objective": "length" if name == "cnn_rrt_star_length_tree" else "energy",
                "ranking_mode": "random" if name == "cnn_rrt_star_random_rank" else args.cnn_ranking_mode,
                "candidate_pool_mode": "global" if name == "cnn_rrt_star_global_pool" else "frontier_mixed",
                "candidate_queue_size": 1 if name == "cnn_rrt_star_no_queue" else args.queue_size,
                "parent_selection": name not in {"cnn_rrt_star_no_energy_parent", "cnn_rrt_star_no_parent_no_rewire"},
                "rewiring": name not in {"cnn_rrt_star_no_rewire", "cnn_rrt_star_no_parent_no_rewire"},
            }
            for name in planners if name.startswith("cnn_rrt_star")
        }
    metadata_path = output.with_name(f"{output.stem}_metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved: {metadata_path}")
    if args.first_snapshot_output:
        first_output = Path(args.first_snapshot_output)
        first_metadata = dict(metadata)
        first_metadata["snapshot"] = {
            "role": "first_feasible_solution",
            "source": str(output),
            "shared_search_trajectory": True,
            "fixed_budget_steps": args.sample_steps,
        }
        first_metadata_path = first_output.with_name(
            f"{first_output.stem}_metadata.json"
        )
        first_metadata_path.write_text(
            json.dumps(first_metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Saved first-solution snapshot: {first_metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

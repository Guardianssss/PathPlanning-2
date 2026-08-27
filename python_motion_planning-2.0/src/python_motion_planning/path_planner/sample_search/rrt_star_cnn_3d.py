"""CNN-guided, wind-aware RRT* for three-dimensional grids."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from python_motion_planning.common import Node
from python_motion_planning.common.wind.uav_energy_3d import (
    DEFAULT_UAV_ENERGY_MODEL_3D, UAV3DEnergyModel,
)
from python_motion_planning.common.utils.child_tree import ChildTree
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    CHANNEL_NAMES, PatchCNN3D, PatchFeatureExtractor3D, load_patch_cnn_checkpoint,
)
from python_motion_planning.path_planner.sample_search.energy_candidate_ranker_3d import (
    SCORE_MODES, STATE_FEATURE_NAMES, extract_coarse_patch,
    load_energy_candidate_checkpoint, load_physics_only_candidate_checkpoint,
)
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar

try:
    import torch
except ImportError:  # pragma: no cover - reported when the planner is constructed
    torch = None


class CNNRRTStar3D(RRTStar):
    """RRT* using CNN-biased sampling and the shared pure-energy edge cost.

    Parameters specific to this planner:
        model_path: PatchCNN3D checkpoint path.
        n_candidates: Candidate patches scored in each guided sampling step.
        cnn_rate: Probability of using queued CNN-ranked samples.
        frontier_rate: Probability of an optional unscored frontier branch;
            the production 5/80/15 protocol sets this to zero because tree-frontier
            candidates are generated and ranked inside the CNN branch.
        global_rate: Normal probability of uniform global exploration.
        candidate_queue_size: Spatially separated candidates retained per inference.
        stagnation_steps: Steps without goal progress before increasing exploration.
        device: PyTorch inference device.
        detailed_timing: Record phase and nested-hotspot timers for diagnostics.
        admissible_neighbor_prefilter: Safely reject edges that cannot improve cost.
        collision_cache_size: Per-plan directed collision-cache capacity.
        edge_energy_cache_size: Per-plan directed edge-energy-cache capacity.
        candidate_pool_mode: ``frontier_mixed`` for the production tree-frontier
            pool or ``global`` for the no-anchor component ablation.
        runtime_masked_channels: Feature channels zeroed for an input-information
            ablation while retaining the same trained checkpoints and execution path.
        runtime_masked_state_features: Candidate-state entries zeroed at runtime;
            Strict NoWind removes wind-derived ranking information this way.
        runtime_ranker_score_mode: Optional inference-only V7 scoring override.
            ``physics_only`` disables the learned residual while retaining the
            physics branch from the frozen full checkpoint.
    """

    def __init__(
        self,
        model_path: str | Path | None,
        n_candidates: int = 30,
        cnn_rate: float = 0.80,
        frontier_rate: float = 0.0,
        global_rate: float = 0.15,
        candidate_queue_size: int = 6,
        candidate_min_separation: float = 5.0,
        stagnation_steps: int = 100,
        stagnation_global_rate: float = 0.30,
        ranking_mode: str = "cnn",
        ranking_seed: int = 0,
        longitudinal_sigma: float = 15.0,
        lateral_sigma: float = 6.0,
        vertical_sigma: float = 4.0,
        device: str = "cpu",
        energy_model: UAV3DEnergyModel | None = None,
        frontier_mode: str = "euclidean",
        score_location: str = "candidate",
        phase_aware: bool = False,
        prefilter_model_path: str | Path | None = None,
        two_stage_top_k: int = 0,
        candidate_execution: str = "queue",
        detailed_timing: bool = False,
        admissible_neighbor_prefilter: bool = True,
        collision_cache_size: int = 100_000,
        edge_energy_cache_size: int = 100_000,
        candidate_pool_mode: str = "frontier_mixed",
        runtime_masked_channels: tuple[str, ...] = (),
        runtime_masked_state_features: tuple[str, ...] = (),
        runtime_ranker_score_mode: str | None = None,
        explicit_physics_ranking: bool = True,
        energy_parent_selection: bool = True,
        energy_rewiring: bool = True,
        candidate_observer=None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self.map_.dim != 3:
            raise ValueError("CNNRRTStar3D requires a 3D Grid map.")
        if n_candidates < 1:
            raise ValueError("n_candidates must be at least 1.")
        sampling_rate = self.goal_sample_rate + cnn_rate + frontier_rate + global_rate
        if min(cnn_rate, frontier_rate, global_rate) < 0 or sampling_rate > 1.0 + 1e-12:
            raise ValueError("goal, CNN, frontier, and global sampling rates must be non-negative and sum to at most 1.")
        if candidate_queue_size < 1 or candidate_queue_size > n_candidates:
            raise ValueError("candidate_queue_size must be between 1 and n_candidates.")
        if candidate_min_separation < 0:
            raise ValueError("candidate_min_separation must be non-negative.")
        if stagnation_steps < 1 or not global_rate <= stagnation_global_rate <= 1.0:
            raise ValueError("stagnation settings are invalid.")
        if ranking_mode not in ("cnn", "calibrated", "random"):
            raise ValueError("ranking_mode must be 'cnn', 'calibrated', or 'random'.")
        if torch is None or PatchCNN3D is None:
            raise ImportError("PyTorch is required for CNNRRTStar3D.")

        if frontier_mode not in ("euclidean", "energy"):
            raise ValueError("frontier_mode must be 'euclidean' or 'energy'")
        if score_location not in ("candidate", "steered"):
            raise ValueError("score_location must be 'candidate' or 'steered'")
        if two_stage_top_k < 0 or two_stage_top_k > n_candidates:
            raise ValueError("two_stage_top_k must be between 0 and n_candidates")
        if two_stage_top_k and two_stage_top_k < candidate_queue_size:
            raise ValueError("two_stage_top_k must be at least candidate_queue_size")
        if candidate_execution not in ("queue", "requested", "immediate"):
            raise ValueError(
                "candidate_execution must be 'queue', 'requested', or 'immediate'"
            )
        if collision_cache_size < 0 or edge_energy_cache_size < 0:
            raise ValueError("Cache sizes must be non-negative")
        if candidate_pool_mode not in ("frontier_mixed", "global"):
            raise ValueError("candidate_pool_mode must be 'frontier_mixed' or 'global'")
        unknown_masked = set(runtime_masked_channels) - set(CHANNEL_NAMES)
        if unknown_masked:
            raise ValueError(f"Unknown runtime-masked channels: {sorted(unknown_masked)}")
        unknown_runtime_state_masks = (
            set(runtime_masked_state_features) - set(STATE_FEATURE_NAMES)
        )
        if unknown_runtime_state_masks:
            raise ValueError(
                "Unknown runtime-masked state features: "
                f"{sorted(unknown_runtime_state_masks)}"
            )
        if (
            runtime_ranker_score_mode is not None
            and runtime_ranker_score_mode not in SCORE_MODES
        ):
            raise ValueError(
                f"runtime_ranker_score_mode must be one of {SCORE_MODES}"
            )
        if (
            model_path is None
            and ranking_mode != "random"
            and (explicit_physics_ranking or prefilter_model_path is None)
        ):
            raise ValueError(
                "model_path may be omitted only for random ranking or "
                "prefilter-only ranking"
            )
        self.model_path = None if model_path is None else str(model_path)
        self.n_candidates = int(n_candidates)
        self.cnn_rate = float(cnn_rate)
        self.frontier_rate = float(frontier_rate)
        self.global_rate = float(global_rate)
        self.candidate_queue_size = int(candidate_queue_size)
        self.candidate_min_separation = float(candidate_min_separation)
        self.stagnation_steps = int(stagnation_steps)
        self.stagnation_global_rate = float(stagnation_global_rate)
        self.ranking_mode = ranking_mode
        self.ranking_seed = int(ranking_seed)
        self._ranking_rng = np.random.RandomState(self.ranking_seed)
        self.longitudinal_sigma = float(longitudinal_sigma)
        self.lateral_sigma = float(lateral_sigma)
        self.vertical_sigma = float(vertical_sigma)
        self.device = device
        self.energy_model = energy_model or DEFAULT_UAV_ENERGY_MODEL_3D
        self.frontier_mode = frontier_mode
        self.score_location = score_location
        self.phase_aware = bool(phase_aware)
        self.prefilter_model_path = (
            None if prefilter_model_path is None else str(prefilter_model_path)
        )
        self.two_stage_top_k = int(two_stage_top_k)
        self.candidate_execution = candidate_execution
        self.detailed_timing = bool(detailed_timing)
        self.admissible_neighbor_prefilter = bool(admissible_neighbor_prefilter)
        self.collision_cache_size = int(collision_cache_size)
        self.edge_energy_cache_size = int(edge_energy_cache_size)
        self.candidate_pool_mode = candidate_pool_mode
        self.runtime_masked_channels = tuple(runtime_masked_channels)
        self.runtime_masked_state_features = tuple(runtime_masked_state_features)
        self.runtime_ranker_score_mode = runtime_ranker_score_mode
        self.explicit_physics_ranking = bool(explicit_physics_ranking)
        self.energy_parent_selection = bool(energy_parent_selection)
        self.energy_rewiring = bool(energy_rewiring)
        self.candidate_observer = candidate_observer
        self._energy_ranker = False
        self._physics_only_ranker = False
        if not self.explicit_physics_ranking and self.prefilter_model_path is not None:
            # Production path: V5A-0 supplies the final candidate order. Do not
            # load the retired V7 physical scorer when its output is unused.
            self._model = None
            self._extractor = PatchFeatureExtractor3D(patch_size=9)
            self.model_config = {
                "architecture": "prefilter_only",
                "use_state": False,
                "use_global": False,
            }
        elif self.model_path is None:
            self._model = None
            self._extractor = PatchFeatureExtractor3D(patch_size=9)
            self.model_config = {"architecture": "random", "use_state": False, "use_global": False}
        else:
            try:
                loader = (
                    load_physics_only_candidate_checkpoint
                    if self.runtime_ranker_score_mode == "physics_only"
                    else load_energy_candidate_checkpoint
                )
                self._model, self._extractor, self.model_config = loader(
                    self.model_path, device,
                )
                self._energy_ranker = True
                self._physics_only_ranker = bool(
                    self.model_config.get("physics_only_lightweight", False)
                )
            except ValueError:
                self._model, self._extractor, self.model_config = load_patch_cnn_checkpoint(
                    self.model_path, device,
                )
        if self.runtime_ranker_score_mode is not None:
            if not self._energy_ranker:
                raise ValueError(
                    "runtime_ranker_score_mode requires a V7 energy-ranker checkpoint"
                )
            if not self._physics_only_ranker:
                self._model.score_mode = self.runtime_ranker_score_mode
                self.model_config = dict(self.model_config)
                self.model_config["runtime_score_mode"] = self.runtime_ranker_score_mode
        configured_masks = tuple(self.model_config.get("masked_channels", ()))
        effective_masks = tuple(dict.fromkeys(
            (*configured_masks, *self.runtime_masked_channels)
        ))
        if effective_masks:
            self._extractor = PatchFeatureExtractor3D(
                patch_size=self._extractor.patch_size,
                wind_reference_speed=self._extractor.wind_reference_speed,
                masked_channels=effective_masks,
            )
        masked_state_names = tuple(dict.fromkeys((
            *self.model_config.get("masked_state_features", ()),
            *self.runtime_masked_state_features,
        )))
        unknown_state_masks = set(masked_state_names) - set(STATE_FEATURE_NAMES)
        if unknown_state_masks:
            raise ValueError(
                f"Unknown masked state features: {sorted(unknown_state_masks)}"
            )
        self._masked_state_indices = tuple(
            STATE_FEATURE_NAMES.index(name) for name in masked_state_names
        )
        self._prefilter_model = None
        if self.prefilter_model_path is not None:
            self._prefilter_model, prefilter_extractor, prefilter_config = load_patch_cnn_checkpoint(
                self.prefilter_model_path, device,
            )
            if prefilter_extractor.patch_size != self._extractor.patch_size:
                raise ValueError("V6 prefilter and ranker patch sizes must match")
            ranker_masks = tuple(effective_masks)
            prefilter_masks = tuple(prefilter_config.get("masked_channels", ()))
            if ranker_masks and prefilter_masks != ranker_masks:
                raise ValueError(
                    "No-wind ranker requires a prefilter trained with the same masks"
                )
            if not ranker_masks and prefilter_masks:
                raise ValueError("Full ranker requires the full wind-aware prefilter")
        if self.two_stage_top_k and self._energy_ranker and self._prefilter_model is None:
            raise ValueError("An energy ranker requires prefilter_model_path in two-stage mode")
        if not self.explicit_physics_ranking and (
            not self.two_stage_top_k or self._prefilter_model is None
        ):
            raise ValueError(
                "Disabling explicit physics ranking requires two-stage prefiltering"
            )
        self._feature_start = None
        self._feature_goal = None
        self._candidate_queue: list[tuple[float, ...]] = []
        self._steps_since_goal_progress = 0
        self.cnn_inference_calls = 0
        self.cnn_inference_time = 0.0
        self.feature_extraction_time = 0.0
        self.prefilter_inference_time = 0.0
        self.candidate_projection_count = 0
        self.stagnation_event_count = 0
        self.stagnation_active_steps = 0
        self._stagnation_was_active = False
        self._active_faiss_index = None
        self._active_faiss_nodes = None
        self._goal_energy_cache: dict[tuple[float, ...], float] = {}
        self._collision_cache: dict[tuple, bool] = {}
        self._edge_energy_cache: dict[tuple, float] = {}
        self._reset_detailed_timing()

    def __str__(self) -> str:
        return "CNN-guided RRT* 3D"

    def _reset_detailed_timing(self) -> None:
        for name in (
            "full_feature_build_time", "candidate_generation_time",
            "candidate_projection_time", "candidate_nearest_search_time",
            "candidate_near_search_time", "candidate_selection_time",
            "ranker_inference_time", "sampling_time", "main_nearest_search_time",
            "steer_time", "initial_collision_time", "near_search_time",
            "parent_selection_time", "tree_insertion_time", "rewiring_time",
            "cost_propagation_time", "goal_connection_time",
            "collision_check_time", "energy_evaluation_time",
        ):
            setattr(self, name, 0.0)
        for name in (
            "candidate_refill_count", "collision_check_count",
            "energy_evaluation_count", "near_node_count",
            "parent_candidate_count", "rewire_candidate_count",
            "successful_rewire_count", "cost_propagation_count",
        ):
            setattr(self, name, 0)

    def _ensure_features(self) -> None:
        if self._feature_start != self.start or self._feature_goal != self.goal:
            started = time.perf_counter() if self.detailed_timing else None
            self._extractor.build_full_features(self.map_, self.start, self.goal)
            if started is not None:
                self.full_feature_build_time += time.perf_counter() - started
            self._feature_start = self.start
            self._feature_goal = self.goal

    def _euclidean(self, p1, p2) -> float:
        return float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float)))

    def _wind_cost(self, p1, p2) -> float:
        key = (tuple(p1), tuple(p2))
        cached = self._edge_energy_cache.get(key)
        if cached is not None:
            return cached
        if not self.detailed_timing:
            result = self.energy_model.edge_energy(p1, p2, self.map_)
        else:
            self.energy_evaluation_count += 1
            started = time.perf_counter()
            result = self.energy_model.edge_energy(p1, p2, self.map_)
            self.energy_evaluation_time += time.perf_counter() - started
        if self.edge_energy_cache_size:
            if len(self._edge_energy_cache) >= self.edge_energy_cache_size:
                self._edge_energy_cache.pop(next(iter(self._edge_energy_cache)))
            self._edge_energy_cache[key] = result
        return result

    def _wind_cost_lower_bound(self, p1, p2) -> float:
        if not self.admissible_neighbor_prefilter:
            return 0.0
        return self.energy_model.edge_energy_lower_bound(p1, p2, self.map_)

    def _collision(self, p1, p2) -> bool:
        key = (tuple(p1), tuple(p2))
        cached = self._collision_cache.get(key)
        if cached is not None:
            return cached
        if not self.detailed_timing:
            result = self.map_.in_collision(p1, p2)
        else:
            self.collision_check_count += 1
            started = time.perf_counter()
            result = self.map_.in_collision(p1, p2)
            self.collision_check_time += time.perf_counter() - started
        if self.collision_cache_size:
            if len(self._collision_cache) >= self.collision_cache_size:
                self._collision_cache.pop(next(iter(self._collision_cache)))
            self._collision_cache[key] = result
        return result

    def _goal_tail_energy(self, point) -> float:
        if point not in self._goal_energy_cache:
            self._goal_energy_cache[point] = self._wind_cost(point, self.goal)
        return self._goal_energy_cache[point]

    def _propagate_energy_costs(self, node: Node) -> None:
        children = self._child[node.current]
        if children is None:
            return
        for child_point in tuple(children):
            child = self._tree.get(child_point)
            if child is None:
                continue
            child.g = node.g + self._wind_cost(node.current, child.current)
            self._propagate_energy_costs(child)

    def _clip_point(self, point: np.ndarray) -> tuple[float, ...]:
        upper = np.asarray(self.map_.shape, dtype=float) - 0.01
        clipped = np.clip(point, np.zeros(3), upper)
        return tuple(float(value) for value in clipped)

    def _frontier_points(self) -> list[tuple[float, ...]]:
        if not self._tree:
            return [self.start]
        parents = {node.parent for node in self._tree.values() if node.parent is not None}
        leaves = [point for point in self._tree if point not in parents and point != self.goal]
        return leaves or list(self._tree.keys())

    def _frontier_distribution(self):
        frontiers = self._frontier_points()
        if self.frontier_mode == "energy":
            values = np.asarray([
                self._tree[point].g + self._goal_tail_energy(point)
                for point in frontiers
            ], dtype=float)
            scale = max(float(np.std(values)), float(np.median(np.abs(values - values.min()))), 1.0)
            weights = np.exp(-(values - values.min()) / scale) + 0.05
        else:
            distances = np.asarray([self._euclidean(point, self.goal) for point in frontiers])
            # Prefer goal-progressing leaves while retaining a non-zero chance for every frontier.
            scale = max(self.max_dist * 4.0, 1.0)
            weights = np.exp(-(distances - distances.min()) / scale) + 0.05
        weights /= weights.sum()
        return frontiers, weights

    def _select_frontier(self, distribution=None) -> np.ndarray:
        frontiers, weights = distribution or self._frontier_distribution()
        return np.asarray(frontiers[int(np.random.choice(len(frontiers), p=weights))], dtype=float)

    def _direction_basis(self, anchor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        direction = np.asarray(self.goal, dtype=float) - anchor
        norm = float(np.linalg.norm(direction))
        forward = direction / norm if norm > 1e-9 else np.asarray([1.0, 0.0, 0.0])
        reference = np.asarray([0.0, 0.0, 1.0])
        if abs(float(np.dot(forward, reference))) > 0.9:
            reference = np.asarray([0.0, 1.0, 0.0])
        lateral = np.cross(forward, reference)
        lateral /= np.linalg.norm(lateral)
        vertical = np.cross(lateral, forward)
        return forward, lateral, vertical

    def _ellipsoid_candidate(self, anchor: np.ndarray, scale: float = 1.0) -> tuple[float, ...]:
        forward, lateral, vertical = self._direction_basis(anchor)
        # A positive longitudinal mean makes the ellipsoid advance instead of oscillating in place.
        longitudinal = np.random.normal(self.longitudinal_sigma * 0.65, self.longitudinal_sigma * 0.45)
        offset = (
            longitudinal * forward
            + np.random.normal(0.0, self.lateral_sigma) * lateral
            + np.random.normal(0.0, self.vertical_sigma) * vertical
        ) * scale
        return self._clip_point(anchor + offset)

    def _uniform_candidate(self) -> tuple[float, ...]:
        return tuple(float(np.random.uniform(0.0, size)) for size in self.map_.shape)

    def _build_candidate_pool(self) -> list[tuple[float, ...]]:
        if self.candidate_pool_mode == "global":
            return [self._uniform_candidate() for _ in range(self.n_candidates)]
        # Recommended 30-point split: 14 local, 8 medium, 4 long-range, 4 global.
        proportions = np.asarray([14, 8, 4, 4], dtype=float)
        counts = np.floor(proportions / proportions.sum() * self.n_candidates).astype(int)
        for index in range(self.n_candidates - int(counts.sum())):
            counts[index % len(counts)] += 1

        candidates: list[tuple[float, ...]] = []
        # The tree cannot change while one pool is being built. Reusing this
        # distribution removes 26 identical leaf scans and long-edge estimates.
        frontier_distribution = self._frontier_distribution()
        for count, scale in zip(counts[:3], (0.75, 1.5, 3.0), strict=True):
            for _ in range(int(count)):
                candidates.append(self._ellipsoid_candidate(
                    self._select_frontier(frontier_distribution), scale,
                ))
        candidates.extend(self._uniform_candidate() for _ in range(int(counts[3])))
        return candidates

    def _candidate_evaluation(
        self, candidate, nearest=None, near_nodes=None, shared_state=None,
        need_state=True, projected_node=None, projected_valid=None,
        allow_neighborhood=True,
    ):
        requested = Node(tuple(candidate), None, 0, 0)
        if nearest is None:
            nearest = self._get_nearest_node(
                self._tree, requested, self._active_faiss_index, self._active_faiss_nodes,
            )
        new_node = projected_node if projected_node is not None else self._steer(nearest, requested)
        if new_node is None:
            result = {
                "requested": tuple(candidate), "point": tuple(candidate),
                "valid": False,
            }
            if need_state:
                result["state"] = np.zeros(12, dtype=np.float32)
            return result
        valid = bool(projected_valid) if projected_valid is not None else not self._collision(
            self.map_.point_float_to_int(nearest.current),
            self.map_.point_float_to_int(new_node.current),
        )
        if not need_state:
            return {
                "requested": tuple(candidate), "point": tuple(new_node.current),
                "valid": bool(valid),
            }
        diagonal = max(1.0, float(np.linalg.norm(np.asarray(self.map_.shape, dtype=float) - 1.0)))
        edge = self._wind_cost(nearest.current, new_node.current) if valid else 0.0
        if near_nodes is None and allow_neighborhood:
            near_nodes = self._get_near_nodes(
                new_node, self._active_faiss_index, self._active_faiss_nodes,
            ) if valid else []
        if near_nodes is None:
            near_nodes = []
        best_g = nearest.g + edge
        for node in near_nodes:
            if self._collision(
                self.map_.point_float_to_int(node.current),
                self.map_.point_float_to_int(new_node.current),
            ):
                continue
            best_g = min(best_g, node.g + self._wind_cost(node.current, new_node.current))
        rewire_gain = 0.0
        if valid:
            for node in near_nodes:
                if node.current == nearest.current:
                    continue
                proposed = best_g + self._wind_cost(new_node.current, node.current)
                rewire_gain += max(0.0, float(node.g - proposed))
        direction = np.asarray(new_node.current, dtype=float) - np.asarray(nearest.current, dtype=float)
        distance = float(np.linalg.norm(direction))
        unit = direction / distance if distance > 1e-9 else np.zeros(3)
        if shared_state is None:
            has_solution = self.goal in self._tree
            incumbent = float(self._tree[self.goal].g) if has_solution else 0.0
            best_goal_distance = min(
                (self._euclidean(point, self.goal) for point in self._tree if point != self.goal),
                default=self._euclidean(self.start, self.goal),
            )
        else:
            has_solution, incumbent, best_goal_distance, diagonal = shared_state
        state = np.asarray((
            min(float(nearest.g) / 1000.0, 2.0), min(edge / 100.0, 2.0),
            self._euclidean(new_node.current, self.goal) / diagonal,
            best_goal_distance / diagonal,
            min(self._steps_since_goal_progress / max(1, self.stagnation_steps), 2.0),
            float(has_solution), min(incumbent / 1000.0, 2.0),
            distance / diagonal, unit[0], unit[1], unit[2],
            min(rewire_gain / 100.0, 2.0),
        ), dtype=np.float32)
        if self._masked_state_indices:
            state[list(self._masked_state_indices)] = 0.0
        return {
            "requested": tuple(candidate), "point": tuple(new_node.current),
            "valid": bool(valid), "state": state, "parent": nearest.current,
            "parent_g": float(nearest.g), "edge_energy": float(edge),
            "best_g": float(best_g), "rewire_gain": float(rewire_gain),
        }

    def _candidate_evaluations(self, candidates, need_state, full_evaluation=True):
        """Project a whole pool with batched FAISS nearest/radius queries."""
        nearest_t0 = time.perf_counter() if self.detailed_timing else None
        if self.use_faiss:
            queries = np.asarray(candidates, dtype=np.float32)
            _, indices = self._active_faiss_index.search(queries, 1)
            nearest_nodes = [self._active_faiss_nodes[int(index)] for index in indices[:, 0]]
        else:
            nearest_nodes = [
                self._get_nearest_node(self._tree, Node(tuple(candidate), None, 0, 0))
                for candidate in candidates
            ]
        if nearest_t0 is not None:
            self.candidate_nearest_search_time += time.perf_counter() - nearest_t0

        projection_t0 = time.perf_counter() if self.detailed_timing else None
        projected = []
        projected_validity = []
        valid_positions = []
        valid_indices = []
        for index, (candidate, nearest) in enumerate(zip(candidates, nearest_nodes, strict=True)):
            requested = Node(tuple(candidate), None, 0, 0)
            node = self._steer(nearest, requested)
            valid = node is not None and not self._collision(
                self.map_.point_float_to_int(nearest.current),
                self.map_.point_float_to_int(node.current) if node is not None else self.map_.point_float_to_int(nearest.current),
            )
            if valid:
                valid_positions.append(node.current)
                valid_indices.append(index)
            projected.append(node)
            projected_validity.append(valid)
        if projection_t0 is not None:
            self.candidate_projection_time += time.perf_counter() - projection_t0

        neighborhoods = {index: [] for index in range(len(candidates))}
        near_t0 = time.perf_counter() if self.detailed_timing else None
        if need_state and full_evaluation and valid_positions:
            if self.use_faiss:
                n = len(self._tree) + 1
                radius = (
                    self.rewire_radius if self.rewire_radius is not None
                    else self.gamma * ((math.log(n) / n) ** (1 / self.dim))
                )
                if self.discrete:
                    radius = max(1.0, radius)
                queries = np.asarray(valid_positions, dtype=np.float32)
                limits, _distances, indices = self._active_faiss_index.range_search(
                    queries, radius * radius,
                )
                for row, candidate_index in enumerate(valid_indices):
                    neighborhoods[candidate_index] = [
                        self._active_faiss_nodes[int(item)]
                        for item in indices[limits[row]:limits[row + 1]]
                    ]
            else:
                for candidate_index in valid_indices:
                    neighborhoods[candidate_index] = self._get_near_nodes(projected[candidate_index])
        if near_t0 is not None:
            self.candidate_near_search_time += time.perf_counter() - near_t0

        shared_state = None
        if need_state:
            diagonal = max(1.0, float(np.linalg.norm(np.asarray(self.map_.shape, dtype=float) - 1.0)))
            has_solution = self.goal in self._tree
            incumbent = float(self._tree[self.goal].g) if has_solution else 0.0
            best_goal_distance = min(
                (self._euclidean(point, self.goal) for point in self._tree if point != self.goal),
                default=self._euclidean(self.start, self.goal),
            )
            shared_state = (has_solution, incumbent, best_goal_distance, diagonal)
        return [
            self._candidate_evaluation(
                candidate, nearest=nearest_nodes[index],
                near_nodes=neighborhoods[index] if need_state else None,
                shared_state=shared_state, need_state=need_state,
                projected_node=projected[index],
                projected_valid=projected_validity[index],
                allow_neighborhood=full_evaluation,
            )
            for index, candidate in enumerate(candidates)
        ]

    def _rank_candidate_indices(self, logits: np.ndarray) -> np.ndarray:
        if self.ranking_mode == "cnn":
            return np.argsort(logits)[::-1]
        if self.ranking_mode == "calibrated":
            # Gumbel-top-k samples a probability-weighted permutation without
            # replacement.  V5-A5 logits already contain the fitted temperature.
            uniform = self._ranking_rng.uniform(1e-7, 1.0 - 1e-7, len(logits))
            gumbel = -np.log(-np.log(uniform))
            return np.argsort(np.asarray(logits, dtype=float) + gumbel)[::-1]
        return self._ranking_rng.permutation(len(logits))

    def _select_queue(self, order, score_points, evaluations):
        selected: list[tuple[float, ...]] = []
        selected_positions: list[tuple[float, ...]] = []
        target_size = 1 if self.candidate_execution == "immediate" else self.candidate_queue_size
        for index in order:
            item = evaluations[int(index)]
            position = score_points[int(index)]
            candidate = item["requested"] if self.candidate_execution == "requested" else position
            if not item["valid"]:
                continue
            if all(self._euclidean(position, other) >= self.candidate_min_separation for other in selected_positions):
                selected.append(candidate)
                selected_positions.append(position)
            if len(selected) == target_size:
                break
        if len(selected) < target_size:
            for index in order:
                item = evaluations[int(index)]
                position = score_points[int(index)]
                candidate = item["requested"] if self.candidate_execution == "requested" else position
                if not item["valid"]:
                    continue
                if candidate not in selected:
                    selected.append(candidate)
                    selected_positions.append(position)
                if len(selected) == target_size:
                    break
        if not selected:
            selected.append(self._uniform_candidate())
        self._candidate_queue = selected

    def _refill_candidate_queue_two_stage(self, candidates) -> None:
        """Cheaply pre-rank all candidates, then project and refine only top-K."""
        feature_t0 = time.perf_counter()
        raw_patches = [self._extractor.extract_patch(*point) for point in candidates]
        self.feature_extraction_time += time.perf_counter() - feature_t0
        prefilter = self._prefilter_model or self._model
        batch = torch.from_numpy(np.stack(raw_patches, axis=0)).float().to(self.device)
        inference_t0 = time.perf_counter()
        with torch.inference_mode():
            prefilter_logits = prefilter(batch).squeeze(-1).cpu().numpy()
        elapsed = time.perf_counter() - inference_t0
        self.prefilter_inference_time += elapsed
        self.cnn_inference_time += elapsed
        self.cnn_inference_calls += 1

        if self.ranking_mode == "random":
            shortlist_indices = self._ranking_rng.permutation(len(candidates))[
                :self.two_stage_top_k
            ]
        else:
            shortlist_indices = np.argsort(np.asarray(prefilter_logits))[::-1][
                :self.two_stage_top_k
            ]
        shortlisted = [candidates[int(index)] for index in shortlist_indices]
        need_state = (
            self.explicit_physics_ranking
            and (
                bool(self.model_config.get("use_state", False))
                or bool(self.model_config.get("use_physics_residual", False))
            )
            or self.candidate_observer is not None
        )
        full_evaluation = (
            self.candidate_observer is not None
            or not bool(self.model_config.get("cheap_state", False))
        )
        evaluations = self._candidate_evaluations(
            shortlisted, need_state, full_evaluation=full_evaluation,
        )
        self.candidate_projection_count += len(shortlisted)
        score_points = [item["point"] for item in evaluations]
        patches = None
        global_patches = None
        if (
            self.explicit_physics_ranking and not self._physics_only_ranker
        ) or self.candidate_observer is not None:
            feature_t0 = time.perf_counter()
            patches = [
                self._extractor.extract_patch(*point) for point in score_points
            ]
            if bool(self.model_config.get("use_global", False)):
                global_patches = [
                    extract_coarse_patch(self._extractor._full_features, point)
                    for point in score_points
                ]
            self.feature_extraction_time += time.perf_counter() - feature_t0
        if self.candidate_observer is not None:
            self.candidate_observer(self, evaluations, patches, global_patches)

        if not self.explicit_physics_ranking:
            # The shortlist is already ordered by the V5A-0 prefilter. Preserve
            # those scores after tree projection instead of introducing random
            # ordering or any explicit physical-state calculation.
            logits = np.asarray(prefilter_logits)[shortlist_indices]
        else:
            inference_t0 = time.perf_counter()
            with torch.inference_mode():
                if self._energy_ranker:
                    states = torch.from_numpy(np.stack([
                        item.get("state", np.zeros(12, dtype=np.float32))
                        for item in evaluations
                    ])).float().to(self.device)
                    if self._physics_only_ranker:
                        logits = self._model.score_group(
                            None, states.unsqueeze(0), None,
                        ).squeeze(0).cpu().numpy()
                    else:
                        batch = torch.from_numpy(
                            np.stack(patches, axis=0)
                        ).float().to(self.device)
                        global_batch = (
                            None if global_patches is None else torch.from_numpy(
                                np.stack(global_patches, axis=0)
                            ).float().to(self.device)
                        )
                        if bool(self.model_config.get("groupwise", False)):
                            logits = self._model.score_group(
                                batch.unsqueeze(0), states.unsqueeze(0),
                                None if global_batch is None else global_batch.unsqueeze(0),
                            ).squeeze(0).cpu().numpy()
                        else:
                            logits = self._model(
                                batch, states, global_batch,
                            ).squeeze(-1).cpu().numpy()
                else:
                    batch = torch.from_numpy(
                        np.stack(patches, axis=0)
                    ).float().to(self.device)
                    logits = self._model(batch).squeeze(-1).cpu().numpy()
            elapsed = time.perf_counter() - inference_t0
            self.cnn_inference_time += elapsed
            self.ranker_inference_time += elapsed
            self.cnn_inference_calls += 1
        logits = np.asarray(logits, dtype=float)
        logits[[not item["valid"] for item in evaluations]] = -np.inf
        selection_t0 = time.perf_counter() if self.detailed_timing else None
        self._select_queue(self._rank_candidate_indices(logits), score_points, evaluations)
        if selection_t0 is not None:
            self.candidate_selection_time += time.perf_counter() - selection_t0

    def _refill_candidate_queue(self) -> None:
        if self.detailed_timing:
            self.candidate_refill_count += 1
        self._ensure_features()
        generation_t0 = time.perf_counter() if self.detailed_timing else None
        candidates = self._build_candidate_pool()
        if generation_t0 is not None:
            self.candidate_generation_time += time.perf_counter() - generation_t0
        if self.two_stage_top_k:
            self._refill_candidate_queue_two_stage(candidates)
            return
        evaluate_extensions = self.score_location == "steered" or self._energy_ranker or self.candidate_observer is not None
        need_state = bool(self.model_config.get("use_state", False)) or self.candidate_observer is not None
        evaluations = self._candidate_evaluations(candidates, need_state) if evaluate_extensions else [
            {"requested": tuple(candidate), "point": tuple(candidate), "valid": True}
            for candidate in candidates
        ]
        score_points = [item["point"] for item in evaluations]
        patches = None
        global_patches = None
        if not self._physics_only_ranker or self.candidate_observer is not None:
            feature_t0 = time.perf_counter()
            patches = [
                self._extractor.extract_patch(*point) for point in score_points
            ]
            if bool(self.model_config.get("use_global", False)):
                global_patches = [
                    extract_coarse_patch(self._extractor._full_features, point)
                    for point in score_points
                ]
            self.feature_extraction_time += time.perf_counter() - feature_t0
        if self.candidate_observer is not None:
            self.candidate_observer(self, evaluations, patches, global_patches)
        inference_t0 = time.perf_counter()
        if self._model is None:
            logits = np.zeros(len(candidates), dtype=float)
        else:
            with torch.inference_mode():
                if self._energy_ranker:
                    states = torch.from_numpy(np.stack([
                        item.get("state", np.zeros(12, dtype=np.float32)) for item in evaluations
                    ])).float().to(self.device)
                    if self._physics_only_ranker:
                        logits = self._model.score_group(
                            None, states.unsqueeze(0), None,
                        ).squeeze(0).cpu().numpy()
                    else:
                        batch = torch.from_numpy(
                            np.stack(patches, axis=0)
                        ).float().to(self.device)
                        global_batch = (
                            None if global_patches is None else torch.from_numpy(
                                np.stack(global_patches, axis=0)
                            ).float().to(self.device)
                        )
                        if bool(self.model_config.get("groupwise", False)):
                            logits = self._model.score_group(
                                batch.unsqueeze(0), states.unsqueeze(0),
                                None if global_batch is None else global_batch.unsqueeze(0),
                            ).squeeze(0).cpu().numpy()
                        else:
                            logits = self._model(
                                batch, states, global_batch,
                            ).squeeze(-1).cpu().numpy()
                else:
                    batch = torch.from_numpy(
                        np.stack(patches, axis=0)
                    ).float().to(self.device)
                    logits = self._model(batch).squeeze(-1).cpu().numpy()
        logits = np.asarray(logits, dtype=float)
        logits[[not item["valid"] for item in evaluations]] = -np.inf
        elapsed = time.perf_counter() - inference_t0
        self.cnn_inference_time += elapsed
        self.ranker_inference_time += elapsed
        self.cnn_inference_calls += 1

        selection_t0 = time.perf_counter() if self.detailed_timing else None
        self._select_queue(self._rank_candidate_indices(logits), score_points, evaluations)
        if selection_t0 is not None:
            self.candidate_selection_time += time.perf_counter() - selection_t0

    def _generate_random_node(self) -> Node:
        draw = float(np.random.random())
        has_solution = self.goal in self._tree
        goal_rate = 0.02 if self.phase_aware and has_solution else self.goal_sample_rate
        base_cnn_rate = 0.75 if self.phase_aware and has_solution else self.cnn_rate
        frontier_rate = (
            min(self.frontier_rate, 0.08)
            if self.phase_aware and has_solution
            else self.frontier_rate
        )
        if draw < goal_rate:
            return Node(self.goal, None, 0, 0)

        stalled = self._steps_since_goal_progress >= self.stagnation_steps
        if stalled:
            self.stagnation_active_steps += 1
            if not self._stagnation_was_active:
                self.stagnation_event_count += 1
        self._stagnation_was_active = stalled
        effective_global_rate = self.stagnation_global_rate if stalled else self.global_rate
        effective_cnn_rate = max(0.0, base_cnn_rate - (effective_global_rate - self.global_rate))

        if draw < goal_rate + effective_cnn_rate:
            if not self._candidate_queue:
                self._refill_candidate_queue()
            return Node(self._candidate_queue.pop(0), None, 0, 0)

        if draw < goal_rate + effective_cnn_rate + frontier_rate:
            return Node(self._ellipsoid_candidate(self._select_frontier(), 0.75), None, 0, 0)

        return Node(self._uniform_candidate(), None, 0, 0)

    def plan(self):
        """Plan using wind-aware costs while retaining Euclidean goal reachability."""
        self._tree = {}
        self._child = ChildTree()
        start_node = Node(self.start, None, 0, 0)
        self._tree[self.start] = start_node
        self._candidate_queue.clear()
        self._steps_since_goal_progress = 0
        self.cnn_inference_calls = 0
        self.cnn_inference_time = 0.0
        self.feature_extraction_time = 0.0
        self.prefilter_inference_time = 0.0
        self.candidate_projection_count = 0
        self.stagnation_event_count = 0
        self.stagnation_active_steps = 0
        self._stagnation_was_active = False
        self._goal_energy_cache.clear()
        self._collision_cache.clear()
        self._edge_energy_cache.clear()
        self._ranking_rng = np.random.RandomState(self.ranking_seed)
        self._reset_detailed_timing()
        best_goal_distance = self._euclidean(self.start, self.goal)

        faiss_index = None
        faiss_nodes = None
        if self.use_faiss:
            import faiss

            faiss_index = faiss.IndexFlatL2(self.dim)
            faiss_nodes = []
            self._faiss_add_node(start_node, faiss_index, faiss_nodes)
        self._active_faiss_index = faiss_index
        self._active_faiss_nodes = faiss_nodes

        step = 0
        first_success_step = None
        first_solution_path = None
        first_solution_time = None
        first_solution_expanded_nodes = None
        plan_started_at = time.perf_counter()
        while not self.stop_func(step, first_success_step, self.max_sample_step):
            step += 1
            self._current_step = step
            self._steps_since_goal_progress += 1
            phase_t0 = time.perf_counter() if self.detailed_timing else None
            random_node = self._generate_random_node()
            if phase_t0 is not None:
                self.sampling_time += time.perf_counter() - phase_t0
            if random_node.current in self._tree:
                continue

            phase_t0 = time.perf_counter() if self.detailed_timing else None
            nearest = self._get_nearest_node(self._tree, random_node, faiss_index, faiss_nodes)
            if phase_t0 is not None:
                self.main_nearest_search_time += time.perf_counter() - phase_t0
            phase_t0 = time.perf_counter() if self.detailed_timing else None
            new_node = self._steer(nearest, random_node)
            if phase_t0 is not None:
                self.steer_time += time.perf_counter() - phase_t0
            phase_t0 = time.perf_counter() if self.detailed_timing else None
            blocked = new_node is None or self._collision(
                self.map_.point_float_to_int(nearest.current),
                self.map_.point_float_to_int(new_node.current),
            )
            if phase_t0 is not None:
                self.initial_collision_time += time.perf_counter() - phase_t0
            if blocked:
                continue

            phase_t0 = time.perf_counter() if self.detailed_timing else None
            near_nodes = (
                self._get_near_nodes(new_node, faiss_index, faiss_nodes)
                if self.energy_parent_selection or self.energy_rewiring else []
            )
            if self.detailed_timing:
                self.near_node_count += len(near_nodes)
            if phase_t0 is not None:
                self.near_search_time += time.perf_counter() - phase_t0
            phase_t0 = time.perf_counter() if self.detailed_timing else None
            best_parent = nearest
            best_cost = nearest.g + self._wind_cost(nearest.current, new_node.current)
            edge_is_free = {nearest.current: True}
            new_point_int = self.map_.point_float_to_int(new_node.current)
            if self.detailed_timing and self.energy_parent_selection:
                self.parent_candidate_count += len(near_nodes)
            if self.energy_parent_selection:
                for node in near_nodes:
                    if node.current == nearest.current:
                        continue
                    if (
                        self.admissible_neighbor_prefilter
                        and node.g + self._wind_cost_lower_bound(node.current, new_node.current)
                        >= best_cost
                    ):
                        continue
                    collision = self._collision(
                        self.map_.point_float_to_int(node.current), new_point_int,
                    )
                    edge_is_free[node.current] = not collision
                    if collision:
                        continue
                    candidate_cost = node.g + self._wind_cost(node.current, new_node.current)
                    if candidate_cost < best_cost:
                        best_parent, best_cost = node, candidate_cost
            if phase_t0 is not None:
                self.parent_selection_time += time.perf_counter() - phase_t0

            phase_t0 = time.perf_counter() if self.detailed_timing else None
            if self.propagate_cost_to_children:
                self._child.remove(new_node.parent, new_node.current)
                self._child.add(best_parent.current, new_node.current)
            new_node.parent = best_parent.current
            new_node.g = best_cost
            self._tree[new_node.current] = new_node
            goal_distance = self._euclidean(new_node.current, self.goal)
            if goal_distance < best_goal_distance - 0.5 * self.max_dist:
                best_goal_distance = goal_distance
                self._steps_since_goal_progress = 0
            if self.use_faiss:
                self._faiss_add_node(new_node, faiss_index, faiss_nodes)
            if phase_t0 is not None:
                self.tree_insertion_time += time.perf_counter() - phase_t0

            phase_t0 = time.perf_counter() if self.detailed_timing else None
            if self.energy_rewiring:
                for node in near_nodes:
                    if node.current == best_parent.current:
                        continue
                    if self.detailed_timing:
                        self.rewire_candidate_count += 1
                    if (
                        self.admissible_neighbor_prefilter
                        and new_node.g + self._wind_cost_lower_bound(new_node.current, node.current)
                        >= node.g
                    ):
                        continue
                    collision_free = edge_is_free.get(node.current)
                    if collision_free is None:
                        collision_free = not self._collision(
                            self.map_.point_float_to_int(node.current), new_point_int,
                        )
                        edge_is_free[node.current] = collision_free
                    if not collision_free:
                        continue
                    rewired_cost = new_node.g + self._wind_cost(new_node.current, node.current)
                    if rewired_cost < node.g:
                        if self.propagate_cost_to_children:
                            self._child.remove(node.parent, node.current)
                            self._child.add(new_node.current, node.current)
                        node.parent = new_node.current
                        node.g = rewired_cost
                        self._tree[node.current] = node
                        if self.detailed_timing:
                            self.successful_rewire_count += 1
                        if self.propagate_cost_to_children:
                            propagation_t0 = time.perf_counter() if self.detailed_timing else None
                            if self.detailed_timing:
                                self.cost_propagation_count += 1
                            self._propagate_energy_costs(node)
                            if propagation_t0 is not None:
                                self.cost_propagation_time += time.perf_counter() - propagation_t0
            if phase_t0 is not None:
                self.rewiring_time += time.perf_counter() - phase_t0

            phase_t0 = time.perf_counter() if self.detailed_timing else None
            if self._euclidean(new_node.current, self.goal) <= self.max_dist and not self._collision(
                self.map_.point_float_to_int(new_node.current),
                self.map_.point_float_to_int(self.goal),
            ):
                goal_cost = new_node.g + self._wind_cost(new_node.current, self.goal)
                if self.goal not in self._tree or goal_cost < self._tree[self.goal].g:
                    self._tree[self.goal] = (
                        new_node
                        if new_node.current == self.goal
                        else Node(self.goal, new_node.current, goal_cost, 0)
                    )
                    path, length, _ = self.extract_path(self._tree)
                    cost = float(self._tree[self.goal].g)
                    if first_success_step is None:
                        first_success_step = step
                        # Keep an immutable snapshot of the first feasible path;
                        # the live tree continues to improve until the budget.
                        first_solution_path = list(path)
                        first_solution_time = time.perf_counter() - plan_started_at
                        first_solution_expanded_nodes = len(self._tree)
                    self.best_results = path, {
                        "success": True,
                        "start": self.start,
                        "goal": self.goal,
                        "length": length,
                        "cost": cost,
                        "first_success_step": first_success_step,
                        "first_solution_path": first_solution_path,
                        "first_solution_time": first_solution_time,
                        "first_solution_expanded_nodes": first_solution_expanded_nodes,
                        "best_step": step,
                        "total_step": step,
                        "expand": self._tree,
                    }
            if phase_t0 is not None:
                self.goal_connection_time += time.perf_counter() - phase_t0

        self.best_results[1]["total_step"] = step
        self.best_results[1]["expand"] = self._tree
        self.best_results[1]["first_solution_path"] = first_solution_path
        self.best_results[1]["first_solution_time"] = first_solution_time
        self.best_results[1]["first_solution_expanded_nodes"] = first_solution_expanded_nodes
        return self.best_results


__all__ = ["CNNRRTStar3D"]

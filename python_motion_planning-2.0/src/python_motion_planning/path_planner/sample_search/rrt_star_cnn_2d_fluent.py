"""Energy-aware and CNN-guided RRT* planners for fixed-altitude 2D flight."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from python_motion_planning.common import Node
from python_motion_planning.common.utils.child_tree import ChildTree
from python_motion_planning.common.wind.uav_energy_2d import (
    DEFAULT_UAV_ENERGY_MODEL_2D,
    UAV2DEnergyModel,
)
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_2d import (
    PatchCNN2D,
    load_patch_cnn_checkpoint,
)
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def first_solution_stop(cur_step: int, first_success_step: int | None, max_steps: int) -> bool:
    return first_success_step is not None or cur_step >= max_steps


def fixed_budget_stop(cur_step: int, first_success_step: int | None, max_steps: int) -> bool:
    del first_success_step
    return cur_step >= max_steps


class EnergyRRTStar2D(RRTStar):
    """RRT* whose parent selection, rewiring and reporting share one energy model."""

    def __init__(self, *args, energy_model: UAV2DEnergyModel | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.map_.dim != 2:
            raise ValueError("EnergyRRTStar2D requires a 2D Grid.")
        self.energy_model = energy_model or DEFAULT_UAV_ENERGY_MODEL_2D

    def __str__(self) -> str:
        return "Energy RRT* 2D"

    def _edge_cost(self, p1, p2) -> float:
        return self.energy_model.edge_energy(p1, p2, self.map_)

    def _spatial_distance(self, p1, p2) -> float:
        return float(np.linalg.norm(np.asarray(p2, dtype=float) - np.asarray(p1, dtype=float)))

    def plan(self):
        path, info = super().plan()
        if info["success"]:
            info["length"] = float(info["length"] * self.map_.resolution)
        return path, info


class CNNRRTStar2DFluent(EnergyRRTStar2D):
    """CNN candidate ranking with queued, frontier and global 2D sampling."""

    def __init__(
        self,
        model_path: str | Path,
        n_candidates: int = 30,
        cnn_rate: float = 0.60,
        frontier_rate: float = 0.20,
        global_rate: float = 0.15,
        candidate_queue_size: int = 6,
        candidate_min_separation: float = 5.0,
        stagnation_steps: int = 100,
        stagnation_cnn_rate: float = 0.45,
        stagnation_global_rate: float = 0.30,
        longitudinal_sigma: float = 15.0,
        lateral_sigma: float = 6.0,
        ranking_mode: str = "cnn",
        seed: int = 0,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        rates = (self.goal_sample_rate, cnn_rate, frontier_rate, global_rate)
        stalled_rates = (
            self.goal_sample_rate,
            stagnation_cnn_rate,
            frontier_rate,
            stagnation_global_rate,
        )
        if min(*rates, *stalled_rates) < 0 or abs(sum(rates) - 1.0) > 1e-9:
            raise ValueError("Normal goal/CNN/frontier/global sampling rates must sum to 1.")
        if abs(sum(stalled_rates) - 1.0) > 1e-9:
            raise ValueError("Stagnation goal/CNN/frontier/global sampling rates must sum to 1.")
        if n_candidates < 1:
            raise ValueError("n_candidates must be positive.")
        if not 1 <= candidate_queue_size <= n_candidates:
            raise ValueError("candidate_queue_size must be between 1 and n_candidates.")
        if candidate_min_separation < 0 or stagnation_steps < 1:
            raise ValueError("Candidate separation and stagnation settings are invalid.")
        if ranking_mode not in {"cnn", "random"}:
            raise ValueError("ranking_mode must be 'cnn' or 'random'.")
        if torch is None or PatchCNN2D is None:
            raise ImportError("PyTorch is required for CNNRRTStar2DFluent.")

        self.model_path = str(model_path)
        self.n_candidates = int(n_candidates)
        self.cnn_rate = float(cnn_rate)
        self.frontier_rate = float(frontier_rate)
        self.global_rate = float(global_rate)
        self.candidate_queue_size = int(candidate_queue_size)
        self.candidate_min_separation = float(candidate_min_separation)
        self.stagnation_steps = int(stagnation_steps)
        self.stagnation_cnn_rate = float(stagnation_cnn_rate)
        self.stagnation_global_rate = float(stagnation_global_rate)
        self.longitudinal_sigma = float(longitudinal_sigma)
        self.lateral_sigma = float(lateral_sigma)
        self.ranking_mode = ranking_mode
        self.seed = int(seed)
        self.device = device
        self._model, self._extractor, self.model_config = load_patch_cnn_checkpoint(
            self.model_path, device
        )
        self._rng = np.random.default_rng(self.seed)
        self._candidate_queue: list[tuple[float, float]] = []
        self._feature_start = None
        self._feature_goal = None
        self._steps_since_goal_progress = 0
        self.cnn_inference_calls = 0
        self.cnn_inference_time = 0.0
        self.feature_extraction_time = 0.0
        self.stagnation_event_count = 0
        self.stagnation_active_steps = 0
        self._stagnation_was_active = False

    def __str__(self) -> str:
        return "CNN-guided Energy RRT* 2D (Fluent)"

    @staticmethod
    def _euclidean(p1, p2) -> float:
        return float(np.linalg.norm(np.asarray(p2, dtype=float) - np.asarray(p1, dtype=float)))

    def _ensure_features(self) -> None:
        if self._feature_start != self.start or self._feature_goal != self.goal:
            self._extractor.build_full_features(self.map_, self.start, self.goal)
            self._feature_start, self._feature_goal = self.start, self.goal

    def _clip_point(self, point: np.ndarray) -> tuple[float, float]:
        clipped = np.clip(point, np.zeros(2), np.asarray(self.map_.shape, dtype=float) - 0.01)
        return float(clipped[0]), float(clipped[1])

    def _frontier_points(self) -> list[tuple[float, float]]:
        if not self._tree:
            return [self.start]
        parents = {node.parent for node in self._tree.values() if node.parent is not None}
        leaves = [point for point in self._tree if point not in parents and point != self.goal]
        return leaves or list(self._tree)

    def _select_frontier(self) -> np.ndarray:
        frontiers = self._frontier_points()
        distances = np.asarray([self._euclidean(point, self.goal) for point in frontiers])
        weights = np.exp(-(distances - distances.min()) / max(self.max_dist * 4.0, 1.0)) + 0.05
        weights /= weights.sum()
        return np.asarray(frontiers[int(self._rng.choice(len(frontiers), p=weights))], dtype=float)

    def _ellipsoid_candidate(self, anchor: np.ndarray, scale: float) -> tuple[float, float]:
        direction = np.asarray(self.goal, dtype=float) - anchor
        norm = float(np.linalg.norm(direction))
        forward = direction / norm if norm > 1e-9 else np.asarray((1.0, 0.0))
        lateral = np.asarray((-forward[1], forward[0]))
        offset = scale * (
            self._rng.normal(self.longitudinal_sigma * 0.65, self.longitudinal_sigma * 0.45) * forward
            + self._rng.normal(0.0, self.lateral_sigma) * lateral
        )
        return self._clip_point(anchor + offset)

    def _uniform_candidate(self) -> tuple[float, float]:
        return tuple(float(self._rng.uniform(0.0, size)) for size in self.map_.shape)

    def _build_candidate_pool(self) -> list[tuple[float, float]]:
        proportions = np.asarray((14, 8, 4, 4), dtype=float)
        counts = np.floor(proportions / proportions.sum() * self.n_candidates).astype(int)
        for index in range(self.n_candidates - int(counts.sum())):
            counts[index % 4] += 1
        candidates: list[tuple[float, float]] = []
        for count, scale in zip(counts[:3], (0.75, 1.5, 3.0), strict=True):
            for _ in range(int(count)):
                candidates.append(self._ellipsoid_candidate(self._select_frontier(), scale))
        candidates.extend(self._uniform_candidate() for _ in range(int(counts[3])))
        return candidates

    def _refill_candidate_queue(self) -> None:
        self._ensure_features()
        candidates = self._build_candidate_pool()
        started = time.perf_counter()
        patches = np.stack([self._extractor.extract_patch(*candidate) for candidate in candidates])
        self.feature_extraction_time += time.perf_counter() - started
        batch = torch.from_numpy(patches).float().to(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            logits = self._model(batch).squeeze(-1).cpu().numpy()
        self.cnn_inference_time += time.perf_counter() - started
        self.cnn_inference_calls += 1
        order = np.argsort(logits)[::-1] if self.ranking_mode == "cnn" else self._rng.permutation(len(logits))
        selected: list[tuple[float, float]] = []
        for index in order:
            candidate = candidates[int(index)]
            if all(self._euclidean(candidate, other) >= self.candidate_min_separation for other in selected):
                selected.append(candidate)
            if len(selected) == self.candidate_queue_size:
                break
        if len(selected) < self.candidate_queue_size:
            selected.extend(
                candidate for candidate in (candidates[int(index)] for index in order)
                if candidate not in selected
            )
        self._candidate_queue = selected[:self.candidate_queue_size]

    def _generate_random_node(self) -> Node:
        draw = float(self._rng.random())
        if draw < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)
        stalled = self._steps_since_goal_progress >= self.stagnation_steps
        if stalled:
            self.stagnation_active_steps += 1
            if not self._stagnation_was_active:
                self.stagnation_event_count += 1
        self._stagnation_was_active = stalled
        cnn_rate = self.stagnation_cnn_rate if stalled else self.cnn_rate
        global_rate = self.stagnation_global_rate if stalled else self.global_rate
        if draw < self.goal_sample_rate + cnn_rate:
            if not self._candidate_queue:
                self._refill_candidate_queue()
            return Node(self._candidate_queue.pop(0), None, 0, 0)
        if draw < self.goal_sample_rate + cnn_rate + self.frontier_rate:
            return Node(self._ellipsoid_candidate(self._select_frontier(), 0.75), None, 0, 0)
        if global_rate <= 0:
            return Node(self.goal, None, 0, 0)
        return Node(self._uniform_candidate(), None, 0, 0)

    def plan(self):
        self._tree = {}
        self._child = ChildTree()
        start_node = Node(self.start, None, 0, 0)
        self._tree[self.start] = start_node
        self._rng = np.random.default_rng(self.seed)
        self._candidate_queue.clear()
        self._steps_since_goal_progress = 0
        self.cnn_inference_calls = 0
        self.cnn_inference_time = 0.0
        self.feature_extraction_time = 0.0
        self.stagnation_event_count = 0
        self.stagnation_active_steps = 0
        self._stagnation_was_active = False
        self.best_results = (self.failed_info[0], dict(self.failed_info[1]))
        best_goal_distance = self._euclidean(self.start, self.goal)

        faiss_index = faiss_nodes = None
        if self.use_faiss:
            import faiss
            faiss_index, faiss_nodes = faiss.IndexFlatL2(self.dim), []
            self._faiss_add_node(start_node, faiss_index, faiss_nodes)

        step = 0
        first_success_step = None
        while not self.stop_func(step, first_success_step, self.max_sample_step):
            step += 1
            self._steps_since_goal_progress += 1
            random_node = self._generate_random_node()
            if random_node.current in self._tree:
                continue
            nearest = self._get_nearest_node(self._tree, random_node, faiss_index, faiss_nodes)
            new_node = self._steer(nearest, random_node)
            if new_node is None or self.map_.in_collision(
                self.map_.point_float_to_int(nearest.current), self.map_.point_float_to_int(new_node.current)
            ):
                continue
            near_nodes = self._get_near_nodes(new_node, faiss_index, faiss_nodes)
            best_parent = nearest
            best_cost = nearest.g + self._edge_cost(nearest.current, new_node.current)
            for node in near_nodes:
                if self.map_.in_collision(
                    self.map_.point_float_to_int(node.current), self.map_.point_float_to_int(new_node.current)
                ):
                    continue
                candidate_cost = node.g + self._edge_cost(node.current, new_node.current)
                if candidate_cost < best_cost:
                    best_parent, best_cost = node, candidate_cost

            self._child.add(best_parent.current, new_node.current)
            new_node.parent, new_node.g = best_parent.current, best_cost
            self._tree[new_node.current] = new_node
            if self.use_faiss:
                self._faiss_add_node(new_node, faiss_index, faiss_nodes)
            goal_distance = self._euclidean(new_node.current, self.goal)
            if goal_distance < best_goal_distance - 0.5 * self.max_dist:
                best_goal_distance = goal_distance
                self._steps_since_goal_progress = 0

            for node in near_nodes:
                if node.current == best_parent.current or self.map_.in_collision(
                    self.map_.point_float_to_int(node.current), self.map_.point_float_to_int(new_node.current)
                ):
                    continue
                rewired_cost = new_node.g + self._edge_cost(new_node.current, node.current)
                if rewired_cost < node.g:
                    self._child.remove(node.parent, node.current)
                    self._child.add(new_node.current, node.current)
                    node.parent, node.g = new_node.current, rewired_cost
                    self._propagate_cost_to_children(node)

            if goal_distance <= self.max_dist and not self.map_.in_collision(
                self.map_.point_float_to_int(new_node.current), self.map_.point_float_to_int(self.goal)
            ):
                goal_cost = new_node.g + self._edge_cost(new_node.current, self.goal)
                if (
                    new_node.current == self.goal
                    or self.goal not in self._tree
                    or goal_cost < self._tree[self.goal].g
                ):
                    self._tree[self.goal] = (
                        new_node if new_node.current == self.goal
                        else Node(self.goal, new_node.current, goal_cost, 0)
                    )
                    path, length, cost = self.extract_path(self._tree)
                    length *= self.map_.resolution
                    if not np.isclose(cost, self.energy_model.path_energy(path, self.map_)):
                        raise RuntimeError("Planner and independent path energy disagree.")
                    first_success_step = first_success_step or step
                    self.best_results = path, {
                        "success": True,
                        "start": self.start,
                        "goal": self.goal,
                        "length": length,
                        "cost": cost,
                        "first_success_step": first_success_step,
                        "best_step": step,
                        "total_step": step,
                        "expand": self._tree,
                    }

        self.best_results[1]["total_step"] = step
        self.best_results[1]["expand"] = self._tree
        self.best_results[1]["cnn_inference_calls"] = self.cnn_inference_calls
        self.best_results[1]["cnn_inference_time"] = self.cnn_inference_time
        self.best_results[1]["feature_extraction_time"] = self.feature_extraction_time
        self.best_results[1]["stagnation_event_count"] = self.stagnation_event_count
        return self.best_results


class GlobalNeuralRRTStar2D(CNNRRTStar2DFluent):
    """PatchCNN-adapted global learned-sampling baseline.

    This controlled baseline follows Neural RRT*'s 50/50 learned/global
    sampling split, while using the project's patch classifier to rank a pool
    of global candidates.  It deliberately disables frontier proposals,
    candidate reuse, and stagnation adaptation.  It is an adaptation rather
    than an exact reproduction of Wang et al.'s dense segmentation network.
    """

    def __init__(self, *args, **kwargs):
        kwargs.update(
            goal_sample_rate=0.0,
            cnn_rate=0.5,
            frontier_rate=0.0,
            global_rate=0.5,
            stagnation_cnn_rate=0.5,
            stagnation_global_rate=0.5,
            candidate_queue_size=1,
            candidate_min_separation=0.0,
        )
        super().__init__(*args, **kwargs)

    def __str__(self) -> str:
        return "Global Neural Energy RRT* 2D (PatchCNN-adapted)"

    def _build_candidate_pool(self) -> list[tuple[float, float]]:
        return [self._uniform_candidate() for _ in range(self.n_candidates)]


__all__ = [
    "EnergyRRTStar2D",
    "CNNRRTStar2DFluent",
    "GlobalNeuralRRTStar2D",
    "first_solution_stop",
    "fixed_budget_stop",
]

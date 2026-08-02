"""CNN-guided, wind-aware RRT* for three-dimensional grids."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from python_motion_planning.common import Node
from python_motion_planning.common.wind.uav_energy_3d import (
    DEFAULT_UAV_ENERGY_MODEL_3D,
    UAV3DEnergyModel,
)
from python_motion_planning.common.utils.child_tree import ChildTree
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    PatchCNN3D,
    PatchFeatureExtractor3D,
)
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar

try:
    import torch
except ImportError:  # pragma: no cover - reported when the planner is constructed
    torch = None


# Keep these defaults aligned with the 3D A* teacher's energy model without
# importing an application-level script into the reusable planning library.
DEFAULT_DRAG_FACTOR = DEFAULT_UAV_ENERGY_MODEL_3D.drag_factor
DEFAULT_CRUISE_SPEED = DEFAULT_UAV_ENERGY_MODEL_3D.cruise_speed
DEFAULT_MIN_GROUND_SPEED = DEFAULT_UAV_ENERGY_MODEL_3D.min_ground_speed


class CNNRRTStar3D(RRTStar):
    """RRT* using CNN-biased sampling and the shared pure-energy edge cost.

    Parameters specific to this planner:
        model_path: PatchCNN3D checkpoint path.
        n_candidates: Candidate patches scored in each guided sampling step.
        cnn_rate: Probability of using queued CNN-ranked samples.
        frontier_rate: Probability of unscored goal-directed frontier sampling.
        global_rate: Normal probability of uniform global exploration.
        candidate_queue_size: Spatially separated candidates retained per inference.
        stagnation_steps: Steps without goal progress before increasing exploration.
        device: PyTorch inference device.
    """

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
        stagnation_global_rate: float = 0.30,
        longitudinal_sigma: float = 15.0,
        lateral_sigma: float = 6.0,
        vertical_sigma: float = 4.0,
        device: str = "cpu",
        wind_scale: float = 1.5,
        use_wind_gradient: bool = True,
        cruise_speed: float = DEFAULT_CRUISE_SPEED,
        min_ground_speed: float = DEFAULT_MIN_GROUND_SPEED,
        drag_factor: float = DEFAULT_DRAG_FACTOR,
        energy_model: UAV3DEnergyModel | None = None,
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
        if torch is None or PatchCNN3D is None:
            raise ImportError("PyTorch is required for CNNRRTStar3D.")

        self.model_path = str(model_path)
        self.n_candidates = int(n_candidates)
        self.cnn_rate = float(cnn_rate)
        self.frontier_rate = float(frontier_rate)
        self.global_rate = float(global_rate)
        self.candidate_queue_size = int(candidate_queue_size)
        self.candidate_min_separation = float(candidate_min_separation)
        self.stagnation_steps = int(stagnation_steps)
        self.stagnation_global_rate = float(stagnation_global_rate)
        self.longitudinal_sigma = float(longitudinal_sigma)
        self.lateral_sigma = float(lateral_sigma)
        self.vertical_sigma = float(vertical_sigma)
        self.device = device
        self.cruise_speed = float(cruise_speed)
        self.min_ground_speed = float(min_ground_speed)
        self.drag_factor = float(drag_factor)
        self.energy_model = energy_model or UAV3DEnergyModel(
            drag_factor=self.drag_factor,
            cruise_speed=self.cruise_speed,
            min_ground_speed=self.min_ground_speed,
        )

        checkpoint = torch.load(self.model_path, map_location=device, weights_only=False)
        state = checkpoint.get("state_dict", checkpoint)
        first_weight = state.get("features.0.weight")
        if first_weight is None:
            raise ValueError("Invalid PatchCNN3D checkpoint: missing features.0.weight.")

        self._model = PatchCNN3D(in_channels=int(first_weight.shape[1]))
        self._model.load_state_dict(state)
        self._model.to(device)
        self._model.eval()
        self._extractor = PatchFeatureExtractor3D(
            wind_scale=wind_scale,
            use_wind_gradient=use_wind_gradient,
        )
        self._feature_start = None
        self._feature_goal = None
        self._candidate_queue: list[tuple[float, ...]] = []
        self._steps_since_goal_progress = 0
        self.cnn_inference_calls = 0
        self.cnn_inference_time = 0.0
        self.feature_extraction_time = 0.0

    def __str__(self) -> str:
        return "CNN-guided RRT* 3D"

    def _ensure_features(self) -> None:
        if self._feature_start != self.start or self._feature_goal != self.goal:
            self._extractor.build_full_features(self.map_, self.start, self.goal)
            self._feature_start = self.start
            self._feature_goal = self.goal

    def _euclidean(self, p1, p2) -> float:
        return float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float)))

    def _wind_cost(self, p1, p2) -> float:
        return self.energy_model.edge_energy(p1, p2, self.map_)

    def _energy_cost(self, p1, p2) -> float:
        return self._wind_cost(p1, p2)

    def _edge_cost(self, p1, p2) -> float:
        """Keep inherited child-cost propagation on the same energy objective."""
        return self._wind_cost(p1, p2)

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

    def _select_frontier(self) -> np.ndarray:
        frontiers = self._frontier_points()
        distances = np.asarray([self._euclidean(point, self.goal) for point in frontiers])
        # Prefer goal-progressing leaves while retaining a non-zero chance for every frontier.
        scale = max(self.max_dist * 4.0, 1.0)
        weights = np.exp(-(distances - distances.min()) / scale) + 0.05
        weights /= weights.sum()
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
        # Recommended 30-point split: 14 local, 8 medium, 4 long-range, 4 global.
        proportions = np.asarray([14, 8, 4, 4], dtype=float)
        counts = np.floor(proportions / proportions.sum() * self.n_candidates).astype(int)
        for index in range(self.n_candidates - int(counts.sum())):
            counts[index % len(counts)] += 1

        candidates: list[tuple[float, ...]] = []
        for count, scale in zip(counts[:3], (0.75, 1.5, 3.0), strict=True):
            for _ in range(int(count)):
                candidates.append(self._ellipsoid_candidate(self._select_frontier(), scale))
        candidates.extend(self._uniform_candidate() for _ in range(int(counts[3])))
        return candidates

    def _refill_candidate_queue(self) -> None:
        self._ensure_features()
        candidates = self._build_candidate_pool()
        feature_t0 = time.perf_counter()
        patches = [self._extractor.extract_patch(*candidate) for candidate in candidates]
        self.feature_extraction_time += time.perf_counter() - feature_t0
        batch = torch.from_numpy(np.stack(patches, axis=0)).float().to(self.device)
        inference_t0 = time.perf_counter()
        with torch.inference_mode():
            logits = self._model(batch).squeeze(-1).cpu().numpy()
        self.cnn_inference_time += time.perf_counter() - inference_t0
        self.cnn_inference_calls += 1

        selected: list[tuple[float, ...]] = []
        for index in np.argsort(logits)[::-1]:
            candidate = candidates[int(index)]
            if all(self._euclidean(candidate, other) >= self.candidate_min_separation for other in selected):
                selected.append(candidate)
            if len(selected) == self.candidate_queue_size:
                break
        if len(selected) < self.candidate_queue_size:
            for index in np.argsort(logits)[::-1]:
                candidate = candidates[int(index)]
                if candidate not in selected:
                    selected.append(candidate)
                if len(selected) == self.candidate_queue_size:
                    break
        self._candidate_queue = selected

    def _generate_random_node(self) -> Node:
        draw = float(np.random.random())
        if draw < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)

        stalled = self._steps_since_goal_progress >= self.stagnation_steps
        effective_global_rate = self.stagnation_global_rate if stalled else self.global_rate
        effective_cnn_rate = max(0.0, self.cnn_rate - (effective_global_rate - self.global_rate))

        if draw < self.goal_sample_rate + effective_cnn_rate:
            if not self._candidate_queue:
                self._refill_candidate_queue()
            return Node(self._candidate_queue.pop(0), None, 0, 0)

        if draw < self.goal_sample_rate + effective_cnn_rate + self.frontier_rate:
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
        best_goal_distance = self._euclidean(self.start, self.goal)

        faiss_index = None
        faiss_nodes = None
        if self.use_faiss:
            import faiss

            faiss_index = faiss.IndexFlatL2(self.dim)
            faiss_nodes = []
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
                self.map_.point_float_to_int(nearest.current),
                self.map_.point_float_to_int(new_node.current),
            ):
                continue

            near_nodes = self._get_near_nodes(new_node, faiss_index, faiss_nodes)
            best_parent = nearest
            best_cost = nearest.g + self._energy_cost(nearest.current, new_node.current)
            for node in near_nodes:
                if self.map_.in_collision(
                    self.map_.point_float_to_int(node.current),
                    self.map_.point_float_to_int(new_node.current),
                ):
                    continue
                candidate_cost = node.g + self._energy_cost(node.current, new_node.current)
                if candidate_cost < best_cost:
                    best_parent, best_cost = node, candidate_cost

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

            for node in near_nodes:
                if node.current == best_parent.current or self.map_.in_collision(
                    self.map_.point_float_to_int(node.current),
                    self.map_.point_float_to_int(new_node.current),
                ):
                    continue
                rewired_cost = new_node.g + self._energy_cost(new_node.current, node.current)
                if rewired_cost < node.g:
                    if self.propagate_cost_to_children:
                        self._child.remove(node.parent, node.current)
                        self._child.add(new_node.current, node.current)
                    node.parent = new_node.current
                    node.g = rewired_cost
                    self._tree[node.current] = node
                    if self.propagate_cost_to_children:
                        self._propagate_cost_to_children(node)

            if self._euclidean(new_node.current, self.goal) <= self.max_dist and not self.map_.in_collision(
                self.map_.point_float_to_int(new_node.current),
                self.map_.point_float_to_int(self.goal),
            ):
                goal_cost = new_node.g + self._energy_cost(new_node.current, self.goal)
                if self.goal not in self._tree or goal_cost < self._tree[self.goal].g:
                    self._tree[self.goal] = (
                        new_node
                        if new_node.current == self.goal
                        else Node(self.goal, new_node.current, goal_cost, 0)
                    )
                    path, length, cost = self.extract_path(self._tree)
                    if first_success_step is None:
                        first_success_step = step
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
        return self.best_results


__all__ = ["CNNRRTStar3D"]

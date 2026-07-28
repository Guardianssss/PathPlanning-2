"""CNN-guided, wind-aware RRT* for three-dimensional grids."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from python_motion_planning.common import Node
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
DEFAULT_DRAG_FACTOR = 0.5 * 1.225 * 0.3 * 0.04 / 0.6
DEFAULT_CRUISE_SPEED = 10.0
DEFAULT_MIN_GROUND_SPEED = 2.5
DEFAULT_CLIMB_FACTOR = 0.35
DEFAULT_DESCENT_FACTOR = 0.10


class CNNRRTStar3D(RRTStar):
    """RRT* using CNN-biased sampling and a wind-aware hybrid edge cost.

    Parameters specific to this planner:
        model_path: PatchCNN3D checkpoint path.
        n_candidates: Candidate patches scored in each guided sampling step.
        wind_weight: Weight of wind energy in ``distance + weight * energy``.
        cnn_rate: Probability of using CNN-guided rather than base sampling.
        device: PyTorch inference device.
    """

    def __init__(
        self,
        model_path: str | Path,
        n_candidates: int = 50,
        wind_weight: float = 0.3,
        cnn_rate: float = 0.8,
        device: str = "cpu",
        wind_scale: float = 1.5,
        use_wind_gradient: bool = True,
        cruise_speed: float = DEFAULT_CRUISE_SPEED,
        min_ground_speed: float = DEFAULT_MIN_GROUND_SPEED,
        drag_factor: float = DEFAULT_DRAG_FACTOR,
        climb_factor: float = DEFAULT_CLIMB_FACTOR,
        descent_factor: float = DEFAULT_DESCENT_FACTOR,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self.map_.dim != 3:
            raise ValueError("CNNRRTStar3D requires a 3D Grid map.")
        if n_candidates < 1:
            raise ValueError("n_candidates must be at least 1.")
        if wind_weight < 0:
            raise ValueError("wind_weight must be non-negative.")
        if not 0.0 <= cnn_rate <= 1.0:
            raise ValueError("cnn_rate must be between 0 and 1.")
        if torch is None or PatchCNN3D is None:
            raise ImportError("PyTorch is required for CNNRRTStar3D.")

        self.model_path = str(model_path)
        self.n_candidates = int(n_candidates)
        self.wind_weight = float(wind_weight)
        self.cnn_rate = float(cnn_rate)
        self.device = device
        self.cruise_speed = float(cruise_speed)
        self.min_ground_speed = float(min_ground_speed)
        self.drag_factor = float(drag_factor)
        self.climb_factor = float(climb_factor)
        self.descent_factor = float(descent_factor)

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
        start = np.asarray(p1, dtype=float)
        end = np.asarray(p2, dtype=float)
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length < 1e-9:
            return 0.0

        unit_direction = direction / length
        dz = float(end[2] - start[2])
        midpoint = tuple(((start + end) / 2.0).tolist())
        wind = np.asarray(self.map_.wind_at_point(midpoint), dtype=float)
        along = float(np.dot(wind, unit_direction))
        cross = float(np.linalg.norm(wind - along * unit_direction))
        ground_speed = max(self.min_ground_speed, self.cruise_speed + along)
        air_speed = math.sqrt(self.cruise_speed**2 + cross**2)
        energy = self.drag_factor * air_speed**3 * length / ground_speed
        vertical = self.climb_factor * dz if dz > 0 else self.descent_factor * abs(dz)
        return float(energy + vertical)

    def _hybrid_cost(self, p1, p2) -> float:
        return self._euclidean(p1, p2) + self.wind_weight * self._wind_cost(p1, p2)

    def _generate_random_node(self) -> Node:
        if np.random.random() > self.cnn_rate:
            return super()._generate_random_node()

        self._ensure_features()
        width, height, depth = self.map_.shape
        tree_points = list(self._tree.keys()) if self._tree else []
        candidates = []

        if len(tree_points) > 5:
            indices = np.random.choice(len(tree_points), min(5, len(tree_points)), replace=False)
            centers = [np.asarray(tree_points[index], dtype=float) for index in indices]
            for _ in range(self.n_candidates):
                point = centers[np.random.randint(len(centers))] + np.random.randn(3) * 15.0
                point = np.clip(point, [0, 0, 0], [width - 0.01, height - 0.01, depth - 0.01])
                candidates.append(tuple(float(value) for value in point))
        else:
            for _ in range(self.n_candidates):
                candidates.append((
                    float(np.random.uniform(0, width)),
                    float(np.random.uniform(0, height)),
                    float(np.random.uniform(0, depth)),
                ))

        patches = [self._extractor.extract_patch(*candidate) for candidate in candidates]
        batch = torch.from_numpy(np.stack(patches, axis=0)).to(self.device)
        with torch.inference_mode():
            logits = self._model(batch).squeeze(-1).cpu().numpy()
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -15, 15)))
        probabilities /= probabilities.sum() + 1e-12
        selected = int(np.random.choice(len(candidates), p=probabilities))
        return Node(candidates[selected], None, 0, 0)

    def plan(self):
        """Plan using wind-aware costs while retaining Euclidean goal reachability."""
        self._tree = {}
        self._child = ChildTree()
        start_node = Node(self.start, None, 0, 0)
        self._tree[self.start] = start_node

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
            best_cost = nearest.g + self._hybrid_cost(nearest.current, new_node.current)
            for node in near_nodes:
                if self.map_.in_collision(
                    self.map_.point_float_to_int(node.current),
                    self.map_.point_float_to_int(new_node.current),
                ):
                    continue
                candidate_cost = node.g + self._hybrid_cost(node.current, new_node.current)
                if candidate_cost < best_cost:
                    best_parent, best_cost = node, candidate_cost

            if self.propagate_cost_to_children:
                self._child.remove(new_node.parent, new_node.current)
                self._child.add(best_parent.current, new_node.current)
            new_node.parent = best_parent.current
            new_node.g = best_cost
            self._tree[new_node.current] = new_node
            if self.use_faiss:
                self._faiss_add_node(new_node, faiss_index, faiss_nodes)

            for node in near_nodes:
                if node.current == best_parent.current or self.map_.in_collision(
                    self.map_.point_float_to_int(node.current),
                    self.map_.point_float_to_int(new_node.current),
                ):
                    continue
                rewired_cost = new_node.g + self._hybrid_cost(new_node.current, node.current)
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
                goal_cost = new_node.g + self._hybrid_cost(new_node.current, self.goal)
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

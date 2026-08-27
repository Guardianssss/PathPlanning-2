"""Stage-P0 sampling-planner baselines adapted to the project's 3D Grid API.

The classes share the repository's collision checker, Euclidean objective,
maximum extension length and stop policy.  This keeps the comparison controlled
while exposing each published algorithm's distinguishing mechanism.  ``BITStar3D``
uses BIT*-style ordered batches with the repository's incremental RRT* steering;
its label therefore deliberately says "BIT*-ordered" rather than claiming a
drop-in reproduction of OMPL's implicit random-geometric-graph implementation.
"""

from __future__ import annotations

import heapq
import math
import random
from typing import Any

import numpy as np

from python_motion_planning.common import Node
from python_motion_planning.common.utils.child_tree import ChildTree
from python_motion_planning.path_planner.sample_search.rrt import TreeType
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.rrt_star_guided_3d import (
    InformedRRTStar3D,
)


def _point_tuple(values: np.ndarray) -> tuple[float, ...]:
    return tuple(float(value) for value in values)


class BidirectionalRRTStar3D(RRTStar):
    """Alternating two-tree RRT* with best bridge retention.

    Each tree performs RRT* best-parent selection and local rewiring.  A
    collision-free edge between the two trees supplies a complete path; under
    a fixed budget, later lower-cost bridges replace the incumbent.
    """

    def __str__(self) -> str:
        return "Bidirectional RRT* 3D"

    def _nearest(self, tree: TreeType, point: tuple[float, ...]) -> Node:
        return min(tree.values(), key=lambda node: self._spatial_distance(node.current, point))

    def _radius(self, total_nodes: int) -> float:
        if self.rewire_radius is not None:
            return float(self.rewire_radius)
        n = max(2, total_nodes)
        return float(self.gamma * ((math.log(n) / n) ** (1.0 / self.dim)))

    def _near(self, tree: TreeType, point: tuple[float, ...], total_nodes: int) -> list[Node]:
        radius = self._radius(total_nodes)
        return [
            node for node in tree.values()
            if self._spatial_distance(node.current, point) <= radius
        ]

    def _sample_bidirectional(self, active_root: tuple, opposite_root: tuple) -> Node:
        if random.random() < self.goal_sample_rate:
            return Node(opposite_root, None, 0, 0)
        return self._generate_uniform_node()

    def _extend_star(self, tree: TreeType, children: ChildTree, target: Node,
                     total_nodes: int) -> Node | None:
        nearest = self._nearest(tree, target.current)
        node_new = self._steer(nearest, target)
        if node_new is None or node_new.current in tree:
            return None
        if self.map_.in_collision(
            self.map_.point_float_to_int(nearest.current),
            self.map_.point_float_to_int(node_new.current),
        ):
            return None
        near_nodes = self._near(tree, node_new.current, total_nodes)
        parent = nearest
        best = nearest.g + self._edge_cost(nearest.current, node_new.current)
        for candidate in near_nodes:
            cost = candidate.g + self._edge_cost(candidate.current, node_new.current)
            if cost >= best:
                continue
            if not self.map_.in_collision(
                self.map_.point_float_to_int(candidate.current),
                self.map_.point_float_to_int(node_new.current),
            ):
                parent, best = candidate, cost
        node_new.parent = parent.current
        node_new.g = best
        tree[node_new.current] = node_new
        children.add(parent.current, node_new.current)
        root = next(iter(tree))
        for candidate in near_nodes:
            if candidate.current in {parent.current, root}:
                continue
            new_cost = node_new.g + self._edge_cost(node_new.current, candidate.current)
            if new_cost + 1e-12 >= candidate.g:
                continue
            if self.map_.in_collision(
                self.map_.point_float_to_int(node_new.current),
                self.map_.point_float_to_int(candidate.current),
            ):
                continue
            children.remove(candidate.parent, candidate.current)
            children.add(node_new.current, candidate.current)
            candidate.parent = node_new.current
            candidate.g = new_cost
            self._propagate_in_tree(tree, children, candidate)
        return node_new

    def _propagate_in_tree(self, tree: TreeType, children: ChildTree, node: Node) -> None:
        for child_point in children[node.current] or ():
            child = tree.get(child_point)
            if child is None:
                continue
            child.g = node.g + self._edge_cost(node.current, child.current)
            self._propagate_in_tree(tree, children, child)

    @staticmethod
    def _root_path(tree: TreeType, point: tuple) -> list[tuple]:
        path = []
        node = tree[point]
        while node is not None:
            path.append(node.current)
            node = tree.get(node.parent)
        return path[::-1]

    def _combined_path(self, start_tree: TreeType, goal_tree: TreeType,
                       start_meet: tuple, goal_meet: tuple) -> list[tuple]:
        left = self._root_path(start_tree, start_meet)
        right = self._root_path(goal_tree, goal_meet)[::-1]
        return left + (right[1:] if start_meet == goal_meet else right)

    def _path_stats(self, path: list[tuple]) -> tuple[float, float]:
        length = sum(self.map_.get_distance(a, b) for a, b in zip(path, path[1:]))
        cost = sum(self._path_edge_cost(a, b) for a, b in zip(path, path[1:]))
        return float(length), float(cost)

    def plan(self):
        start_tree: TreeType = {self.start: Node(self.start, None, 0, 0)}
        goal_tree: TreeType = {self.goal: Node(self.goal, None, 0, 0)}
        start_children, goal_children = ChildTree(), ChildTree()
        best_path: list[tuple] = []
        best_cost = math.inf
        first_success = None
        best_step = None
        step = 0
        while not self.stop_func(step, first_success, self.max_sample_step):
            step += 1
            grow_start = step % 2 == 1
            active = start_tree if grow_start else goal_tree
            other = goal_tree if grow_start else start_tree
            children = start_children if grow_start else goal_children
            active_root = self.start if grow_start else self.goal
            other_root = self.goal if grow_start else self.start
            target = self._sample_bidirectional(active_root, other_root)
            node_new = self._extend_star(
                active, children, target, len(start_tree) + len(goal_tree)
            )
            if node_new is None:
                continue
            opposite = self._nearest(other, node_new.current)
            if self._spatial_distance(node_new.current, opposite.current) > self.max_dist:
                continue
            if self.map_.in_collision(
                self.map_.point_float_to_int(node_new.current),
                self.map_.point_float_to_int(opposite.current),
            ):
                continue
            start_meet = node_new.current if grow_start else opposite.current
            goal_meet = opposite.current if grow_start else node_new.current
            path = self._combined_path(start_tree, goal_tree, start_meet, goal_meet)
            _length, cost = self._path_stats(path)
            if first_success is None:
                first_success = step
            if cost < best_cost:
                best_path, best_cost, best_step = path, cost, step

        if not best_path:
            info = dict(self.failed_info[1])
            info.update(expand=[start_tree, goal_tree], first_success_step=None,
                        best_step=None, total_step=step)
            return [], info
        length, cost = self._path_stats(best_path)
        return best_path, {
            "success": True, "start": self.start, "goal": self.goal,
            "length": length, "cost": cost, "first_success_step": first_success,
            "best_step": best_step, "total_step": step,
            "expand": [start_tree, goal_tree],
        }


class HeuristicBidirectionalRRTStar3D(BidirectionalRRTStar3D):
    """Bidirectional RRT* with a start-goal prolate-corridor sample branch."""

    def __init__(self, *args: Any, heuristic_rate: float = 0.70,
                 heuristic_stretch: float = 1.5, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not 0.0 <= heuristic_rate <= 1.0:
            raise ValueError("heuristic_rate must be in [0, 1]")
        if heuristic_stretch < 1.0:
            raise ValueError("heuristic_stretch must be at least 1")
        self.heuristic_rate = float(heuristic_rate)
        self.heuristic_stretch = float(heuristic_stretch)
        self._helper = InformedRRTStar3D(
            map_=self.map_, start=self.start, goal=self.goal,
            goal_sample_rate=0.0, use_faiss=False,
        )

    def __str__(self) -> str:
        return "Heuristic Bidirectional RRT* 3D"

    def _sample_bidirectional(self, active_root: tuple, opposite_root: tuple) -> Node:
        draw = random.random()
        if draw < self.goal_sample_rate:
            return Node(opposite_root, None, 0, 0)
        if draw < self.goal_sample_rate + self.heuristic_rate:
            point = self._helper._informed_candidate(
                max(self._helper._c_min * self.heuristic_stretch,
                    self._helper._c_min + 1e-6)
            )
            if point is not None:
                return Node(point, None, 0, 0)
        return self._generate_uniform_node()


class RRTStarSmart3D(RRTStar):
    """RRT*-Smart intelligent sampling around incumbent-path beacons."""

    def __init__(self, *args: Any, beacon_rate: float = 0.60,
                 beacon_radius: float | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.beacon_rate = float(beacon_rate)
        self.beacon_radius = float(beacon_radius or self.max_dist)

    def __str__(self) -> str:
        return "RRT*-Smart 3D"

    def _beacons(self) -> list[tuple]:
        if self._tree is None or self.goal not in self._tree:
            return []
        path = []
        node = self._tree[self.goal]
        while node is not None:
            path.append(node.current)
            node = self._tree.get(node.parent)
        return path[1:-1]

    def _generate_random_node(self) -> Node:
        draw = random.random()
        if draw < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)
        beacons = self._beacons()
        if beacons and draw < self.goal_sample_rate + self.beacon_rate:
            centre = np.asarray(random.choice(beacons), dtype=float)
            point = centre + np.random.normal(size=3) * (self.beacon_radius / 3.0)
            point = np.clip(point, -0.49, np.asarray(self.map_.shape) - 0.51)
            return Node(_point_tuple(point), None, 0, 0)
        return self._generate_uniform_node()


class RRTSharp3D(RRTStar):
    """RRT#-style one-step lookahead and priority-queue consistency repair."""

    def __init__(self, *args: Any, repair_limit: int = 64, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.repair_limit = int(repair_limit)
        self.lmc: dict[tuple, float] = {}

    def __str__(self) -> str:
        return "RRT# 3D"

    def _would_cycle(self, point: tuple, parent: tuple) -> bool:
        if self._tree is None:
            return False
        cursor = self._tree.get(parent)
        while cursor is not None:
            if cursor.current == point:
                return True
            cursor = self._tree.get(cursor.parent)
        return False

    def _after_node_added(self, node_new: Node, near_nodes: list[Node]) -> None:
        if self._tree is None or self._child is None:
            return
        queue: list[tuple[float, int, tuple, tuple]] = []
        serial = 0
        for node in near_nodes:
            if node.current == self.start:
                continue
            candidates = self._get_near_nodes(node, None, None) if not self.use_faiss else near_nodes
            best_parent = self._tree.get(node.parent)
            best = node.g
            for parent in candidates:
                if parent.current == node.current or self._would_cycle(node.current, parent.current):
                    continue
                tentative = parent.g + self._edge_cost(parent.current, node.current)
                if tentative + 1e-12 >= best:
                    continue
                if self.map_.in_collision(
                    self.map_.point_float_to_int(parent.current),
                    self.map_.point_float_to_int(node.current),
                ):
                    continue
                best, best_parent = tentative, parent
            self.lmc[node.current] = best
            if best_parent is not None and best + 1e-12 < node.g:
                heapq.heappush(queue, (best + self.get_heuristic(node.current), serial,
                                       node.current, best_parent.current))
                serial += 1
        repairs = 0
        while queue and repairs < self.repair_limit:
            _, _, point, parent_point = heapq.heappop(queue)
            node, parent = self._tree.get(point), self._tree.get(parent_point)
            if node is None or parent is None or self._would_cycle(point, parent_point):
                continue
            new_cost = parent.g + self._edge_cost(parent.current, node.current)
            if new_cost + 1e-12 >= node.g:
                continue
            self._child.remove(node.parent, node.current)
            self._child.add(parent.current, node.current)
            node.parent, node.g = parent.current, new_cost
            self._propagate_cost_to_children(node)
            repairs += 1


class SORRTStar3D(InformedRRTStar3D):
    """Sample-ordering RRT*: expand a heuristic-sorted candidate batch."""

    def __init__(self, *args: Any, sample_batch_size: int = 16, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.sample_batch_size = max(1, int(sample_batch_size))
        self._ordered_samples: list[tuple[float, ...]] = []

    def __str__(self) -> str:
        return "SORRT* 3D"

    def _generate_random_node(self) -> Node:
        if random.random() < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)
        if not self._ordered_samples:
            candidates = []
            for _ in range(self.sample_batch_size):
                if self._tree is not None and self.goal in self._tree:
                    point = self._informed_candidate(float(self._tree[self.goal].g))
                else:
                    point = self._generate_uniform_node().current
                if point is not None:
                    score = self.get_cost(self.start, point) + self.get_cost(point, self.goal)
                    candidates.append((score, point))
            candidates.sort(reverse=True)
            self._ordered_samples = [point for _, point in candidates]
        return Node(self._ordered_samples.pop(), None, 0, 0)


class BITStar3D(InformedRRTStar3D):
    """BIT*-ordered batch expansion with bounded incremental steering.

    Candidate samples are pruned by the incumbent bound and sorted by the
    admissible key ``g(nearest)+c(nearest,x)+h(x)``.  RRT* then performs the
    repository-standard bounded extension, collision checking and rewiring.
    """

    def __init__(self, *args: Any, batch_size: int = 32, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.batch_size = max(2, int(batch_size))
        self._queue: list[tuple[float, ...]] = []

    def __str__(self) -> str:
        return "BIT*-ordered RRT* 3D"

    def _generate_random_node(self) -> Node:
        if random.random() < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)
        if not self._queue:
            keyed = []
            incumbent = (
                float(self._tree[self.goal].g)
                if self._tree is not None and self.goal in self._tree else math.inf
            )
            for _ in range(self.batch_size):
                point = (
                    self._informed_candidate(incumbent)
                    if math.isfinite(incumbent) else self._generate_uniform_node().current
                )
                if point is None or self._tree is None:
                    continue
                nearest = min(self._tree.values(), key=lambda node: self.get_cost(node.current, point))
                key = nearest.g + self._edge_cost(nearest.current, point) + self.get_cost(point, self.goal)
                if key < incumbent:
                    keyed.append((key, point))
            keyed.sort(reverse=True)
            self._queue = [point for _, point in keyed]
            if not self._queue:
                return self._generate_uniform_node()
        return Node(self._queue.pop(), None, 0, 0)


class LegacyVFRRT3D(RRTStar):
    """Original wind-only VFRRT retained for reproducible comparison."""

    def __init__(self, *args: Any, vector_field_weight: float = 0.50, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not 0.0 <= vector_field_weight <= 1.0:
            raise ValueError("vector_field_weight must be in [0, 1]")
        self.vector_field_weight = float(vector_field_weight)

    def __str__(self) -> str:
        return "VFRRT Legacy 3D"

    def _generate_random_node(self) -> Node:
        if random.random() < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)
        raw = self._generate_uniform_node()
        if self._tree is None or not self._tree:
            return raw
        nearest = min(self._tree.values(), key=lambda node: self.get_cost(node.current, raw.current))
        random_direction = np.asarray(raw.current) - np.asarray(nearest.current)
        random_norm = float(np.linalg.norm(random_direction))
        wind = np.asarray(self.map_.wind_at_point(nearest.current), dtype=float)
        wind_norm = float(np.linalg.norm(wind))
        if random_norm <= 1e-12 or wind_norm <= 1e-12:
            return raw
        direction = ((1.0 - self.vector_field_weight) * random_direction / random_norm
                     + self.vector_field_weight * wind / wind_norm)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            return raw
        point = np.asarray(nearest.current) + self.max_dist * direction / norm
        point = np.clip(point, -0.49, np.asarray(self.map_.shape) - 0.51)
        return Node(_point_tuple(point), None, 0, 0)


class VFRRT3D(RRTStar):
    """Goal-progress-constrained wind/clearance vector-field RRT*.

    The old implementation treated the wind vector itself as the navigation
    target, so crosswind or tailwind pointing away from the goal could dominate
    exploration.  The redesigned field uses goal progress as its principal
    component; local wind and the ESDF clearance gradient are bounded
    corrections.  A map-wide branch preserves exploration completeness.
    """

    def __init__(
        self,
        *args: Any,
        vector_field_weight: float = 0.75,
        global_sample_rate: float = 0.20,
        goal_weight: float = 1.0,
        wind_weight: float = 0.35,
        clearance_weight: float = 0.25,
        clearance_radius: float = 8.0,
        wind_reference_speed: float = 5.0,
        min_progress_cos: float = 0.25,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not 0.0 <= vector_field_weight <= 1.0:
            raise ValueError("vector_field_weight must be in [0, 1]")
        if not 0.0 <= global_sample_rate <= 1.0 - self.goal_sample_rate:
            raise ValueError("global_sample_rate plus goal bias must not exceed 1")
        if min(goal_weight, wind_weight, clearance_weight) < 0:
            raise ValueError("vector-field component weights must be non-negative")
        if clearance_radius <= 0 or wind_reference_speed <= 0:
            raise ValueError("clearance radius and wind reference speed must be positive")
        if not 0.0 <= min_progress_cos < 1.0:
            raise ValueError("min_progress_cos must be in [0, 1)")
        self.vector_field_weight = float(vector_field_weight)
        self.global_sample_rate = float(global_sample_rate)
        self.goal_weight = float(goal_weight)
        self.wind_weight = float(wind_weight)
        self.clearance_weight = float(clearance_weight)
        self.clearance_radius = float(clearance_radius)
        self.wind_reference_speed = float(wind_reference_speed)
        self.min_progress_cos = float(min_progress_cos)

    def __str__(self) -> str:
        return "Energy-Goal VFRRT 3D"

    @staticmethod
    def _unit(vector: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-12 else np.zeros_like(vector)

    def _clearance_direction(self, point: tuple) -> np.ndarray:
        index = np.asarray(self.map_.point_float_to_int(point), dtype=int)
        index = np.clip(index, 0, np.asarray(self.map_.shape) - 1)
        clearance = float(self.map_.esdf[tuple(index)])
        if clearance >= self.clearance_radius:
            return np.zeros(3, dtype=float)
        gradient = np.zeros(3, dtype=float)
        for axis in range(3):
            lower, upper = index.copy(), index.copy()
            lower[axis] = max(0, lower[axis] - 1)
            upper[axis] = min(self.map_.shape[axis] - 1, upper[axis] + 1)
            span = int(upper[axis] - lower[axis])
            if span:
                gradient[axis] = (
                    float(self.map_.esdf[tuple(upper)])
                    - float(self.map_.esdf[tuple(lower)])
                ) / span
        proximity = max(0.0, 1.0 - clearance / self.clearance_radius)
        return self._unit(gradient) * proximity

    def _enforce_goal_progress(
        self, direction: np.ndarray, goal_direction: np.ndarray
    ) -> np.ndarray:
        goal_unit = self._unit(goal_direction)
        unit = self._unit(direction)
        if not np.any(goal_unit):
            return unit
        cosine = float(np.dot(unit, goal_unit))
        if cosine >= self.min_progress_cos:
            return unit
        lateral = unit - cosine * goal_unit
        lateral_norm = float(np.linalg.norm(lateral))
        if lateral_norm <= 1e-12:
            return goal_unit
        return (
            self.min_progress_cos * goal_unit
            + math.sqrt(1.0 - self.min_progress_cos**2) * lateral / lateral_norm
        )

    def _navigation_field(self, point: tuple) -> np.ndarray:
        goal_direction = np.asarray(self.goal, dtype=float) - np.asarray(point, dtype=float)
        goal_unit = self._unit(goal_direction)
        wind = np.asarray(self.map_.wind_at_point(point), dtype=float)
        wind_scale = min(float(np.linalg.norm(wind)) / self.wind_reference_speed, 1.5)
        field = (
            self.goal_weight * goal_unit
            + self.wind_weight * wind_scale * self._unit(wind)
            + self.clearance_weight * self._clearance_direction(point)
        )
        return self._enforce_goal_progress(field, goal_direction)

    def _generate_random_node(self) -> Node:
        draw = random.random()
        if draw < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)
        raw = self._generate_uniform_node()
        if draw < self.goal_sample_rate + self.global_sample_rate:
            return raw
        if self._tree is None or not self._tree:
            return raw
        nearest = min(
            self._tree.values(),
            key=lambda node: self.get_cost(node.current, raw.current),
        )
        random_direction = self._unit(
            np.asarray(raw.current, dtype=float) - np.asarray(nearest.current, dtype=float)
        )
        goal_direction = np.asarray(self.goal, dtype=float) - np.asarray(nearest.current, dtype=float)
        direction = self._enforce_goal_progress(
            (1.0 - self.vector_field_weight) * random_direction
            + self.vector_field_weight * self._navigation_field(nearest.current),
            goal_direction,
        )
        if not np.any(direction):
            return raw
        point = np.asarray(nearest.current, dtype=float) + self.max_dist * direction
        point = np.clip(point, -0.49, np.asarray(self.map_.shape) - 0.51)
        return Node(_point_tuple(point), None, 0, 0)


class TRRT3D(RRTStar):
    """Transition-based RRT with Metropolis acceptance and RRT* rewiring."""

    def __init__(self, *args: Any, initial_temperature: float = 0.10,
                 temperature_factor: float = 2.0, max_failures: int = 10,
                 clearance_weight: float = 1.0, headwind_weight: float = 0.25,
                 **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.temperature = max(float(initial_temperature), 1e-9)
        self.temperature_factor = max(float(temperature_factor), 1.000001)
        self.max_failures = max(1, int(max_failures))
        self.clearance_weight = float(clearance_weight)
        self.headwind_weight = float(headwind_weight)
        self._transition_failures = 0

    def __str__(self) -> str:
        return "TRRT 3D"

    def _state_cost(self, point: tuple) -> float:
        index = self.map_.point_float_to_int(point)
        clearance = max(float(self.map_.esdf[index]), 1e-6)
        goal_direction = np.asarray(self.goal) - np.asarray(point)
        norm = float(np.linalg.norm(goal_direction))
        headwind = 0.0
        if norm > 1e-12:
            wind = np.asarray(self.map_.wind_at_point(point), dtype=float)
            headwind = max(0.0, -float(np.dot(wind, goal_direction / norm)))
        return self.clearance_weight / clearance + self.headwind_weight * headwind

    def _accept_new_node(self, node_nearest: Node, node_new: Node) -> bool:
        delta = self._state_cost(node_new.current) - self._state_cost(node_nearest.current)
        if delta <= 0.0 or random.random() < math.exp(-delta / self.temperature):
            self._transition_failures = 0
            self.temperature /= self.temperature_factor
            return True
        self._transition_failures += 1
        if self._transition_failures >= self.max_failures:
            self.temperature *= self.temperature_factor
            self._transition_failures = 0
        return False


__all__ = [
    "BidirectionalRRTStar3D", "HeuristicBidirectionalRRTStar3D",
    "RRTStarSmart3D", "RRTSharp3D", "SORRTStar3D", "BITStar3D",
    "LegacyVFRRT3D", "VFRRT3D", "TRRT3D",
]

"""
@file: rrt_star_uav3d.py
@author: OpenAI Codex
@update: 2026.5.17
"""
import math
import random
from typing import Dict, List, Optional, Tuple, cast

import faiss
import numpy as np

from python_motion_planning.common import Grid, Node
from python_motion_planning.path_planner.base_path_planner import PlanResult
from python_motion_planning.path_planner.sample_search.rrt import TreeType
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar, RRTStarPathInfoType


class UAVRRTStar3DPathInfoType(RRTStarPathInfoType, total=False):
    raw_path: List[Tuple[float, ...]]
    optimized_path: List[Tuple[float, ...]]
    z_profile_raw: List[float]
    z_profile_final: List[float]
    total_climb: float
    raw_total_climb: float
    max_altitude: float              
    raw_max_altitude: float
    climb_cost: float
    altitude_cost: float
    variation_cost: float
    post_optimized: bool



class UAVRRTStar3D(RRTStar):
    """
    A 3D RRT* variant biased toward low-climb UAV routes.

    It differs from the baseline RRT* in three ways:
    1. Continue optimizing after the first feasible path is found.
    2. Use a UAV-aware edge cost that penalizes climb, altitude, and height ripple.
    3. Post-process the raw path with low-altitude shortcutting.
    """

    def __init__(
        self,
        *args,
        climb_weight: float = 1.25,
        altitude_weight: float = 0.35,
        z_variation_weight: float = 0.85,
        reference_altitude: Optional[float] = None,
        altitude_band: float = 8.0,
        post_optimize: bool = True,
        low_altitude_sample_rate: float = 0.45,
        corridor_sample_rate: float = 0.25,
        optimize_after_first_success_factor: float = 3.0,
        min_optimize_steps: int = 1000,
        **kwargs,
    ) -> None:
        default_stop = kwargs.pop("stop_func", None)
        super().__init__(*args, stop_func=(default_stop or self._continue_after_first_success), **kwargs)
        self.climb_weight = climb_weight
        self.altitude_weight = altitude_weight
        self.z_variation_weight = z_variation_weight
        self.reference_altitude = reference_altitude
        self.altitude_band = altitude_band
        self.post_optimize = post_optimize
        self.low_altitude_sample_rate = low_altitude_sample_rate
        self.corridor_sample_rate = corridor_sample_rate
        self.optimize_after_first_success_factor = optimize_after_first_success_factor
        self.min_optimize_steps = min_optimize_steps
        self._segment_visibility_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], bool] = {}

    def __str__(self) -> str:
        return "UAV RRT* 3D"

    def plan(self) -> PlanResult:
        if not isinstance(self.map_, Grid) or self.map_.dim != 3:
            raise ValueError("UAVRRTStar3D requires a 3D Grid map.")

        self._segment_visibility_cache = {}
        self.best_results = (
            self.failed_info[0],
            cast(UAVRRTStar3DPathInfoType, dict(self.failed_info[1])),
        )

        self._tree = {}
        self._child = self._child.__class__() if self._child is not None else None
        if self._child is None:
            from python_motion_planning.common.utils.child_tree import ChildTree

            self._child = ChildTree()

        start_node = Node(self.start, None, 0, 0)
        self._tree[self.start] = start_node

        if self.use_faiss:
            faiss_index = faiss.IndexFlatL2(self.dim)
            faiss_nodes: List[Node] = []
            self._faiss_add_node(start_node, faiss_index, faiss_nodes)
        else:
            faiss_index = None
            faiss_nodes = None

        i = 0
        first_success_i: Optional[int] = None

        while True:
            if self.stop_func(i, first_success_i, self.max_sample_step):
                break
            i += 1

            node_rand = self._generate_random_node()
            if node_rand.current in self._tree:
                continue

            node_nearest = self._get_nearest_node(self._tree, node_rand, faiss_index, faiss_nodes)
            node_new = self._steer(node_nearest, node_rand)
            if node_new is None:
                continue

            if self.map_.in_collision(
                self.map_.point_float_to_int(node_nearest.current),
                self.map_.point_float_to_int(node_new.current),
            ):
                continue

            near_nodes = self._get_near_nodes(node_new, faiss_index, faiss_nodes)
            min_parent = node_nearest
            min_cost = self._node_path_cost(node_nearest, node_new.current)

            for node in near_nodes:
                if self.map_.in_collision(
                    self.map_.point_float_to_int(node.current),
                    self.map_.point_float_to_int(node_new.current),
                ):
                    continue
                cost = self._node_path_cost(node, node_new.current)
                if cost < min_cost:
                    min_parent = node
                    min_cost = cost

            if self.propagate_cost_to_children:
                self._child.remove(node_new.parent, node_new.current)
                self._child.add(min_parent.current, node_new.current)

            node_new.parent = min_parent.current
            node_new.g = min_cost
            self._tree[node_new.current] = node_new
            if self.use_faiss:
                self._faiss_add_node(node_new, faiss_index, faiss_nodes)

            for node in near_nodes:
                if node.current == min_parent.current:
                    continue
                if self.map_.in_collision(
                    self.map_.point_float_to_int(node.current),
                    self.map_.point_float_to_int(node_new.current),
                ):
                    continue

                new_cost = self._node_path_cost(node_new, node.current)
                if new_cost < node.g:
                    if self.propagate_cost_to_children:
                        self._child.remove(node.parent, node.current)
                        self._child.add(node_new.current, node.current)

                    node.parent = node_new.current
                    node.g = new_cost
                    self._tree[node.current] = node

                    if self.propagate_cost_to_children:
                        self._propagate_uav_costs(node)

            dist_to_goal = self.get_cost(node_new.current, self.goal)
            if dist_to_goal <= self.max_dist:
                if not self.map_.in_collision(
                    self.map_.point_float_to_int(node_new.current),
                    self.map_.point_float_to_int(self.goal),
                ):
                    goal_cost = self._node_path_cost(node_new, self.goal)
                    if self.goal not in self._tree or goal_cost < self._tree[self.goal].g:
                        if node_new.current == self.goal:
                            self._tree[self.goal] = node_new
                        else:
                            self._tree[self.goal] = Node(self.goal, node_new.current, goal_cost, 0)

                        raw_path, raw_info = self._extract_uav_path_info(self._tree)
                        if first_success_i is None:
                            first_success_i = i

                        final_path, final_info = self._finalize_path(raw_path, raw_info)
                        final_info["success"] = True
                        final_info["start"] = self.start
                        final_info["goal"] = self.goal
                        final_info["first_success_step"] = first_success_i
                        final_info["best_step"] = i
                        final_info["total_step"] = i
                        final_info["expand"] = self._tree
                        self.best_results = final_path, final_info

        best_info = cast(UAVRRTStar3DPathInfoType, dict(self.best_results[1]))
        best_info["total_step"] = i
        best_info["expand"] = self._tree
        return self.best_results[0], best_info

    def _continue_after_first_success(self, cur_step: int, first_success_step: Optional[int], max_sample_step: int) -> bool:
        if first_success_step is None:
            return cur_step >= max_sample_step
        budget = max(
            int(first_success_step * self.optimize_after_first_success_factor),
            first_success_step + self.min_optimize_steps,
        )
        return cur_step >= min(max_sample_step, budget)

    def _generate_random_node(self) -> Node:
        if random.random() < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)

        selector = random.random()
        if selector < self.low_altitude_sample_rate:
            point = self._sample_low_altitude_point()
        elif selector < self.low_altitude_sample_rate + self.corridor_sample_rate:
            point = self._sample_corridor_point()
        else:
            point = self._sample_uniform_point()

        if self.discrete:
            point = self.map_.point_float_to_int(point)
        return Node(point, None, 0, 0)

    def _sample_uniform_point(self) -> Tuple[float, ...]:
        point = []
        for d in range(self.dim):
            d_min, d_max = -0.5, self.map_.shape[d] - 0.5
            point.append(random.uniform(d_min, d_max))
        return tuple(point)

    def _sample_low_altitude_point(self) -> Tuple[float, ...]:
        z_ref = self._reference_altitude()
        x = random.uniform(-0.5, self.map_.shape[0] - 0.5)
        y = random.uniform(-0.5, self.map_.shape[1] - 0.5)
        z_min = max(-0.5, z_ref - self.altitude_band)
        z_max = min(self.map_.shape[2] - 0.5, z_ref + self.altitude_band)
        z = random.uniform(z_min, z_max)
        return (x, y, z)

    def _sample_corridor_point(self) -> Tuple[float, ...]:
        start = np.asarray(self.start, dtype=float)
        goal = np.asarray(self.goal, dtype=float)
        t = random.random()
        center = start + t * (goal - start)
        radius_xy = max(6.0, self.max_dist * 3.0)
        band_z = max(3.0, self.altitude_band * 0.6)
        x = center[0] + random.uniform(-radius_xy, radius_xy)
        y = center[1] + random.uniform(-radius_xy, radius_xy)
        z_center = min(center[2], self._reference_altitude() + self.altitude_band * 0.5)
        z = z_center + random.uniform(-band_z, band_z)
        return (x, y, z)

    def _reference_altitude(self) -> float:
        if self.reference_altitude is not None:
            return float(self.reference_altitude)
        return float(max(self.start[2], self.goal[2]))

    def _node_path_cost(self, parent: Node, child_point: Tuple[float, ...]) -> float:
        grandparent_point = None
        if parent.parent is not None:
            grandparent_point = parent.parent
        return parent.g + self._edge_cost(parent.current, child_point, grandparent_point)

    def _edge_cost(
        self,
        from_point: Tuple[float, ...],
        to_point: Tuple[float, ...],
        prev_point: Optional[Tuple[float, ...]] = None,
    ) -> float:
        start = np.asarray(from_point, dtype=float)
        end = np.asarray(to_point, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        dz = float(end[2] - start[2])
        mean_altitude_excess = max(0.0, ((start[2] + end[2]) * 0.5) - self._reference_altitude())
        variation = 0.0
        if prev_point is not None:
            prev = np.asarray(prev_point, dtype=float)
            variation = abs(float(end[2] - 2.0 * start[2] + prev[2]))
        return (
            length
            + self.climb_weight * abs(dz)
            + self.altitude_weight * mean_altitude_excess
            + self.z_variation_weight * variation
        )

    def _propagate_uav_costs(self, node: Node) -> None:
        child_set = self._child[node.current]
        if child_set is None:
            return
        for child in child_set:
            node_child = self._tree.get(child)
            if node_child is None:
                continue
            old_g = node_child.g
            node_child.g = self._node_path_cost(node, node_child.current)
            if not math.isclose(node_child.g, old_g):
                self._propagate_uav_costs(node_child)

    def _extract_uav_path_info(self, closed_list: TreeType) -> Tuple[List[Tuple[float, ...]], UAVRRTStar3DPathInfoType]:
        node = closed_list.get(self.goal)
        if node is None:
            return [], cast(UAVRRTStar3DPathInfoType, dict(self.failed_info[1]))

        path = [node.current]
        total_length = 0.0
        total_cost = 0.0
        total_climb = 0.0
        climb_cost = 0.0
        altitude_cost = 0.0
        variation_cost = 0.0
        prev_prev = None

        while node.current != self.start:
            parent = closed_list.get(node.parent)
            if parent is None:
                break
            total_length += self.get_cost(node.current, parent.current)
            total_cost += self._edge_cost(parent.current, node.current, parent.parent)
            dz = abs(float(node.current[2] - parent.current[2]))
            total_climb += dz
            climb_cost += self.climb_weight * dz
            altitude_cost += self.altitude_weight * max(
                0.0, ((node.current[2] + parent.current[2]) * 0.5) - self._reference_altitude()
            )
            if prev_prev is not None:
                variation_cost += self.z_variation_weight * abs(float(prev_prev[2] - 2.0 * node.current[2] + parent.current[2]))
            prev_prev = parent.current
            node = parent
            path.append(node.current)

        path.reverse()
        z_profile = [float(point[2]) for point in path]
        info: UAVRRTStar3DPathInfoType = {
            "success": True,
            "start": self.start,
            "goal": self.goal,
            "length": total_length,
            "cost": total_cost,
            "raw_path": path,
            "optimized_path": path,
            "z_profile_raw": z_profile,
            "z_profile_final": z_profile,
            "total_climb": total_climb,
            "raw_total_climb": total_climb,
            "max_altitude": max(z_profile) if z_profile else 0.0,
            "raw_max_altitude": max(z_profile) if z_profile else 0.0,
            "climb_cost": climb_cost,
            "altitude_cost": altitude_cost,
            "variation_cost": variation_cost,
            "post_optimized": False,
        }
        return path, info

    def _finalize_path(
        self, raw_path: List[Tuple[float, ...]], raw_info: UAVRRTStar3DPathInfoType
    ) -> Tuple[List[Tuple[float, ...]], UAVRRTStar3DPathInfoType]:
        path = list(raw_path)
        if self.post_optimize:
            path = self._optimize_low_altitude_path(path)
        info = self._recompute_metrics(path, raw_path, raw_info)
        return path, info

    def _optimize_low_altitude_path(self, path: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
        if len(path) <= 2:
            return path
        path = self._deduplicate_path(path)
        path = self._shortcut_path(path)
        path = self._flatten_path(path)
        path = self._shortcut_path(path)
        return self._deduplicate_path(path)

    def _shortcut_path(self, path: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
        if len(path) <= 2:
            return path
        simplified = [path[0]]
        anchor_idx = 0
        while anchor_idx < len(path) - 1:
            next_idx = anchor_idx + 1
            for probe_idx in range(len(path) - 1, anchor_idx + 1, -1):
                if self._segment_is_free(path[anchor_idx], path[probe_idx]):
                    candidate = simplified + [path[probe_idx]]
                    if self._path_cost(candidate) <= self._path_cost(simplified + path[anchor_idx + 1 : probe_idx + 1]) + 1e-6:
                        next_idx = probe_idx
                        break
            simplified.append(path[next_idx])
            anchor_idx = next_idx
        return simplified

    def _flatten_path(self, path: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
        if len(path) <= 2:
            return path

        flattened = [path[0]]
        for idx in range(1, len(path) - 1):
            prev_point = flattened[-1]
            current = path[idx]
            next_point = path[idx + 1]
            best_point = current
            best_cost = self._path_cost([prev_point, current, next_point])

            x = int(round(current[0]))
            y = int(round(current[1]))
            z_floor = int(math.floor(min(prev_point[2], current[2], next_point[2], self._reference_altitude())))
            z_candidates = list(range(max(0, z_floor - int(max(2, self.altitude_band))), int(round(current[2])) + 1))

            for z in z_candidates:
                candidate = (x, y, z) if self.discrete else (float(x), float(y), float(z))
                if not self.map_.within_bounds(self.map_.point_float_to_int(candidate)):
                    continue
                if not self.map_.is_expandable(self.map_.point_float_to_int(candidate)):
                    continue
                if not self._segment_is_free(prev_point, candidate):
                    continue
                if not self._segment_is_free(candidate, next_point):
                    continue
                candidate_cost = self._path_cost([prev_point, candidate, next_point])
                if candidate_cost + 1e-6 < best_cost:
                    best_cost = candidate_cost
                    best_point = candidate

            flattened.append(best_point)
        flattened.append(path[-1])
        return flattened

    def _recompute_metrics(
        self,
        final_path: List[Tuple[float, ...]],
        raw_path: List[Tuple[float, ...]],
        raw_info: UAVRRTStar3DPathInfoType,
    ) -> UAVRRTStar3DPathInfoType:
        z_profile_final = [float(point[2]) for point in final_path]
        total_climb = self._total_climb(final_path)
        info = cast(UAVRRTStar3DPathInfoType, dict(raw_info))
        info["raw_path"] = raw_path
        info["optimized_path"] = final_path
        info["length"] = self._path_length(final_path)
        info["cost"] = self._path_cost(final_path)
        info["z_profile_final"] = z_profile_final
        info["total_climb"] = total_climb
        info["max_altitude"] = max(z_profile_final) if z_profile_final else 0.0
        info["post_optimized"] = final_path != raw_path
        return info

    def _total_climb(self, path: List[Tuple[float, ...]]) -> float:
        if len(path) <= 1:
            return 0.0
        return float(sum(abs(path[i + 1][2] - path[i][2]) for i in range(len(path) - 1)))

    def _path_length(self, path: List[Tuple[float, ...]]) -> float:
        if len(path) <= 1:
            return 0.0
        return float(sum(self.get_cost(path[i], path[i + 1]) for i in range(len(path) - 1)))

    def _path_cost(self, path: List[Tuple[float, ...]]) -> float:
        if len(path) <= 1:
            return 0.0
        total = 0.0
        for i in range(len(path) - 1):
            prev_point = path[i - 1] if i > 0 else None
            total += self._edge_cost(path[i], path[i + 1], prev_point)
        return total

    def _deduplicate_path(self, path: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
        if len(path) <= 1:
            return path
        simplified = [path[0]]
        for point in path[1:]:
            if point != simplified[-1]:
                simplified.append(point)
        return simplified

    def _segment_is_free(self, p1: Tuple[float, ...], p2: Tuple[float, ...]) -> bool:
        p1_int = self.map_.point_float_to_int(p1)
        p2_int = self.map_.point_float_to_int(p2)
        key = tuple(sorted((p1_int, p2_int)))
        cached = self._segment_visibility_cache.get(key)
        if cached is not None:
            return cached
        visible = not self.map_.in_collision(p1_int, p2_int)
        self._segment_visibility_cache[key] = visible
        return visible

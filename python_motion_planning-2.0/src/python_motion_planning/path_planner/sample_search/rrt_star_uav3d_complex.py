"""
@file: rrt_star_uav3d_complex.py
@author: OpenAI Codex
@update: 2026.5.17
"""
import math
import random
from typing import Any, Dict, List, Optional, Tuple, cast

import faiss
import numpy as np

from python_motion_planning.common import Grid, Node
from python_motion_planning.path_planner.base_path_planner import PlanResult
from python_motion_planning.path_planner.sample_search.rrt import TreeType
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar, RRTStarPathInfoType


class ComplexUAVRRTStar3DPathInfoType(RRTStarPathInfoType, total=False):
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
    flight_time: float
    raw_flight_time: float
    energy: float
    raw_energy: float
    risk: float
    raw_risk: float
    headwind_cost: float
    crosswind_cost: float
    vertical_wind_cost: float
    turn_cost: float
    safety_cost: float
    post_optimized: bool


class ComplexUAVRRTStar3D(RRTStar):
    """
    Experimental 3D UAV RRT* for complex city logistics scenarios.

    Main additions over the baseline UAV planner:
    1. Wind-aware energy / risk cost.
    2. Soft-risk and hard no-fly volumes from map metadata.
    3. Corridor / low-altitude / safe-region biased sampling.
    4. Continued optimization after the first success.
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
        low_altitude_sample_rate: float = 0.30,
        corridor_sample_rate: float = 0.25,
        safe_region_sample_rate: float = 0.20,
        optimize_after_first_success_factor: float = 3.0,
        min_optimize_steps: int = 1000,
        descent_weight: float = 0.35,
        headwind_weight: float = 1.40,
        crosswind_weight: float = 0.75,
        vertical_wind_weight: float = 0.95,
        tailwind_reward_weight: float = 0.30,
        turn_weight: float = 0.30,
        safety_weight: float = 1.10,
        risk_weight: float = 2.20,
        cruise_speed: float = 10.0,
        min_ground_speed: float = 2.5,
        preferred_clearance: float = 4.0,
        max_soft_risk: Optional[float] = None,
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
        self.safe_region_sample_rate = safe_region_sample_rate
        self.optimize_after_first_success_factor = optimize_after_first_success_factor
        self.min_optimize_steps = min_optimize_steps
        self.descent_weight = descent_weight
        self.headwind_weight = headwind_weight
        self.crosswind_weight = crosswind_weight
        self.vertical_wind_weight = vertical_wind_weight
        self.tailwind_reward_weight = tailwind_reward_weight
        self.turn_weight = turn_weight
        self.safety_weight = safety_weight
        self.risk_weight = risk_weight
        self.cruise_speed = cruise_speed
        self.min_ground_speed = min_ground_speed
        self.preferred_clearance = preferred_clearance
        self.max_soft_risk = max_soft_risk
        self._segment_visibility_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], bool] = {}

    def __str__(self) -> str:
        return "Complex UAV RRT* 3D"

    def plan(self) -> PlanResult:
        if not isinstance(self.map_, Grid) or self.map_.dim != 3:
            raise ValueError("ComplexUAVRRTStar3D requires a 3D Grid map.")

        self._segment_visibility_cache = {}
        self.best_results = (
            self.failed_info[0],
            cast(ComplexUAVRRTStar3DPathInfoType, dict(self.failed_info[1])),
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

            if not self._edge_is_traversable(node_nearest.current, node_new.current, node_nearest.parent):
                continue

            near_nodes = self._get_near_nodes(node_new, faiss_index, faiss_nodes)
            min_parent = node_nearest
            min_cost = self._node_path_cost(node_nearest, node_new.current)

            for node in near_nodes:
                if not self._edge_is_traversable(node.current, node_new.current, node.parent):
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
                if not self._edge_is_traversable(node_new.current, node.current, node_new.parent):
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
                        self._propagate_complex_costs(node)

            dist_to_goal = self.get_cost(node_new.current, self.goal)
            if dist_to_goal <= self.max_dist and self._edge_is_traversable(node_new.current, self.goal, node_new.parent):
                goal_cost = self._node_path_cost(node_new, self.goal)
                if self.goal not in self._tree or goal_cost < self._tree[self.goal].g:
                    if node_new.current == self.goal:
                        self._tree[self.goal] = node_new
                    else:
                        self._tree[self.goal] = Node(self.goal, node_new.current, goal_cost, 0)

                    raw_path, raw_info = self._extract_path_info(self._tree)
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

        best_info = cast(ComplexUAVRRTStar3DPathInfoType, dict(self.best_results[1]))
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
        elif selector < self.low_altitude_sample_rate + self.corridor_sample_rate + self.safe_region_sample_rate:
            point = self._sample_safe_region_point()
        else:
            point = self._sample_uniform_point()

        if self.discrete:
            point = self.map_.point_float_to_int(point)
        return Node(point, None, 0, 0)

    def _sample_uniform_point(self) -> Tuple[float, ...]:
        return tuple(random.uniform(-0.5, self.map_.shape[d] - 0.5) for d in range(self.dim))

    def _sample_low_altitude_point(self) -> Tuple[float, ...]:
        z_ref = self._reference_altitude()
        x = random.uniform(-0.5, self.map_.shape[0] - 0.5)
        y = random.uniform(-0.5, self.map_.shape[1] - 0.5)
        z = random.uniform(max(-0.5, z_ref - self.altitude_band), min(self.map_.shape[2] - 0.5, z_ref + self.altitude_band))
        return (x, y, z)

    def _sample_corridor_point(self) -> Tuple[float, ...]:
        corridors = self._map_context().get("preferred_corridors", [])
        if corridors:
            return self._sample_box_point(random.choice(corridors)["bounds"])
        return self._sample_uniform_point()

    def _sample_safe_region_point(self) -> Tuple[float, ...]:
        safe_regions = self._map_context().get("safe_regions", [])
        if safe_regions:
            return self._sample_box_point(random.choice(safe_regions)["bounds"])
        return self._sample_low_altitude_point()

    def _sample_box_point(self, bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]) -> Tuple[float, ...]:
        return tuple(random.uniform(low, high) for low, high in bounds)

    def _reference_altitude(self) -> float:
        if self.reference_altitude is not None:
            return float(self.reference_altitude)
        if getattr(self.map_, "reference_altitude", None) is not None:
            return float(self.map_.reference_altitude)
        return float(max(self.start[2], self.goal[2]))

    def _node_path_cost(self, parent: Node, child_point: Tuple[float, ...]) -> float:
        grandparent_point = parent.parent if parent.parent is not None else None
        return parent.g + self._edge_cost(parent.current, child_point, grandparent_point)

    def _edge_cost(
        self,
        from_point: Tuple[float, ...],
        to_point: Tuple[float, ...],
        prev_point: Optional[Tuple[float, ...]] = None,
    ) -> float:
        return self._edge_metrics(from_point, to_point, prev_point)["cost"]

    def _edge_metrics(
        self,
        from_point: Tuple[float, ...],
        to_point: Tuple[float, ...],
        prev_point: Optional[Tuple[float, ...]] = None,
    ) -> Dict[str, float]:
        start = np.asarray(from_point, dtype=float)
        end = np.asarray(to_point, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length <= 1e-9:
            return {key: 0.0 for key in self._empty_totals().keys()}

        unit_dir = delta / length
        dz = float(end[2] - start[2])
        mean_altitude_excess = max(0.0, ((start[2] + end[2]) * 0.5) - self._reference_altitude())

        variation = 0.0
        turn_cost = 0.0
        if prev_point is not None:
            prev = np.asarray(prev_point, dtype=float)
            variation = abs(float(end[2] - 2.0 * start[2] + prev[2]))
            prev_dir = start - prev
            prev_norm = float(np.linalg.norm(prev_dir))
            if prev_norm > 1e-9:
                cos_angle = float(np.clip(np.dot(prev_dir / prev_norm, unit_dir), -1.0, 1.0))
                turn_cost = self.turn_weight * math.acos(cos_angle)

        env_metrics = self._segment_environment(from_point, to_point)
        avg_wind = env_metrics["avg_wind"]
        soft_risk = env_metrics["soft_risk"]
        safety_cost = env_metrics["safety_cost"]

        along_wind = float(np.dot(avg_wind, unit_dir))
        headwind = max(0.0, -along_wind)
        tailwind = max(0.0, along_wind)
        crosswind = float(np.linalg.norm(avg_wind - along_wind * unit_dir))
        vertical_wind = abs(float(avg_wind[2]))

        ground_speed = max(self.min_ground_speed, self.cruise_speed + tailwind - 0.7 * headwind)
        flight_time = length / ground_speed

        climb_cost = self.climb_weight * max(0.0, dz)
        descent_cost = self.descent_weight * max(0.0, -dz)
        altitude_cost = self.altitude_weight * mean_altitude_excess
        variation_cost = self.z_variation_weight * variation
        headwind_cost = self.headwind_weight * headwind * flight_time
        crosswind_cost = self.crosswind_weight * crosswind * flight_time
        vertical_wind_cost = self.vertical_wind_weight * vertical_wind * flight_time
        tailwind_reward = self.tailwind_reward_weight * tailwind * flight_time

        energy = length + climb_cost + descent_cost + altitude_cost + headwind_cost + 0.35 * crosswind_cost + turn_cost
        risk = soft_risk + crosswind_cost + vertical_wind_cost + safety_cost
        total_cost = energy + variation_cost + self.risk_weight * risk - tailwind_reward

        return {
            "length": length,
            "cost": float(total_cost),
            "total_climb": abs(dz),
            "flight_time": float(flight_time),
            "energy": float(energy),
            "risk": float(risk),
            "climb_cost": float(climb_cost),
            "altitude_cost": float(altitude_cost),
            "variation_cost": float(variation_cost),
            "headwind_cost": float(headwind_cost),
            "crosswind_cost": float(crosswind_cost),
            "vertical_wind_cost": float(vertical_wind_cost),
            "turn_cost": float(turn_cost),
            "safety_cost": float(safety_cost),
        }

    def _segment_environment(self, p1: Tuple[float, ...], p2: Tuple[float, ...]) -> Dict[str, Any]:
        samples = self._segment_sample_points(p1, p2)
        soft_risk = 0.0
        safety_cost = 0.0
        for point in samples:
            soft_risk += self._soft_risk_at_point(point)
            safety_cost += self._safety_penalty(point)
        denom = max(1, len(samples))
        return {
            "avg_wind": self.map_.average_wind_along_segment(p1, p2, sample_step=1.0, map_frame=True),
            "soft_risk": float(soft_risk / denom),
            "safety_cost": float(safety_cost / denom),
        }

    def _soft_risk_at_point(self, point: Tuple[float, ...]) -> float:
        total = 0.0
        for box in self._map_context().get("risk_boxes", []):
            if box.get("kind", "soft") == "hard":
                continue
            if self._point_in_bounds(point, box["bounds"]):
                total += float(box.get("risk", 0.0))
        return total

    def _safety_penalty(self, point: Tuple[float, ...]) -> float:
        point_map = self.map_.point_float_to_int(point)
        clearance = float(self.map_.esdf[point_map])
        if clearance >= self.preferred_clearance:
            return 0.0
        return self.safety_weight * (self.preferred_clearance - max(0.0, clearance))

    def _edge_is_traversable(
        self,
        from_point: Tuple[float, ...],
        to_point: Tuple[float, ...],
        prev_point: Optional[Tuple[float, ...]] = None,
    ) -> bool:
        if not self._segment_is_free(from_point, to_point):
            return False
        if self._segment_hits_hard_risk(from_point, to_point):
            return False
        if self.max_soft_risk is None:
            return True
        return self._edge_metrics(from_point, to_point, prev_point)["risk"] <= self.max_soft_risk

    def _segment_hits_hard_risk(self, p1: Tuple[float, ...], p2: Tuple[float, ...]) -> bool:
        for point in self._segment_sample_points(p1, p2):
            for box in self._map_context().get("risk_boxes", []):
                if box.get("kind", "soft") != "hard":
                    continue
                if self._point_in_bounds(point, box["bounds"]):
                    return True
        return False

    def _propagate_complex_costs(self, node: Node) -> None:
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
                self._propagate_complex_costs(node_child)

    def _extract_path_info(self, closed_list: TreeType) -> Tuple[List[Tuple[float, ...]], ComplexUAVRRTStar3DPathInfoType]:
        node = closed_list.get(self.goal)
        if node is None:
            return [], cast(ComplexUAVRRTStar3DPathInfoType, dict(self.failed_info[1]))

        path = [node.current]
        totals = self._empty_totals()

        while node.current != self.start:
            parent = closed_list.get(node.parent)
            if parent is None:
                break
            metrics = self._edge_metrics(parent.current, node.current, parent.parent)
            self._accumulate_totals(totals, metrics)
            node = parent
            path.append(node.current)

        path.reverse()
        z_profile = [float(point[2]) for point in path]
        info: ComplexUAVRRTStar3DPathInfoType = {
            "success": True,
            "start": self.start,
            "goal": self.goal,
            "length": totals["length"],
            "cost": totals["cost"],
            "raw_path": path,
            "optimized_path": path,
            "z_profile_raw": z_profile,
            "z_profile_final": z_profile,
            "total_climb": totals["total_climb"],
            "raw_total_climb": totals["total_climb"],
            "max_altitude": max(z_profile) if z_profile else 0.0,
            "raw_max_altitude": max(z_profile) if z_profile else 0.0,
            "climb_cost": totals["climb_cost"],
            "altitude_cost": totals["altitude_cost"],
            "variation_cost": totals["variation_cost"],
            "flight_time": totals["flight_time"],
            "raw_flight_time": totals["flight_time"],
            "energy": totals["energy"],
            "raw_energy": totals["energy"],
            "risk": totals["risk"],
            "raw_risk": totals["risk"],
            "headwind_cost": totals["headwind_cost"],
            "crosswind_cost": totals["crosswind_cost"],
            "vertical_wind_cost": totals["vertical_wind_cost"],
            "turn_cost": totals["turn_cost"],
            "safety_cost": totals["safety_cost"],
            "post_optimized": False,
        }
        return path, info

    def _finalize_path(
        self,
        raw_path: List[Tuple[float, ...]],
        raw_info: ComplexUAVRRTStar3DPathInfoType,
    ) -> Tuple[List[Tuple[float, ...]], ComplexUAVRRTStar3DPathInfoType]:
        path = list(raw_path)
        if self.post_optimize:
            path = self._optimize_path(path)
        info = self._recompute_metrics(path, raw_path, raw_info)
        return path, info

    def _optimize_path(self, path: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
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
                prev_point = simplified[-2] if len(simplified) >= 2 else None
                if not self._edge_is_traversable(path[anchor_idx], path[probe_idx], prev_point):
                    continue
                candidate = simplified + [path[probe_idx]]
                baseline = simplified + path[anchor_idx + 1 : probe_idx + 1]
                if self._path_cost(candidate) <= self._path_cost(baseline) + 1e-6:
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
                candidate_map = self.map_.point_float_to_int(candidate)
                if not self.map_.within_bounds(candidate_map):
                    continue
                if not self.map_.is_expandable(candidate_map):
                    continue
                prev_prev = flattened[-2] if len(flattened) >= 2 else None
                if not self._edge_is_traversable(prev_point, candidate, prev_prev):
                    continue
                if not self._edge_is_traversable(candidate, next_point, prev_point):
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
        raw_info: ComplexUAVRRTStar3DPathInfoType,
    ) -> ComplexUAVRRTStar3DPathInfoType:
        totals = self._path_totals(final_path)
        z_profile_final = [float(point[2]) for point in final_path]
        info = cast(ComplexUAVRRTStar3DPathInfoType, dict(raw_info))
        info["raw_path"] = raw_path
        info["optimized_path"] = final_path
        info["length"] = totals["length"]
        info["cost"] = totals["cost"]
        info["z_profile_final"] = z_profile_final
        info["total_climb"] = totals["total_climb"]
        info["max_altitude"] = max(z_profile_final) if z_profile_final else 0.0
        info["flight_time"] = totals["flight_time"]
        info["energy"] = totals["energy"]
        info["risk"] = totals["risk"]
        info["climb_cost"] = totals["climb_cost"]
        info["altitude_cost"] = totals["altitude_cost"]
        info["variation_cost"] = totals["variation_cost"]
        info["headwind_cost"] = totals["headwind_cost"]
        info["crosswind_cost"] = totals["crosswind_cost"]
        info["vertical_wind_cost"] = totals["vertical_wind_cost"]
        info["turn_cost"] = totals["turn_cost"]
        info["safety_cost"] = totals["safety_cost"]
        info["post_optimized"] = final_path != raw_path
        return info

    def _path_totals(self, path: List[Tuple[float, ...]]) -> Dict[str, float]:
        totals = self._empty_totals()
        if len(path) <= 1:
            return totals
        for i in range(len(path) - 1):
            prev_point = path[i - 1] if i > 0 else None
            self._accumulate_totals(totals, self._edge_metrics(path[i], path[i + 1], prev_point))
        return totals

    def _path_cost(self, path: List[Tuple[float, ...]]) -> float:
        return self._path_totals(path)["cost"]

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

    def _segment_sample_points(self, p1: Tuple[float, ...], p2: Tuple[float, ...]) -> List[Tuple[float, ...]]:
        start = np.asarray(p1, dtype=float)
        end = np.asarray(p2, dtype=float)
        length = float(np.linalg.norm(end - start))
        steps = max(2, int(math.ceil(length / max(1.0, self.map_.resolution))))
        return [tuple((start + (end - start) * (i / steps)).tolist()) for i in range(steps + 1)]

    def _point_in_bounds(
        self,
        point: Tuple[float, ...],
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    ) -> bool:
        return all(bounds[d][0] <= point[d] <= bounds[d][1] for d in range(3))

    def _map_context(self) -> Dict[str, Any]:
        context = getattr(self.map_, "uav_context", None)
        return context if isinstance(context, dict) else {}

    def _empty_totals(self) -> Dict[str, float]:
        return {
            "length": 0.0,
            "cost": 0.0,
            "total_climb": 0.0,
            "flight_time": 0.0,
            "energy": 0.0,
            "risk": 0.0,
            "climb_cost": 0.0,
            "altitude_cost": 0.0,
            "variation_cost": 0.0,
            "headwind_cost": 0.0,
            "crosswind_cost": 0.0,
            "vertical_wind_cost": 0.0,
            "turn_cost": 0.0,
            "safety_cost": 0.0,
        }

    def _accumulate_totals(self, totals: Dict[str, float], metrics: Dict[str, float]) -> None:
        for key in totals.keys():
            totals[key] += float(metrics.get(key, 0.0))

"""
@file: rrt_star_cnn_3d.py

CNN-guided RRT* for 3D wind-aware UAV path planning.

Standalone version with CNN sampling + 3D wind cost + post-processing.

Improvements over vanilla RRT*:
  1. PatchCNN3D sampling — 3D convolutional network guides candidate generation
  2. 3D wind-aware edge cost — UAV energy model (headwind/crosswind/vertical wind/climb)
  3. 3D wind-aware post-processing — shortcut + spherical lateral adjustment
  4. Optimization budget — continues after first success
"""

import math
import random
from typing import Dict, List, Optional, Tuple, cast

import faiss
import numpy as np

from python_motion_planning.common import Grid, Node
from python_motion_planning.path_planner.base_path_planner import PlanResult
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import PatchCNNSampler3D
from python_motion_planning.path_planner.sample_search.rrt import TreeType
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar, RRTStarPathInfoType


# ---------------------------------------------------------------------------
# 3D wind helpers
# ---------------------------------------------------------------------------

def _has_wind_3d(map_: Grid) -> bool:
    return map_.has_wind_field()


def _wind_at_point_3d(map_: Grid, point: Tuple[float, ...], map_frame: bool = True) -> np.ndarray:
    if map_.has_wind_field():
        return np.asarray(map_.wind_at_point(point, map_frame=map_frame), dtype=float)
    return np.zeros(3, dtype=float)


def _wind_along_segment_uniform(
    map_: Grid,
    p1: Tuple[float, ...],
    p2: Tuple[float, ...],
    sample_step: float = 2.0,
    map_frame: bool = True,
    counter: Optional[List[int]] = None,
) -> np.ndarray:
    """Uniform sampling of wind along a 3D segment."""
    start = np.asarray(p1 if map_frame else map_.world_to_map(p1, discrete=False), dtype=float)
    end = np.asarray(p2 if map_frame else map_.world_to_map(p2, discrete=False), dtype=float)
    length = float(np.linalg.norm(end - start))
    if length <= 1e-9:
        if counter is not None:
            counter[0] += 1
        return _wind_at_point_3d(map_, tuple(start.tolist()), map_frame=True)
    steps = max(2, int(math.ceil(length / max(sample_step, 1e-6))))
    winds = []
    for i in range(steps + 1):
        pt = start + (end - start) * (i / steps)
        winds.append(_wind_at_point_3d(map_, tuple(pt.tolist()), map_frame=True))
    if counter is not None:
        counter[0] += len(winds)
    return np.mean(np.asarray(winds, dtype=float), axis=0)


# ---------------------------------------------------------------------------
# PathInfo type
# ---------------------------------------------------------------------------

class CNNRRTStar3DPathInfoType(RRTStarPathInfoType, total=False):
    raw_path: List[Tuple[float, ...]]
    optimized_path: List[Tuple[float, ...]]
    headwind_cost: float
    crosswind_cost: float
    vertical_wind_cost: float
    climb_cost: float
    descent_cost: float
    wind_cost: float
    turn_cost: float
    flight_time: float
    length_cost: float
    energy_like_cost: float
    post_optimized: bool


# ---------------------------------------------------------------------------
# CNNRRTStar3D
# ---------------------------------------------------------------------------

class CNNRRTStar3D(RRTStar):
    """3D RRT* with CNN-guided sampling and wind-aware cost.

    Improvements over vanilla RRT*:
      1. PatchCNN3D sampling — 3D convolutional network scores candidate points
      2. 3D wind-aware edge cost — UAV energy model with headwind/crosswind/vertical wind
      3. Climb/descent cost — asymmetric gravity penalty
      4. 3D wind-aware post-processing — shortcut + spherical lateral adjustment
      5. Optimization budget — continues after first success
    """

    def __init__(
        self,
        *args,
        # Wind cost weights
        length_weight: float = 1.0,
        headwind_weight: float = 1.40,
        crosswind_weight: float = 0.95,
        vertical_wind_weight: float = 1.05,
        turn_weight: float = 0.30,
        # Climb/descent
        climb_weight: float = 1.25,
        descent_weight: float = 0.40,
        altitude_weight: float = 0.35,
        reference_altitude: Optional[float] = None,
        # Flight dynamics
        cruise_speed: float = 10.0,
        min_ground_speed: float = 2.5,
        headwind_speed_penalty: float = 0.70,
        # PatchCNN3D
        use_nn_patch_sample: bool = True,
        nn_patch_sample_rate: float = 0.50,
        nn_patch_model_path: Optional[str] = None,
        nn_patch_device: str = "cpu",
        nn_patch_num_candidates: int = 20,
        nn_patch_use_wind_gradient: bool = True,
        # Wind sampling
        wind_base_step: float = 2.0,
        # Post-processing
        post_optimize: bool = True,
        lateral_adjust_radius: float = 3.0,
        lateral_adjust_samples: int = 12,
        lateral_adjust_z_samples: int = 5,
        # Optimization budget
        optimize_after_first_success_factor: float = 3.0,
        min_optimize_steps: int = 1000,
        **kwargs,
    ) -> None:
        default_stop = kwargs.pop("stop_func", None)
        super().__init__(
            *args,
            stop_func=(default_stop or self._continue_after_first_success),
            **kwargs,
        )
        # Wind cost weights
        self.length_weight = length_weight
        self.headwind_weight = headwind_weight
        self.crosswind_weight = crosswind_weight
        self.vertical_wind_weight = vertical_wind_weight
        self.turn_weight = turn_weight
        # Climb/descent
        self.climb_weight = climb_weight
        self.descent_weight = descent_weight
        self.altitude_weight = altitude_weight
        self.reference_altitude = reference_altitude
        # Flight dynamics
        self.cruise_speed = cruise_speed
        self.min_ground_speed = min_ground_speed
        self.headwind_speed_penalty = headwind_speed_penalty
        # PatchCNN3D
        self.use_nn_patch_sample = use_nn_patch_sample
        self.nn_patch_sample_rate = nn_patch_sample_rate
        self.nn_patch_model_path = nn_patch_model_path
        self.nn_patch_device = nn_patch_device
        self.nn_patch_num_candidates = nn_patch_num_candidates
        self.nn_patch_use_wind_gradient = nn_patch_use_wind_gradient
        self._patch_sampler: Optional[PatchCNNSampler3D] = None
        # Wind sampling
        self.wind_base_step = wind_base_step
        # Post-processing
        self.post_optimize = post_optimize
        self.lateral_adjust_radius = lateral_adjust_radius
        self.lateral_adjust_samples = lateral_adjust_samples
        self.lateral_adjust_z_samples = lateral_adjust_z_samples
        # Optimization budget
        self.optimize_after_first_success_factor = optimize_after_first_success_factor
        self.min_optimize_steps = min_optimize_steps

    def __str__(self) -> str:
        return "CNN-Guided RRT* 3D"

    # ------------------------------------------------------------------
    # Plan
    # ------------------------------------------------------------------

    def plan(self) -> PlanResult:
        if self.map_.dim != 3:
            raise ValueError("CNNRRTStar3D requires a 3D Grid map.")

        self.best_results = (
            self.failed_info[0],
            cast(CNNRRTStar3DPathInfoType, dict(self.failed_info[1])),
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
                        self._propagate_wind_costs(node)

            dist_to_goal = self.map_.get_distance(node_new.current, self.goal)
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

                        raw_path, raw_info = self._extract_wind_path_info(self._tree)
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

        best_info = cast(CNNRRTStar3DPathInfoType, dict(self.best_results[1]))
        best_info["total_step"] = i
        best_info["expand"] = self._tree
        return self.best_results[0], best_info

    # ------------------------------------------------------------------
    # CNN sampling
    # ------------------------------------------------------------------

    def _init_patch_sampler(self) -> None:
        if self._patch_sampler is not None:
            return
        if not self.nn_patch_model_path:
            raise ValueError("nn_patch_model_path is required when use_nn_patch_sample=True")
        self._patch_sampler = PatchCNNSampler3D(
            model_path=self.nn_patch_model_path,
            device=self.nn_patch_device,
            use_wind_gradient=self.nn_patch_use_wind_gradient,
        )

    def _sample_from_nn_patch(self) -> Tuple[float, float, float]:
        """Generate 3D candidates near tree frontier and score with CNN."""
        if self._patch_sampler is None:
            self._init_patch_sampler()
        assert self._patch_sampler is not None

        if not self._tree:
            return self._sample_uniform_point_3d()

        # Find frontier nodes (leaf nodes)
        parent_set = set()
        for node in self._tree.values():
            if node.parent is not None:
                parent_set.add(node.parent)
        frontier = [pt for pt in self._tree if pt not in parent_set]
        if not frontier:
            frontier = list(self._tree.keys())

        anchor = frontier[random.randint(0, len(frontier) - 1)]
        ax, ay, az = anchor[0], anchor[1], anchor[2]

        # Generate 3D candidates in a sphere around anchor
        local_radius = self.max_dist * 3.0
        K = self.nn_patch_num_candidates
        candidates = []
        for _ in range(K):
            # Uniform sphere sampling
            theta = random.uniform(0, 2 * math.pi)
            phi = random.uniform(0, math.pi)
            r = random.uniform(0, local_radius)
            cx = ax + r * math.sin(phi) * math.cos(theta)
            cy = ay + r * math.sin(phi) * math.sin(theta)
            cz = az + r * math.cos(phi)
            # Clip to map bounds
            cx = max(0.5, min(cx, self.map_.shape[0] - 1.5))
            cy = max(0.5, min(cy, self.map_.shape[1] - 1.5))
            cz = max(0.5, min(cz, self.map_.shape[2] - 1.5))
            candidates.append((cx, cy, cz))

        return self._patch_sampler.sample_point_from_candidates(
            self.map_, self.start, self.goal, candidates
        )

    def _sample_uniform_point_3d(self) -> Tuple[float, float, float]:
        x = random.uniform(-0.5, self.map_.shape[0] - 0.5)
        y = random.uniform(-0.5, self.map_.shape[1] - 0.5)
        z = random.uniform(-0.5, self.map_.shape[2] - 0.5)
        return (x, y, z)

    def _generate_random_node(self) -> Node:
        if random.random() < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)

        if self.use_nn_patch_sample and self.nn_patch_model_path and random.random() < self.nn_patch_sample_rate:
            point = self._sample_from_nn_patch()
        else:
            point = self._sample_uniform_point_3d()

        if self.discrete:
            point = self.map_.point_float_to_int(point)
        return Node(point, None, 0, 0)

    # ------------------------------------------------------------------
    # Edge cost (3D wind-aware energy model)
    # ------------------------------------------------------------------

    def _node_path_cost(self, parent: Node, child_point: Tuple[float, ...]) -> float:
        prev_point = parent.parent if parent.parent is not None else None
        return parent.g + self._edge_cost(parent.current, child_point, prev_point)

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
            return self._zero_metrics()

        unit_dir = delta / length
        dz = float(end[2] - start[2])

        # Climb/descent cost
        climb_cost = self.climb_weight * max(0.0, dz)
        descent_cost = self.descent_weight * max(0.0, -dz)

        # Altitude cost (penalty for flying above reference altitude)
        ref_alt = self._reference_altitude()
        mean_alt = float((start[2] + end[2]) * 0.5)
        altitude_cost = self.altitude_weight * max(0.0, mean_alt - ref_alt)

        # Wind query (3D)
        if _has_wind_3d(self.map_):
            avg_wind = _wind_along_segment_uniform(
                self.map_, from_point, to_point,
                sample_step=self.wind_base_step,
            )
        else:
            avg_wind = np.zeros(3, dtype=float)

        # 3D wind decomposition
        along_wind = float(np.dot(avg_wind, unit_dir))
        headwind = max(0.0, -along_wind)
        crosswind_vec = avg_wind - along_wind * unit_dir
        crosswind = float(np.linalg.norm(crosswind_vec))
        vertical_wind = abs(float(avg_wind[2]))

        # Ground speed & flight time
        effective_ground_speed = max(
            self.min_ground_speed,
            self.cruise_speed - self.headwind_speed_penalty * headwind,
        )
        flight_time = length / effective_ground_speed

        # Wind costs
        length_cost = self.length_weight * length
        headwind_cost = self.headwind_weight * headwind * flight_time
        crosswind_cost = self.crosswind_weight * crosswind * flight_time
        vertical_wind_cost = self.vertical_wind_weight * vertical_wind * flight_time
        wind_cost = headwind_cost + crosswind_cost + vertical_wind_cost

        # Turn cost (3D angle)
        turn_cost = 0.0
        if prev_point is not None:
            prev = np.asarray(prev_point, dtype=float)
            prev_dir = start - prev
            prev_norm = float(np.linalg.norm(prev_dir))
            if prev_norm > 1e-9:
                cos_angle = float(np.clip(np.dot(prev_dir / prev_norm, unit_dir), -1.0, 1.0))
                turn_cost = self.turn_weight * math.acos(cos_angle)

        energy_like_cost = length_cost + climb_cost + descent_cost + altitude_cost + wind_cost + turn_cost

        return {
            "length": length,
            "cost": float(energy_like_cost),
            "headwind_cost": float(headwind_cost),
            "crosswind_cost": float(crosswind_cost),
            "vertical_wind_cost": float(vertical_wind_cost),
            "climb_cost": float(climb_cost),
            "descent_cost": float(descent_cost),
            "wind_cost": float(wind_cost),
            "turn_cost": float(turn_cost),
            "flight_time": float(flight_time),
            "length_cost": float(length_cost),
            "energy_like_cost": float(energy_like_cost),
        }

    def _reference_altitude(self) -> float:
        if self.reference_altitude is not None:
            return float(self.reference_altitude)
        return float(max(self.start[2], self.goal[2]))

    # ------------------------------------------------------------------
    # Path post-processing
    # ------------------------------------------------------------------

    def _finalize_path(
        self,
        raw_path: List[Tuple[float, ...]],
        raw_info: CNNRRTStar3DPathInfoType,
    ) -> Tuple[List[Tuple[float, ...]], CNNRRTStar3DPathInfoType]:
        path = list(raw_path)
        if self.post_optimize and _has_wind_3d(self.map_) and len(path) > 2:
            path = self._wind_shortcut_path(path)
            path = self._wind_lateral_adjust_3d(path)
            path = self._wind_shortcut_path(path)
            path = self._deduplicate_path(path)
        info = self._recompute_metrics(path, raw_path, raw_info)
        return path, info

    def _wind_shortcut_path(self, path: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
        if len(path) <= 2:
            return path
        simplified = [path[0]]
        anchor_idx = 0
        while anchor_idx < len(path) - 1:
            best_next = anchor_idx + 1
            best_cost = float("inf")
            for probe_idx in range(len(path) - 1, anchor_idx, -1):
                if not self._segment_is_free(path[anchor_idx], path[probe_idx]):
                    continue
                candidate_path = simplified + [path[probe_idx]]
                candidate_cost = self._path_cost(candidate_path)
                if candidate_cost < best_cost - 1e-8:
                    best_cost = candidate_cost
                    best_next = probe_idx
                    break
            simplified.append(path[best_next])
            anchor_idx = best_next
        return simplified

    def _wind_lateral_adjust_3d(self, path: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
        """3D spherical lateral adjustment — perturb each waypoint in a sphere."""
        if len(path) <= 2:
            return path
        adjusted = [path[0]]
        for idx in range(1, len(path) - 1):
            prev_point = adjusted[-1]
            current = np.asarray(path[idx], dtype=float)
            next_point = np.asarray(path[idx + 1], dtype=float)
            best_point = tuple(current.tolist())
            best_cost = self._path_cost([prev_point, best_point, tuple(next_point.tolist())])

            # Sample points on a sphere
            for s in range(self.lateral_adjust_samples):
                theta = 2.0 * math.pi * s / self.lateral_adjust_samples
                for zi in range(self.lateral_adjust_z_samples):
                    phi = math.pi * (zi + 1) / (self.lateral_adjust_z_samples + 1)
                    for r_factor in (0.5, 1.0):
                        r = self.lateral_adjust_radius * r_factor
                        cx = float(current[0] + r * math.sin(phi) * math.cos(theta))
                        cy = float(current[1] + r * math.sin(phi) * math.sin(theta))
                        cz = float(current[2] + r * math.cos(phi))
                        candidate = (cx, cy, cz)
                        pm = self.map_.world_to_map(candidate, discrete=True)
                        if not self.map_.within_bounds(pm) or self.map_.type_map[pm] != 0:
                            continue
                        if not self._segment_is_free(prev_point, candidate):
                            continue
                        if not self._segment_is_free(candidate, tuple(next_point.tolist())):
                            continue
                        cand_cost = self._path_cost([prev_point, candidate, tuple(next_point.tolist())])
                        if cand_cost + 1e-6 < best_cost:
                            best_cost = cand_cost
                            best_point = candidate
            adjusted.append(best_point)
        adjusted.append(path[-1])
        return adjusted

    def _segment_is_free(self, p1: Tuple[float, ...], p2: Tuple[float, ...]) -> bool:
        p1_int = self.map_.point_float_to_int(p1)
        p2_int = self.map_.point_float_to_int(p2)
        return not self.map_.in_collision(p1_int, p2_int)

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
        out = [path[0]]
        for p in path[1:]:
            if p != out[-1]:
                out.append(p)
        return out

    def _recompute_metrics(
        self,
        final_path: List[Tuple[float, ...]],
        raw_path: List[Tuple[float, ...]],
        raw_info: CNNRRTStar3DPathInfoType,
    ) -> CNNRRTStar3DPathInfoType:
        totals = self._zero_metrics()
        if len(final_path) > 1:
            for i in range(len(final_path) - 1):
                prev_point = final_path[i - 1] if i > 0 else None
                metrics = self._edge_metrics(final_path[i], final_path[i + 1], prev_point)
                self._accumulate_metrics(totals, metrics)
        info = cast(CNNRRTStar3DPathInfoType, dict(raw_info))
        info["raw_path"] = raw_path
        info["optimized_path"] = final_path
        info["length"] = totals["length"]
        info["cost"] = totals["cost"]
        info["headwind_cost"] = totals["headwind_cost"]
        info["crosswind_cost"] = totals["crosswind_cost"]
        info["vertical_wind_cost"] = totals["vertical_wind_cost"]
        info["climb_cost"] = totals["climb_cost"]
        info["descent_cost"] = totals["descent_cost"]
        info["wind_cost"] = totals["wind_cost"]
        info["turn_cost"] = totals["turn_cost"]
        info["flight_time"] = totals["flight_time"]
        info["length_cost"] = totals["length_cost"]
        info["energy_like_cost"] = totals["energy_like_cost"]
        info["post_optimized"] = final_path != raw_path
        return info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _continue_after_first_success(self, cur_step: int, first_success_step: Optional[int], max_sample_step: int) -> bool:
        if first_success_step is None:
            return cur_step >= max_sample_step
        budget = max(
            int(first_success_step * self.optimize_after_first_success_factor),
            first_success_step + self.min_optimize_steps,
        )
        return cur_step >= min(max_sample_step, budget)

    def _extract_wind_path_info(self, closed_list: TreeType):
        node = closed_list.get(self.goal)
        if node is None:
            return [], cast(CNNRRTStar3DPathInfoType, dict(self.failed_info[1]))

        path = [node.current]
        totals = self._zero_metrics()
        while node.current != self.start:
            parent = closed_list.get(node.parent)
            if parent is None:
                break
            metrics = self._edge_metrics(parent.current, node.current, parent.parent)
            self._accumulate_metrics(totals, metrics)
            node = parent
            path.append(node.current)
        path.reverse()

        info: CNNRRTStar3DPathInfoType = {
            "success": True,
            "start": self.start,
            "goal": self.goal,
            "length": totals["length"],
            "cost": totals["cost"],
            "raw_path": path,
            "optimized_path": path,
            "headwind_cost": totals["headwind_cost"],
            "crosswind_cost": totals["crosswind_cost"],
            "vertical_wind_cost": totals["vertical_wind_cost"],
            "climb_cost": totals["climb_cost"],
            "descent_cost": totals["descent_cost"],
            "wind_cost": totals["wind_cost"],
            "turn_cost": totals["turn_cost"],
            "flight_time": totals["flight_time"],
            "length_cost": totals["length_cost"],
            "energy_like_cost": totals["energy_like_cost"],
            "post_optimized": False,
        }
        return path, info

    def _propagate_wind_costs(self, node: Node) -> None:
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
                self._propagate_wind_costs(node_child)

    def _zero_metrics(self) -> Dict[str, float]:
        return {
            "length": 0.0,
            "cost": 0.0,
            "headwind_cost": 0.0,
            "crosswind_cost": 0.0,
            "vertical_wind_cost": 0.0,
            "climb_cost": 0.0,
            "descent_cost": 0.0,
            "wind_cost": 0.0,
            "turn_cost": 0.0,
            "flight_time": 0.0,
            "length_cost": 0.0,
            "energy_like_cost": 0.0,
        }

    def _accumulate_metrics(self, totals: Dict[str, float], metrics: Dict[str, float]) -> None:
        for key in totals:
            totals[key] += float(metrics.get(key, 0.0))

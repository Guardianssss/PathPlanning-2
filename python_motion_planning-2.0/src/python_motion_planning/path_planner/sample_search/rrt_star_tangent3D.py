"""
@file: rrt_star_tangent3D.py
@author: OpenAI Codex
@update: 2026.5.14
"""
import heapq
from itertools import product
from typing import Dict, List, Optional, Tuple, Set, cast

import numpy as np

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.base_path_planner import PlanResult
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar, RRTStarPathInfoType


class RRTStarTangent3DPathInfoType(RRTStarPathInfoType, total=False):
    tangent_pruned: bool
    raw_path: List[Tuple[float, ...]]
    raw_length: float
    raw_cost: float
    tangent_points: List[Tuple[float, ...]]
    tangent_path: List[Tuple[float, ...]]


class RRTStarTangent3D(RRTStar):
    """
    RRT* with post-processing tangent pruning for 3D grid maps.

    The planner first runs standard RRT* to obtain a feasible path, then builds a
    visibility graph over obstacle-boundary tangent candidates in 3D to replace
    long zig-zag subpaths with shorter collision-free segments that skim obstacle
    surfaces.
    """

    def __init__(
        self,
        *args,
        tangent_search_margin: int = 4,
        tangent_clearance: int = 1,
        max_tangent_candidates: int = 96,
        tangent_lookahead: int = 6,
        tangent_max_overhead_ratio: float = 1.15,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.tangent_search_margin = tangent_search_margin
        self.tangent_clearance = tangent_clearance
        self.max_tangent_candidates = max_tangent_candidates
        self.tangent_lookahead = tangent_lookahead
        self.tangent_max_overhead_ratio = tangent_max_overhead_ratio
        self._visibility_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], bool] = {}
        self._obstacle_points: np.ndarray | None = None
        self._obstacle_boundary_neighbors: List[List[Tuple[int, ...]]] = []

    def __str__(self) -> str:
        return "RRT* Tangent 3D"

    def plan(self) -> PlanResult:
        self._visibility_cache = {}
        use_tangent_pruning = isinstance(self.map_, Grid) and self.map_.dim == 3
        if use_tangent_pruning:
            self._prepare_tangent_support_data()
        else:
            self._obstacle_points = None
            self._obstacle_boundary_neighbors = []

        path, base_path_info = super().plan()
        path_info = cast(RRTStarTangent3DPathInfoType, dict(base_path_info))

        if not path_info.get("success", False):
            return path, path_info

        raw_length = float(path_info.get("length", 0.0))
        raw_cost = float(path_info.get("cost", 0.0))

        if not use_tangent_pruning:
            path_info["tangent_pruned"] = False
            path_info["raw_path"] = path
            path_info["raw_length"] = raw_length
            path_info["raw_cost"] = raw_cost
            return path, path_info

        pruned_path, tangent_points = self._prune_path_with_tangents(path)
        pruned_path = self._remove_redundant_points(pruned_path)
        pruned_length = self._path_length(pruned_path)
        tangent_points = [point for point in tangent_points if point in pruned_path]

        path_info["raw_path"] = path
        path_info["raw_length"] = raw_length
        path_info["raw_cost"] = raw_cost
        path_info["tangent_pruned"] = len(pruned_path) != len(path) or pruned_length < raw_length
        path_info["tangent_points"] = tangent_points
        path_info["length"] = pruned_length
        path_info["cost"] = pruned_length
        path_info["tangent_path"] = pruned_path
        return pruned_path, path_info

    def _prune_path_with_tangents(
        self, path: List[Tuple[float, ...]]
    ) -> Tuple[List[Tuple[float, ...]], List[Tuple[float, ...]]]:
        if len(path) <= 2:
            return path, []

        pruned = list(path)
        tangent_points: List[Tuple[float, ...]] = []
        anchor_idx = 0

        while anchor_idx < len(pruned) - 1:
            anchor = pruned[anchor_idx]
            blocked_idx = self._first_blocked_index(anchor, pruned, anchor_idx)
            if blocked_idx is None:
                break

            target = pruned[blocked_idx]
            original_subpath = pruned[anchor_idx : blocked_idx + 1]
            bridge = self._build_tangent_bridge(anchor, target, original_subpath)
            if bridge is None:
                anchor_idx += 1
                continue

            inserted = [point for point in bridge[:-1] if point not in tangent_points]
            tangent_points.extend(inserted)
            pruned = pruned[: anchor_idx + 1] + bridge + pruned[blocked_idx + 1 :]
            anchor_idx += 1

        return pruned, tangent_points

    def _first_blocked_index(
        self, anchor: Tuple[float, ...], path: List[Tuple[float, ...]], anchor_idx: int
    ) -> Optional[int]:
        for idx in range(anchor_idx + 2, len(path)):
            if not self._segment_is_free(anchor, path[idx]):
                return idx
        return None

    def _build_tangent_bridge(
        self,
        anchor: Tuple[float, ...],
        target: Tuple[float, ...],
        original_subpath: List[Tuple[float, ...]],
    ) -> Optional[List[Tuple[float, ...]]]:
        if self._segment_is_free(anchor, target):
            return [target]

        original_cost = self._path_length(original_subpath)
        best_bridge: Optional[List[Tuple[float, ...]]] = None
        best_bridge_cost = float("inf")

        for margin_scale, candidate_scale in ((1, 1), (2, 2), (3, 4)):
            search_margin = self.tangent_search_margin * margin_scale
            candidate_limit = self.max_tangent_candidates * candidate_scale
            candidates = self._collect_tangent_candidates(
                anchor,
                target,
                search_margin=search_margin,
                candidate_limit=candidate_limit,
            )
            if not candidates:
                continue

            bridge = self._shortest_visibility_bridge(anchor, target, candidates)
            if bridge is None:
                continue

            bridge_cost = self._path_length([anchor] + bridge)
            allowed_cost = original_cost * self.tangent_max_overhead_ratio + 1e-6
            if bridge_cost > allowed_cost:
                continue
            if bridge_cost >= best_bridge_cost:
                continue

            best_bridge = bridge
            best_bridge_cost = bridge_cost

        return best_bridge

    def _collect_tangent_candidates(
        self,
        anchor: Tuple[float, ...],
        target: Tuple[float, ...],
        search_margin: Optional[int] = None,
        candidate_limit: Optional[int] = None,
    ) -> List[Tuple[int, ...]]:
        anchor_int = self.map_.point_float_to_int(anchor)
        target_int = self.map_.point_float_to_int(target)
        search_margin = self.tangent_search_margin if search_margin is None else search_margin
        candidate_limit = self.max_tangent_candidates if candidate_limit is None else candidate_limit

        mins = []
        maxs = []
        for dim in range(self.map_.dim):
            mins.append(max(0, min(anchor_int[dim], target_int[dim]) - search_margin))
            maxs.append(min(self.map_.shape[dim] - 1, max(anchor_int[dim], target_int[dim]) + search_margin))

        segment_start = np.asarray(anchor_int, dtype=float)
        segment_end = np.asarray(target_int, dtype=float)

        if self._obstacle_points is None or len(self._obstacle_points) == 0:
            return []

        bbox_mask = np.ones(len(self._obstacle_points), dtype=bool)
        for dim in range(self.map_.dim):
            bbox_mask &= self._obstacle_points[:, dim] >= mins[dim]
            bbox_mask &= self._obstacle_points[:, dim] <= maxs[dim]
        candidate_indices = np.flatnonzero(bbox_mask)
        if len(candidate_indices) == 0:
            return []

        obstacle_points = self._obstacle_points[candidate_indices]
        distances = self._distance_points_to_segment(obstacle_points, segment_start, segment_end)
        candidate_indices = candidate_indices[distances <= search_margin]
        if len(candidate_indices) == 0:
            return []

        candidates: Set[Tuple[int, ...]] = set()
        for obstacle_idx in candidate_indices:
            candidates.update(self._obstacle_boundary_neighbors[int(obstacle_idx)])

        segment = segment_end - segment_start
        segment_len_sq = float(np.dot(segment, segment))

        def progress(point: Tuple[int, ...]) -> float:
            if segment_len_sq <= 1e-9:
                return 0.0
            rel = np.asarray(point, dtype=float) - segment_start
            return float(np.dot(rel, segment) / segment_len_sq)

        ranked = sorted(
            (
                point
                for point in candidates
                if -0.05 <= progress(point) <= 1.05
            ),
            key=lambda point: (
                abs(progress(point) - 0.5),
                self._distance_point_to_segment(
                    np.asarray(point, dtype=float), segment_start, segment_end
                ),
                self.get_cost(anchor, point) + self.get_cost(point, target),
            ),
        )
        return ranked[:candidate_limit]

    def _shortest_visibility_bridge(
        self,
        anchor: Tuple[float, ...],
        target: Tuple[float, ...],
        candidates: List[Tuple[int, ...]],
    ) -> Optional[List[Tuple[float, ...]]]:
        nodes: List[Tuple[float, ...]] = [anchor]
        seen: Set[Tuple[float, ...]] = {anchor, target}

        anchor_is_float = any(isinstance(value, float) for value in anchor)
        for candidate in candidates:
            node = tuple(float(v) if anchor_is_float else int(v) for v in candidate)
            if node in seen:
                continue
            seen.add(node)
            nodes.append(node)

        nodes.append(target)
        target_idx = len(nodes) - 1
        node_ints = [self.map_.point_float_to_int(node) for node in nodes]
        anchor_vec = np.asarray(self.map_.point_float_to_int(anchor), dtype=float)
        target_vec = np.asarray(self.map_.point_float_to_int(target), dtype=float)
        segment = target_vec - anchor_vec
        segment_len_sq = float(np.dot(segment, segment))

        def projection_progress(point: Tuple[float, ...]) -> float:
            if segment_len_sq <= 1e-9:
                return 0.0
            rel = np.asarray(self.map_.point_float_to_int(point), dtype=float) - anchor_vec
            return float(np.dot(rel, segment) / segment_len_sq)

        progress = [projection_progress(node) for node in nodes]

        dist = [float("inf")] * len(nodes)
        prev = [-1] * len(nodes)
        dist[0] = 0.0
        heap: List[Tuple[float, float, int]] = [(self.get_cost(anchor, target), 0.0, 0)]
        neighbor_cache: Dict[int, List[Tuple[int, float]]] = {}
        visibility_cache: Dict[Tuple[int, int], bool] = {}

        def is_visible(i: int, j: int) -> bool:
            key = (i, j) if i < j else (j, i)
            cached = visibility_cache.get(key)
            if cached is not None:
                return cached

            point_key = tuple(sorted((node_ints[i], node_ints[j])))
            global_cached = self._visibility_cache.get(point_key)
            if global_cached is None:
                global_cached = not self.map_.in_collision(node_ints[i], node_ints[j])
                self._visibility_cache[point_key] = global_cached

            visibility_cache[key] = global_cached
            return global_cached

        while heap:
            _, cur_dist, node_idx = heapq.heappop(heap)
            if cur_dist > dist[node_idx]:
                continue
            if node_idx == target_idx:
                break

            neighbors = neighbor_cache.get(node_idx)
            if neighbors is None:
                neighbors = []
                for next_idx in range(len(nodes)):
                    if next_idx == node_idx:
                        continue
                    if next_idx != target_idx and progress[next_idx] <= progress[node_idx] + 1e-3:
                        continue
                    if not is_visible(node_idx, next_idx):
                        continue
                    neighbors.append((next_idx, self.get_cost(nodes[node_idx], nodes[next_idx])))
                neighbor_cache[node_idx] = neighbors

            for next_idx, edge_cost in neighbors:
                new_dist = cur_dist + edge_cost
                if new_dist >= dist[next_idx]:
                    continue
                dist[next_idx] = new_dist
                prev[next_idx] = node_idx
                estimate = new_dist + self.get_cost(nodes[next_idx], target)
                heapq.heappush(heap, (estimate, new_dist, next_idx))

        if not np.isfinite(dist[target_idx]):
            return None

        chain = []
        cur = target_idx
        while cur != -1:
            chain.append(nodes[cur])
            cur = prev[cur]
        chain.reverse()
        return chain[1:]

    def _deduplicate_path(self, path: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
        if len(path) <= 1:
            return path

        simplified = [path[0]]
        for point in path[1:]:
            if point != simplified[-1]:
                simplified.append(point)

        return simplified

    def _remove_redundant_points(
        self, path: List[Tuple[float, ...]]
    ) -> List[Tuple[float, ...]]:
        path = self._deduplicate_path(path)
        if len(path) <= 2:
            return path

        simplified = [path[0]]
        anchor_idx = 0

        while anchor_idx < len(path) - 1:
            next_idx = anchor_idx + 1
            for probe_idx in range(len(path) - 1, anchor_idx + 1, -1):
                if self._segment_is_free(path[anchor_idx], path[probe_idx]):
                    next_idx = probe_idx
                    break
            simplified.append(path[next_idx])
            anchor_idx = next_idx

        return simplified

    def _segment_is_free(self, p1: Tuple[float, ...], p2: Tuple[float, ...]) -> bool:
        p1_int = self.map_.point_float_to_int(p1)
        p2_int = self.map_.point_float_to_int(p2)
        key = tuple(sorted((p1_int, p2_int)))
        cached = self._visibility_cache.get(key)
        if cached is not None:
            return cached

        visible = not self.map_.in_collision(p1_int, p2_int)
        self._visibility_cache[key] = visible
        return visible

    def _path_length(self, path: List[Tuple[float, ...]]) -> float:
        if len(path) <= 1:
            return 0.0
        return float(sum(self.get_cost(path[i], path[i + 1]) for i in range(len(path) - 1)))

    def _distance_point_to_segment(
        self, point: np.ndarray, seg_start: np.ndarray, seg_end: np.ndarray
    ) -> float:
        seg = seg_end - seg_start
        seg_len_sq = float(np.dot(seg, seg))
        if seg_len_sq <= 1e-9:
            return float(np.linalg.norm(point - seg_start))
        t = float(np.dot(point - seg_start, seg) / seg_len_sq)
        t = max(0.0, min(1.0, t))
        projection = seg_start + t * seg
        return float(np.linalg.norm(point - projection))

    def _distance_points_to_segment(
        self, points: np.ndarray, seg_start: np.ndarray, seg_end: np.ndarray
    ) -> np.ndarray:
        seg = seg_end - seg_start
        seg_len_sq = float(np.dot(seg, seg))
        if seg_len_sq <= 1e-9:
            return np.linalg.norm(points - seg_start, axis=1)
        rel = points - seg_start
        t = np.clip(np.dot(rel, seg) / seg_len_sq, 0.0, 1.0)
        projection = seg_start + np.outer(t, seg)
        return np.linalg.norm(points - projection, axis=1)

    def _is_boundary_free_cell(self, point: Tuple[int, ...]) -> bool:
        offsets = product((-1, 0, 1), repeat=self.map_.dim)
        for offset in offsets:
            if all(delta == 0 for delta in offset):
                continue
            neighbor = tuple(point[dim] + offset[dim] for dim in range(self.map_.dim))
            if not self.map_.within_bounds(neighbor):
                continue
            if self.map_.type_map[neighbor] == TYPES.OBSTACLE:
                return True
        return False

    def _prepare_tangent_support_data(self) -> None:
        obstacle_points = np.argwhere(self.map_.type_map.data == TYPES.OBSTACLE)
        if obstacle_points.size == 0:
            obstacle_points = np.empty((0, self.map_.dim), dtype=int)

        self._obstacle_points = obstacle_points
        self._obstacle_boundary_neighbors = []

        for obstacle_point in obstacle_points:
            ranges = [
                range(
                    max(0, int(obstacle_point[dim]) - self.tangent_clearance),
                    min(self.map_.shape[dim] - 1, int(obstacle_point[dim]) + self.tangent_clearance) + 1,
                )
                for dim in range(self.map_.dim)
            ]
            candidates: List[Tuple[int, ...]] = []
            seen: Set[Tuple[int, ...]] = set()
            for point in product(*ranges):
                point = tuple(int(value) for value in point)
                if point in seen:
                    continue
                if not self.map_.is_expandable(point):
                    continue
                if not self._is_boundary_free_cell(point):
                    continue
                seen.add(point)
                candidates.append(point)
            self._obstacle_boundary_neighbors.append(candidates)

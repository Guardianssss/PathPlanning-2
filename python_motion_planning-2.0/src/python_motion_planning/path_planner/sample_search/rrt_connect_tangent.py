"""
@file: rrt_connect_tangent.py
@author: OpenAI Codex
@update: 2026.5.15
"""
import heapq
from typing import Dict, List, Optional, Set, Tuple, cast

import numpy as np

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.base_path_planner import PlanResult
from python_motion_planning.path_planner.sample_search.rrt_connect import (
    RRTConnect,
    RRTConnectPathInfoType,
)


class RRTConnectTangentPathInfoType(RRTConnectPathInfoType, total=False):
    tangent_pruned: bool
    raw_path: List[Tuple[float, ...]]
    raw_length: float
    raw_cost: float
    tangent_points: List[Tuple[float, ...]]
    tangent_path: List[Tuple[float, ...]]


class RRTConnectTANGENT(RRTConnect):
    """
    RRT-Connect with post-processing tangent pruning for 2D grid maps.

    The planner first uses bidirectional tree growth to quickly obtain a feasible
    path, then applies tangent-based shortcutting and redundant-point removal to
    the final 2D path.
    """

    def __init__(
        self,
        *args,
        tangent_search_margin: int = 4,
        tangent_clearance: int = 1,
        max_tangent_candidates: int = 64,
        tangent_lookahead: int = 6,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.tangent_search_margin = tangent_search_margin
        self.tangent_clearance = tangent_clearance
        self.max_tangent_candidates = max_tangent_candidates
        self.tangent_lookahead = tangent_lookahead
        self._visibility_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], bool] = {}
        self._obstacle_points: np.ndarray | None = None
        self._obstacle_boundary_neighbors: List[List[Tuple[int, int]]] = []

    def __str__(self) -> str:
        return "RRT-Connect TANGENT"

    def plan(self) -> PlanResult:
        self._visibility_cache = {}
        use_tangent_pruning = isinstance(self.map_, Grid) and self.map_.dim == 2
        if use_tangent_pruning:
            self._prepare_tangent_support_data()
        else:
            self._obstacle_points = None
            self._obstacle_boundary_neighbors = []

        path, base_path_info = super().plan()
        path_info = cast(RRTConnectTangentPathInfoType, dict(base_path_info))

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

        pruned = [path[0]]
        tangent_points: List[Tuple[float, ...]] = []
        anchor_idx = 0

        while anchor_idx < len(path) - 1:
            anchor = pruned[-1]
            blocked_idx = self._first_blocked_index(anchor, path, anchor_idx)
            if blocked_idx is None:
                for point in path[anchor_idx + 1 :]:
                    if point != pruned[-1]:
                        pruned.append(point)
                break

            best_target_idx = anchor_idx + 1
            best_bridge = [path[anchor_idx + 1]]
            max_target_idx = min(len(path) - 1, blocked_idx + self.tangent_lookahead)

            for target_idx in range(max_target_idx, blocked_idx - 1, -1):
                target = path[target_idx]
                bridge = self._build_tangent_bridge(anchor, target, path[anchor_idx : target_idx + 1])
                if bridge is None:
                    continue
                best_target_idx = target_idx
                best_bridge = bridge
                break

            for point in best_bridge[:-1]:
                if point not in tangent_points:
                    tangent_points.append(point)
            for point in best_bridge:
                if point != pruned[-1]:
                    pruned.append(point)

            anchor_idx = best_target_idx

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

        candidates = self._collect_tangent_candidates(anchor, target)
        if not candidates:
            return None

        bridge = self._shortest_visibility_bridge(anchor, target, candidates)
        if bridge is None:
            return None

        original_cost = self._path_length(original_subpath)
        bridge_cost = self._path_length([anchor] + bridge)
        if bridge_cost > original_cost + 1e-6:
            return None

        return bridge

    def _collect_tangent_candidates(
        self, anchor: Tuple[float, ...], target: Tuple[float, ...]
    ) -> List[Tuple[int, int]]:
        anchor_int = self.map_.point_float_to_int(anchor)
        target_int = self.map_.point_float_to_int(target)

        x0 = max(0, min(anchor_int[0], target_int[0]) - self.tangent_search_margin)
        x1 = min(self.map_.shape[0] - 1, max(anchor_int[0], target_int[0]) + self.tangent_search_margin)
        y0 = max(0, min(anchor_int[1], target_int[1]) - self.tangent_search_margin)
        y1 = min(self.map_.shape[1] - 1, max(anchor_int[1], target_int[1]) + self.tangent_search_margin)

        segment_start = np.asarray(anchor_int, dtype=float)
        segment_end = np.asarray(target_int, dtype=float)

        if self._obstacle_points is None or len(self._obstacle_points) == 0:
            return []

        bbox_mask = (
            (self._obstacle_points[:, 0] >= x0)
            & (self._obstacle_points[:, 0] <= x1)
            & (self._obstacle_points[:, 1] >= y0)
            & (self._obstacle_points[:, 1] <= y1)
        )
        candidate_indices = np.flatnonzero(bbox_mask)
        if len(candidate_indices) == 0:
            return []

        obstacle_points = self._obstacle_points[candidate_indices]
        distances = self._distance_points_to_segment(obstacle_points, segment_start, segment_end)
        candidate_indices = candidate_indices[distances <= self.tangent_search_margin]
        if len(candidate_indices) == 0:
            return []

        candidates: Set[Tuple[int, int]] = set()
        for obstacle_idx in candidate_indices:
            candidates.update(self._obstacle_boundary_neighbors[int(obstacle_idx)])

        ranked = sorted(
            candidates,
            key=lambda point: (
                self._distance_point_to_segment(np.asarray(point, dtype=float), segment_start, segment_end),
                self.get_cost(anchor, point) + self.get_cost(point, target),
            ),
        )
        return ranked[: self.max_tangent_candidates]

    def _shortest_visibility_bridge(
        self,
        anchor: Tuple[float, ...],
        target: Tuple[float, ...],
        candidates: List[Tuple[int, int]],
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

        chain: List[Tuple[float, ...]] = []
        cur = target_idx
        while cur != -1:
            chain.append(nodes[cur])
            cur = prev[cur]
        chain.reverse()
        return chain[1:]

    def _remove_redundant_points(
        self, path: List[Tuple[float, ...]]
    ) -> List[Tuple[float, ...]]:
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

    def _is_boundary_free_cell(self, point: Tuple[int, int]) -> bool:
        x, y = point
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if not self.map_.within_bounds((nx, ny)):
                    continue
                if self.map_.type_map[nx, ny] == TYPES.OBSTACLE:
                    return True
        return False

    def _prepare_tangent_support_data(self) -> None:
        obstacle_points_list: List[Tuple[int, int]] = []
        for ox in range(self.map_.shape[0]):
            for oy in range(self.map_.shape[1]):
                if self.map_.type_map[ox, oy] == TYPES.OBSTACLE:
                    obstacle_points_list.append((ox, oy))

        obstacle_points = np.asarray(obstacle_points_list, dtype=int)
        if obstacle_points.size == 0:
            obstacle_points = np.empty((0, 2), dtype=int)

        self._obstacle_points = obstacle_points
        self._obstacle_boundary_neighbors = []

        for ox, oy in obstacle_points:
            candidates: List[Tuple[int, int]] = []
            seen: Set[Tuple[int, int]] = set()
            for nx in range(max(0, ox - self.tangent_clearance), min(self.map_.shape[0] - 1, ox + self.tangent_clearance) + 1):
                for ny in range(max(0, oy - self.tangent_clearance), min(self.map_.shape[1] - 1, oy + self.tangent_clearance) + 1):
                    point = (int(nx), int(ny))
                    if point in seen:
                        continue
                    if not self.map_.is_expandable(point):
                        continue
                    if not self._is_boundary_free_cell(point):
                        continue
                    seen.add(point)
                    candidates.append(point)
            self._obstacle_boundary_neighbors.append(candidates)

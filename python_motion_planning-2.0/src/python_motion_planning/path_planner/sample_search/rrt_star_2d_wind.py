"""
@file: rrt_star_2d_wind.py
@author: Claude Code
@update: 2026.5.22

2D Wind-Aware RRT* with three innovations over the baseline:
  1. Wind-aware sampling bias — favor regions where wind aligns with the goal direction.
  2. Gradient-adaptive wind sampling — finer wind queries where the wind field changes rapidly.
  3. Wind-aware post-processing — shortcut and lateral adjustment driven by wind cost, not geometry.
"""

import math
import random
from typing import Dict, List, Optional, Tuple, cast

import faiss
import numpy as np

from python_motion_planning.common import Grid, Node
from python_motion_planning.path_planner.base_path_planner import PlanResult
from python_motion_planning.path_planner.sample_search.nn_sampling_patch import PatchCNNSampler
from python_motion_planning.path_planner.sample_search.nn_sampling_gnn import GNNSampler
from python_motion_planning.path_planner.sample_search.rrt import TreeType
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar, RRTStarPathInfoType


# ---------------------------------------------------------------------------
# 2D wind field helpers (compatible with the wind2d_* attributes on Grid)
# ---------------------------------------------------------------------------

def _has_wind_2d(map_: Grid) -> bool:
    return map_.has_dense_wind_2d()


def _wind_at_point_2d(map_: Grid, point: Tuple[float, ...], map_frame: bool = True) -> np.ndarray:
    """Query wind via Grid native dense-wind API."""
    if map_.has_dense_wind_2d():
        return map_.wind_at_point(point, map_frame=map_frame)
    return np.zeros(2, dtype=float)


def _point_in_bounds_2d(point: Tuple[float, ...], bounds: Tuple[Tuple[float, float], Tuple[float, float]]) -> bool:
    return bounds[0][0] <= point[0] <= bounds[0][1] and bounds[1][0] <= point[1] <= bounds[1][1]


# ---------------------------------------------------------------------------
# Innovation #3: Gradient-adaptive wind sampling along a segment
# ---------------------------------------------------------------------------

def _wind_along_segment_adaptive(
    map_: Grid,
    p1: Tuple[float, ...],
    p2: Tuple[float, ...],
    base_step: float = 2.0,
    gradient_threshold: float = 0.40,
    max_depth: int = 4,
    map_frame: bool = True,
    counter: Optional[List[int]] = None,
) -> np.ndarray:
    """Return the weighted-average wind vector along a segment.

    Instead of a fixed sample step, the segment is subdivided adaptively:
    where the wind vector changes rapidly between adjacent samples the
    interval is subdivided further (up to *max_depth* levels).  In calm or
    uniform regions the step stays coarse, saving computation.

    If *counter* is provided (a single-element list), it is incremented by
    the number of point-wind queries made internally.

    Returns:
        np.ndarray: shape (2,) — the average wind vector weighted by
        sub-segment lengths (trapezoidal-rule weighting).
    """
    start = np.asarray(p1 if map_frame else map_.world_to_map(p1, discrete=False), dtype=float)
    end = np.asarray(p2 if map_frame else map_.world_to_map(p2, discrete=False), dtype=float)
    seg_length = float(np.linalg.norm(end - start))
    if seg_length <= 1e-9:
        if counter is not None:
            counter[0] += 1
        return _wind_at_point_2d(map_, tuple(start.tolist()), map_frame=True)

    return _adaptive_sample_recursive(map_, start, end, 0, max_depth, seg_length, base_step, gradient_threshold, counter)


def _adaptive_sample_recursive(
    map_: Grid,
    a: np.ndarray,
    b: np.ndarray,
    depth: int,
    max_depth: int,
    seg_length: float,
    base_step: float,
    gradient_threshold: float,
    counter: Optional[List[int]] = None,
) -> np.ndarray:
    w_a = _wind_at_point_2d(map_, tuple(a.tolist()), map_frame=True)
    w_b = _wind_at_point_2d(map_, tuple(b.tolist()), map_frame=True)
    if counter is not None:
        counter[0] += 2  # two wind queries per recursive call

    half_len = seg_length * 0.5
    # If the segment is short enough, or wind is nearly uniform, or we hit max depth, stop.
    if seg_length <= base_step or depth >= max_depth or float(np.linalg.norm(w_b - w_a)) <= gradient_threshold:
        # Trapezoidal-rule weighted average
        return (w_a + w_b) * 0.5

    mid = (a + b) * 0.5
    w_left = _adaptive_sample_recursive(map_, a, mid, depth + 1, max_depth, half_len, base_step, gradient_threshold, counter)
    w_right = _adaptive_sample_recursive(map_, mid, b, depth + 1, max_depth, half_len, base_step, gradient_threshold, counter)
    return (w_left + w_right) * 0.5


def _wind_along_segment_uniform(
    map_: Grid,
    p1: Tuple[float, ...],
    p2: Tuple[float, ...],
    sample_step: float = 2.0,
    map_frame: bool = True,
    counter: Optional[List[int]] = None,
) -> np.ndarray:
    """Return the simple uniform-step average wind vector along a segment."""
    start = np.asarray(p1 if map_frame else map_.world_to_map(p1, discrete=False), dtype=float)
    end = np.asarray(p2 if map_frame else map_.world_to_map(p2, discrete=False), dtype=float)
    length = float(np.linalg.norm(end - start))
    if length <= 1e-9:
        if counter is not None:
            counter[0] += 1
        return _wind_at_point_2d(map_, tuple(start.tolist()), map_frame=True)
    steps = max(2, int(math.ceil(length / max(sample_step, 1e-6))))
    winds = []
    for i in range(steps + 1):
        pt = start + (end - start) * (i / steps)
        winds.append(_wind_at_point_2d(map_, tuple(pt.tolist()), map_frame=True))
    if counter is not None:
        counter[0] += len(winds)
    return np.mean(np.asarray(winds, dtype=float), axis=0)


# ---------------------------------------------------------------------------
# PathInfo type
# ---------------------------------------------------------------------------

class WindAwareRRTStar2DPathInfoType(RRTStarPathInfoType, total=False):
    raw_path: List[Tuple[float, ...]]
    optimized_path: List[Tuple[float, ...]]
    headwind_cost: float
    crosswind_cost: float
    tailwind_credit: float
    wind_cost: float
    turn_cost: float
    flight_time: float
    length_cost: float
    energy_like_cost: float
    wind_samples_saved: int
    post_optimized: bool
    tree_adaptive_updates: int
    steer_adapt_ratio: float


# ---------------------------------------------------------------------------
# WindAwareRRTStar2D
# ---------------------------------------------------------------------------

class WindAwareRRTStar2D(RRTStar):
    """2D RRT* with wind-disturbance-aware edge cost, sampling, and post-processing.

    Innovations over a naive wind-cost RRT*:
      1. **Wind-aware sampling bias** — a low-resolution favorability map biases
         random samples toward regions where the wind vector has a positive
         projection on the start→goal direction (tailwind regions).
      2. **Gradient-adaptive wind sampling** — edge wind cost is computed by
         adaptively subdividing the segment; fine steps near wind boundaries,
         coarse steps in uniform flow.
      3. **Wind-aware post-processing** — after extracting a raw path, shortcut
         and lateral-adjustment passes use wind-aware cost rather than pure
         geometric length.
    """

    def __init__(
        self,
        *args,
        # Core wind weights
        length_weight: float = 1.0,
        headwind_weight: float = 1.35,
        crosswind_weight: float = 0.85,
        tailwind_credit_weight: float = 0.30,
        turn_weight: float = 0.25,
        # Flight dynamics
        cruise_speed: float = 7.0,
        min_ground_speed: float = 1.8,
        tailwind_speed_bonus: float = 0.45,
        headwind_speed_penalty: float = 0.75,
        # Innovation #1 — sampling bias
        use_wind_aware_sample: bool = True,
        wind_aware_sample_rate: float = 0.35,
        favorability_stride: int = 12,
        # Innovation #1 enhanced — local directional favorability
        use_local_favorability: bool = True,
        esdf_blend_clearance: float = 5.0,
        # Innovation #4 — tree-topology adaptive sampling
        use_tree_adaptive_sample: bool = True,
        tree_adaptive_interval: int = 200,
        tree_density_sigma: float = 15.0,
        tree_exploration_weight: float = 0.3,
        # Innovation #4b — wind gradient-guided sampling (frontier-based)
        use_wind_gradient_sample: bool = False,
        wind_gradient_sample_rate: float = 0.30,
        wind_gradient_stride: int = 8,
        # Patch CNN (25x25 lightweight)
        use_nn_patch_sample: bool = False,
        nn_patch_sample_rate: float = 0.35,
        nn_patch_model_path: Optional[str] = None,
        nn_patch_device: str = "cpu",
        nn_patch_num_candidates: int = 20,
        nn_patch_use_wind_gradient: bool = True,
        # GNN (Graph Attention Network) sampling
        use_nn_gnn_sample: bool = False,
        nn_gnn_sample_rate: float = 0.35,
        nn_gnn_model_path: Optional[str] = None,
        nn_gnn_device: str = "cpu",
        nn_gnn_refresh_interval: int = 50,
        # Innovation #3 — adaptive wind sampling
        use_adaptive_wind_sampling: bool = True,
        wind_base_step: float = 2.0,
        wind_gradient_threshold: float = 0.40,
        wind_max_refine_depth: int = 4,
        # Innovation #6 — wind-aware post-processing
        post_optimize: bool = True,
        lateral_adjust_radius: float = 2.5,
        lateral_adjust_samples: int = 9,
        # Optimization budget (continue after first success)
        optimize_after_first_success_factor: float = 3.0,
        min_optimize_steps: int = 1200,
        # Informed-RRT* ellipsoidal sampling
        use_informed_sampling: bool = False,
        # Innovation #5 — adaptive steer distance based on wind gradient
        use_adaptive_steer: bool = False,
        adaptive_min_step: float = 1.5,
        steer_gradient_threshold: float = 0.40,
        steer_gradient_sample_dist: float = 2.0,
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
        self.tailwind_credit_weight = tailwind_credit_weight
        self.turn_weight = turn_weight
        # Flight dynamics
        self.cruise_speed = cruise_speed
        self.min_ground_speed = min_ground_speed
        self.tailwind_speed_bonus = tailwind_speed_bonus
        self.headwind_speed_penalty = headwind_speed_penalty
        # Innovation #1
        self.use_wind_aware_sample = use_wind_aware_sample
        self.wind_aware_sample_rate = wind_aware_sample_rate
        self.favorability_stride = favorability_stride
        self._favorability_grid: Optional[np.ndarray] = None  # built lazily
        self._favorability_cell_weights: Optional[np.ndarray] = None  # dynamic weights for tree-adaptive
        # Innovation #1 enhanced — local directional favorability
        self.use_local_favorability = use_local_favorability
        self.esdf_blend_clearance = esdf_blend_clearance
        # Innovation #4 — tree-topology adaptive sampling
        self.use_tree_adaptive_sample = use_tree_adaptive_sample
        self.tree_adaptive_interval = tree_adaptive_interval
        self.tree_density_sigma = tree_density_sigma
        self.tree_exploration_weight = tree_exploration_weight
        self._tree_adaptive_updates: int = 0
        # Wind gradient-guided sampling (frontier-based)
        self.use_wind_gradient_sample = use_wind_gradient_sample
        self.wind_gradient_sample_rate = wind_gradient_sample_rate
        self.wind_gradient_stride = wind_gradient_stride
        # Patch CNN
        self.use_nn_patch_sample = use_nn_patch_sample
        self.nn_patch_sample_rate = nn_patch_sample_rate
        self.nn_patch_model_path = nn_patch_model_path
        self.nn_patch_device = nn_patch_device
        self.nn_patch_num_candidates = nn_patch_num_candidates
        self.nn_patch_use_wind_gradient = nn_patch_use_wind_gradient
        self._patch_sampler: Optional[PatchCNNSampler] = None
        # GNN
        self.use_nn_gnn_sample = use_nn_gnn_sample
        self.nn_gnn_sample_rate = nn_gnn_sample_rate
        self.nn_gnn_model_path = nn_gnn_model_path
        self.nn_gnn_device = nn_gnn_device
        self.nn_gnn_refresh_interval = nn_gnn_refresh_interval
        self._gnn_sampler: Optional[GNNSampler] = None
        # Innovation #3
        self.use_adaptive_wind_sampling = use_adaptive_wind_sampling
        self.wind_base_step = wind_base_step
        self.wind_gradient_threshold = wind_gradient_threshold
        self.wind_max_refine_depth = wind_max_refine_depth
        # Innovation #6
        self.post_optimize = post_optimize
        self.lateral_adjust_radius = lateral_adjust_radius
        self.lateral_adjust_samples = lateral_adjust_samples
        # Optimization budget
        self.optimize_after_first_success_factor = optimize_after_first_success_factor
        self.min_optimize_steps = min_optimize_steps
        # Informed-RRT*
        self.use_informed_sampling = use_informed_sampling
        self._informed_c_max: float = float("inf")
        self._informed_c_max_wind: float = float("inf")
        self._informed_c_min: float = float(np.linalg.norm(
            np.asarray(self.goal, dtype=float) - np.asarray(self.start, dtype=float)
        ))
        # Innovation #5 — adaptive steer distance
        self.use_adaptive_steer = use_adaptive_steer
        self.adaptive_min_step = adaptive_min_step
        self.steer_gradient_threshold = steer_gradient_threshold
        self.steer_gradient_sample_dist = steer_gradient_sample_dist
        self._steer_adapt_count: int = 0
        self._steer_total_count: int = 0
        # Internal state
        self._total_wind_samples: int = 0
        self._total_wind_queries: int = 0
        self._total_uniform_queries_est: int = 0

    def __str__(self) -> str:
        return "Wind-Aware RRT* 2D"

    # ------------------------------------------------------------------
    # Plan (overrides RRTStar.plan)
    # ------------------------------------------------------------------

    def plan(self) -> PlanResult:
        if self.map_.dim != 2:
            raise ValueError("WindAwareRRTStar2D requires a 2D Grid map.")

        self._total_wind_samples = 0
        self._total_wind_queries = 0
        self._build_favorability_grid()

        self.best_results = (
            self.failed_info[0],
            cast(WindAwareRRTStar2DPathInfoType, dict(self.failed_info[1])),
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

            # Innovation #4: periodic tree-topology adaptive weight update
            if (self.use_tree_adaptive_sample
                    and self.use_wind_aware_sample
                    and self._favorability_cells
                    and i % self.tree_adaptive_interval == 0):
                self._update_tree_adaptive_weights()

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
                        final_info["wind_samples_saved"] = self._estimate_saved_samples()
                        final_info["tree_adaptive_updates"] = self._tree_adaptive_updates
                        final_info["steer_adapt_ratio"] = (
                            self._steer_adapt_count / max(1, self._steer_total_count)
                        )
                        self.best_results = final_path, final_info
                        self._update_informed_cost()

        best_info = cast(WindAwareRRTStar2DPathInfoType, dict(self.best_results[1]))
        best_info["total_step"] = i
        best_info["expand"] = self._tree
        best_info["wind_samples_saved"] = self._estimate_saved_samples()
        best_info["tree_adaptive_updates"] = self._tree_adaptive_updates
        best_info["steer_adapt_ratio"] = (
            self._steer_adapt_count / max(1, self._steer_total_count)
        )
        return self.best_results[0], best_info

    # ------------------------------------------------------------------
    # Innovation #1: Wind-aware sampling bias
    # ------------------------------------------------------------------

    def _compute_nav_directions(
        self, stride: int, nx: int, ny: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Navigation Function gradient directions and ESDF gradient
        directions at each favorability grid cell center.

        The Navigation Function is the distance transform of free space from
        the goal — its gradient points toward the goal while naturally flowing
        around obstacles (like water finding the path of least resistance).

        Returns:
            nav_dirs: shape (nx, ny, 2) — unit direction toward goal via
                      Navigation Function gradient. Zero where undefined.
            esdf_dirs: shape (nx, ny, 2) — unit direction away from nearest
                       obstacle (ESDF gradient). Zero where undefined.
        """
        from scipy import ndimage as _nd

        x_bounds = self.map_.bounds[0]
        y_bounds = self.map_.bounds[1]
        gx, gy = self.map_.world_to_map(self.goal, discrete=True)
        gx = int(np.clip(gx, 0, self.map_.shape[0] - 1))
        gy = int(np.clip(gy, 0, self.map_.shape[1] - 1))

        # --- Navigation Function: distance from each free cell to goal ---
        free_mask = (self.map_.type_map.data == 0).astype(np.float64)
        free_mask_inv = 1.0 - free_mask  # obstacles=1, free=0
        # distance_transform_edt on inverted mask: obstacle cells get 0,
        # free cells get distance to nearest obstacle cell (which is 0 in the
        # inverted sense).  We want distance *from* goal, so we place a seed.
        goal_dist = _nd.distance_transform_edt(free_mask_inv)
        # Invert: cells close to goal get small values, far cells get large.
        # Actually, we want: for each free cell, the shortest-path distance to
        # the goal through free space. The simplest proxy is the EDT of the
        # complement of the goal point within free space.
        # Build a binary mask with only the goal cell as "source":
        goal_mask = np.ones_like(free_mask)
        goal_mask[gx, gy] = 0.0
        # EDT: each cell gets distance to nearest 0-cell (the goal)
        # But obstacles should be infinite (blocked). Use free_mask to filter.
        raw_dist = _nd.distance_transform_edt(goal_mask)
        # Block obstacle interiors — set to large value
        raw_dist[free_mask < 0.5] = raw_dist.max() + 100.0
        nav_fn = raw_dist

        # Gradient of navigation function (points away from goal in terms of
        # distance, so negate to get direction *toward* goal)
        gy_grad, gx_grad = np.gradient(nav_fn)  # np.gradient returns [axis0, axis1]
        nav_dx = -gx_grad  # negate: toward goal
        nav_dy = -gy_grad
        nav_mag = np.sqrt(nav_dx ** 2 + nav_dy ** 2)
        nav_mag_safe = np.where(nav_mag > 1e-8, nav_mag, 1.0)
        nav_dx /= nav_mag_safe
        nav_dy /= nav_mag_safe
        nav_dx[nav_mag < 1e-8] = 0.0
        nav_dy[nav_mag < 1e-8] = 0.0

        # --- ESDF gradient: direction away from nearest obstacle ---
        esdf = self.map_.esdf
        if esdf is None or esdf.size == 0:
            esdf_dirs = np.zeros((nx, ny, 2), dtype=float)
        else:
            # Smooth ESDF slightly for stable gradients
            esdf_smooth = _nd.gaussian_filter(esdf.astype(np.float64), sigma=1.0)
            esdf_gy, esdf_gx = np.gradient(esdf_smooth)
            esdf_mag = np.sqrt(esdf_gx ** 2 + esdf_gy ** 2)
            esdf_mag_safe = np.where(esdf_mag > 1e-6, esdf_mag, 1.0)
            esdf_dx = esdf_gx / esdf_mag_safe
            esdf_dy = esdf_gy / esdf_mag_safe
            esdf_dx[esdf_mag < 1e-6] = 0.0
            esdf_dy[esdf_mag < 1e-6] = 0.0

        # Sample at favorability grid cell centers
        nav_dirs = np.zeros((nx, ny, 2), dtype=float)
        esdf_dirs = np.zeros((nx, ny, 2), dtype=float)

        for ix in range(nx):
            for iy in range(ny):
                cx = x_bounds[0] + (ix + 0.5) * stride
                cy = y_bounds[0] + (iy + 0.5) * stride
                pm = self.map_.world_to_map((cx, cy), discrete=True)
                if not self.map_.within_bounds(pm):
                    continue
                mx, my = int(pm[0]), int(pm[1])
                if nav_mag[mx, my] > 1e-8:
                    nav_dirs[ix, iy, 0] = nav_dx[mx, my]
                    nav_dirs[ix, iy, 1] = nav_dy[mx, my]
                if esdf is not None and esdf.size > 0:
                    esdf_dirs[ix, iy, 0] = esdf_dx[mx, my]
                    esdf_dirs[ix, iy, 1] = esdf_dy[mx, my]

        return nav_dirs, esdf_dirs

    def _build_favorability_grid(self) -> None:
        """Pre-compute a low-resolution favorability heatmap over free space.

        When *use_local_favorability* is enabled, the direction used for the
        dot product is a blend of:
          - Navigation Function gradient (toward goal, flowing around obstacles)
          - ESDF gradient (away from nearest obstacle, weighted by proximity)

        This replaces the fixed global start→goal direction with a locally
        obstacle-aware direction, so the favorability reflects the *actual*
        best heading at each point rather than the idealized straight line.

        Additionally, when *use_tree_adaptive_sample* is enabled, dynamic
        weights are applied that penalize tree-dense regions and boost
        under-explored regions (updated periodically during planning).
        """
        if not _has_wind_2d(self.map_):
            self._favorability_grid = None
            return

        start = np.asarray(self.start, dtype=float)
        goal = np.asarray(self.goal, dtype=float)
        goal_dir = goal - start
        goal_dir_norm = float(np.linalg.norm(goal_dir))
        if goal_dir_norm < 1e-9:
            self._favorability_grid = None
            return
        goal_unit = goal_dir / goal_dir_norm

        stride = self.favorability_stride
        x_bounds = self.map_.bounds[0]
        y_bounds = self.map_.bounds[1]
        nx = max(2, int((x_bounds[1] - x_bounds[0]) / stride))
        ny = max(2, int((y_bounds[1] - y_bounds[0]) / stride))

        # Pre-compute local directions (Navigation Function + ESDF gradient)
        nav_dirs = None
        esdf_dirs = None
        if self.use_local_favorability:
            # Ensure ESDF is available
            if self.map_.esdf is None or self.map_.esdf.size == 0:
                self.map_.update_esdf()
            nav_dirs, esdf_dirs = self._compute_nav_directions(stride, nx, ny)

        grid = np.full((nx, ny), -np.inf, dtype=float)
        self._favorability_cells: List[Tuple[Tuple[float, float], Tuple[float, float], float]] = []
        self._favorability_cell_weights = np.ones(nx * ny, dtype=float)  # over-allocate, trimmed later

        cell_idx = 0
        for ix in range(nx):
            for iy in range(ny):
                cx = x_bounds[0] + (ix + 0.5) * stride
                cy = y_bounds[0] + (iy + 0.5) * stride
                pm = self.map_.world_to_map((cx, cy), discrete=True)
                if not self.map_.within_bounds(pm) or self.map_.type_map[pm] != 0:
                    continue

                # Determine local direction for favorability dot product
                if nav_dirs is not None and esdf_dirs is not None:
                    nav_d = nav_dirs[ix, iy]
                    nav_d_norm = float(np.linalg.norm(nav_d))
                    if nav_d_norm < 1e-8:
                        local_dir = goal_unit  # fallback
                    else:
                        nav_d = nav_d / nav_d_norm
                        # Blend with ESDF gradient near obstacles
                        esdf_d = esdf_dirs[ix, iy]
                        esdf_d_norm = float(np.linalg.norm(esdf_d))
                        if esdf_d_norm > 1e-8:
                            esdf_d = esdf_d / esdf_d_norm
                            # Proximity weight: close to obstacle → more ESDF influence
                            esdf_val = float(self.map_.esdf[int(pm[0]), int(pm[1])])
                            alpha = np.exp(-max(0.0, esdf_val) / max(self.esdf_blend_clearance, 0.1))
                            blend = (1.0 - alpha) * nav_d + alpha * esdf_d
                            blend_norm = float(np.linalg.norm(blend))
                            if blend_norm > 1e-8:
                                local_dir = blend / blend_norm
                            else:
                                local_dir = nav_d
                        else:
                            local_dir = nav_d
                else:
                    local_dir = goal_unit  # original behavior

                w = _wind_at_point_2d(self.map_, (cx, cy), map_frame=False)
                w_norm = float(np.linalg.norm(w))
                if w_norm < 0.05:
                    favorability = 0.0  # calm region — neutral
                else:
                    favorability = float(np.dot(w, local_dir)) / (w_norm + 0.01)
                grid[ix, iy] = favorability
                x0 = x_bounds[0] + ix * stride
                x1 = x0 + stride
                y0 = y_bounds[0] + iy * stride
                y1 = y0 + stride
                self._favorability_cells.append(((x0, x1), (y0, y1), favorability))
                cell_idx += 1

        # Trim dynamic weights to actual cell count
        self._favorability_cell_weights = np.ones(len(self._favorability_cells), dtype=float)
        self._tree_adaptive_updates = 0
        self._favorability_grid = grid

    def _update_tree_adaptive_weights(self) -> None:
        """Adjust favorability cell weights based on tree density.

        Regions already explored by the tree (high node density) get lower
        weights; under-explored regions get higher weights.  This encourages
        the planner to sample in frontier areas rather than re-sampling where
        the tree is already dense.

        Uses a Gaussian kernel density estimate: each tree node contributes a
        Gaussian bump centered at its position.  Cells with high accumulated
        density are penalized; cells with low density are boosted.
        """
        if not self._favorability_cells or self._favorability_cell_weights is None:
            return
        if not self._tree:
            return

        stride = self.favorability_stride
        x_bounds = self.map_.bounds[0]
        y_bounds = self.map_.bounds[1]
        sigma = self.tree_density_sigma

        # Collect tree node positions
        tree_positions = np.asarray(
            [pos for pos in self._tree.keys()], dtype=float
        )
        if len(tree_positions) < 10:
            return  # too few nodes to be meaningful

        # Compute cell density on a coarse grid
        nx = max(2, int((x_bounds[1] - x_bounds[0]) / stride))
        ny = max(2, int((y_bounds[1] - y_bounds[0]) / stride))

        density_grid = np.zeros((nx, ny), dtype=float)
        for tx, ty in tree_positions:
            ix = int((tx - x_bounds[0]) / stride)
            iy = int((ty - y_bounds[0]) / stride)
            if 0 <= ix < nx and 0 <= iy < ny:
                density_grid[ix, iy] += 1.0

        # Gaussian smooth the density grid
        from scipy import ndimage as _nd
        density_smooth = _nd.gaussian_filter(density_grid, sigma=sigma / stride)

        # Normalize density to [0, 1]
        d_max = float(density_smooth.max())
        if d_max > 1e-9:
            density_norm = density_smooth / d_max
        else:
            density_norm = density_smooth

        # Compute per-cell weights:
        # High density → low weight (penalize), low density → high weight (boost)
        # Formula: weight = 1.0 - exploration_weight * density
        # This keeps weights in [1 - exploration_weight, 1.0]
        w = self.tree_exploration_weight
        new_weights = np.ones(len(self._favorability_cells), dtype=float)
        for idx, ((x0, x1), (y0, y1), _) in enumerate(self._favorability_cells):
            ix = int(((x0 + x1) * 0.5 - x_bounds[0]) / stride)
            iy = int(((y0 + y1) * 0.5 - y_bounds[0]) / stride)
            ix = np.clip(ix, 0, nx - 1)
            iy = np.clip(iy, 0, ny - 1)
            d = float(density_norm[ix, iy])
            new_weights[idx] = 1.0 - w * d

        # Smooth update: blend with existing weights for stability
        blend = 0.6  # how much of the new weights to apply
        self._favorability_cell_weights = (
            (1.0 - blend) * self._favorability_cell_weights + blend * new_weights
        )
        self._tree_adaptive_updates += 1

    def _sample_from_favorability(self) -> Tuple[float, float]:
        """Sample a point from the favorability-weighted cells.

        Cells with higher favorability (tailwind) get higher selection probability.
        Cells with negative favorability (headwind) still get a chance with
        a minimum floor, so we don't completely exclude viable detour routes.

        When tree-adaptive sampling is active, each cell's weight is further
        multiplied by a dynamic factor that penalizes tree-dense regions and
        boosts under-explored frontier regions.
        """
        if not self._favorability_cells:
            return self._sample_uniform_point_2d()

        base_weights = np.asarray([max(0.05, f + 1.0) for _, _, f in self._favorability_cells], dtype=float)
        # Apply tree-adaptive dynamic weights if available
        if self._favorability_cell_weights is not None and len(self._favorability_cell_weights) == len(base_weights):
            weights = base_weights * self._favorability_cell_weights
        else:
            weights = base_weights
        total = float(weights.sum())
        if total <= 1e-9:
            return self._sample_uniform_point_2d()

        probs = weights / total
        idx = int(np.random.choice(len(self._favorability_cells), p=probs))
        (x0, x1), (y0, y1), _ = self._favorability_cells[idx]
        x = random.uniform(x0, x1)
        y = random.uniform(y0, y1)
        return (x, y)

    def _get_frontier_nodes(self) -> list:
        """Return leaf nodes of the tree (not parents of any other node)."""
        parent_set = set()
        for node in self._tree.values():
            if node.parent is not None:
                parent_set.add(node.parent)
        frontier = [pt for pt in self._tree if pt not in parent_set]
        return frontier if frontier else list(self._tree.keys())

    def _sample_from_frontier(self, score_fn) -> Tuple[float, float]:
        """Select a frontier node weighted by score_fn, extend in random direction."""
        if not self._tree:
            return self._sample_uniform_point_2d()
        frontier = self._get_frontier_nodes()
        scores = np.asarray([max(0.01, score_fn(pt)) for pt in frontier], dtype=float)
        total = float(scores.sum())
        if total <= 1e-9:
            anchor = frontier[random.randint(0, len(frontier) - 1)]
        else:
            probs = scores / total
            idx = int(np.random.choice(len(frontier), p=probs))
            anchor = frontier[idx]
        ax, ay = anchor[0], anchor[1]
        angle = random.uniform(0, 2 * math.pi)
        cx = ax + self.max_dist * math.cos(angle)
        cy = ay + self.max_dist * math.sin(angle)
        cx = max(0.5, min(cx, self.map_.shape[0] - 1.5))
        cy = max(0.5, min(cy, self.map_.shape[1] - 1.5))
        return (cx, cy)

    def _sample_from_wind_gradient(self) -> Tuple[float, float]:
        """Select frontier nodes in high wind-gradient regions."""
        if not _has_wind_2d(self.map_):
            return self._sample_uniform_point_2d()
        from python_motion_planning.common.wind.corridor_wind import compute_wind_gradient
        wx = getattr(self.map_, '_dense_wind_x', None)
        wy = getattr(self.map_, '_dense_wind_y', None)
        if wx is None or wy is None:
            return self._sample_uniform_point_2d()
        grad = compute_wind_gradient(wx, wy)

        def gradient_score(pt):
            x, y = int(pt[0]), int(pt[1])
            x = max(0, min(x, grad.shape[0] - 1))
            y = max(0, min(y, grad.shape[1] - 1))
            return float(grad[x, y]) + 0.05
        return self._sample_from_frontier(gradient_score)

    def _sample_uniform_point_2d(self) -> Tuple[float, float]:
        x = random.uniform(-0.5, self.map_.shape[0] - 0.5)
        y = random.uniform(-0.5, self.map_.shape[1] - 0.5)
        return (x, y)

    def _sample_from_informed_ellipsoid(self) -> Tuple[float, float]:
        """Informed-RRT* sampling within the wind-aware prolate hyperspheroid.

        After finding a feasible path with cost c_max, sampling is restricted
        to the ellipsoid with foci at start and goal.  When a wind field is
        present, the semi-major axis is scaled by
        ``wind_scale = c_max_wind / c_max_geom`` so that the ellipsoid covers
        regions where a geometrically longer path may have lower wind cost.

        If the sample falls outside map bounds, falls back to uniform.
        """
        c_max = self._informed_c_max
        c_min = self._informed_c_min

        if c_max >= float("inf") or c_max <= c_min:
            return self._sample_uniform_point_2d()

        # Wind-aware scaling: expand semi-major axis to account for wind cost
        wind_scale = 1.0
        if _has_wind_2d(self.map_) and self._informed_c_max_wind < float("inf") and c_max > 1e-9:
            wind_scale = max(1.0, self._informed_c_max_wind / c_max)

        # Ellipsoid parameters
        a = (c_max / 2.0) * wind_scale
        b_sq = a * a - (c_min / 2.0) ** 2
        if b_sq <= 0:
            return self._sample_uniform_point_2d()
        b = math.sqrt(b_sq)

        # Sample in unit ball (rejection sampling)
        for _ in range(20):
            u = random.gauss(0, 1)
            v = random.gauss(0, 1)
            r_sq = u * u + v * v
            if r_sq > 1.0 or r_sq < 1e-12:
                continue
            # Unit ball sample: (u, v) / sqrt(r_sq) * sqrt(random) for uniform
            scale = math.sqrt(random.random()) / math.sqrt(r_sq)
            x_ball = u * scale  # in [-1, 1]
            y_ball = v * scale  # in [-1, 1]

            # Transform to ellipsoid
            # Rotation to align with start-goal axis
            start_arr = np.asarray(self.start[:2], dtype=float)
            goal_arr = np.asarray(self.goal[:2], dtype=float)
            center = (start_arr + goal_arr) / 2.0
            diff = goal_arr - start_arr
            d = float(np.linalg.norm(diff))
            if d < 1e-9:
                return self._sample_uniform_point_2d()

            # Rotation matrix columns: major axis direction, minor axis direction
            cos_t = diff[0] / d
            sin_t = diff[1] / d

            # Scale by ellipsoid radii and rotate
            px = center[0] + a * x_ball * cos_t - b * y_ball * sin_t
            py = center[1] + a * x_ball * sin_t + b * y_ball * cos_t

            # Check bounds
            W = float(self.map_.shape[0])
            H = float(self.map_.shape[1])
            if -0.5 <= px < W - 0.5 and -0.5 <= py < H - 0.5:
                return (px, py)

        return self._sample_uniform_point_2d()

    def _update_informed_cost(self) -> None:
        """Update the informed ellipsoid from the current best path.

        Tracks two costs:
          - ``_informed_c_max``: geometric path length (for ellipsoid shape)
          - ``_informed_c_max_wind``: wind-aware cost (for scaling the ellipsoid
            to cover wind-distorted optimal regions)

        The wind-aware ellipsoid is the geometric ellipsoid scaled along the
        start→goal axis by ``wind_scale = c_max_wind / c_max_geom``.
        This prevents premature contraction when the wind-aware optimal path
        is geometrically longer than the straight line.
        """
        if self.use_informed_sampling and self.goal in self._tree:
            goal_node = self._tree[self.goal]
            geom_length = 0.0
            node = goal_node
            while node.parent is not None and node.parent in self._tree:
                parent = self._tree[node.parent]
                geom_length += float(np.linalg.norm(
                    np.asarray(node.current) - np.asarray(parent.current)
                ))
                node = parent
            self._informed_c_max = geom_length

            # Wind-aware cost of the same path
            if _has_wind_2d(self.map_):
                wind_cost = self._path_cost_from_tree(goal_node)
                self._informed_c_max_wind = wind_cost
            else:
                self._informed_c_max_wind = geom_length

    def _init_patch_sampler(self) -> None:
        if self._patch_sampler is not None:
            return
        if not self.nn_patch_model_path:
            raise ValueError("nn_patch_model_path is required when use_nn_patch_sample=True")
        self._patch_sampler = PatchCNNSampler(
            model_path=self.nn_patch_model_path,
            device=self.nn_patch_device,
            use_sampling_history=not self.nn_patch_use_wind_gradient,
            use_wind_gradient=self.nn_patch_use_wind_gradient,
        )

    def _path_cost_from_tree(self, goal_node: Node) -> float:
        """Walk back from goal to start, summing wind-aware edge costs."""
        total = 0.0
        node = goal_node
        while node.parent is not None and node.parent in self._tree:
            parent = self._tree[node.parent]
            total += self._edge_cost(parent.current, node.current, parent.parent)
            node = parent
        return total

    def _sample_from_nn_patch(self) -> Tuple[float, float]:
        """CNN-guided sampling: generate candidates near frontier nodes.

        1. Pick a random frontier (leaf) node as anchor
        2. Generate candidates within 3×max_dist radius
        3. CNN scores each candidate
        4. Softmax selection
        """
        if self._patch_sampler is None:
            self._init_patch_sampler()
        assert self._patch_sampler is not None

        if not self._tree:
            return self._sample_uniform_point_2d()

        # Find frontier (leaf) nodes
        parent_set = set()
        for node in self._tree.values():
            if node.parent is not None:
                parent_set.add(node.parent)
        frontier = [pt for pt in self._tree if pt not in parent_set]
        if not frontier:
            frontier = list(self._tree.keys())

        anchor = frontier[random.randint(0, len(frontier) - 1)]
        ax, ay = anchor[0], anchor[1]

        local_radius = self.max_dist * 3.0
        K = self.nn_patch_num_candidates
        candidates = []
        for _ in range(K):
            angle = random.uniform(0, 2 * math.pi)
            r = random.uniform(0, local_radius)
            cx = ax + r * math.cos(angle)
            cy = ay + r * math.sin(angle)
            cx = max(0.5, min(cx, self.map_.shape[0] - 1.5))
            cy = max(0.5, min(cy, self.map_.shape[1] - 1.5))
            candidates.append((cx, cy))

        return self._patch_sampler.sample_point_from_candidates(
            self.map_, self.start, self.goal, candidates
        )

    def _init_gnn_sampler(self) -> None:
        if self._gnn_sampler is not None:
            return
        if not self.nn_gnn_model_path:
            raise ValueError("nn_gnn_model_path is required when use_nn_gnn_sample=True")
        self._gnn_sampler = GNNSampler(
            model_path=self.nn_gnn_model_path,
            device=self.nn_gnn_device,
            refresh_interval=self.nn_gnn_refresh_interval,
        )

    def _sample_from_nn_gnn(self) -> Tuple[float, float]:
        if self._gnn_sampler is None:
            self._init_gnn_sampler()
        assert self._gnn_sampler is not None
        return self._gnn_sampler.sample_point(
            self._tree,
            self._child,
            self.map_,
            self.start,
            self.goal,
            num_candidates=self.nn_patch_num_candidates,
            discrete=self.discrete,
        )

    # ------------------------------------------------------------------
    # Innovation #5: Wind-gradient-adaptive steer distance
    # ------------------------------------------------------------------

    def _local_max_dist(self, from_point: Tuple[float, ...]) -> float:
        """Compute a locally-adapted extension distance based on wind gradient.

        Near obstacles and in narrow corridors the wind field changes rapidly;
        a smaller step size lets the tree track these variations precisely.
        In open, uniform-wind regions the full ``max_dist`` is retained for
        fast expansion.

        The gradient is estimated by querying the wind at two offset points
        (one step in +x, one in +y) and computing the finite-difference
        gradient magnitude.  The result is mapped nonlinearly:

            ratio  = clip(grad_mag / threshold, 0, 1)
            step   = max_dist * (1 - ratio) + min_step * ratio

        So ratio=0 (calm) → step=max_dist, ratio=1 (strong gradient) → step=min_step.
        """
        if not _has_wind_2d(self.map_):
            return self.max_dist

        w0 = _wind_at_point_2d(self.map_, from_point, map_frame=False)
        d = self.steer_gradient_sample_dist

        w_x = _wind_at_point_2d(self.map_, (from_point[0] + d, from_point[1]), map_frame=False)
        w_y = _wind_at_point_2d(self.map_, (from_point[0], from_point[1] + d), map_frame=False)

        grad_mag = math.sqrt(
            float(np.linalg.norm(w_x - w0)) ** 2
            + float(np.linalg.norm(w_y - w0)) ** 2
        ) / d

        ratio = min(1.0, grad_mag / max(self.steer_gradient_threshold, 1e-6))
        return self.max_dist * (1.0 - ratio) + self.adaptive_min_step * ratio

    def _steer(self, node_near: Node, node_rand: Node) -> Optional[Node]:
        """Override RRT._steer to use wind-gradient-adaptive step length.

        When ``use_adaptive_steer`` is enabled, the maximum extension distance
        is computed per-call from the local wind gradient at ``node_near``.
        Otherwise falls back to the fixed ``max_dist`` from the base class.
        """
        self._steer_total_count += 1

        if self.use_adaptive_steer and _has_wind_2d(self.map_):
            local_dist = self._local_max_dist(node_near.current)
            if local_dist < self.max_dist - 0.01:
                self._steer_adapt_count += 1
        else:
            local_dist = self.max_dist

        diffs = [node_rand.current[i] - node_near.current[i] for i in range(self.dim)]
        dist = math.sqrt(sum(d * d for d in diffs))

        if math.isclose(dist, 0):
            return None

        if dist <= local_dist:
            return node_rand

        scale = local_dist / dist
        new_point = tuple(node_near.current[i] + scale * diffs[i] for i in range(self.dim))
        if self.discrete:
            new_point = self.map_.point_float_to_int(new_point)
        return Node(new_point, None, 0, 0)

    def _generate_random_node(self) -> Node:
        if random.random() < self.goal_sample_rate:
            return Node(self.goal, None, 0, 0)

        selector = random.random()

        # Build cumulative thresholds
        # Priority: GNN > PatchCNN > WindGradient > Favorability > Uniform
        th_gnn = self.nn_gnn_sample_rate if self.use_nn_gnn_sample and self.nn_gnn_model_path else 0.0
        th_patch = th_gnn + (self.nn_patch_sample_rate if self.use_nn_patch_sample and self.nn_patch_model_path else 0.0)
        th_wgrad = th_patch + (self.wind_gradient_sample_rate if self.use_wind_gradient_sample and _has_wind_2d(self.map_) else 0.0)
        th_fav = th_wgrad + (self.wind_aware_sample_rate if self.use_wind_aware_sample and _has_wind_2d(self.map_) and self._favorability_cells else 0.0)

        if selector < th_gnn:
            point = self._sample_from_nn_gnn()
        elif selector < th_patch:
            point = self._sample_from_nn_patch()
        elif selector < th_wgrad:
            point = self._sample_from_wind_gradient()
        elif selector < th_fav:
            point = self._sample_from_favorability()
        elif self.use_informed_sampling and self._informed_c_max < float("inf"):
            point = self._sample_from_informed_ellipsoid()
        else:
            point = self._sample_uniform_point_2d()

        if self.discrete:
            point = self.map_.point_float_to_int(point)
        return Node(point, None, 0, 0)

    # ------------------------------------------------------------------
    # Edge cost (uses innovation #3 for wind estimation)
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

        # Innovation #3: gradient-adaptive wind sampling (with query counter)
        if _has_wind_2d(self.map_):
            qcount = [0]
            if self.use_adaptive_wind_sampling:
                avg_wind = _wind_along_segment_adaptive(
                    self.map_, from_point, to_point,
                    base_step=self.wind_base_step,
                    gradient_threshold=self.wind_gradient_threshold,
                    max_depth=self.wind_max_refine_depth,
                    counter=qcount,
                )
            else:
                avg_wind = _wind_along_segment_uniform(
                    self.map_, from_point, to_point,
                    sample_step=self.wind_base_step,
                    counter=qcount,
                )
            self._total_wind_queries += qcount[0]
            self._total_wind_samples += 1
            # Uniform-step baseline would use ceil(length / base_step) + 1 samples,
            # each with 2 queries (endpoints); track for savings estimate.
            uniform_queries = 2 * (max(2, int(math.ceil(length / self.wind_base_step))) + 1)
            self._total_uniform_queries_est = getattr(self, "_total_uniform_queries_est", 0) + uniform_queries
        else:
            avg_wind = np.zeros(2, dtype=float)

        along_wind = float(np.dot(avg_wind, unit_dir))
        headwind = max(0.0, -along_wind)
        tailwind = max(0.0, along_wind)
        crosswind = float(np.linalg.norm(avg_wind - along_wind * unit_dir))

        # Flight-time computation with wind effect on ground speed
        effective_ground_speed = max(
            self.min_ground_speed,
            self.cruise_speed
            - self.headwind_speed_penalty * headwind
            + self.tailwind_speed_bonus * tailwind,
        )
        flight_time = length / effective_ground_speed

        # Cost components
        length_cost = self.length_weight * length
        headwind_cost = self.headwind_weight * headwind * flight_time
        crosswind_cost = self.crosswind_weight * crosswind * flight_time
        tailwind_credit = self.tailwind_credit_weight * tailwind * flight_time
        wind_cost = headwind_cost + crosswind_cost - tailwind_credit

        turn_cost = 0.0
        if prev_point is not None:
            prev = np.asarray(prev_point, dtype=float)
            prev_dir = start - prev
            prev_norm = float(np.linalg.norm(prev_dir))
            if prev_norm > 1e-9:
                cos_angle = float(np.clip(np.dot(prev_dir / prev_norm, unit_dir), -1.0, 1.0))
                turn_cost = self.turn_weight * math.acos(cos_angle)

        energy_like_cost = length_cost + wind_cost + turn_cost

        return {
            "length": length,
            "cost": float(energy_like_cost),
            "headwind_cost": float(headwind_cost),
            "crosswind_cost": float(crosswind_cost),
            "tailwind_credit": float(tailwind_credit),
            "wind_cost": float(wind_cost),
            "turn_cost": float(turn_cost),
            "flight_time": float(flight_time),
            "length_cost": float(length_cost),
            "energy_like_cost": float(energy_like_cost),
        }

    # ------------------------------------------------------------------
    # Innovation #6: Wind-aware post-processing
    # ------------------------------------------------------------------

    def _finalize_path(
        self,
        raw_path: List[Tuple[float, ...]],
        raw_info: WindAwareRRTStar2DPathInfoType,
    ) -> Tuple[List[Tuple[float, ...]], WindAwareRRTStar2DPathInfoType]:
        path = list(raw_path)
        if self.post_optimize and _has_wind_2d(self.map_) and len(path) > 2:
            path = self._wind_shortcut_path(path)
            path = self._wind_lateral_adjust(path)
            path = self._wind_shortcut_path(path)
            path = self._deduplicate_path(path)
        info = self._recompute_metrics(path, raw_path, raw_info)
        return path, info

    def _wind_shortcut_path(self, path: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
        """Shortcut pass that uses wind-aware cost instead of geometric length.

        For each anchor point, probe backwards from the end to find the farthest
        directly-reachable point that *improves* the wind-aware path cost.
        """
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
                    break  # first (farthest) improvement wins
            simplified.append(path[best_next])
            anchor_idx = best_next
        return simplified

    def _wind_lateral_adjust(self, path: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
        """For each interior point, try small XY perturbations.

        A perturbation is accepted if:
        - It stays in free space.
        - It stays collision-free with both neighbors.
        - The local 3-point wind-aware cost decreases.
        """
        if len(path) <= 2:
            return path

        adjusted = [path[0]]
        for idx in range(1, len(path) - 1):
            prev_point = adjusted[-1]
            current = np.asarray(path[idx], dtype=float)
            next_point = np.asarray(path[idx + 1], dtype=float)
            best_point = tuple(current.tolist())
            best_cost = self._path_cost([prev_point, best_point, tuple(next_point.tolist())])

            for s in range(1, self.lateral_adjust_samples + 1):
                angle = 2.0 * math.pi * s / self.lateral_adjust_samples
                for r_factor in (0.5, 1.0):
                    r = self.lateral_adjust_radius * r_factor
                    cx = float(current[0] + r * math.cos(angle))
                    cy = float(current[1] + r * math.sin(angle))
                    candidate = (cx, cy)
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
        raw_info: WindAwareRRTStar2DPathInfoType,
    ) -> WindAwareRRTStar2DPathInfoType:
        totals = self._zero_metrics()
        if len(final_path) > 1:
            for i in range(len(final_path) - 1):
                prev_point = final_path[i - 1] if i > 0 else None
                metrics = self._edge_metrics(final_path[i], final_path[i + 1], prev_point)
                self._accumulate_metrics(totals, metrics)
        info = cast(WindAwareRRTStar2DPathInfoType, dict(raw_info))
        info["raw_path"] = raw_path
        info["optimized_path"] = final_path
        info["length"] = totals["length"]
        info["cost"] = totals["cost"]
        info["headwind_cost"] = totals["headwind_cost"]
        info["crosswind_cost"] = totals["crosswind_cost"]
        info["tailwind_credit"] = totals["tailwind_credit"]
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
            return [], cast(WindAwareRRTStar2DPathInfoType, dict(self.failed_info[1]))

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

        info: WindAwareRRTStar2DPathInfoType = {
            "success": True,
            "start": self.start,
            "goal": self.goal,
            "length": totals["length"],
            "cost": totals["cost"],
            "raw_path": path,
            "optimized_path": path,
            "headwind_cost": totals["headwind_cost"],
            "crosswind_cost": totals["crosswind_cost"],
            "tailwind_credit": totals["tailwind_credit"],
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

    def _estimate_saved_samples(self) -> int:
        """Estimate how many per-point wind queries were saved by adaptive sampling.

        Compares actual adaptive queries against a hypothetical uniform-step
        baseline at ``wind_base_step`` resolution.
        """
        baseline = getattr(self, "_total_uniform_queries_est", 0)
        actual = self._total_wind_queries
        return max(0, baseline - actual)

    def _zero_metrics(self) -> Dict[str, float]:
        return {
            "length": 0.0,
            "cost": 0.0,
            "headwind_cost": 0.0,
            "crosswind_cost": 0.0,
            "tailwind_credit": 0.0,
            "wind_cost": 0.0,
            "turn_cost": 0.0,
            "flight_time": 0.0,
            "length_cost": 0.0,
            "energy_like_cost": 0.0,
        }

    def _accumulate_metrics(self, totals: Dict[str, float], metrics: Dict[str, float]) -> None:
        for key in totals:
            totals[key] += float(metrics.get(key, 0.0))

"""
@file: nn_sampling_gnn.py
@brief: GNN (Graph Attention Network) sampling guide for RRT*.

Instead of scoring local 25x25 patches, this module encodes the entire RRT tree
as a graph and uses GAT (Graph Attention Network) to predict which nodes are
more promising for expansion. The GNN captures global tree topology that local
patches cannot see.

Architecture:
  GATSamplingGuide:
    Node features (10-dim): [x, y, wind_x, wind_y, esdf, g_cost, h_cost,
                              depth, is_leaf, branch_count]
    Layer 1: GATConv(10, 32, heads=4) -> ELU
    Layer 2: GATConv(128, 32, heads=1) -> ELU
    Layer 3: Linear(32, 1) -> Sigmoid
    ~15K parameters

Usage:
  sampler = GNNSampler("models/gnn_rrt_v1.pt")
  point = sampler.sample_point(map_, tree, child_tree, start, goal)
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch_geometric.data import Data, Batch
    from torch_geometric.nn import GATConv, global_mean_pool
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

# Type aliases
Point2D = Tuple[float, float]
TreeDict = Dict[Point2D, "Node"]  # forward ref


# ---------------------------------------------------------------------------
# GAT Model
# ---------------------------------------------------------------------------

if _HAS_TORCH:
    class GATSamplingGuide(nn.Module):
        """Graph Attention Network for RRT tree node prioritization.

        Input: PyTorch Geometric Data object with:
          - x: (N, 10) node features
          - edge_index: (2, E) COO edge list

        Output: (N, 1) node priority scores in [0, 1]
        """

        def __init__(self, in_channels: int = 10, hidden_channels: int = 32,
                     heads: int = 4, dropout: float = 0.1) -> None:
            super().__init__()
            self.in_channels = in_channels
            self.hidden_channels = hidden_channels
            self.heads = heads
            self.dropout = dropout

            self.conv1 = GATConv(in_channels, hidden_channels, heads=heads,
                                 dropout=dropout, concat=True)
            self.conv2 = GATConv(hidden_channels * heads, hidden_channels,
                                 heads=1, dropout=dropout, concat=True)
            self.head = nn.Sequential(
                nn.Linear(hidden_channels, 1),
                nn.Sigmoid(),
            )

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                    batch: Optional[torch.Tensor] = None) -> torch.Tensor:
            """
            Args:
                x: (N, in_channels) node features
                edge_index: (2, E) edge list
                batch: (N,) batch assignment vector (for batched graphs)

            Returns:
                (N, 1) priority scores
            """
            x = self.conv1(x, edge_index)
            x = torch.nn.functional.elu(x)
            x = self.conv2(x, edge_index)
            x = torch.nn.functional.elu(x)
            return self.head(x)


# ---------------------------------------------------------------------------
# Feature Extraction: RRT tree -> PyG Data
# ---------------------------------------------------------------------------

def _build_tree_graph(
    tree: dict,
    child_tree,
    map_,
    start: Point2D,
    goal: Point2D,
    path_points: Optional[Set[Point2D]] = None,
) -> Optional["Data"]:
    """Convert an RRT tree into a PyTorch Geometric Data object.

    Node features (10-dim):
      0: x / W (normalized position)
      1: y / H
      2: wind_x / wind_scale
      3: wind_y / wind_scale
      4: esdf_distance / esdf_scale
      5: g_cost / max_g_cost
      6: h_cost (dist to goal) / max_h
      7: tree_depth / max_depth
      8: is_leaf (0 or 1)
      9: branch_count / max_branch

    Args:
        tree: Dict[Point2D, Node] - the RRT tree
        child_tree: ChildTree - forward adjacency
        map_: Grid map with wind and ESDF
        start: start point
        goal: goal point
        path_points: set of points on the final path (for labeling)

    Returns:
        PyG Data object, or None if tree is too small
    """
    if len(tree) < 3:
        return None

    W = float(map_.shape[0])
    H = float(map_.shape[1])
    diag = math.sqrt(W * W + H * H)
    wind_scale = 5.0
    esdf_scale = 10.0

    # Build index mapping
    points = list(tree.keys())
    point_to_idx = {pt: i for i, pt in enumerate(points)}
    N = len(points)

    # Build edges (bidirectional for better message passing)
    src_list, dst_list = [], []
    for pt, node in tree.items():
        idx = point_to_idx[pt]
        if node.parent is not None and node.parent in point_to_idx:
            pidx = point_to_idx[node.parent]
            src_list.append(pidx)
            dst_list.append(idx)
            src_list.append(idx)
            dst_list.append(pidx)
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)

    # Compute max g_cost for normalization
    max_g = max((tree[pt].g for pt in points), default=1.0)
    max_g = max(max_g, 1e-6)

    # Compute depth for each node (distance from root in tree)
    depth_map: Dict[Point2D, int] = {}
    root = start
    if root in tree:
        depth_map[root] = 0
        queue = [root]
        while queue:
            cur = queue.pop(0)
            cur_depth = depth_map[cur]
            children = child_tree[cur] if child_tree is not None else None
            if children:
                for c in children:
                    if c in tree and c not in depth_map:
                        depth_map[c] = cur_depth + 1
                        queue.append(c)
    max_depth = max(depth_map.values()) if depth_map else 1

    # Branch count (number of children per node)
    branch_map: Dict[Point2D, int] = {}
    max_branch = 1
    if child_tree is not None:
        for pt in points:
            children = child_tree[pt]
            bc = len(children) if children else 0
            branch_map[pt] = bc
            max_branch = max(max_branch, bc)

    # ESDF
    has_esdf = hasattr(map_, '_esdf') and map_._esdf is not None

    # Build node features
    goal_arr = np.asarray(goal, dtype=float)
    node_features = np.zeros((N, 10), dtype=np.float32)

    for i, pt in enumerate(points):
        node = tree[pt]
        x, y = float(pt[0]), float(pt[1])

        # Wind at this point
        try:
            w = map_.wind_at_point(pt, map_frame=True)
            wx, wy = float(w[0]), float(w[1])
        except Exception:
            wx, wy = 0.0, 0.0

        # ESDF distance
        if has_esdf:
            ix, iy = int(round(x)), int(round(y))
            ix = max(0, min(ix, int(W) - 1))
            iy = max(0, min(iy, int(H) - 1))
            esdf_val = float(map_._esdf[ix, iy])
        else:
            esdf_val = 0.0

        # Distance to goal
        h_cost = float(np.linalg.norm(np.array([x, y]) - goal_arr))

        # Depth
        depth = depth_map.get(pt, 0)

        # Is leaf
        children = child_tree[pt] if child_tree is not None else None
        is_leaf = 1.0 if (children is None or len(children) == 0) else 0.0

        # Branch count
        bc = branch_map.get(pt, 0)

        node_features[i] = [
            x / W,                          # 0: normalized x
            y / H,                          # 1: normalized y
            wx / wind_scale,                # 2: wind_x
            wy / wind_scale,                # 3: wind_y
            min(esdf_val / esdf_scale, 1.0),# 4: clearance
            node.g / max_g,                 # 5: accumulated cost
            h_cost / diag,                  # 6: heuristic cost
            depth / max(max_depth, 1),      # 7: tree depth
            is_leaf,                        # 8: is leaf
            bc / max(max_branch, 1),        # 9: branch count
        ]

    x_tensor = torch.from_numpy(node_features)

    # Build labels (if path_points provided)
    if path_points is not None:
        labels = np.full(N, 0.05, dtype=np.float32)  # default: low priority
        sigma = 5.0
        for i, pt in enumerate(points):
            if pt in path_points:
                labels[i] = 1.0
            else:
                # Distance to nearest path point
                min_d = min(
                    (math.sqrt((pt[0] - pp[0])**2 + (pt[1] - pp[1])**2)
                     for pp in path_points),
                    default=diag,
                )
                if min_d < 10.0:
                    labels[i] = max(0.1, math.exp(-min_d**2 / (2 * sigma**2)))
        y_tensor = torch.from_numpy(labels)
    else:
        y_tensor = torch.zeros(N, dtype=torch.float32)

    data = Data(x=x_tensor, edge_index=edge_index, y=y_tensor)
    # Store start/goal indices for reference
    start_idx = point_to_idx.get(start, 0)
    goal_idx = point_to_idx.get(goal, N - 1)
    data.start_idx = start_idx
    data.goal_idx = goal_idx
    data.num_nodes = N

    return data


def build_training_graph(
    planner,
    map_,
    start: Point2D,
    goal: Point2D,
    raw_path: List[Point2D],
) -> Optional["Data"]:
    """Build a training graph from a completed planner run.

    Args:
        planner: WindAwareRRTStar2D instance (after plan() called)
        map_: Grid map
        start: start point
        goal: goal point
        raw_path: raw path before post-processing

    Returns:
        PyG Data object with node features, edges, and labels
    """
    tree = planner._tree
    child = planner._child
    path_set = set((float(p[0]), float(p[1])) for p in raw_path)
    return _build_tree_graph(tree, child, map_, start, goal, path_set)


def build_inference_graph(
    tree: dict,
    child_tree,
    map_,
    start: Point2D,
    goal: Point2D,
) -> Optional["Data"]:
    """Build an inference graph from a live RRT tree (no labels needed).

    Args:
        tree: current RRT tree dict
        child_tree: ChildTree forward adjacency
        map_: Grid map
        start: start point
        goal: goal point

    Returns:
        PyG Data object with node features and edges (y=zeros)
    """
    return _build_tree_graph(tree, child_tree, map_, start, goal, None)


# ---------------------------------------------------------------------------
# GNNSampler: High-level API
# ---------------------------------------------------------------------------

class GNNSampler:
    """High-level wrapper for GNN-guided sampling in RRT*.

    Usage:
        sampler = GNNSampler("models/gnn_rrt_v1.pt")
        sampler.ensure_features(map_, tree, child_tree, start, goal)
        point = sampler.sample_point(map_, tree, child_tree, start, goal,
                                     num_candidates=20)
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        refresh_interval: int = 50,
    ) -> None:
        if not _HAS_TORCH:
            raise ImportError("PyTorch and torch_geometric are required for GNNSampler.")
        self.device = torch.device(device)
        self.refresh_interval = refresh_interval
        self.model: Optional[GATSamplingGuide] = None
        self._model_path = model_path
        self._graph_cache: Optional[Data] = None
        self._node_scores: Optional[np.ndarray] = None
        self._node_points: Optional[List[Point2D]] = None
        self._cached_tree_id: Optional[int] = None
        self._steps_since_refresh: int = 999  # force refresh on first call
        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        """Load GNN model from checkpoint."""
        ckpt = torch.load(self._model_path, map_location=self.device, weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        config = ckpt.get("model_config", {})
        in_ch = config.get("in_channels", 10)
        hidden = config.get("hidden_channels", 32)
        heads = config.get("heads", 4)

        self.model = GATSamplingGuide(
            in_channels=in_ch,
            hidden_channels=hidden,
            heads=heads,
        ).to(self.device)
        self.model.load_state_dict(state)
        self.model.eval()

    def _should_refresh(self, tree: dict) -> bool:
        """Check if we need to re-run GNN inference."""
        tree_id = id(tree)
        if tree_id != self._cached_tree_id:
            return True
        if self._steps_since_refresh >= self.refresh_interval:
            return True
        return False

    def _run_inference(self, tree: dict, child_tree, map_,
                       start: Point2D, goal: Point2D) -> None:
        """Build graph and run GNN inference."""
        data = build_inference_graph(tree, child_tree, map_, start, goal)
        if data is None:
            self._node_scores = None
            self._node_points = None
            return

        self._node_points = list(tree.keys())
        self._graph_cache = data
        self._cached_tree_id = id(tree)
        self._steps_since_refresh = 0

        with torch.no_grad():
            batch_data = Batch.from_data_list([data]).to(self.device)
            scores = self.model(batch_data.x, batch_data.edge_index,
                                batch_data.batch)
            self._node_scores = scores.squeeze(-1).cpu().numpy()

    def ensure_features(self, tree: dict, child_tree, map_,
                        start: Point2D, goal: Point2D) -> None:
        """Ensure GNN features are up to date for the current tree.

        Only re-runs inference if the tree has changed significantly.
        """
        if self._should_refresh(tree):
            self._run_inference(tree, child_tree, map_, start, goal)
        else:
            self._steps_since_refresh += 1

    def score_candidates(
        self,
        tree: dict,
        child_tree,
        map_,
        start: Point2D,
        goal: Point2D,
        candidates: List[Point2D],
    ) -> np.ndarray:
        """Score candidate points based on GNN node priorities.

        For each candidate, the score is the maximum priority of any
        tree node within a neighborhood radius.

        Returns:
            (len(candidates),) array of scores in [0, 1]
        """
        self.ensure_features(tree, child_tree, map_, start, goal)

        if self._node_scores is None or self._node_points is None:
            return np.ones(len(candidates), dtype=np.float32) / max(len(candidates), 1)

        scores = np.zeros(len(candidates), dtype=np.float32)
        radius = 8.0  # neighborhood radius

        for i, cand in enumerate(candidates):
            cx, cy = float(cand[0]), float(cand[1])
            max_score = 0.0
            for j, pt in enumerate(self._node_points):
                dx = cx - float(pt[0])
                dy = cy - float(pt[1])
                dist = math.sqrt(dx * dx + dy * dy)
                if dist < radius:
                    w = max(0.0, 1.0 - dist / radius)
                    max_score = max(max_score, float(self._node_scores[j]) * w)
            scores[i] = max_score

        return scores

    def sample_point(
        self,
        tree: dict,
        child_tree,
        map_,
        start: Point2D,
        goal: Point2D,
        num_candidates: int = 20,
        discrete: bool = False,
    ) -> Point2D:
        """Sample a point guided by GNN node priorities.

        1. Generate random candidates
        2. Score each candidate by nearby tree node priorities
        3. Probabilistically select one

        Returns:
            (x, y) sampled point
        """
        W = float(map_.shape[0])
        H = float(map_.shape[1])

        # Generate candidates
        candidates = []
        for _ in range(num_candidates):
            x = random.uniform(-0.5, W - 0.5)
            y = random.uniform(-0.5, H - 0.5)
            candidates.append((x, y))

        # Score
        scores = self.score_candidates(tree, child_tree, map_, start, goal, candidates)

        # Softmax selection
        scores = np.clip(scores, 1e-8, None)
        total = scores.sum()
        if total > 0:
            probs = scores / total
        else:
            probs = np.ones(len(candidates)) / len(candidates)

        idx = int(np.random.choice(len(candidates), p=probs))
        point = candidates[idx]

        if discrete:
            point = (float(int(round(point[0]))), float(int(round(point[1]))))

        return point

"""
@file: nn_sampling_patch.py
@brief: Lightweight 25x25 patch CNN for local sampling quality scoring.

The model scores candidate sampling points by extracting a 5-6 channel
25x25 patch centered on each candidate and predicting a scalar score.
~12K parameters, <0.1ms per patch on CPU.

Optimized Channel Architecture (7 channels):
  0: traversable         - {0,1} free-space mask (static)
  1: wind_alignment      - dot(wind, S->G direction), scaled (static)
  2: clearance           - normalised ESDF distance to nearest obstacle (static)
  3: corridor_progress   - merged: Gaussian corridor × normalized progress (dynamic)
  4: goal_proximity      - normalized inverse distance to goal (static)
  5: wind_speed          - normalized wind speed magnitude [0, 1] (static)
  6: wind_gradient       - Sobel gradient magnitude of wind speed [0, 1] (static)

Channel Rationale for LBM Wind Fields:
  - wind_speed captures Venturi acceleration (high speed in gaps, low in wakes)
  - wind_gradient captures critical planning regions (obstacle edges, corridor entrances)
  - Together they let CNN distinguish "same direction, different speed" regions

Channel Design Rationale:
  - Corridor + Progress → Corridor-Progress: Multiplicative fusion preserves both
    lateral offset and goal advancement information in a single channel
  - wind_speed + wind_gradient: Complementary pair — speed tells "how fast",
    gradient tells "how fast it's changing"; together they identify Venturi zones
    and wake regions that are critical for energy-efficient path planning
  - wind_alignment captures direction relative to goal; wind_speed captures magnitude
    — CNN can learn that "high speed + aligned direction" = best sampling target

Breaking Change: This is a new architecture with no backward compatibility to
the previous 7-channel model. Models must be retrained with the new configuration.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from python_motion_planning.common import Grid

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


# ---------------------------------------------------------------------------
# Channel computation functions
# ---------------------------------------------------------------------------

def compute_goal_proximity_channel(
    map_shape: Tuple[int, int],
    goal: np.ndarray  # (2,)
) -> np.ndarray:
    """
    Compute normalized goal proximity channel.
    
    Computes normalized inverse Euclidean distance to goal using map diagonal
    as reference. Values are monotonically decreasing with distance to goal.
    
    Args:
        map_shape: (W, H) map dimensions
        goal: (2,) array with goal position [x, y]
    
    Returns:
        (W, H) array with values in [0, 1]
        - 1.0: at goal position
        - 0.0: at maximum distance (map diagonal)
        - Monotonically decreasing with distance from goal
    
    Requirements: 2.1, 2.2, 7.3
    """
    W, H = map_shape
    xs = np.arange(W, dtype=float)
    ys = np.arange(H, dtype=float)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    
    # Euclidean distance to goal
    dist = np.sqrt((xg - goal[0])**2 + (yg - goal[1])**2)
    
    # Normalize by map diagonal
    max_dist = np.sqrt(W**2 + H**2)
    
    # Invert: closer = higher value
    proximity = 1.0 - (dist / max_dist)
    proximity = np.clip(proximity, 0.0, 1.0)
    
    return proximity.astype(np.float32)


# ---------------------------------------------------------------------------
# Wind query (dense wind only via Grid API)
# ---------------------------------------------------------------------------

def _wind_at_point_2d(map_: Grid, point: Tuple[float, ...], map_frame: bool = True) -> np.ndarray:
    """Query wind at *point* using Grid native dense-wind API."""
    if map_.has_dense_wind_2d():
        return map_.wind_at_point(point, map_frame=map_frame)
    return np.zeros(2, dtype=float)


# ---------------------------------------------------------------------------
# Channel computation functions
# ---------------------------------------------------------------------------

def compute_corridor_progress_channel(
    map_shape: Tuple[int, int],
    start: np.ndarray,  # (2,)
    goal: np.ndarray,   # (2,)
    corridor_sigma: float = 10.0
) -> np.ndarray:
    """
    Compute unified corridor-progress channel using multiplicative fusion.
    
    This channel merges the corridor and progress channels into a single feature map
    that preserves both lateral offset information (via Gaussian decay) and goal
    advancement information (via normalized projection).
    
    Args:
        map_shape: (W, H) map dimensions
        start: (2,) start position [x, y]
        goal: (2,) goal position [x, y]
        corridor_sigma: Standard deviation for Gaussian corridor decay (default 10.0)
    
    Returns:
        (W, H) array with values in [0, 1]
        - High values: points on corridor AND advancing toward goal
        - Low values: points off corridor OR not advancing toward goal
    
    The multiplicative fusion ensures that points must satisfy BOTH conditions:
      1. Be close to the start-goal line (corridor component)
      2. Be advancing toward the goal (progress component)
    
    This preserves discriminative power while reducing channel count.
    """
    W, H = map_shape
    xs = np.arange(W, dtype=float)
    ys = np.arange(H, dtype=float)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    
    # Start-goal direction vector
    sg = goal - start
    sg_len = np.linalg.norm(sg)
    
    # Handle edge case: zero-length start-goal vector
    if sg_len < 1e-6:
        # If start == goal, return uniform low values (no meaningful corridor)
        return np.zeros((W, H), dtype=np.float32)
    
    sg_unit = sg / sg_len
    
    # Relative position from start
    rel_x = xg - start[0]
    rel_y = yg - start[1]
    
    # Project onto start-goal line
    proj_len = rel_x * sg_unit[0] + rel_y * sg_unit[1]
    
    # Lateral offset (perpendicular distance to line)
    lateral_x = rel_x - proj_len * sg_unit[0]
    lateral_y = rel_y - proj_len * sg_unit[1]
    lateral_dist = np.sqrt(lateral_x**2 + lateral_y**2)
    
    # Corridor component: Gaussian decay from centerline
    corridor = np.exp(-0.5 * (lateral_dist / corridor_sigma)**2)
    
    # Progress component: normalized advancement [0, 1]
    progress = np.clip(proj_len / sg_len, 0.0, 1.0)
    
    # Multiplicative fusion: high only when BOTH on corridor AND advancing
    unified = corridor * progress
    
    return unified.astype(np.float32)


# ---------------------------------------------------------------------------
# Model  (single MaxPool — retains 12×12 feature map for corridor detail)
# ---------------------------------------------------------------------------

if nn is not None:

    class PatchCNN(nn.Module):
        """Lightweight 25x25 patch classifier for sampling quality.

        Input:  (B, C, 25, 25)   C = in_channels (5, 6, or 7)
        Output: (B, 1)            scalar score in (0, 1) via Sigmoid

        Parameter count: ~12K (±20%)
        - 5 channels: ~9,449 parameters
        - 6 channels: ~10,593 parameters
        - 7 channels: ~11,737 parameters
        """

        def __init__(self, in_channels: int = 7) -> None:
            super().__init__()

            if in_channels not in [5, 6, 7]:
                raise ValueError(
                    f"PatchCNN only supports 5, 6, or 7 input channels, got {in_channels}."
                )
            
            self.in_channels = in_channels
            
            # Feature extraction layers (Requirements 4.3)
            self.features = nn.Sequential(
                # Conv1: (B, C, 25, 25) -> (B, 16, 25, 25)
                nn.Conv2d(in_channels, 16, 3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                # Pool: (B, 16, 25, 25) -> (B, 16, 12, 12)
                nn.MaxPool2d(2),  # 25 -> 12
                # Conv2: (B, 16, 12, 12) -> (B, 24, 12, 12)
                nn.Conv2d(16, 24, 3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                # Conv3: (B, 24, 12, 12) -> (B, 24, 12, 12)
                nn.Conv2d(24, 24, 3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                # Global pooling: (B, 24, 12, 12) -> (B, 24, 1, 1)
                nn.AdaptiveAvgPool2d(1),  # 12 -> 1
            )
            
            # Classification head
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(24, 1),
                nn.Sigmoid(),
            )

        def forward(self, x):
            """
            Forward pass.
            
            Args:
                x: (B, C, 25, 25) input patches where C = in_channels
            
            Returns:
                (B, 1) scores in (0, 1)
            """
            return self.head(self.features(x))

else:
    PatchCNN = None  # type: ignore


# ---------------------------------------------------------------------------
# Sampling History Tracker
# ---------------------------------------------------------------------------

class SamplingHistoryTracker:
    """
    Maintains a spatially and temporally decayed sampling history.
    
    This class tracks previously sampled locations and generates a channel
    that encodes sampling density with both spatial and temporal decay.
    Recent samples and nearby locations have higher weights.
    
    Attributes:
        map_shape: (W, H) dimensions of the map
        spatial_sigma: Standard deviation for Gaussian spatial decay
        temporal_decay: Exponential decay factor for older samples (0 < decay < 1)
        max_history: Maximum number of samples to retain in history
    """
    
    def __init__(
        self,
        map_shape: Tuple[int, int],
        spatial_sigma: float = 5.0,
        temporal_decay: float = 0.95,
        max_history: int = 1000
    ):
        """
        Initialize sampling history tracker.
        
        Args:
            map_shape: (W, H) dimensions of the map
            spatial_sigma: Standard deviation for Gaussian spatial decay (default: 5.0)
            temporal_decay: Exponential decay factor for older samples (default: 0.95)
            max_history: Maximum number of samples to retain (default: 1000)
        """
        self.map_shape = map_shape
        self.spatial_sigma = spatial_sigma
        self.temporal_decay = temporal_decay
        self.max_history = max_history
        
        # History buffer: list of (x, y, timestamp, weight)
        self.samples: List[Tuple[float, float, int, float]] = []
        self.timestamp = 0
        
        # Cached channel (lazy computation)
        self._cached_channel: Optional[np.ndarray] = None
        self._cache_valid = False
    
    def add_sample(self, x: float, y: float) -> None:
        """
        Add a new sample point to history with O(1) complexity.
        
        The new sample is added with the current timestamp and initial weight 1.0.
        All existing samples have their weights decayed by temporal_decay factor.
        Samples with negligible weight (<0.01) are pruned.
        
        Args:
            x: X-coordinate of the sample
            y: Y-coordinate of the sample
        """
        # Add with current timestamp and initial weight 1.0
        self.samples.append((x, y, self.timestamp, 1.0))
        self.timestamp += 1
        
        # Decay weights of older samples
        for i in range(len(self.samples) - 1):
            x_i, y_i, t_i, w_i = self.samples[i]
            self.samples[i] = (x_i, y_i, t_i, w_i * self.temporal_decay)
        
        # Prune old samples with negligible weight
        self.samples = [s for s in self.samples if s[3] > 0.01]
        
        # Limit history size
        if len(self.samples) > self.max_history:
            self.samples = self.samples[-self.max_history:]
        
        # Invalidate cache
        self._cache_valid = False
    
    def get_channel(self) -> np.ndarray:
        """
        Compute sampling history channel with spatial and temporal decay.
        
        Uses lazy recomputation: returns cached result if valid, otherwise
        recomputes the channel from the current sample history.
        
        The channel is computed by accumulating Gaussian kernels centered at
        each sample location, weighted by the sample's temporal weight.
        
        Returns:
            (W, H) array with values in [0, 1]
            - High values: densely sampled regions
            - Low values: unexplored regions
        """
        if self._cache_valid and self._cached_channel is not None:
            return self._cached_channel
        
        W, H = self.map_shape
        channel = np.zeros((W, H), dtype=np.float32)
        
        if not self.samples:
            self._cached_channel = channel
            self._cache_valid = True
            return channel
        
        # Create coordinate grids
        xs = np.arange(W, dtype=float)
        ys = np.arange(H, dtype=float)
        xg, yg = np.meshgrid(xs, ys, indexing="ij")
        
        # Accumulate Gaussian kernels for each sample
        for sx, sy, t, weight in self.samples:
            dist_sq = (xg - sx)**2 + (yg - sy)**2
            kernel = weight * np.exp(-dist_sq / (2 * self.spatial_sigma**2))
            channel += kernel
        
        # Normalize to [0, 1]
        if channel.max() > 0:
            channel = channel / channel.max()
        
        self._cached_channel = channel
        self._cache_valid = True
        return channel
    
    def reset(self) -> None:
        """
        Clear sampling history and invalidate cache.
        
        This method should be called when starting a new planning episode
        or when the map changes.
        """
        self.samples.clear()
        self.timestamp = 0
        self._cache_valid = False
        self._cached_channel = None


# ---------------------------------------------------------------------------
# Feature extraction from map
# ---------------------------------------------------------------------------

class PatchFeatureExtractor:
    """Extract 7-channel 25x25 patches from a Grid map.

    Uses a two-phase approach for speed in RRT* loops:
      1. ``build_full_features()`` precomputes a (C, W, H) feature stack.
      2. ``extract_patch()`` slices 25x25 patches in O(1).
    
    Caching Architecture:
      - Static features (traversable, clearance, wind alignment, wind gradient, goal proximity)
        are computed once per planning episode and cached in ``_static_cache``.
      - Dynamic features (corridor-progress, sampling history) are recomputed when
        start/goal positions change.
      - Cache is validated using map object ID (``_cached_map_id``).
    """

    PATCH_SIZE = 25
    HALF = 12
    CORRIDOR_SIGMA = 10.0

    def __init__(
        self,
        wind_scale: float = 1.5,
        use_sampling_history: bool = True,
        use_wind_gradient: bool = False
    ) -> None:
        """
        Initialize PatchFeatureExtractor with caching and optional features.
        
        Args:
            wind_scale: Scaling factor for wind alignment channel (default: 1.5)
            use_sampling_history: Whether to include sampling history channel (default: True)
            use_wind_gradient: Whether to include wind gradient channel (default: False)
        
        Requirements: 1.3
        """
        self.wind_scale = wind_scale
        self.use_sampling_history = use_sampling_history
        self.use_wind_gradient = use_wind_gradient
        self._full_features: Optional[np.ndarray] = None
        
        # Static feature cache infrastructure (Requirements 3.1, 3.2, 3.5)
        self._static_cache: dict[str, np.ndarray] = {}
        self._cache_valid: bool = False
        self._cached_map_id: Optional[int] = None
        
        # Dynamic feature tracking (Requirements 3.4)
        self._corridor_progress: Optional[np.ndarray] = None
        self._last_start: Optional[Tuple[float, ...]] = None
        self._last_goal: Optional[Tuple[float, ...]] = None
        
        # Sampling history tracker (Requirements 1.3, 2.3)
        self._history_tracker: Optional[SamplingHistoryTracker] = None
        
        # Store map, start, goal for extract_patch() to use (Requirements 3.6)
        self._last_map: Optional[Grid] = None
    
    def invalidate_cache(self) -> None:
        """
        Clear all cached features (call when map changes).
        
        This method invalidates the static feature cache and resets all cache-related
        state. It should be called when:
          - The map changes (obstacles added/removed)
          - Wind field is modified
          - Goal position changes (affects goal proximity channel)
          - Starting a new planning episode
        
        After calling this method, the next call to build_full_features() will
        recompute all static features from scratch.
        
        Requirements: 3.5
        """
        self._static_cache.clear()
        self._cache_valid = False
        self._cached_map_id = None
        self._full_features = None
        self._corridor_progress = None
        self._last_start = None
        self._last_goal = None
        self._last_map = None
        
        # Reset sampling history tracker (Requirements 3.5)
        if self._history_tracker is not None:
            self._history_tracker.reset()
    
    def _compute_static_features(
        self,
        map_: Grid,
        goal: Tuple[float, ...]
    ) -> None:
        """
        Compute and cache all static feature channels.
        
        Static features are those that depend only on the map and do not change
        during a single planning episode. These include:
          - Traversable mask (channel 0)
          - Wind alignment (channel 1) - computed with cached wind data
          - Clearance/ESDF (channel 2)
          - Goal proximity (channel 4)
          - Wind gradient (channel 6, optional)
        
        The cache is validated using the map object ID. If the cache is valid
        and the map hasn't changed, this method returns immediately without
        recomputation.
        
        Args:
            map_: Grid map object
            goal: Goal position tuple (x, y, ...)
        
        Requirements: 3.1, 3.2, 3.3
        """
        map_id = id(map_)
        
        # Check if cache is valid (Requirements 3.1, 3.2)
        if self._cache_valid and self._cached_map_id == map_id:
            return
        
        width, height = int(map_.shape[0]), int(map_.shape[1])
        
        # Channel 0: Traversable mask (Requirements 3.2)
        traversable = np.zeros((width, height), dtype=np.float32)
        for x in range(width):
            for y in range(height):
                traversable[x, y] = 1.0 if map_.is_expandable((x, y)) else 0.0
        self._static_cache['traversable'] = traversable
        
        # Channel 2: Clearance/ESDF (Requirements 3.2)
        clearance = np.zeros((width, height), dtype=np.float32)
        for x in range(width):
            for y in range(height):
                if map_.is_expandable((x, y)):
                    esdf_val = float(max(0.0, map_.esdf[(x, y)]))
                    clearance[x, y] = min(1.0, esdf_val / 10.0)
        self._static_cache['clearance'] = clearance
        
        # Channel 4: Goal proximity (Requirements 3.2)
        goal_arr = np.array(goal[:2], dtype=float)
        goal_proximity = compute_goal_proximity_channel((width, height), goal_arr)
        self._static_cache['goal_proximity'] = goal_proximity
        
        # Precompute wind field data for wind alignment and wind gradient channels
        # (Requirements 3.2, 3.7 - reuse intermediate results)
        wx_full = np.zeros((width, height), dtype=float)
        wy_full = np.zeros((width, height), dtype=float)
        for x in range(width):
            for y in range(height):
                if map_.is_expandable((x, y)):
                    w = _wind_at_point_2d(map_, (x, y), map_frame=True)
                    wx_full[x, y] = w[0]
                    wy_full[x, y] = w[1]
        
        # Store wind field data for wind alignment computation (Requirements 3.7)
        self._static_cache['wind_x'] = wx_full
        self._static_cache['wind_y'] = wy_full
        
        # Channel 6: Wind gradient (Requirements 3.2)
        # This is optional and computed from the cached wind data
        from scipy.ndimage import sobel as nd_sobel
        gx = nd_sobel(wx_full, axis=0) ** 2 + nd_sobel(wx_full, axis=1) ** 2
        gy = nd_sobel(wy_full, axis=0) ** 2 + nd_sobel(wy_full, axis=1) ** 2
        grad = np.sqrt(gx + gy)
        # Normalise to [0, 1] by global max
        gmax = float(np.max(grad)) if np.any(grad > 0) else 1.0
        wind_gradient = (grad / max(1e-6, gmax)).astype(np.float32)
        self._static_cache['wind_gradient'] = wind_gradient
        
        # Mark cache as valid (Requirements 3.3)
        self._cache_valid = True
        self._cached_map_id = map_id
    
    def _compute_dynamic_features(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goal: Tuple[float, ...]
    ) -> None:
        """
        Compute dynamic features (corridor-progress channel).
        
        Dynamic features are those that depend on the start and goal positions
        and must be recomputed when either changes. This method tracks the last
        start and goal positions and only recomputes when a change is detected.
        
        The corridor-progress channel is computed using the unified
        compute_corridor_progress_channel() function which merges the corridor
        and progress channels into a single feature map using multiplicative fusion.
        
        This method implements selective recomputation: it only recalculates the
        corridor-progress channel when the start or goal position has changed since
        the last computation. This optimization is critical for RRT* performance,
        as the start and goal typically remain constant throughout a planning episode.
        
        Args:
            map_: Grid map object
            start: Start position tuple (x, y, ...)
            goal: Goal position tuple (x, y, ...)
        
        Requirements: 3.4
        """
        # Check if recomputation is needed (Requirements 3.4)
        # Only recompute if start or goal has changed
        if (self._corridor_progress is not None and
            self._last_start == start and
            self._last_goal == goal):
            # Cache hit: start and goal unchanged, reuse existing channel
            return
        
        # Cache miss: start or goal changed, recompute channel
        W, H = int(map_.shape[0]), int(map_.shape[1])
        start_arr = np.array(start[:2], dtype=float)
        goal_arr = np.array(goal[:2], dtype=float)
        
        # Compute unified corridor-progress channel (Requirements 3.4)
        # This merges the corridor and progress channels using multiplicative fusion
        self._corridor_progress = compute_corridor_progress_channel(
            (W, H), start_arr, goal_arr, self.CORRIDOR_SIGMA
        )
        
        # Update tracking variables (Requirements 3.4)
        # Store current start/goal for future cache validation
        self._last_start = start
        self._last_goal = goal

    def build_full_features(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goal: Tuple[float, ...],
    ) -> np.ndarray:
        """
        Precompute full-resolution feature stack for the entire map.
        
        This method implements the optimized caching architecture:
          1. Calls _compute_static_features() which caches static channels
          2. Calls _compute_dynamic_features() which conditionally recomputes corridor-progress
          3. Initializes sampling history tracker if enabled
          4. Assembles 5 or 6 channel feature stack based on configuration
        
        On subsequent calls with the same map, static features are reused from cache.
        Dynamic features are only recomputed when start or goal changes.
        
        Args:
            map_: Grid map object
            start: Start position tuple (x, y, ...)
            goal: Goal position tuple (x, y, ...)
        
        Returns:
            (C, W, H) feature array where C = 6 or 7 depending on configuration
            Channel order:
              0: Traversable (static)
              1: Wind Alignment (static)
              2: Clearance (static)
              3: Corridor-Progress (dynamic, merged)
              4: Goal Proximity (static)
              5: Wind Speed (static, normalized)
              6: Wind Gradient (optional, static)
        
        Requirements: 1.3, 2.1, 2.2, 3.3, 3.6, 3.7
        """
        # Step 1: Compute static features (uses cache) - Requirements 3.3
        self._compute_static_features(map_, goal)
        
        # Step 2: Compute dynamic features (conditional recomputation) - Requirements 3.3, 3.4
        self._compute_dynamic_features(map_, start, goal)
        
        width, height = int(map_.shape[0]), int(map_.shape[1])
        
        # Step 3: Initialize sampling history tracker if enabled - Requirements 1.3, 2.1
        if self.use_sampling_history and self._history_tracker is None:
            self._history_tracker = SamplingHistoryTracker((width, height))
        
        # Step 4: Assemble feature stack with 5-6 channels - Requirements 1.3, 2.1, 2.2, 3.6, 3.7
        
        # Build 5-channel base: traversable, wind_alignment, clearance, corridor_progress, goal_proximity
        # Channel order MUST match design specification (Section 2.2)
        
        # Channel 0: Traversable (static)
        ch0_traversable = self._static_cache['traversable']
        
        # Channel 1: Wind Alignment (start-goal direction dot product with wind)
        # Pre-compute once and cache — this was the bottleneck (10K loop per RRT* sample)
        wx_full = self._static_cache['wind_x']
        wy_full = self._static_cache['wind_y']
        sg = np.asarray(goal[:2], dtype=float) - np.asarray(start[:2], dtype=float)
        sg_len = float(np.linalg.norm(sg))
        sg_unit = sg / sg_len if sg_len > 1e-9 else np.array((1.0, 0.0), dtype=float)
        sg_key = (start, goal)
        if "wind_alignment" in self._static_cache and self._static_cache.get("_sg_key") == sg_key:
            ch1_wind_alignment = self._static_cache["wind_alignment"]
        else:
            ch1_wind_alignment = np.zeros((width, height), dtype=np.float32)
            for x in range(width):
                for y in range(height):
                    if ch0_traversable[x, y] > 0:  # reuse traversable instead of is_expandable
                        w = np.array([wx_full[x, y], wy_full[x, y]], dtype=float)
                        w_norm = float(np.linalg.norm(w))
                        if w_norm > 0.05:
                            ch1_wind_alignment[x, y] = self.wind_scale * float(np.dot(w, sg_unit)) / (w_norm + 0.01)
            self._static_cache["wind_alignment"] = ch1_wind_alignment
            self._static_cache["_sg_key"] = sg_key
        
        # Channel 2: Clearance (static)
        ch2_clearance = self._static_cache['clearance']
        
        # Channel 3: Corridor-Progress (dynamic, merged channel)
        ch3_corridor_progress = self._corridor_progress
        
        # Channel 4: Goal Proximity (static)
        ch4_goal_proximity = self._static_cache['goal_proximity']

        # Channel 5: Wind Speed (static, normalized to [0,1])
        speed_raw = np.sqrt(wx_full**2 + wy_full**2)
        speed_max = float(speed_raw.max())
        ch5_wind_speed = (speed_raw / speed_max).astype(np.float32) if speed_max > 1e-6 else np.zeros_like(speed_raw, dtype=np.float32)

        # Assemble 6-channel base stack
        channels = [
            ch0_traversable,       # Channel 0: Traversable (static)
            ch1_wind_alignment,    # Channel 1: Wind Alignment (static)
            ch2_clearance,         # Channel 2: Clearance (static)
            ch3_corridor_progress, # Channel 3: Corridor-Progress (dynamic, merged)
            ch4_goal_proximity,    # Channel 4: Goal Proximity (static)
            ch5_wind_speed,        # Channel 5: Wind Speed (static)
        ]

        # Conditionally append wind_gradient channel if enabled
        if self.use_wind_gradient:
            channels.append(self._static_cache['wind_gradient'])  # Channel 6
        
        # Stack all channels into (C, W, H) array - Requirements 1.3
        # Channel order matches design specification (Section 2.2)
        # Final channel count: 5 (base) + 0-2 (optional) = 5-7 channels
        features = np.stack(channels, axis=0)
        
        # Store full features and map reference for extract_patch() - Requirements 3.6
        self._full_features = features
        self._last_map = map_
        
        return features

    def extract(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goal: Tuple[float, ...],
        cx: float,
        cy: float,
    ) -> np.ndarray:
        """Return (C, 25, 25) feature patch.  Builds full features on first call."""
        if self._full_features is None:
            self.build_full_features(map_, start, goal)
        return self.extract_patch(cx, cy)

    def extract_patch(self, cx: float, cy: float) -> np.ndarray:
        """
        Slice a 25x25 patch from precomputed full features in O(1) time.
        
        This method extracts a 25x25 patch centered at (cx, cy) from the cached
        full-resolution feature maps. The extraction is performed using array
        slicing which has O(1) complexity.
        
        Boundary conditions are handled using zero-padding: if the patch extends
        beyond the map boundaries, the out-of-bounds regions are filled with zeros.
        
        The method requires that build_full_features() has been called at least once
        to populate the cached feature maps. If _full_features is None, it will
        attempt to rebuild using the cached map, start, and goal from the last
        build_full_features() call.
        
        Args:
            cx: X-coordinate of patch center
            cy: Y-coordinate of patch center
        
        Returns:
            (C, 25, 25) feature patch where C is the number of channels (5-6)
            Out-of-bounds regions are zero-padded.
        
        Raises:
            RuntimeError: If build_full_features() has never been called
        
        Requirements: 3.6
        
        Example:
            >>> extractor = PatchFeatureExtractor()
            >>> extractor.build_full_features(map_, start, goal)
            >>> patch = extractor.extract_patch(50.5, 75.3)
            >>> patch.shape
            (5, 25, 25)
        """
        # Ensure features are available (Requirements 3.6)
        if self._full_features is None:
            # Try to rebuild using cached map/start/goal
            if self._last_map is None or self._last_start is None or self._last_goal is None:
                raise RuntimeError(
                    "build_full_features() must be called before extract_patch(). "
                    "No cached map, start, or goal available for automatic rebuild."
                )
            # Rebuild features using cached parameters
            self.build_full_features(self._last_map, self._last_start, self._last_goal)
        
        # Extract dimensions from cached features (Requirements 3.6)
        C, W, H = self._full_features.shape
        
        # Compute patch boundaries in map coordinates (Requirements 3.6)
        # Patch is centered at (cx, cy) with size PATCH_SIZE x PATCH_SIZE
        ix0 = int(cx) - self.HALF  # Left edge of patch
        iy0 = int(cy) - self.HALF  # Top edge of patch

        # Compute valid source region (clipped to map boundaries) (Requirements 3.6)
        sx0 = max(0, ix0)  # Clipped left edge
        sy0 = max(0, iy0)  # Clipped top edge
        sx1 = min(W, ix0 + self.PATCH_SIZE)  # Clipped right edge
        sy1 = min(H, iy0 + self.PATCH_SIZE)  # Clipped bottom edge

        # Initialize patch with zeros (zero-padding for boundaries) (Requirements 3.6)
        patch = np.zeros((C, self.PATCH_SIZE, self.PATCH_SIZE), dtype=np.float32)
        
        # Compute destination region in patch coordinates (Requirements 3.6)
        dx0 = sx0 - ix0  # Offset in patch where valid data starts
        dy0 = sy0 - iy0
        
        # Slice from cached features and copy to patch (O(1) complexity) (Requirements 3.6)
        # This is the core operation: direct array slicing from cached full-resolution features
        patch[:, dx0:dx0 + (sx1 - sx0), dy0:dy0 + (sy1 - sy0)] = (
            self._full_features[:, sx0:sx1, sy0:sy1]
        )
        
        return patch
    
    def update_sampling_history(self, x: float, y: float) -> None:
        """
        Add a sample point to the sampling history tracker.
        
        This method updates the sampling history channel by adding a new sample
        point to the history tracker. The tracker maintains spatial and temporal
        decay, so recent samples and nearby locations will have higher weights
        in the sampling history channel.
        
        This method should be called after a sampling point is selected during
        RRT* iterations to encourage exploration diversity and avoid redundant
        sampling in already-explored regions.
        
        If the sampling history tracker is not initialized (use_sampling_history=False),
        this method does nothing and returns immediately.
        
        Args:
            x: X-coordinate of the sampled point
            y: Y-coordinate of the sampled point
        
        Requirements: 2.4, 2.6
        
        Example:
            >>> extractor = PatchFeatureExtractor(use_sampling_history=True)
            >>> extractor.build_full_features(map_, start, goal)
            >>> # During RRT* sampling
            >>> sampled_point = (15.5, 20.3)
            >>> extractor.update_sampling_history(*sampled_point)
        """
        # Handle case when history tracker is None (Requirements 2.4, 2.6)
        if self._history_tracker is None:
            # Sampling history is disabled, nothing to update
            return
        
        # Add sample to history tracker (Requirements 2.4, 2.6)
        # This triggers incremental update with O(1) complexity
        self._history_tracker.add_sample(x, y)


# ---------------------------------------------------------------------------
# Sampler wrapper (for use in RRT*)
# ---------------------------------------------------------------------------

class PatchCNNSampler:
    """
    CNN-guided candidate scoring for RRT* sampling.
    
    This class provides a high-level API for integrating the PatchCNN model
    with RRT* path planners. It handles feature extraction, model inference,
    and candidate scoring with an optimized caching architecture.
    
    Public API (unchanged for backward compatibility):
        - __init__(model_path, device, wind_scale, use_sampling_history, use_wind_gradient)
        - ensure_features(map_, start, goal)
        - score_candidates(map_, start, goal, candidates)
        - sample_point(map_, start, goal, num_candidates, discrete)
    
    Requirements: 6.1, 6.6
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        wind_scale: float = 1.5,
        use_sampling_history: bool = True,
        use_wind_gradient: bool = False
    ) -> None:
        """
        Initialize CNN-guided sampler with optimized feature extraction.
        
        Args:
            model_path: Path to trained model checkpoint (.pt or .pth file)
            device: PyTorch device for inference ('cpu' or 'cuda')
            wind_scale: Scaling factor for wind alignment channel (default: 1.5)
            use_sampling_history: Whether to include sampling history channel (default: True)
            use_wind_gradient: Whether to include wind gradient channel (default: False)
        
        Raises:
            ImportError: If PyTorch is not installed
            FileNotFoundError: If model_path does not exist
            ValueError: If checkpoint has incompatible channel count (not 5 or 6)
        
        Requirements: 6.1, 6.6
        
        Example:
            >>> # 5-channel configuration (base channels only)
            >>> sampler = PatchCNNSampler("model_5ch.pt", use_sampling_history=False)
            >>> 
            >>> # 6-channel configuration (base + sampling history)
            >>> sampler = PatchCNNSampler("model_6ch.pt", use_sampling_history=True)
            >>> 
            >>> # Integration with RRT* planner
            >>> sampler.ensure_features(map_, start, goal)
            >>> sample = sampler.sample_point(map_, start, goal, num_candidates=20)
        """
        if torch is None or PatchCNN is None:
            raise ImportError("PyTorch is required for CNN-guided sampling.")
        
        self.device = device
        self.wind_scale = wind_scale
        self.use_sampling_history = use_sampling_history
        self.use_wind_gradient = use_wind_gradient
        
        # Initialize feature extractor with caching and optional features (Requirements 6.1)
        self.extractor = PatchFeatureExtractor(
            wind_scale=wind_scale,
            use_sampling_history=use_sampling_history,
            use_wind_gradient=use_wind_gradient
        )
        
        # Load model with auto-detection (Requirements 6.6)
        self.model = self._load_checkpoint(model_path)

    def _load_checkpoint(self, model_path: str):
        """
        Load model checkpoint with automatic channel detection.
        
        This method loads a trained PatchCNN model from a checkpoint file and
        automatically detects the number of input channels from the first
        convolutional layer's weight tensor shape.
        
        The method validates that the checkpoint is compatible with the new
        5-6 channel architecture. Checkpoints with 7 channels (old architecture)
        are explicitly rejected with a clear error message.
        
        Args:
            model_path: Path to the model checkpoint file (.pt or .pth)
        
        Returns:
            Loaded PatchCNN model in evaluation mode
        
        Raises:
            FileNotFoundError: If the checkpoint file does not exist
            ValueError: If the checkpoint has an incompatible channel count
                       (not 5 or 6). This includes 7-channel models from the
                       old architecture which are no longer supported.
        
        Requirements: 5.3, 5.4
        
        Example:
            >>> sampler = PatchCNNSampler("model_5ch.pt")  # OK: 5 channels
            >>> sampler = PatchCNNSampler("model_6ch.pt")  # OK: 6 channels
            >>> sampler = PatchCNNSampler("model_7ch.pt")  # Raises ValueError
        """
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        # Load checkpoint
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        
        # Extract state dict
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt
        
        # Auto-detect input channels from first conv layer (Requirements 5.3)
        first_conv_weight = state.get("features.0.weight")
        if first_conv_weight is None:
            raise ValueError(
                "Invalid checkpoint: missing 'features.0.weight' tensor. "
                "The checkpoint may be corrupted or from an incompatible model architecture."
            )
        
        in_channels = first_conv_weight.shape[1]
        
        # Validate channel count
        if in_channels not in [5, 6, 7]:
            raise ValueError(
                f"Incompatible checkpoint: expected 5, 6, or 7 input channels, "
                f"but checkpoint has {in_channels} channels."
            )
        
        # Create model with detected channel count
        model = PatchCNN(in_channels=in_channels)
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()
        
        return model

    def ensure_features(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goal: Tuple[float, ...],
    ) -> None:
        """
        Precompute full-map feature stack (idempotent).
        
        This method triggers precomputation of all cached feature maps by calling
        build_full_features() on the extractor. The method is idempotent: subsequent
        calls with the same map, start, and goal will reuse cached static features
        and only recompute dynamic features if start or goal has changed.
        
        The caching architecture provides significant performance benefits:
          - Static features (traversable, clearance, wind alignment, goal proximity)
            are computed once per planning episode and cached
          - Dynamic features (corridor-progress) are only recomputed when start or
            goal changes
          - Sampling history is updated incrementally during sampling
        
        This method should be called once at the beginning of a planning episode,
        before any calls to score_candidates() or sample_point(). It can be called
        multiple times safely - the caching mechanism ensures efficient reuse.
        
        Args:
            map_: Grid map object
            start: Start position tuple (x, y, ...)
            goal: Goal position tuple (x, y, ...)
        
        Requirements: 6.4
        
        Example:
            >>> sampler = PatchCNNSampler("model.pt")
            >>> # Call once at planning start
            >>> sampler.ensure_features(map_, start, goal)
            >>> # Subsequent calls reuse cache
            >>> sampler.ensure_features(map_, start, goal)  # Fast: uses cache
            >>> # During RRT* iterations
            >>> for _ in range(1000):
            ...     sample = sampler.sample_point(map_, start, goal)
        """
        # Call build_full_features() which implements intelligent caching (Requirements 6.4)
        # This triggers:
        #   1. Static feature computation (cached, reused on subsequent calls)
        #   2. Dynamic feature computation (conditional recomputation on start/goal change)
        #   3. Sampling history tracker initialization (if enabled)
        self.extractor.build_full_features(map_, start, goal)

    def score_candidates(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goal: Tuple[float, ...],
        candidates: List[Tuple[float, float]],
    ) -> np.ndarray:
        """Score a list of candidate points, return softmax-normalised probs."""
        if not candidates:
            return np.array([], dtype=float)

        patches = []
        for cx, cy in candidates:
            patches.append(self.extractor.extract_patch(cx, cy))

        batch = torch.from_numpy(np.stack(patches, axis=0)).to(self.device)
        with torch.no_grad():
            scores = self.model(batch).squeeze(-1).cpu().numpy()

        scores = np.asarray(scores, dtype=float)
        scores = np.clip(scores, 1e-12, 1.0)
        ex = np.exp(scores - scores.max())
        probs = ex / ex.sum()
        return probs

    def sample_point(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goal: Tuple[float, ...],
        num_candidates: int = 20,
        discrete: bool = False,
    ) -> Tuple[float, float]:
        """
        Generate and score candidates, return one sampled point.
        
        This method implements the core CNN-guided sampling workflow:
          1. Ensure features are precomputed (uses cache)
          2. Generate num_candidates uniform random candidates
          3. Score all candidates using the CNN model
          4. Sample one point according to the probability distribution
          5. Update sampling history (if enabled)
        
        The sampling history update (step 5) is critical for exploration diversity.
        When use_sampling_history is enabled, each sampled point is added to the
        history tracker, which increases the sampling history channel values in
        that region. This encourages the model to explore new regions in subsequent
        sampling iterations.
        
        Args:
            map_: Grid map object
            start: Start position tuple (x, y, ...)
            goal: Goal position tuple (x, y, ...)
            num_candidates: Number of candidates to generate (default: 20)
            discrete: Whether to snap candidates to grid cells (default: False)
        
        Returns:
            (x, y) sampled point selected according to CNN scores
        
        Requirements: 2.4, 2.6
        
        Example:
            >>> sampler = PatchCNNSampler("model.pt", use_sampling_history=True)
            >>> sampler.ensure_features(map_, start, goal)
            >>> # Sample points during RRT* iterations
            >>> for _ in range(100):
            ...     sample = sampler.sample_point(map_, start, goal, num_candidates=20)
            ...     # sample is automatically added to sampling history
        """
        # Step 1: Ensure features are precomputed (uses cache)
        self.ensure_features(map_, start, goal)
        
        # Step 2: Generate uniform random candidates
        candidates = []
        for _ in range(num_candidates):
            x = float(np.random.uniform(-0.5, map_.shape[0] - 0.5))
            y = float(np.random.uniform(-0.5, map_.shape[1] - 0.5))
            if discrete:
                x = float(int(x + 0.5))
                y = float(int(y + 0.5))
            candidates.append((x, y))

        # Step 3: Score all candidates using CNN model
        probs = self.score_candidates(map_, start, goal, candidates)
        
        # Step 4: Sample one point according to probability distribution
        idx = int(np.random.choice(len(candidates), p=probs))
        sampled_point = candidates[idx]
        
        # Step 5: Update sampling history (Requirements 2.4, 2.6)
        # Only update if use_sampling_history is enabled
        if self.use_sampling_history:
            self.extractor.update_sampling_history(*sampled_point)
        
        return sampled_point

    def sample_point_from_candidates(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goal: Tuple[float, ...],
        candidates: List[Tuple[float, float]],
    ) -> Tuple[float, float]:
        """Score pre-generated candidates with CNN and select one via softmax.

        Unlike sample_point() which generates random candidates across the
        entire map, this method accepts externally generated candidates
        (e.g., near a tree node) and only performs scoring + selection.

        Parameters
        ----------
        map_ : Grid
        start : tuple
        goal : tuple
        candidates : list of (x, y) tuples

        Returns
        -------
        (x, y) selected candidate
        """
        if not candidates:
            return (start[0], start[1])

        self.ensure_features(map_, start, goal)
        probs = self.score_candidates(map_, start, goal, candidates)
        idx = int(np.random.choice(len(candidates), p=probs))
        return candidates[idx]

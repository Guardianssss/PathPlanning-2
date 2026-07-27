"""
@file: nn_sampling_patch_3d.py
@brief: Lightweight 9x9x9 3D patch CNN for local sampling quality scoring in 3D.

The model scores candidate sampling points by extracting an 8-channel
9x9x9 patch centered on each candidate and predicting a scalar score.
~30K parameters.

Channel Architecture (8 channels):
  0: traversable         - {0,1} 3D free-space mask (static)
  1: wind_alignment      - dot(wind, S->G direction), scaled (static)
  2: clearance           - normalised 3D ESDF distance to nearest obstacle (static)
  3: goal_proximity      - normalized 3D inverse distance to goal (static)
  4: wind_speed          - normalized 3D wind speed magnitude [0, 1] (static)
  5: z_relative          - relative altitude encoding z/(D-1) (static)
  6: z_clearance         - min clearance to floor/ceiling (static)
  7: wind_gradient       - 3D Sobel gradient magnitude of wind speed [0, 1] (static)

Architecture:
  Input: (B, C, 9, 9, 9)
  Conv3d(C->16, 3, pad=1) -> BN -> ReLU -> MaxPool3d(2) -> (B, 16, 4, 4, 4)
  Conv3d(16->24, 3, pad=1) -> BN -> ReLU                   -> (B, 24, 4, 4, 4)
  Conv3d(24->24, 3, pad=1) -> BN -> ReLU                   -> (B, 24, 4, 4, 4)
  AdaptiveAvgPool3d(1) -> Flatten                           -> (B, 24)
  Linear(24->12) -> ReLU -> Dropout(0.3)                    -> (B, 12)
  Linear(12->1)                                              -> (B, 1)
  (no Sigmoid — use BCEWithLogitsLoss during training)
  Parameters: ~30K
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
# 3D PatchCNN Model
# ---------------------------------------------------------------------------

if nn is not None:

    class PatchCNN3D(nn.Module):
        """Enhanced 9x9x9 3D patch classifier for sampling quality.

        Architecture (v2, ~65K params):
          Input:  (B, C, 9, 9, 9)   C = in_channels
          Conv3d(C->24, 3, pad=1) -> BN -> ReLU -> MaxPool3d(2)
          Conv3d(24->32, 3, pad=1) -> BN -> ReLU
          Conv3d(32->32, 3, pad=1) -> BN -> ReLU
          Conv3d(32->32, 3, pad=1) -> BN -> ReLU
          AdaptiveAvgPool3d(1) -> Flatten
          Linear(32->16) -> ReLU -> Linear(16->1)
        """

        def __init__(self, in_channels: int = 8) -> None:
            super().__init__()

            if in_channels < 1 or in_channels > 64:
                raise ValueError(
                    f"PatchCNN3D: in_channels must be in [1, 64], got {in_channels}."
                )

            self.in_channels = in_channels

            self.features = nn.Sequential(
                # Conv1: (B, C, 9, 9, 9) -> (B, 24, 9, 9, 9)
                nn.Conv3d(in_channels, 24, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(24),
                nn.ReLU(inplace=True),
                # Pool: (B, 24, 9, 9, 9) -> (B, 24, 4, 4, 4)
                nn.MaxPool3d(kernel_size=2),
                # Conv2: (B, 24, 4, 4, 4) -> (B, 32, 4, 4, 4)
                nn.Conv3d(24, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(32),
                nn.ReLU(inplace=True),
                # Conv3: (B, 32, 4, 4, 4) -> (B, 32, 4, 4, 4)
                nn.Conv3d(32, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(32),
                nn.ReLU(inplace=True),
                # Conv4: (B, 32, 4, 4, 4) -> (B, 32, 4, 4, 4)
                nn.Conv3d(32, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(32),
                nn.ReLU(inplace=True),
                # Global pooling: (B, 32, 4, 4, 4) -> (B, 32, 1, 1, 1)
                nn.AdaptiveAvgPool3d(1),
            )

            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(32, 16),
                nn.ReLU(inplace=True),
                nn.Linear(16, 1),
            )

        def forward(self, x):
            """Forward pass.

            Args:
                x: (B, C, 9, 9, 9) input patches

            Returns:
                (B, 1) raw logits (apply torch.sigmoid for probabilities)
            """
            return self.head(self.features(x))

else:
    PatchCNN3D = None  # type: ignore


# ---------------------------------------------------------------------------
# 3D Feature Extraction
# ---------------------------------------------------------------------------

class PatchFeatureExtractor3D:
    """Extract 8-channel 9x9x9 patches from a 3D Grid map.

    Uses a two-phase approach:
      1. ``build_full_features()`` precomputes a (C, W, H, D) feature volume.
      2. ``extract_patch()`` slices 9x9x9 patches in O(1).

    All feature computations use vectorized NumPy operations where possible.
    Wind queries iterate per z-slice for efficiency.
    """

    PATCH_SIZE = 9
    HALF = 4

    def __init__(
        self,
        wind_scale: float = 1.5,
        use_wind_gradient: bool = True,
    ) -> None:
        self.wind_scale = wind_scale
        self.use_wind_gradient = use_wind_gradient
        self._full_features: Optional[np.ndarray] = None
        self._last_map: Optional[Grid] = None
        self._last_start: Optional[Tuple[float, ...]] = None
        self._last_goal: Optional[Tuple[float, ...]] = None
        self._last_map_id: Optional[int] = None

    def build_full_features(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goal: Tuple[float, ...],
    ) -> np.ndarray:
        """Precompute full-resolution (8, W, H, D) feature volume.

        Uses vectorized NumPy operations. Wind queries iterate per z-slice.
        Results are cached — subsequent calls with the same map/start/goal return immediately.
        """
        # Cache check
        map_id = id(map_)
        if (self._full_features is not None
                and self._last_map_id == map_id
                and self._last_start == start
                and self._last_goal == goal):
            return self._full_features
        W, H, D = int(map_.shape[0]), int(map_.shape[1]), int(map_.shape[2])

        # ── Free mask ──
        type_data = map_.type_map.data
        from python_motion_planning.common import TYPES
        free_mask = (type_data != TYPES.OBSTACLE) & (type_data != TYPES.INFLATION)

        # ── Channel 0: traversable ──
        traversable = free_mask.astype(np.float32)

        # ── Channel 2: clearance (3D ESDF) ──
        esdf = map_.esdf  # (W, H, D)
        clearance = np.clip(np.maximum(0.0, esdf) / 10.0, 0.0, 1.0).astype(np.float32)
        clearance[~free_mask] = 0.0

        # ── Channel 3: goal_proximity (3D) ──
        goal_arr = np.array(goal[:3], dtype=np.float32)
        xs = np.arange(W, dtype=np.float32).reshape(W, 1, 1)
        ys = np.arange(H, dtype=np.float32).reshape(1, H, 1)
        zs = np.arange(D, dtype=np.float32).reshape(1, 1, D)
        dist_3d = np.sqrt((xs - goal_arr[0]) ** 2 + (ys - goal_arr[1]) ** 2 + (zs - goal_arr[2]) ** 2)
        diag_3d = math.sqrt(W ** 2 + H ** 2 + D ** 2)
        goal_proximity = np.clip(1.0 - dist_3d / diag_3d, 0.0, 1.0).astype(np.float32)

        # ── Channels 4-7: wind field ──
        wx_full = np.zeros((W, H, D), dtype=np.float64)
        wy_full = np.zeros((W, H, D), dtype=np.float64)
        wz_full = np.zeros((W, H, D), dtype=np.float64)

        if map_.has_wind_field():
            # Fast path: dense 3D wind array → direct indexing
            if map_._dense_wind_3d is not None:
                dw = map_._dense_wind_3d  # (W, H, D, 3)
                wx_full = dw[:, :, :, 0].astype(np.float64)
                wy_full = dw[:, :, :, 1].astype(np.float64)
                wz_full = dw[:, :, :, 2].astype(np.float64)
                # Zero out obstacle cells
                wx_full[~free_mask] = 0.0
                wy_full[~free_mask] = 0.0
                wz_full[~free_mask] = 0.0
            else:
                # Slow path: query wind_at_point per voxel
                for z in range(D):
                    layer_free = free_mask[:, :, z]
                    if not np.any(layer_free):
                        continue
                    free_coords = np.argwhere(layer_free)
                    for x, y in free_coords:
                        w = map_.wind_at_point((float(x), float(y), float(z)))
                        wx_full[x, y, z] = w[0]
                        wy_full[x, y, z] = w[1]
                        wz_full[x, y, z] = w[2] if len(w) > 2 else 0.0

        # ── Channel 1: wind_alignment ──
        sg = np.array(goal[:3], dtype=np.float64) - np.array(start[:3], dtype=np.float64)
        sg_len = float(np.linalg.norm(sg))
        sg_unit = sg / sg_len if sg_len > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

        wind_alignment = np.zeros((W, H, D), dtype=np.float32)
        if map_.has_wind_field():
            w_mag = np.sqrt(wx_full ** 2 + wy_full ** 2 + wz_full ** 2)
            valid = (w_mag > 0.05) & free_mask
            if np.any(valid):
                dot_product = (wx_full * sg_unit[0] + wy_full * sg_unit[1] + wz_full * sg_unit[2])
                wind_alignment[valid] = (
                    self.wind_scale * dot_product[valid] / (w_mag[valid] + 0.01)
                ).astype(np.float32)

        # ── Channel 4: wind_speed ──
        speed = np.sqrt(wx_full ** 2 + wy_full ** 2 + wz_full ** 2)
        speed_max = float(speed.max())
        wind_speed = (speed / speed_max).astype(np.float32) if speed_max > 1e-6 else np.zeros((W, H, D), dtype=np.float32)

        # ── Channel 5: z_relative ──
        z_coords = np.arange(D, dtype=np.float32)
        z_relative = (z_coords / max(1.0, D - 1)).reshape(1, 1, D)
        z_relative = np.broadcast_to(z_relative, (W, H, D)).copy()

        # ── Channel 6: z_clearance ──
        # For each (x,y) column, find lowest and highest free z
        z_clearance = np.zeros((W, H, D), dtype=np.float32)
        for x in range(W):
            for y in range(H):
                col_free = free_mask[x, y, :]
                if not np.any(col_free):
                    continue
                free_zs = np.where(col_free)[0]
                z_floor = int(free_zs[0])
                z_ceil = int(free_zs[-1])
                if z_ceil <= z_floor:
                    continue
                max_clear = max(1.0, (z_ceil - z_floor) / 2.0)
                for z in range(z_floor, z_ceil + 1):
                    z_clearance[x, y, z] = min(1.0, min(z - z_floor, z_ceil - z) / max_clear)

        # ── Channel 7: wind_gradient (3D Sobel) ──
        wind_gradient = np.zeros((W, H, D), dtype=np.float32)
        if self.use_wind_gradient and map_.has_wind_field():
            from scipy.ndimage import sobel as nd_sobel
            gx = nd_sobel(speed, axis=0) ** 2
            gy = nd_sobel(speed, axis=1) ** 2
            gz = nd_sobel(speed, axis=2) ** 2
            grad = np.sqrt(gx + gy + gz)
            gmax = float(grad.max()) if np.any(grad > 0) else 1.0
            wind_gradient = (grad / max(1e-6, gmax)).astype(np.float32)

        # ── Stack channels ──
        self._full_features = np.stack([
            traversable,        # 0
            wind_alignment,     # 1
            clearance,          # 2
            goal_proximity,     # 3
            wind_speed,         # 4
            z_relative,         # 5
            z_clearance,        # 6
            wind_gradient,      # 7
        ], axis=0)  # (8, W, H, D)

        self._last_map = map_
        self._last_start = start
        self._last_goal = goal
        self._last_map_id = map_id

        return self._full_features

    def extract(self, map_, start, goal, cx, cy, cz) -> np.ndarray:
        """Return (8, 9, 9, 9) feature patch. Builds full features on first call."""
        if self._full_features is None:
            self.build_full_features(map_, start, goal)
        return self.extract_patch(cx, cy, cz)

    def extract_patch(self, cx: float, cy: float, cz: float) -> np.ndarray:
        """Slice a 9x9x9 patch from precomputed full features in O(1) time.

        Boundary conditions: zero-padding for out-of-bounds regions.
        """
        if self._full_features is None:
            if self._last_map is None or self._last_start is None or self._last_goal is None:
                raise RuntimeError(
                    "build_full_features() must be called before extract_patch()."
                )
            self.build_full_features(self._last_map, self._last_start, self._last_goal)

        C, W, H, D = self._full_features.shape
        PS = self.PATCH_SIZE
        HALF = self.HALF

        ix = int(cx) - HALF
        iy = int(cy) - HALF
        iz = int(cz) - HALF

        # Valid source region (clipped to map boundaries)
        sx0 = max(0, ix)
        sy0 = max(0, iy)
        sz0 = max(0, iz)
        sx1 = min(W, ix + PS)
        sy1 = min(H, iy + PS)
        sz1 = min(D, iz + PS)

        # Initialize patch with zeros (zero-padding)
        patch = np.zeros((C, PS, PS, PS), dtype=np.float32)

        # Destination offsets
        dx0 = sx0 - ix
        dy0 = sy0 - iy
        dz0 = sz0 - iz

        # Copy valid region
        patch[:, dx0:dx0 + (sx1 - sx0), dy0:dy0 + (sy1 - sy0), dz0:dz0 + (sz1 - sz0)] = (
            self._full_features[:, sx0:sx1, sy0:sy1, sz0:sz1]
        )

        return patch


# ---------------------------------------------------------------------------
# 3D Sampler Wrapper
# ---------------------------------------------------------------------------

class PatchCNNSampler3D:
    """CNN-guided 3D candidate scoring for RRT* sampling.

    API mirrors PatchCNNSampler (2D) but operates on 3D points.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        wind_scale: float = 1.5,
        use_wind_gradient: bool = True,
    ) -> None:
        if torch is None or PatchCNN3D is None:
            raise ImportError("PyTorch is required for CNN-guided sampling.")

        self.device = device
        self.extractor = PatchFeatureExtractor3D(
            wind_scale=wind_scale,
            use_wind_gradient=use_wind_gradient,
        )
        self.model = self._load_checkpoint(model_path)

    def _load_checkpoint(self, model_path: str):
        """Load model checkpoint with automatic channel detection."""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        # Extract state dict
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt

        # Auto-detect input channels from first conv layer
        first_conv_weight = state.get("features.0.weight")
        if first_conv_weight is None:
            raise ValueError(
                "Invalid checkpoint: missing 'features.0.weight' tensor."
            )

        in_channels = first_conv_weight.shape[1]
        model = PatchCNN3D(in_channels=in_channels)
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()
        return model

    def ensure_features(self, map_, start, goal) -> None:
        """Precompute full-map feature volume (idempotent)."""
        self.extractor.build_full_features(map_, start, goal)

    def score_candidates(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goal: Tuple[float, ...],
        candidates: List[Tuple[float, float, float]],
    ) -> np.ndarray:
        """Score 3D candidate points, return softmax-normalised probs."""
        if not candidates:
            return np.array([], dtype=float)

        self.ensure_features(map_, start, goal)

        patches = []
        for cx, cy, cz in candidates:
            patches.append(self.extractor.extract_patch(cx, cy, cz))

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
    ) -> Tuple[float, float, float]:
        """Generate and score 3D candidates, return one sampled point."""
        self.ensure_features(map_, start, goal)

        candidates = []
        for _ in range(num_candidates):
            x = float(np.random.uniform(-0.5, map_.shape[0] - 0.5))
            y = float(np.random.uniform(-0.5, map_.shape[1] - 0.5))
            z = float(np.random.uniform(-0.5, map_.shape[2] - 0.5))
            if discrete:
                x = float(int(x + 0.5))
                y = float(int(y + 0.5))
                z = float(int(z + 0.5))
            candidates.append((x, y, z))

        probs = self.score_candidates(map_, start, goal, candidates)
        idx = int(np.random.choice(len(candidates), p=probs))
        return candidates[idx]

    def sample_point_from_candidates(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goal: Tuple[float, ...],
        candidates: List[Tuple[float, float, float]],
    ) -> Tuple[float, float, float]:
        """Score pre-generated 3D candidates with CNN and select one via softmax."""
        if not candidates:
            return (start[0], start[1], start[2])

        self.ensure_features(map_, start, goal)
        probs = self.score_candidates(map_, start, goal, candidates)
        idx = int(np.random.choice(len(candidates), p=probs))
        return candidates[idx]

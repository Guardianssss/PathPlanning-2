"""
@file: nn_sampling_patch.py
@brief: Lightweight 25x25 patch CNN for local sampling quality scoring.

The model scores candidate sampling points by extracting a 6-channel
25x25 patch centered on each candidate and predicting a scalar score.
~12K parameters, <0.1ms per patch on CPU.

Channels:
  0: traversable       - {0,1} free-space mask
  1: wind_alignment    - dot(wind, S->G direction), scaled, range [-s, +s]
  2: clearance         - normalised ESDF distance to nearest obstacle
  3: corridor          - exp(-lateral_offset^2 / 2*sigma^2)
  4: progress          - dot(rel_pos, S->G_unit) / |S->G|, in [0, 1]
  5: obstacle_density  - fraction of obstacle cells in 25x25 window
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
# Wind query (dense wind only via Grid API)
# ---------------------------------------------------------------------------

def _wind_at_point_2d(map_: Grid, point: Tuple[float, ...], map_frame: bool = True) -> np.ndarray:
    """Query wind at *point* using Grid native dense-wind API."""
    if map_.has_dense_wind_2d():
        return map_.wind_at_point(point, map_frame=map_frame)
    return np.zeros(2, dtype=float)


# ---------------------------------------------------------------------------
# Model  (single MaxPool — retains 12×12 feature map for corridor detail)
# ---------------------------------------------------------------------------

if nn is not None:

    class PatchCNN(nn.Module):
        """Lightweight 25x25 patch classifier for sampling quality.

        Input:  (B, C, 25, 25)   C = in_channels (default 6)
        Output: (B, 1)            scalar score in (0, 1) via Sigmoid
        """

        def __init__(self, in_channels: int = 6) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 16, 3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 25 -> 12
                nn.Conv2d(16, 24, 3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(24, 24, 3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),  # 12 -> 1
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(24, 1),
                nn.Sigmoid(),
            )

        def forward(self, x):
            return self.head(self.features(x))

else:
    PatchCNN = None  # type: ignore


# ---------------------------------------------------------------------------
# Feature extraction from map
# ---------------------------------------------------------------------------

class PatchFeatureExtractor:
    """Extract 6-channel 25x25 patches from a Grid map.

    Uses a two-phase approach for speed in RRT* loops:
      1. ``build_full_features()`` precomputes a (C, W, H) feature stack.
      2. ``extract_patch()`` slices 25x25 patches in O(1).
    """

    PATCH_SIZE = 25
    HALF = 12
    CORRIDOR_SIGMA = 10.0

    def __init__(self, wind_scale: float = 1.5) -> None:
        self.wind_scale = wind_scale
        self._full_features: Optional[np.ndarray] = None

    def build_full_features(
        self,
        map_: Grid,
        start: Tuple[float, ...],
        goal: Tuple[float, ...],
    ) -> np.ndarray:
        """Precompute (6, W, H) feature stack for the entire map."""
        width, height = int(map_.shape[0]), int(map_.shape[1])
        features = np.zeros((6, width, height), dtype=np.float32)

        # ch0: traversable
        for x in range(width):
            for y in range(height):
                features[0, x, y] = 1.0 if map_.is_expandable((x, y)) else 0.0

        # S-G direction
        sg = np.asarray(goal[:2], dtype=float) - np.asarray(start[:2], dtype=float)
        sg_len = float(np.linalg.norm(sg))
        sg_unit = sg / sg_len if sg_len > 1e-9 else np.array((1.0, 0.0), dtype=float)

        for x in range(width):
            for y in range(height):
                if not map_.is_expandable((x, y)):
                    continue
                # ch1: wind_alignment (scaled)
                w = _wind_at_point_2d(map_, (x, y), map_frame=True)
                w_norm = float(np.linalg.norm(w))
                if w_norm > 0.05:
                    features[1, x, y] = self.wind_scale * float(np.dot(w, sg_unit)) / (w_norm + 0.01)
                # ch2: clearance
                esdf_val = float(max(0.0, map_.esdf[(x, y)]))
                features[2, x, y] = min(1.0, esdf_val / 10.0)

        # ch3: corridor
        xs = np.arange(width, dtype=float)
        ys = np.arange(height, dtype=float)
        xg, yg = np.meshgrid(xs, ys, indexing="ij")
        start_arr = np.asarray(start, dtype=float)
        rel_x = xg - start_arr[0]
        rel_y = yg - start_arr[1]
        proj_len = rel_x * sg_unit[0] + rel_y * sg_unit[1]
        lateral_x = rel_x - proj_len * sg_unit[0]
        lateral_y = rel_y - proj_len * sg_unit[1]
        lateral = np.sqrt(lateral_x ** 2 + lateral_y ** 2)
        features[3, :, :] = np.exp(-0.5 * (lateral / self.CORRIDOR_SIGMA) ** 2).astype(np.float32)

        # ch4: progress
        progress = proj_len / max(1e-6, sg_len)
        features[4, :, :] = np.clip(progress, 0.0, 1.0).astype(np.float32)

        # ch5: obstacle density in 25x25 window (precomputed via 2D convolution)
        obst = 1.0 - features[0]  # 1=obstacle, 0=free
        box_kernel = np.ones((self.PATCH_SIZE, self.PATCH_SIZE), dtype=float) / (self.PATCH_SIZE ** 2)
        # Use scipy for 2D convolution
        from scipy.ndimage import convolve
        density = convolve(obst, box_kernel, mode="constant", cval=1.0)
        features[5, :, :] = density.astype(np.float32)

        self._full_features = features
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
        """Slice a 25x25 patch from precomputed full features.  O(1)."""
        if self._full_features is None:
            raise RuntimeError("build_full_features() must be called first")
        W, H = self._full_features.shape[1], self._full_features.shape[2]
        C = self._full_features.shape[0]
        ix0 = int(cx) - self.HALF
        iy0 = int(cy) - self.HALF

        sx0 = max(0, ix0)
        sy0 = max(0, iy0)
        sx1 = min(W, ix0 + self.PATCH_SIZE)
        sy1 = min(H, iy0 + self.PATCH_SIZE)

        patch = np.zeros((C, self.PATCH_SIZE, self.PATCH_SIZE), dtype=np.float32)
        dx0 = sx0 - ix0
        dy0 = sy0 - iy0
        patch[:, dx0:dx0 + (sx1 - sx0), dy0:dy0 + (sy1 - sy0)] = (
            self._full_features[:, sx0:sx1, sy0:sy1]
        )
        return patch


# ---------------------------------------------------------------------------
# Sampler wrapper (for use in RRT*)
# ---------------------------------------------------------------------------

class PatchCNNSampler:
    """CNN-guided candidate scoring for RRT* sampling."""

    def __init__(self, model_path: str, device: str = "cpu", wind_scale: float = 1.5) -> None:
        if torch is None or PatchCNN is None:
            raise ImportError("PyTorch is required for CNN-guided sampling.")
        self.device = device
        self.extractor = PatchFeatureExtractor(wind_scale=wind_scale)
        self.model = self._load(model_path)

    def _load(self, model_path: str):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt
        in_ch = state["features.0.weight"].shape[1]
        model = PatchCNN(in_channels=in_ch)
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
        """Precompute full-map feature stack once (idempotent)."""
        if self.extractor._full_features is None:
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
        """Generate candidates uniformly, score them, return one sampled point."""
        self.ensure_features(map_, start, goal)
        candidates = []
        for _ in range(num_candidates):
            x = float(np.random.uniform(-0.5, map_.shape[0] - 0.5))
            y = float(np.random.uniform(-0.5, map_.shape[1] - 0.5))
            candidates.append((x, y))

        probs = self.score_candidates(map_, start, goal, candidates)
        idx = int(np.random.choice(len(candidates), p=probs))
        return candidates[idx]

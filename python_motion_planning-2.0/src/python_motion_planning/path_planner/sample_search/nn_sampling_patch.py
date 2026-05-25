"""
@file: nn_sampling_patch.py
@brief: Lightweight 25x25 patch CNN for local sampling quality scoring.

The model scores candidate sampling points by extracting a 4-channel
25x25 patch centered on each candidate and predicting a scalar score.
~9K parameters, <0.1ms per patch on CPU.

Channels:
  0: traversable     - {0,1} free-space mask
  1: wind_alignment  - dot(wind, S->G direction) in [-1, 1]
  2: clearance       - normalised ESDF distance to nearest obstacle
  3: corridor        - exp(-lateral_offset^2 / 2*sigma^2), sigma=10
  4: progress        - dot(rel_pos, S->G_unit) / |S->G|, in [0, 1]
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from python_motion_planning.common import Grid

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


# ---------------------------------------------------------------------------
# Wind helpers (duck-typed 2D)
# ---------------------------------------------------------------------------

def _has_wind_2d(map_: Grid) -> bool:
    return bool(getattr(map_, "wind2d_enabled", False))


def _wind_at_point_2d(map_: Grid, point: Tuple[float, ...], map_frame: bool = True) -> np.ndarray:
    if not _has_wind_2d(map_):
        return np.zeros(2, dtype=float)
    pm = tuple(float(v) for v in (point if map_frame else map_.world_to_map(point, discrete=False)))
    w = np.asarray(getattr(map_, "wind2d_base", np.zeros(2)), dtype=float).copy()
    for layer in getattr(map_, "wind2d_layers", []):
        b = layer.get("bounds")
        if b is None:
            continue
        if b[0][0] <= pm[0] <= b[0][1] and b[1][0] <= pm[1] <= b[1][1]:
            w += np.asarray(layer["vector"], dtype=float)
    return w


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

if nn is not None:

    class PatchCNN(nn.Module):
        """Lightweight 25x25 patch classifier for sampling quality.

        Input:  (B, 4, 25, 25)
        Output: (B, 1)  — scalar score in (0, 1) via Sigmoid
        """

        def __init__(self, in_channels: int = 5) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 16, 3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 25 -> 12
                nn.Conv2d(16, 24, 3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 12 -> 6
                nn.Conv2d(24, 24, 3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),  # 6 -> 1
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
    """Extract 4-channel 25x25 patches from a Grid map.

    Uses a two-phase approach for speed in RRT* loops:
      1. ``build_full_features()`` precomputes a (4, W, H) feature stack once.
      2. ``extract_patch()`` slices 25x25 patches from the precomputed stack
         in O(1) time.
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
        """Precompute (5, W, H) feature stack for the entire map.  Reuse across calls."""
        width, height = int(map_.shape[0]), int(map_.shape[1])
        features = np.zeros((5, width, height), dtype=np.float32)

        # ch0: traversable (vectorised over whole map)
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
                # ch1: wind_alignment (scaled for stronger wind sensitivity)
                w = _wind_at_point_2d(map_, (x, y), map_frame=True)
                w_norm = float(np.linalg.norm(w))
                if w_norm > 0.05:
                    features[1, x, y] = self.wind_scale * float(np.dot(w, sg_unit)) / (w_norm + 0.01)
                # ch2: clearance
                esdf_val = float(max(0.0, map_.esdf[(x, y)]))
                features[2, x, y] = min(1.0, esdf_val / 10.0)

        # ch3: corridor (world-frame lateral distance to S-G line)
        xs = np.arange(width, dtype=float)
        ys = np.arange(height, dtype=float)
        xg, yg = np.meshgrid(xs, ys, indexing="ij")
        start_arr = np.asarray(start, dtype=float)
        rel_x = xg - start_arr[0]
        rel_y = yg - start_arr[1]
        proj_len = rel_x * sg_unit[0] + rel_y * sg_unit[1]
        # lateral distance in world frame: |rel - proj_len * sg_unit|
        lateral_x = rel_x - proj_len * sg_unit[0]
        lateral_y = rel_y - proj_len * sg_unit[1]
        lateral = np.sqrt(lateral_x ** 2 + lateral_y ** 2)
        features[3, :, :] = np.exp(-0.5 * (lateral / self.CORRIDOR_SIGMA) ** 2).astype(np.float32)

        # ch4: progress along S->G direction (0 at start, 1 at goal)
        progress = proj_len / max(1e-6, sg_len)
        features[4, :, :] = np.clip(progress, 0.0, 1.0).astype(np.float32)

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
        """Return (4, 25, 25) feature patch.  Builds full features on first call."""
        if self._full_features is None:
            self.build_full_features(map_, start, goal)
        return self.extract_patch(cx, cy)

    def extract_patch(self, cx: float, cy: float) -> np.ndarray:
        """Slice a 25x25 patch from precomputed full features.  O(1)."""
        if self._full_features is None:
            raise RuntimeError("build_full_features() must be called first")
        W, H = self._full_features.shape[1], self._full_features.shape[2]
        ix0 = int(cx) - self.HALF
        iy0 = int(cy) - self.HALF

        # Compute slice boundaries with zero-padding
        sx0 = max(0, ix0)
        sy0 = max(0, iy0)
        sx1 = min(W, ix0 + self.PATCH_SIZE)
        sy1 = min(H, iy0 + self.PATCH_SIZE)

        num_ch = self._full_features.shape[0]
        patch = np.zeros((num_ch, self.PATCH_SIZE, self.PATCH_SIZE), dtype=np.float32)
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
            cfg = ckpt.get("model_config", {})
        else:
            state = ckpt
            cfg = {}
        in_ch = int(cfg.get("in_channels", len(state["features.0.weight"].shape) == 3 and state["features.0.weight"].shape[1] or 4))
        # Simpler: infer from state_dict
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
        """Score a list of candidate points, return softmax-normalised probs.

        Requires ``ensure_features()`` to have been called first.
        """
        if not candidates:
            return np.array([], dtype=float)

        patches = []
        for cx, cy in candidates:
            p = self.extractor.extract_patch(cx, cy)
            patches.append(p)

        batch = torch.from_numpy(np.stack(patches, axis=0)).to(self.device)
        with torch.no_grad():
            scores = self.model(batch).squeeze(-1).cpu().numpy()

        # softmax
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

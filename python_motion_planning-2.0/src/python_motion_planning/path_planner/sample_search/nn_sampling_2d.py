"""
@file: nn_sampling_2d.py
@brief: PyTorch CNN-based 2D neural-guided sampling heatmap utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from python_motion_planning.common import Grid

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - depends on user environment
    torch = None
    nn = None


def _has_wind_2d(map_: Grid) -> bool:
    return bool(getattr(map_, "wind2d_enabled", False))


def _wind_at_point_2d(map_: Grid, point: Tuple[float, ...], map_frame: bool = True) -> np.ndarray:
    if not _has_wind_2d(map_):
        return np.zeros(2, dtype=float)
    point_map = tuple(float(v) for v in (point if map_frame else map_.world_to_map(point, discrete=False)))
    wind = np.asarray(getattr(map_, "wind2d_base", np.zeros(2, dtype=float)), dtype=float).copy()
    for layer in getattr(map_, "wind2d_layers", []):
        bounds = layer.get("bounds")
        if bounds is None:
            continue
        if bounds[0][0] <= point_map[0] <= bounds[0][1] and bounds[1][0] <= point_map[1] <= bounds[1][1]:
            wind += np.asarray(layer["vector"], dtype=float)
    return wind


def _softmax_masked(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    probs = np.zeros_like(logits, dtype=float)
    valid = mask.astype(bool)
    if not np.any(valid):
        return probs
    masked_logits = np.where(valid, logits, -np.inf)
    finite_logits = masked_logits[valid]
    max_logit = float(np.max(finite_logits))
    exp_logits = np.zeros_like(logits, dtype=float)
    exp_logits[valid] = np.exp(masked_logits[valid] - max_logit)
    denom = float(np.sum(exp_logits[valid]))
    if denom <= 1e-12:
        probs[valid] = 1.0 / float(np.count_nonzero(valid))
        return probs
    probs[valid] = exp_logits[valid] / denom
    return probs


@dataclass
class NeuralSamplingMetadata2D:
    source: str
    model_path: Optional[str]
    feature_channels: int
    free_cells: int
    entropy: float
    peak_probability: float


if nn is not None:
    class ConvBlock2D(nn.Module):
        def __init__(self, in_channels: int, out_channels: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)


    class SamplingUNet2D(nn.Module):
        def __init__(self, in_channels: int = 11, base_channels: int = 24, out_channels: int = 1) -> None:
            super().__init__()
            c1 = base_channels
            c2 = base_channels * 2
            c3 = base_channels * 4

            self.enc1 = ConvBlock2D(in_channels, c1)
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = ConvBlock2D(c1, c2)
            self.pool2 = nn.MaxPool2d(2)
            self.bottleneck = ConvBlock2D(c2, c3)

            self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
            self.dec2 = ConvBlock2D(c2 + c2, c2)
            self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
            self.dec1 = ConvBlock2D(c1 + c1, c1)
            self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

        def _resize_like(self, src, ref):
            if src.shape[-2:] == ref.shape[-2:]:
                return src
            return nn.functional.interpolate(src, size=ref.shape[-2:], mode="bilinear", align_corners=False)

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool1(e1))
            b = self.bottleneck(self.pool2(e2))

            d2 = self.up2(b)
            d2 = self._resize_like(d2, e2)
            d2 = self.dec2(torch.cat([d2, e2], dim=1))

            d1 = self.up1(d2)
            d1 = self._resize_like(d1, e1)
            d1 = self.dec1(torch.cat([d1, e1], dim=1))
            return self.head(d1)
else:  # pragma: no cover
    SamplingUNet2D = None


class NeuralSamplingHeatmap2D:
    FEATURE_NAMES = (
        "free_space",
        "obstacle",
        "start_gaussian",
        "goal_gaussian",
        "goal_distance_inv",
        "corridor",
        "wind_x",
        "wind_y",
        "wind_alignment",
        "wind_speed",
        "clearance",
    )

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        start_goal_sigma: float = 5.0,
        corridor_sigma: float = 10.0,
    ) -> None:
        if torch is None or SamplingUNet2D is None:  # pragma: no cover
            raise ImportError("PyTorch is required for CNN-guided sampling.")
        if not model_path:
            raise ValueError("A PyTorch CNN checkpoint path is required for neural-guided sampling.")

        self.model_path = model_path
        self.device = device
        self.start_goal_sigma = start_goal_sigma
        self.corridor_sigma = corridor_sigma
        self._torch_model = self._load_model(model_path)

    def _load_model(self, model_path: str):
        path = Path(model_path)
        if path.suffix.lower() not in {".pt", ".pth"}:
            raise ValueError(f"CNN checkpoint must be a .pt or .pth file, got: {path}")
        if not path.exists():
            raise FileNotFoundError(f"Sampling model file not found: {path}")

        checkpoint = torch.load(path, map_location=self.device)
        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
        model_cfg = checkpoint.get("model_config", {}) if isinstance(checkpoint, dict) else {}
        in_channels = int(model_cfg.get("in_channels", len(self.FEATURE_NAMES)))
        base_channels = int(model_cfg.get("base_channels", 24))
        model = SamplingUNet2D(in_channels=in_channels, base_channels=base_channels)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def build_feature_stack(
        self,
        map_: Grid,
        start: Tuple[int, int],
        goal: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        height = int(map_.shape[1])
        width = int(map_.shape[0])

        xs = np.arange(width, dtype=float)[:, None]
        ys = np.arange(height, dtype=float)[None, :]
        xg = np.broadcast_to(xs, (width, height))
        yg = np.broadcast_to(ys, (width, height))

        traversable_mask = np.zeros((width, height), dtype=bool)
        obstacle_mask = np.zeros((width, height), dtype=bool)
        wind_x = np.zeros((width, height), dtype=float)
        wind_y = np.zeros((width, height), dtype=float)

        for x in range(width):
            for y in range(height):
                point = (x, y)
                traversable_mask[x, y] = bool(map_.is_expandable(point))
                obstacle_mask[x, y] = not traversable_mask[x, y]
                if traversable_mask[x, y] and _has_wind_2d(map_):
                    w = _wind_at_point_2d(map_, point, map_frame=True)
                    wind_x[x, y] = float(w[0])
                    wind_y[x, y] = float(w[1])

        start_arr = np.asarray(start, dtype=float)
        goal_arr = np.asarray(goal, dtype=float)

        start_sq = (xg - start_arr[0]) ** 2 + (yg - start_arr[1]) ** 2
        goal_sq = (xg - goal_arr[0]) ** 2 + (yg - goal_arr[1]) ** 2
        start_gaussian = np.exp(-0.5 * start_sq / max(1e-6, self.start_goal_sigma ** 2))
        goal_gaussian = np.exp(-0.5 * goal_sq / max(1e-6, self.start_goal_sigma ** 2))

        goal_distance = np.sqrt(goal_sq)
        goal_distance_inv = 1.0 / (1.0 + goal_distance)

        segment = goal_arr - start_arr
        segment_len = float(np.linalg.norm(segment))
        if segment_len <= 1e-9:
            corridor = np.ones((width, height), dtype=float)
            goal_unit = np.array((1.0, 0.0), dtype=float)
        else:
            goal_unit = segment / segment_len
            rel_x = xg - start_arr[0]
            rel_y = yg - start_arr[1]
            cross = np.abs(rel_x * segment[1] - rel_y * segment[0]) / segment_len
            corridor = np.exp(-0.5 * (cross / max(1e-6, self.corridor_sigma)) ** 2)

        wind_mag = np.sqrt(wind_x ** 2 + wind_y ** 2)
        wind_mag_norm = float(np.max(wind_mag[traversable_mask])) if np.any(traversable_mask) else 0.0
        if wind_mag_norm > 1e-9:
            wind_x = wind_x / wind_mag_norm
            wind_y = wind_y / wind_mag_norm
            wind_speed = wind_mag / wind_mag_norm
        else:
            wind_speed = np.zeros_like(wind_mag)

        wind_alignment = wind_x * goal_unit[0] + wind_y * goal_unit[1]

        clearance = np.maximum(map_.esdf, 0.0).astype(float)
        clearance_norm = float(np.max(clearance[traversable_mask])) if np.any(traversable_mask) else 0.0
        if clearance_norm > 1e-9:
            clearance = clearance / clearance_norm

        features = np.stack(
            [
                traversable_mask.astype(float),
                obstacle_mask.astype(float),
                start_gaussian,
                goal_gaussian,
                goal_distance_inv,
                corridor,
                wind_x,
                wind_y,
                wind_alignment,
                wind_speed,
                clearance,
            ],
            axis=0,
        )
        return features.astype(np.float32), traversable_mask

    def predict_distribution(
        self,
        map_: Grid,
        start: Tuple[int, int],
        goal: Tuple[int, int],
    ) -> Tuple[np.ndarray, NeuralSamplingMetadata2D]:
        features, traversable_mask = self.build_feature_stack(map_, start, goal)
        with torch.no_grad():
            x = torch.from_numpy(features[None, ...]).to(self.device)
            logits = self._torch_model(x).squeeze(0).squeeze(0).detach().cpu().numpy()
        logits = np.where(traversable_mask, logits, -1e9)
        probs = _softmax_masked(logits, traversable_mask)
        valid_probs = probs[traversable_mask]
        entropy = float(-np.sum(valid_probs * np.log(valid_probs + 1e-12))) if valid_probs.size else 0.0
        peak_probability = float(np.max(valid_probs)) if valid_probs.size else 0.0
        metadata = NeuralSamplingMetadata2D(
            source="pytorch-cnn",
            model_path=str(self.model_path),
            feature_channels=features.shape[0],
            free_cells=int(np.count_nonzero(traversable_mask)),
            entropy=entropy,
            peak_probability=peak_probability,
        )
        return probs, metadata

    def sample_point(
        self,
        probability_grid: np.ndarray,
        discrete: bool = True,
    ) -> Tuple[float, float]:
        flat = probability_grid.reshape(-1)
        total = float(np.sum(flat))
        if total <= 1e-12:
            raise ValueError("Sampling probability grid is empty.")
        idx = int(np.random.choice(flat.size, p=flat / total))
        x, y = np.unravel_index(idx, probability_grid.shape)
        if discrete:
            return (float(x), float(y))
        return (float(x) + np.random.uniform(-0.5, 0.5), float(y) + np.random.uniform(-0.5, 0.5))

    def metadata_dict(self, metadata: NeuralSamplingMetadata2D) -> Dict[str, object]:
        return {
            "source": metadata.source,
            "model_path": metadata.model_path,
            "feature_channels": metadata.feature_channels,
            "free_cells": metadata.free_cells,
            "entropy": metadata.entropy,
            "peak_probability": metadata.peak_probability,
        }

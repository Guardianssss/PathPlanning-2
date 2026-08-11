"""Versioned eight-channel 2D patch features and center-aware PatchCNN."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from python_motion_planning.common import Grid, TYPES

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - handled by public constructors
    torch = None
    nn = None


FEATURE_VERSION = "uav_energy_2d_8ch_v1"
CHANNEL_NAMES = (
    "traversable",
    "clearance",
    "wind_x",
    "wind_y",
    "wind_goal_alignment",
    "goal_dx",
    "goal_dy",
    "goal_distance",
)
NO_WIND_CHANNELS = ("wind_x", "wind_y", "wind_goal_alignment")
N_CHANNELS = len(CHANNEL_NAMES)
DEFAULT_PATCH_SIZE = 9
DEFAULT_WIND_REFERENCE_SPEED = 15.0
SUPPORTED_PATCH_SIZES = (5, 9, 15)


if nn is not None:
    class PatchCNN2D(nn.Module):
        """Small candidate-quality classifier using center and context features."""

        def __init__(self, in_channels: int = N_CHANNELS, patch_size: int = DEFAULT_PATCH_SIZE):
            super().__init__()
            if in_channels != N_CHANNELS:
                raise ValueError(f"{FEATURE_VERSION} requires {N_CHANNELS} channels.")
            if patch_size not in SUPPORTED_PATCH_SIZES:
                raise ValueError(f"patch_size must be one of {SUPPORTED_PATCH_SIZES}.")
            self.in_channels = int(in_channels)
            self.patch_size = int(patch_size)
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 24, 3, padding=1, bias=False),
                nn.GroupNorm(6, 24),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(24, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.ReLU(inplace=True),
            )
            self.head = nn.Sequential(
                nn.Linear(64, 32),
                nn.ReLU(inplace=True),
                nn.Dropout(0.20),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            features = self.features(x)
            center = features[:, :, features.shape[2] // 2, features.shape[3] // 2]
            context = features.mean(dim=(2, 3))
            return self.head(torch.cat((center, context), dim=1))
else:
    PatchCNN2D = None  # type: ignore


class PatchFeatureExtractor2D:
    def __init__(
        self,
        patch_size: int = DEFAULT_PATCH_SIZE,
        wind_reference_speed: float = DEFAULT_WIND_REFERENCE_SPEED,
        masked_channels: Iterable[str] = (),
    ) -> None:
        if patch_size not in SUPPORTED_PATCH_SIZES:
            raise ValueError(f"patch_size must be one of {SUPPORTED_PATCH_SIZES}.")
        if wind_reference_speed <= 0:
            raise ValueError("wind_reference_speed must be positive.")
        unknown = set(masked_channels) - set(CHANNEL_NAMES)
        if unknown:
            raise ValueError(f"Unknown masked feature channels: {sorted(unknown)}")
        self.patch_size = int(patch_size)
        self.half = self.patch_size // 2
        self.wind_reference_speed = float(wind_reference_speed)
        self.masked_channels = tuple(name for name in CHANNEL_NAMES if name in set(masked_channels))
        self.masked_channel_indices = tuple(CHANNEL_NAMES.index(name) for name in self.masked_channels)
        self._full_features: np.ndarray | None = None
        self._cache_key = None

    @property
    def feature_config(self) -> dict:
        return {
            "feature_version": FEATURE_VERSION,
            "channel_names": list(CHANNEL_NAMES),
            "in_channels": N_CHANNELS,
            "patch_size": self.patch_size,
            "wind_reference_speed": self.wind_reference_speed,
            "masked_channels": list(self.masked_channels),
        }

    def build_full_features(self, map_: Grid, start, goal) -> np.ndarray:
        if map_.dim != 2:
            raise ValueError("PatchFeatureExtractor2D requires a 2D Grid.")
        dense_x = getattr(map_, "_dense_wind_x", None)
        dense_y = getattr(map_, "_dense_wind_y", None)
        cache_key = (id(map_), tuple(start[:2]), tuple(goal[:2]), id(dense_x), id(dense_y))
        if self._full_features is not None and self._cache_key == cache_key:
            return self._full_features

        width, height = map_.shape
        free = (
            (map_.type_map.data != TYPES.OBSTACLE)
            & (map_.type_map.data != TYPES.INFLATION)
        )
        traversable = free.astype(np.float32)
        esdf = np.asarray(map_.esdf)
        if not np.any(esdf) and np.any(~free):
            map_.update_esdf()
            esdf = np.asarray(map_.esdf)
        clearance = np.clip(np.maximum(esdf, 0.0) / 10.0, 0.0, 1.0).astype(np.float32)
        clearance[~free] = 0.0

        wind = np.zeros((width, height, 2), dtype=np.float32)
        if dense_x is not None and dense_y is not None:
            wind[..., 0] = np.asarray(dense_x, dtype=np.float32)
            wind[..., 1] = np.asarray(dense_y, dtype=np.float32)
        elif map_.has_wind_field():
            for coordinate in np.argwhere(free):
                point = tuple(float(value) for value in coordinate)
                wind[tuple(coordinate)] = np.asarray(map_.wind_at_point(point), dtype=np.float32)[:2]
        wind[~free] = 0.0
        wind_scaled = np.clip(wind / self.wind_reference_speed, -1.0, 1.0)

        xs = np.arange(width, dtype=np.float32).reshape(width, 1)
        ys = np.arange(height, dtype=np.float32).reshape(1, height)
        goal_array = np.asarray(goal[:2], dtype=np.float32)
        dx = goal_array[0] - xs
        dy = goal_array[1] - ys
        distance = np.sqrt(dx**2 + dy**2)
        diagonal = max(1.0, math.hypot(width - 1, height - 1))
        goal_dx = np.broadcast_to(dx / max(1, width - 1), (width, height)).astype(np.float32)
        goal_dy = np.broadcast_to(dy / max(1, height - 1), (width, height)).astype(np.float32)
        goal_distance = np.clip(distance / diagonal, 0.0, 1.0).astype(np.float32)
        unit_x = np.divide(dx, distance, out=np.zeros_like(distance), where=distance > 1e-6)
        unit_y = np.divide(dy, distance, out=np.zeros_like(distance), where=distance > 1e-6)
        wind_norm = np.linalg.norm(wind, axis=-1)
        alignment = np.divide(
            wind[..., 0] * unit_x + wind[..., 1] * unit_y,
            wind_norm,
            out=np.zeros_like(distance),
            where=wind_norm > 1e-6,
        )
        alignment = np.clip(alignment, -1.0, 1.0).astype(np.float32)

        self._full_features = np.stack((
            traversable,
            clearance,
            wind_scaled[..., 0],
            wind_scaled[..., 1],
            alignment,
            goal_dx,
            goal_dy,
            goal_distance,
        )).astype(np.float32)
        if self.masked_channel_indices:
            self._full_features[list(self.masked_channel_indices)] = 0.0
        self._cache_key = cache_key
        return self._full_features

    def extract_patch(self, cx: float, cy: float) -> np.ndarray:
        if self._full_features is None:
            raise RuntimeError("build_full_features() must be called first.")
        channels, width, height = self._full_features.shape
        center_x, center_y = int(round(cx)), int(round(cy))
        start_x, start_y = center_x - self.half, center_y - self.half
        source_x0, source_y0 = max(0, start_x), max(0, start_y)
        source_x1 = min(width, start_x + self.patch_size)
        source_y1 = min(height, start_y + self.patch_size)
        destination_x, destination_y = source_x0 - start_x, source_y0 - start_y
        patch = np.zeros((channels, self.patch_size, self.patch_size), dtype=np.float32)
        patch[
            :,
            destination_x:destination_x + source_x1 - source_x0,
            destination_y:destination_y + source_y1 - source_y0,
        ] = self._full_features[:, source_x0:source_x1, source_y0:source_y1]
        return patch

    def extract(self, map_: Grid, start, goal, cx: float, cy: float) -> np.ndarray:
        self.build_full_features(map_, start, goal)
        return self.extract_patch(cx, cy)


def load_patch_cnn_checkpoint(model_path, device: str = "cpu"):
    if torch is None or PatchCNN2D is None:
        raise ImportError("PyTorch is required for the 2D PatchCNN pipeline.")
    checkpoint = torch.load(Path(model_path), map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Legacy checkpoint rejected: retrain with the 8-channel 2D pipeline.")
    config = checkpoint.get("model_config", {})
    if config.get("feature_version") != FEATURE_VERSION:
        raise ValueError(
            f"Checkpoint feature version {config.get('feature_version')!r} is incompatible "
            f"with {FEATURE_VERSION!r}."
        )
    if tuple(config.get("channel_names", ())) != CHANNEL_NAMES:
        raise ValueError("Checkpoint channel order does not match the 2D runtime extractor.")
    if int(config.get("in_channels", -1)) != N_CHANNELS:
        raise ValueError("Checkpoint channel count does not match the 2D feature contract.")
    patch_size = int(config.get("patch_size", -1))
    wind_reference_speed = float(config.get("wind_reference_speed", -1.0))
    model = PatchCNN2D(in_channels=N_CHANNELS, patch_size=patch_size)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    extractor = PatchFeatureExtractor2D(
        patch_size=patch_size,
        wind_reference_speed=wind_reference_speed,
        masked_channels=tuple(config.get("masked_channels", ())),
    )
    return model, extractor, config


class PatchCNNSampler2D:
    def __init__(self, model_path, device: str = "cpu") -> None:
        self.device = device
        self.model, self.extractor, self.model_config = load_patch_cnn_checkpoint(model_path, device)

    def score_candidates(self, map_: Grid, start, goal, candidates: Sequence[tuple[float, float]]) -> np.ndarray:
        if not candidates:
            return np.empty(0, dtype=float)
        self.extractor.build_full_features(map_, start, goal)
        batch = torch.from_numpy(np.stack([self.extractor.extract_patch(*point) for point in candidates])).to(self.device)
        with torch.inference_mode():
            return torch.sigmoid(self.model(batch).squeeze(-1)).cpu().numpy()


__all__ = [
    "FEATURE_VERSION",
    "CHANNEL_NAMES",
    "NO_WIND_CHANNELS",
    "N_CHANNELS",
    "DEFAULT_PATCH_SIZE",
    "DEFAULT_WIND_REFERENCE_SPEED",
    "SUPPORTED_PATCH_SIZES",
    "PatchCNN2D",
    "PatchFeatureExtractor2D",
    "PatchCNNSampler2D",
    "load_patch_cnn_checkpoint",
]

"""Feature extraction and the final V5A-0 3D candidate-ranking network."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from python_motion_planning.common import Grid, TYPES

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


FEATURE_VERSION = "uav_energy_12ch_v1"
CHANNEL_NAMES = (
    "traversable", "clearance", "wind_x", "wind_y", "wind_z",
    "wind_goal_alignment", "goal_dx", "goal_dy", "goal_dz",
    "goal_distance", "z_relative", "vertical_clearance",
)
NO_WIND_CHANNELS = ("wind_x", "wind_y", "wind_z", "wind_goal_alignment")
N_CHANNELS = len(CHANNEL_NAMES)
DEFAULT_PATCH_SIZE = 9
DEFAULT_WIND_REFERENCE_SPEED = 15.0
SUPPORTED_PATCH_SIZES = (9,)
SUPPORTED_CONTEXT_WINDOW_SIZES = (3, 6, 9, 12, 15)
ARCHITECTURE_NAMES = ("v5a0",)
ARCHITECTURE_DESCRIPTIONS = {
    "v5a0": "odd-aligned 8-channel environment backbone plus 4D goal embedding",
}
SPATIAL_CHANNELS = tuple(CHANNEL_NAMES.index(name) for name in (
    "traversable", "clearance", "wind_x", "wind_y", "wind_z",
    "wind_goal_alignment", "z_relative", "vertical_clearance",
))
GOAL_CHANNELS = tuple(CHANNEL_NAMES.index(name) for name in (
    "goal_dx", "goal_dy", "goal_dz", "goal_distance",
))


if nn is not None:
    def _center_feature(features):
        return features[
            :, :, features.shape[2] // 2, features.shape[3] // 2,
            features.shape[4] // 2,
        ]


    class _V5AlignedEnvironmentBackbone(nn.Module):
        """Map an 8x9x9x9 patch to an odd-aligned 32x5x5x5 grid."""

        def __init__(self, in_channels=8):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv3d(in_channels, 24, 3, padding=1, bias=False),
                nn.GroupNorm(6, 24), nn.GELU(),
                nn.Conv3d(24, 32, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv3d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv3d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.GELU(),
            )

        def forward(self, x):
            return self.features(x)


    class PatchCNN3DV5A0(nn.Module):
        """Final candidate ranker with an environment tensor and goal vector."""

        architecture = "v5a0"
        spatial_channels = SPATIAL_CHANNELS
        goal_channels = GOAL_CHANNELS

        def __init__(self, in_channels=N_CHANNELS, patch_size=DEFAULT_PATCH_SIZE):
            super().__init__()
            if in_channels != N_CHANNELS:
                raise ValueError(
                    f"{FEATURE_VERSION} requires {N_CHANNELS} channels, got {in_channels}."
                )
            if patch_size != DEFAULT_PATCH_SIZE:
                raise ValueError("V5A0 requires patch_size=9 for a centered 5^3 grid.")
            self.in_channels = int(in_channels)
            self.patch_size = int(patch_size)
            self.spatial_in_channels = len(self.spatial_channels)
            self.condition_features = len(self.goal_channels)
            self.backbone = _V5AlignedEnvironmentBackbone(self.spatial_in_channels)
            self.goal_encoder = nn.Sequential(
                nn.Linear(4, 16), nn.GELU(), nn.LayerNorm(16),
            )
            self.head = nn.Sequential(
                nn.Linear(80, 32), nn.ReLU(inplace=True),
                nn.Dropout(0.20), nn.Linear(32, 1),
            )

        def split_patch(self, patch):
            if patch.ndim != 5 or patch.shape[1] != N_CHANNELS:
                raise ValueError(
                    f"Expected a (B,{N_CHANNELS},9,9,9) patch, got {tuple(patch.shape)}."
                )
            center = self.patch_size // 2
            return (
                patch[:, self.spatial_channels],
                patch[:, self.goal_channels, center, center, center],
            )

        def forward(self, environment, goal_condition=None):
            if goal_condition is None:
                environment, goal_condition = self.split_patch(environment)
            if environment.ndim != 5 or environment.shape[1] != self.spatial_in_channels:
                raise ValueError("Spatial input must have shape (B,8,9,9,9).")
            if goal_condition.ndim != 2 or goal_condition.shape[1] != 4:
                raise ValueError("Goal condition must have shape (B,4).")
            if environment.shape[0] != goal_condition.shape[0]:
                raise ValueError("Spatial and goal-condition batch sizes must match.")
            features = self.backbone(environment)
            goal = self.goal_encoder(goal_condition)
            representation = torch.cat((
                _center_feature(features),
                features.mean(dim=(2, 3, 4)),
                goal,
            ), dim=1)
            return self.head(representation)


    PatchCNN3D = PatchCNN3DV5A0


    def build_patch_cnn_3d(
        architecture="v5a0", in_channels=N_CHANNELS, patch_size=DEFAULT_PATCH_SIZE,
    ):
        architecture = str(architecture).lower()
        if architecture != "v5a0":
            raise ValueError(
                f"Architecture {architecture!r} was retired; use 'v5a0'."
            )
        return PatchCNN3DV5A0(in_channels, patch_size)
else:
    PatchCNN3D = PatchCNN3DV5A0 = None  # type: ignore
    build_patch_cnn_3d = None  # type: ignore


class PatchFeatureExtractor3D:
    def __init__(
        self,
        patch_size=9,
        wind_reference_speed=15.0,
        masked_channels=(),
        context_window_size=None,
    ):
        if patch_size not in SUPPORTED_PATCH_SIZES:
            raise ValueError(f"patch_size must be one of {SUPPORTED_PATCH_SIZES}.")
        if context_window_size is None:
            context_window_size = patch_size
        if context_window_size not in SUPPORTED_CONTEXT_WINDOW_SIZES:
            raise ValueError(
                "context_window_size must be one of "
                f"{SUPPORTED_CONTEXT_WINDOW_SIZES}."
            )
        if wind_reference_speed <= 0:
            raise ValueError("wind_reference_speed must be positive.")
        self.patch_size = int(patch_size)
        self.half = self.patch_size // 2
        self.context_window_size = int(context_window_size)
        self.wind_reference_speed = float(wind_reference_speed)
        requested = set(masked_channels)
        unknown = sorted(requested - set(CHANNEL_NAMES))
        if unknown:
            raise ValueError(f"Unknown masked feature channels: {unknown}")
        self.masked_channels = tuple(name for name in CHANNEL_NAMES if name in requested)
        self.masked_channel_indices = tuple(
            CHANNEL_NAMES.index(name) for name in self.masked_channels
        )
        self._full_features = None
        self._cache_key = None

    @property
    def feature_config(self):
        return {
            "feature_version": FEATURE_VERSION,
            "channel_names": list(CHANNEL_NAMES),
            "in_channels": N_CHANNELS,
            "patch_size": self.patch_size,
            "context_window_size": self.context_window_size,
            "wind_reference_speed": self.wind_reference_speed,
            "masked_channels": list(self.masked_channels),
        }

    def build_full_features(self, map_: Grid, start, goal):
        cache_key = (id(map_), tuple(start), tuple(goal))
        if self._full_features is not None and cache_key == self._cache_key:
            return self._full_features
        width, height, depth = map_.shape
        free = (
            (map_.type_map.data != TYPES.OBSTACLE)
            & (map_.type_map.data != TYPES.INFLATION)
        )
        traversable = free.astype(np.float32)
        clearance = np.clip(np.maximum(map_.esdf, 0.0) / 10.0, 0.0, 1.0).astype(np.float32)
        clearance[~free] = 0.0

        wind = np.zeros((width, height, depth, 3), dtype=np.float32)
        if getattr(map_, "_dense_wind_3d", None) is not None:
            wind[...] = np.asarray(map_._dense_wind_3d, dtype=np.float32)
        elif map_.has_wind_field():
            for coordinate in np.argwhere(free):
                point = tuple(float(value) for value in coordinate)
                wind[tuple(coordinate)] = np.asarray(map_.wind_at_point(point), dtype=np.float32)
        wind[~free] = 0.0
        wind_scaled = np.clip(wind / self.wind_reference_speed, -1.0, 1.0).astype(np.float32)

        xs = np.arange(width, dtype=np.float32).reshape(width, 1, 1)
        ys = np.arange(height, dtype=np.float32).reshape(1, height, 1)
        zs = np.arange(depth, dtype=np.float32).reshape(1, 1, depth)
        goal = np.asarray(goal[:3], dtype=np.float32)
        dx, dy, dz = goal[0] - xs, goal[1] - ys, goal[2] - zs
        distance = np.sqrt(dx**2 + dy**2 + dz**2)
        diagonal = max(1.0, math.sqrt((width - 1)**2 + (height - 1)**2 + (depth - 1)**2))
        goal_dx = np.broadcast_to(dx / max(1, width - 1), (width, height, depth)).astype(np.float32)
        goal_dy = np.broadcast_to(dy / max(1, height - 1), (width, height, depth)).astype(np.float32)
        goal_dz = np.broadcast_to(dz / max(1, depth - 1), (width, height, depth)).astype(np.float32)
        goal_distance = np.clip(distance / diagonal, 0.0, 1.0).astype(np.float32)

        unit_x = np.divide(dx, distance, out=np.zeros_like(distance), where=distance > 1e-6)
        unit_y = np.divide(dy, distance, out=np.zeros_like(distance), where=distance > 1e-6)
        unit_z = np.divide(dz, distance, out=np.zeros_like(distance), where=distance > 1e-6)
        alignment = np.clip(
            (wind[..., 0] * unit_x + wind[..., 1] * unit_y + wind[..., 2] * unit_z)
            / self.wind_reference_speed, -1.0, 1.0,
        ).astype(np.float32)
        z_relative = np.broadcast_to(zs / max(1, depth - 1), (width, height, depth)).astype(np.float32)
        boundary_clearance = np.minimum(zs, (depth - 1) - zs)
        vertical_clearance = np.clip(
            np.minimum(np.broadcast_to(boundary_clearance, (width, height, depth)), np.maximum(map_.esdf, 0.0)) / 10.0,
            0.0, 1.0,
        ).astype(np.float32)
        vertical_clearance[~free] = 0.0

        self._full_features = np.stack((
            traversable, clearance,
            wind_scaled[..., 0], wind_scaled[..., 1], wind_scaled[..., 2],
            alignment, goal_dx, goal_dy, goal_dz, goal_distance,
            z_relative, vertical_clearance,
        )).astype(np.float32)
        if self.masked_channel_indices:
            self._full_features[list(self.masked_channel_indices)] = 0.0
        self._cache_key = cache_key
        return self._full_features

    def extract_patch(self, cx, cy, cz):
        if self._full_features is None:
            raise RuntimeError("build_full_features() must be called first.")
        if self.context_window_size != self.patch_size:
            return self._extract_resampled_context(cx, cy, cz)
        channels, width, height, depth = self._full_features.shape
        starts = [int(cx) - self.half, int(cy) - self.half, int(cz) - self.half]
        sizes = (width, height, depth)
        source_start = [max(0, starts[index]) for index in range(3)]
        source_end = [min(sizes[index], starts[index] + self.patch_size) for index in range(3)]
        destination = [source_start[index] - starts[index] for index in range(3)]
        patch = np.zeros(
            (channels, self.patch_size, self.patch_size, self.patch_size),
            dtype=np.float32,
        )
        patch[
            :, destination[0]:destination[0] + source_end[0] - source_start[0],
            destination[1]:destination[1] + source_end[1] - source_start[1],
            destination[2]:destination[2] + source_end[2] - source_start[2],
        ] = self._full_features[
            :, source_start[0]:source_end[0], source_start[1]:source_end[1],
            source_start[2]:source_end[2],
        ]
        return patch

    def _extract_resampled_context(self, cx, cy, cz):
        """Sample a centred physical context into the fixed 9-cube model input.

        V5A-0 is frozen at a 9x9x9 tensor input.  Sensitivity experiments vary
        only the physical context span and use trilinear interpolation to keep
        the candidate exactly at the central output voxel.  The P9 path above
        remains byte-for-byte identical to the production extractor.
        """
        center = np.asarray((int(cx), int(cy), int(cz)), dtype=np.float32)
        radius = (self.context_window_size - 1) / 2.0
        offsets = np.linspace(
            -radius, radius, self.patch_size, dtype=np.float32,
        )
        coordinates = np.meshgrid(
            center[0] + offsets,
            center[1] + offsets,
            center[2] + offsets,
            indexing="ij",
        )
        spatial_coordinates = np.stack(coordinates, axis=0)
        channels = self._full_features.shape[0]
        sample_coordinates = np.empty(
            (4, channels) + (self.patch_size,) * 3, dtype=np.float32,
        )
        sample_coordinates[0] = np.arange(channels, dtype=np.float32)[
            :, None, None, None
        ]
        sample_coordinates[1:] = spatial_coordinates[:, None]
        return map_coordinates(
            self._full_features,
            sample_coordinates,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        ).astype(np.float32, copy=False)

    def extract(self, map_, start, goal, cx, cy, cz):
        self.build_full_features(map_, start, goal)
        return self.extract_patch(cx, cy, cz)


def load_patch_cnn_checkpoint(model_path, device="cpu"):
    if torch is None:
        raise ImportError("PyTorch is required.")
    checkpoint = torch.load(Path(model_path), map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Unsupported checkpoint: expected a state_dict payload.")
    config = checkpoint.get("model_config", {})
    if config.get("feature_version") != FEATURE_VERSION:
        raise ValueError(
            f"Checkpoint feature version {config.get('feature_version')!r} "
            f"is incompatible with {FEATURE_VERSION!r}."
        )
    if tuple(config.get("channel_names", ())) != CHANNEL_NAMES:
        raise ValueError("Checkpoint channel order does not match the runtime extractor.")
    model = build_patch_cnn_3d(
        architecture=str(config.get("architecture", "")).lower(),
        in_channels=int(config["in_channels"]),
        patch_size=int(config["patch_size"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    extractor = PatchFeatureExtractor3D(
        patch_size=int(config["patch_size"]),
        wind_reference_speed=float(config["wind_reference_speed"]),
        masked_channels=tuple(config.get("masked_channels", ())),
    )
    return model, extractor, config


class PatchCNNSampler3D:
    def __init__(self, model_path, device="cpu"):
        self.device = device
        self.model, self.extractor, self.model_config = load_patch_cnn_checkpoint(model_path, device)

    def score_candidates(self, map_: Grid, start, goal, candidates: List[Tuple[float, float, float]]):
        if not candidates:
            return np.empty(0, dtype=float)
        self.extractor.build_full_features(map_, start, goal)
        batch = torch.from_numpy(np.stack([
            self.extractor.extract_patch(*candidate) for candidate in candidates
        ])).to(self.device)
        with torch.inference_mode():
            logits = self.model(batch).squeeze(-1)
            probabilities = torch.softmax(logits, dim=0)
        return probabilities.cpu().numpy()

    def sample_point_from_candidates(self, map_, start, goal, candidates):
        probabilities = self.score_candidates(map_, start, goal, candidates)
        if len(probabilities) == 0:
            return tuple(start[:3])
        return candidates[int(np.random.choice(len(candidates), p=probabilities))]


__all__ = [
    "FEATURE_VERSION", "CHANNEL_NAMES", "NO_WIND_CHANNELS", "N_CHANNELS",
    "SUPPORTED_PATCH_SIZES", "SUPPORTED_CONTEXT_WINDOW_SIZES",
    "ARCHITECTURE_NAMES", "ARCHITECTURE_DESCRIPTIONS",
    "SPATIAL_CHANNELS", "GOAL_CHANNELS", "PatchCNN3D", "PatchCNN3DV5A0",
    "build_patch_cnn_3d", "PatchFeatureExtractor3D", "PatchCNNSampler3D",
    "load_patch_cnn_checkpoint",
]

"""Physically scaled 12-channel 3D patch features and center-aware CNN."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np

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
NO_WIND_CHANNELS = (
    "wind_x", "wind_y", "wind_z", "wind_goal_alignment",
)
N_CHANNELS = len(CHANNEL_NAMES)
DEFAULT_PATCH_SIZE = 12
DEFAULT_WIND_REFERENCE_SPEED = 15.0
SUPPORTED_PATCH_SIZES = (3, 6, 9, 12, 15)


ARCHITECTURE_NAMES = ("v0", "v1", "v2", "v3", "v4")
ARCHITECTURE_DESCRIPTIONS = {
    "v0": "original PatchCNN3D: max-pool 9^3 to 4^3",
    "v1": "odd-aligned strided convolution: 9^3 to 5^3",
    "v2": "V1 stem with 3D ConvNeXt-V2/GRN blocks",
    "v3": "V2 with center-query attention readout",
    "v4": "V3 with explicit 8-channel spatial input and 4D goal-condition FiLM",
}


if nn is not None:
    def _validate_model_input(in_channels, patch_size, odd_aligned=False):
        if in_channels != N_CHANNELS:
            raise ValueError(
                f"{FEATURE_VERSION} requires {N_CHANNELS} channels, got {in_channels}."
            )
        if patch_size not in SUPPORTED_PATCH_SIZES:
            raise ValueError(f"patch_size must be one of {SUPPORTED_PATCH_SIZES}.")
        if odd_aligned and patch_size != 9:
            raise ValueError(
                "V1-V4 are controlled P9 ablations: patch_size must be 9 so "
                "the stride-2 convolution maps 9^3 to an odd 5^3 feature grid."
            )


    def _center_feature(features):
        return features[
            :, :, features.shape[2] // 2, features.shape[3] // 2,
            features.shape[4] // 2,
        ]


    def _score_head():
        return nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(inplace=True),
            nn.Dropout(0.20), nn.Linear(32, 1),
        )


    class PatchCNN3DV0(nn.Module):
        """Unchanged historical PatchCNN3D baseline."""

        architecture = "v0"

        def __init__(self, in_channels=N_CHANNELS, patch_size=DEFAULT_PATCH_SIZE):
            super().__init__()
            _validate_model_input(in_channels, patch_size)
            self.in_channels = int(in_channels)
            self.patch_size = int(patch_size)
            self.features = nn.Sequential(
                nn.Conv3d(in_channels, 24, 3, padding=1, bias=False),
                nn.GroupNorm(6, 24), nn.ReLU(inplace=True),
                nn.MaxPool3d(2),
                nn.Conv3d(24, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
                nn.Conv3d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
                nn.Conv3d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            )
            self.head = _score_head()

        def forward(self, x):
            features = self.features(x)
            center = _center_feature(features)
            context = features.mean(dim=(2, 3, 4))
            return self.head(torch.cat((center, context), dim=1))


    class PatchCNN3DV1(nn.Module):
        """V0 with only the ambiguous 4^3 grid replaced by an aligned 5^3 grid."""

        architecture = "v1"

        def __init__(self, in_channels=N_CHANNELS, patch_size=9):
            super().__init__()
            _validate_model_input(in_channels, patch_size, odd_aligned=True)
            self.in_channels = int(in_channels)
            self.patch_size = int(patch_size)
            self.features = nn.Sequential(
                nn.Conv3d(in_channels, 24, 3, padding=1, bias=False),
                nn.GroupNorm(6, 24), nn.ReLU(inplace=True),
                nn.Conv3d(24, 32, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
                nn.Conv3d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
                nn.Conv3d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            )
            self.head = _score_head()

        def forward(self, x):
            features = self.features(x)
            return self.head(torch.cat((
                _center_feature(features), features.mean(dim=(2, 3, 4))
            ), dim=1))


    class GlobalResponseNorm3D(nn.Module):
        """ConvNeXt-V2 GRN for channels-last 3D features (B,D,H,W,C)."""

        def __init__(self, channels):
            super().__init__()
            self.gamma = nn.Parameter(torch.zeros(1, 1, 1, 1, channels))
            self.beta = nn.Parameter(torch.zeros(1, 1, 1, 1, channels))

        def forward(self, x):
            response = torch.linalg.vector_norm(x, ord=2, dim=(1, 2, 3), keepdim=True)
            normalized = response / (response.mean(dim=-1, keepdim=True) + 1e-6)
            return x + self.gamma * (x * normalized) + self.beta


    class ConvNeXtV2Block3D(nn.Module):
        """Small 3D adaptation of a ConvNeXt-V2 residual block."""

        def __init__(self, channels=32, expansion=4, kernel_size=5):
            super().__init__()
            hidden = channels * expansion
            self.depthwise = nn.Conv3d(
                channels, channels, kernel_size, padding=kernel_size // 2,
                groups=channels,
            )
            self.norm = nn.LayerNorm(channels, eps=1e-6)
            self.expand = nn.Linear(channels, hidden)
            self.activation = nn.GELU()
            self.grn = GlobalResponseNorm3D(hidden)
            self.project = nn.Linear(hidden, channels)

        def forward(self, x):
            residual = x
            x = self.depthwise(x).permute(0, 2, 3, 4, 1)
            x = self.project(self.grn(self.activation(self.expand(self.norm(x)))))
            return residual + x.permute(0, 4, 1, 2, 3)


    class _ModernBackbone3D(nn.Module):
        def __init__(self, in_channels=N_CHANNELS):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv3d(in_channels, 24, 3, padding=1, bias=False),
                nn.GroupNorm(6, 24), nn.GELU(),
                nn.Conv3d(24, 32, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.GELU(),
            )
            self.blocks = nn.Sequential(
                ConvNeXtV2Block3D(32), ConvNeXtV2Block3D(32),
            )

        def forward(self, x):
            return self.blocks(self.stem(x))


    class PatchCNN3DV2(nn.Module):
        architecture = "v2"

        def __init__(self, in_channels=N_CHANNELS, patch_size=9):
            super().__init__()
            _validate_model_input(in_channels, patch_size, odd_aligned=True)
            self.in_channels = int(in_channels)
            self.patch_size = int(patch_size)
            self.features = _ModernBackbone3D(in_channels)
            self.head = _score_head()

        def forward(self, x):
            features = self.features(x)
            return self.head(torch.cat((
                _center_feature(features), features.mean(dim=(2, 3, 4))
            ), dim=1))


    class CenterQueryAttention3D(nn.Module):
        """One center query attends to all 125 positions on the 5^3 grid."""

        def __init__(self, channels=32, heads=2, grid_size=5):
            super().__init__()
            axis = torch.linspace(-1.0, 1.0, grid_size)
            coords = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
            self.register_buffer("relative_coordinates", coords.reshape(1, -1, 3))
            self.position = nn.Linear(3, channels, bias=False)
            self.attention = nn.MultiheadAttention(
                channels, heads, dropout=0.0, batch_first=True,
            )
            self.norm = nn.LayerNorm(channels)

        def forward(self, features):
            tokens = features.flatten(2).transpose(1, 2)
            tokens = tokens + self.position(self.relative_coordinates).to(tokens.dtype)
            center = _center_feature(features).unsqueeze(1)
            context, _ = self.attention(center, tokens, tokens, need_weights=False)
            return self.norm(center + context).squeeze(1)


    class PatchCNN3DV3(nn.Module):
        architecture = "v3"

        def __init__(self, in_channels=N_CHANNELS, patch_size=9):
            super().__init__()
            _validate_model_input(in_channels, patch_size, odd_aligned=True)
            self.in_channels = int(in_channels)
            self.patch_size = int(patch_size)
            self.features = _ModernBackbone3D(in_channels)
            self.context = CenterQueryAttention3D()
            self.head = _score_head()

        def forward(self, x):
            features = self.features(x)
            return self.head(torch.cat((
                _center_feature(features), self.context(features)
            ), dim=1))


    class PatchCNN3DV4(nn.Module):
        architecture = "v4"
        spatial_channels = tuple(CHANNEL_NAMES.index(name) for name in (
            "traversable", "clearance", "wind_x", "wind_y", "wind_z",
            "wind_goal_alignment", "z_relative", "vertical_clearance",
        ))
        goal_channels = tuple(CHANNEL_NAMES.index(name) for name in (
            "goal_dx", "goal_dy", "goal_dz", "goal_distance"
        ))

        def __init__(self, in_channels=N_CHANNELS, patch_size=9):
            super().__init__()
            _validate_model_input(in_channels, patch_size, odd_aligned=True)
            self.in_channels = int(in_channels)
            self.patch_size = int(patch_size)
            self.spatial_in_channels = len(self.spatial_channels)
            self.condition_features = len(self.goal_channels)
            self.features = _ModernBackbone3D(self.spatial_in_channels)
            self.condition = nn.Sequential(
                nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 64),
            )
            self.context = CenterQueryAttention3D()
            self.head = _score_head()

        def split_patch(self, patch):
            """Adapt a legacy/shared 12-channel patch to the true dual input."""
            if patch.ndim != 5 or patch.shape[1] != N_CHANNELS:
                raise ValueError(
                    f"Automatic V4 adaptation expects (B,{N_CHANNELS},P,P,P), "
                    f"got {tuple(patch.shape)}."
                )
            input_center = self.patch_size // 2
            environment = patch[:, self.spatial_channels]
            goal_condition = patch[
                :, self.goal_channels, input_center, input_center, input_center
            ]
            return environment, goal_condition

        def forward(self, environment, goal_condition=None):
            if goal_condition is None:
                environment, goal_condition = self.split_patch(environment)
            if environment.ndim != 5 or environment.shape[1] != self.spatial_in_channels:
                raise ValueError(
                    "Explicit V4 spatial input must have shape (B,8,P,P,P)."
                )
            if goal_condition.ndim != 2 or goal_condition.shape[1] != self.condition_features:
                raise ValueError("Explicit V4 goal condition must have shape (B,4).")
            if environment.shape[0] != goal_condition.shape[0]:
                raise ValueError("V4 spatial and condition batch sizes must match.")
            features = self.features.stem(environment)
            gamma, beta = self.condition(goal_condition).chunk(2, dim=1)
            features = features * (1.0 + gamma[:, :, None, None, None])
            features = features + beta[:, :, None, None, None]
            features = self.features.blocks(features)
            return self.head(torch.cat((
                _center_feature(features), self.context(features)
            ), dim=1))


    # Backward-compatible public name: old checkpoints without an architecture
    # field must continue to instantiate the exact historical V0 network.
    PatchCNN3D = PatchCNN3DV0


    _ARCHITECTURE_CLASSES = {
        "v0": PatchCNN3DV0,
        "v1": PatchCNN3DV1,
        "v2": PatchCNN3DV2,
        "v3": PatchCNN3DV3,
        "v4": PatchCNN3DV4,
    }


    def build_patch_cnn_3d(architecture="v0", in_channels=N_CHANNELS, patch_size=9):
        architecture = str(architecture).lower()
        if architecture not in _ARCHITECTURE_CLASSES:
            raise ValueError(
                f"Unknown architecture {architecture!r}; choose from {ARCHITECTURE_NAMES}."
            )
        return _ARCHITECTURE_CLASSES[architecture](in_channels, patch_size)
else:
    PatchCNN3D = None  # type: ignore
    PatchCNN3DV0 = PatchCNN3DV1 = PatchCNN3DV2 = None  # type: ignore
    PatchCNN3DV3 = PatchCNN3DV4 = None  # type: ignore
    build_patch_cnn_3d = None  # type: ignore


class PatchFeatureExtractor3D:
    def __init__(
        self,
        patch_size=DEFAULT_PATCH_SIZE,
        wind_reference_speed=DEFAULT_WIND_REFERENCE_SPEED,
        masked_channels=(),
    ):
        if patch_size not in SUPPORTED_PATCH_SIZES:
            raise ValueError(f"patch_size must be one of {SUPPORTED_PATCH_SIZES}.")
        if wind_reference_speed <= 0:
            raise ValueError("wind_reference_speed must be positive.")
        self.patch_size = int(patch_size)
        self.half = self.patch_size // 2
        self.wind_reference_speed = float(wind_reference_speed)
        requested_masked_channels = set(masked_channels)
        unknown_channels = sorted(requested_masked_channels - set(CHANNEL_NAMES))
        if unknown_channels:
            raise ValueError(f"Unknown masked feature channels: {unknown_channels}")
        self.masked_channels = tuple(
            name for name in CHANNEL_NAMES if name in requested_masked_channels
        )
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
            "wind_reference_speed": self.wind_reference_speed,
            "masked_channels": list(self.masked_channels),
        }

    def build_full_features(self, map_: Grid, start, goal):
        cache_key = (id(map_), tuple(start), tuple(goal))
        if self._full_features is not None and cache_key == self._cache_key:
            return self._full_features
        W, H, D = map_.shape
        free = (
            (map_.type_map.data != TYPES.OBSTACLE)
            & (map_.type_map.data != TYPES.INFLATION)
        )
        traversable = free.astype(np.float32)
        clearance = np.clip(np.maximum(map_.esdf, 0.0) / 10.0, 0.0, 1.0).astype(np.float32)
        clearance[~free] = 0.0

        wind = np.zeros((W, H, D, 3), dtype=np.float32)
        if getattr(map_, "_dense_wind_3d", None) is not None:
            wind[...] = np.asarray(map_._dense_wind_3d, dtype=np.float32)
        elif map_.has_wind_field():
            for coordinate in np.argwhere(free):
                point = tuple(float(value) for value in coordinate)
                wind[tuple(coordinate)] = np.asarray(map_.wind_at_point(point), dtype=np.float32)
        wind[~free] = 0.0
        wind_scaled = np.clip(
            wind / self.wind_reference_speed, -1.0, 1.0
        ).astype(np.float32)

        xs = np.arange(W, dtype=np.float32).reshape(W, 1, 1)
        ys = np.arange(H, dtype=np.float32).reshape(1, H, 1)
        zs = np.arange(D, dtype=np.float32).reshape(1, 1, D)
        goal = np.asarray(goal[:3], dtype=np.float32)
        dx, dy, dz = goal[0] - xs, goal[1] - ys, goal[2] - zs
        distance = np.sqrt(dx**2 + dy**2 + dz**2)
        diagonal = max(1.0, math.sqrt((W - 1)**2 + (H - 1)**2 + (D - 1)**2))
        goal_dx = np.broadcast_to(dx / max(1, W - 1), (W, H, D)).astype(np.float32)
        goal_dy = np.broadcast_to(dy / max(1, H - 1), (W, H, D)).astype(np.float32)
        goal_dz = np.broadcast_to(dz / max(1, D - 1), (W, H, D)).astype(np.float32)
        goal_distance = np.clip(distance / diagonal, 0.0, 1.0).astype(np.float32)

        unit_x = np.divide(dx, distance, out=np.zeros_like(distance), where=distance > 1e-6)
        unit_y = np.divide(dy, distance, out=np.zeros_like(distance), where=distance > 1e-6)
        unit_z = np.divide(dz, distance, out=np.zeros_like(distance), where=distance > 1e-6)
        alignment = np.clip(
            (wind[..., 0] * unit_x + wind[..., 1] * unit_y + wind[..., 2] * unit_z)
            / self.wind_reference_speed,
            -1.0, 1.0,
        ).astype(np.float32)

        z_relative = np.broadcast_to(zs / max(1, D - 1), (W, H, D)).astype(np.float32)
        boundary_clearance = np.minimum(zs, (D - 1) - zs)
        vertical_clearance = np.clip(
            np.minimum(np.broadcast_to(boundary_clearance, (W, H, D)), np.maximum(map_.esdf, 0.0))
            / 10.0,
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
        C, W, H, D = self._full_features.shape
        starts = [int(cx) - self.half, int(cy) - self.half, int(cz) - self.half]
        sizes = (W, H, D)
        source_start = [max(0, starts[d]) for d in range(3)]
        source_end = [min(sizes[d], starts[d] + self.patch_size) for d in range(3)]
        destination = [source_start[d] - starts[d] for d in range(3)]
        patch = np.zeros((C, self.patch_size, self.patch_size, self.patch_size), dtype=np.float32)
        patch[
            :, destination[0]:destination[0] + source_end[0] - source_start[0],
            destination[1]:destination[1] + source_end[1] - source_start[1],
            destination[2]:destination[2] + source_end[2] - source_start[2],
        ] = self._full_features[
            :, source_start[0]:source_end[0], source_start[1]:source_end[1],
            source_start[2]:source_end[2],
        ]
        return patch

    def extract(self, map_, start, goal, cx, cy, cz):
        self.build_full_features(map_, start, goal)
        return self.extract_patch(cx, cy, cz)


def load_patch_cnn_checkpoint(model_path, device="cpu"):
    if torch is None:
        raise ImportError("PyTorch is required.")
    checkpoint = torch.load(Path(model_path), map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Legacy checkpoint rejected: retrain with the 12-channel pipeline.")
    config = checkpoint.get("model_config", {})
    if config.get("feature_version") != FEATURE_VERSION:
        raise ValueError(
            f"Checkpoint feature version {config.get('feature_version')!r} is incompatible with {FEATURE_VERSION!r}."
        )
    if tuple(config.get("channel_names", ())) != CHANNEL_NAMES:
        raise ValueError("Checkpoint channel order does not match the runtime extractor.")
    architecture = str(config.get("architecture", "v0")).lower()
    legacy_architecture = "center_context_patchcnn3d_v1"
    if architecture == legacy_architecture:
        architecture = "v0"
    model = build_patch_cnn_3d(
        architecture=architecture,
        in_channels=int(config["in_channels"]), patch_size=int(config["patch_size"])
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
        self.model, self.extractor, self.model_config = load_patch_cnn_checkpoint(
            model_path, device
        )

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
    "SUPPORTED_PATCH_SIZES", "ARCHITECTURE_NAMES", "ARCHITECTURE_DESCRIPTIONS",
    "PatchCNN3D", "PatchCNN3DV0", "PatchCNN3DV1", "PatchCNN3DV2",
    "PatchCNN3DV3", "PatchCNN3DV4", "build_patch_cnn_3d",
    "PatchFeatureExtractor3D", "PatchCNNSampler3D", "load_patch_cnn_checkpoint",
]

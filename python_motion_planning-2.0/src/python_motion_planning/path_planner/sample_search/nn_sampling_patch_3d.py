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
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    F = None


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


LEGACY_ARCHITECTURE_NAMES = ("v0", "v1", "v2", "v3", "v4")
V5_ARCHITECTURE_NAMES = ("v5a", "v5b", "v5c", "v5d", "v5e")
V5A_REFINEMENT_ARCHITECTURE_NAMES = (
    "v5a0", "v5a1", "v5a2", "v5a3", "v5a4", "v5a5",
)
ARCHITECTURE_NAMES = (
    LEGACY_ARCHITECTURE_NAMES + V5_ARCHITECTURE_NAMES
    + V5A_REFINEMENT_ARCHITECTURE_NAMES
)
ARCHITECTURE_DESCRIPTIONS = {
    "v0": "original PatchCNN3D: max-pool 9^3 to 4^3",
    "v1": "odd-aligned strided convolution: 9^3 to 5^3",
    "v2": "V1 stem with 3D ConvNeXt-V2/GRN blocks",
    "v3": "V2 with center-query attention readout",
    "v4": "V3 with explicit 8-channel spatial input and 4D goal-condition FiLM",
    "v5a": "V1-aligned 8-channel backbone with a separate 4D goal embedding",
    "v5b": "V5-A with goal-conditioned spatial attention",
    "v5c": "V5-B trained with within-state candidate-list ranking",
    "v5d": "V5-C with feasibility, energy-to-go, and progress auxiliary heads",
    "v5e": "V5-D trained with model-in-the-loop hard-example replay",
    "v5a0": "exact V5-A baseline under the accelerated training pipeline",
    "v5a1": "V5-A with separate unit-direction and distance encoders",
    "v5a2": "V5-A1 with zero-initialised local 3^3 residual context",
    "v5a3": "V5-A2 with deterministic goal-directional context pooling",
    "v5a4": "V5-A3 with zero-initialised late residual FiLM",
    "v5a5": "post-hoc temperature-calibrated V5-A4 deployment model",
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
                "V1-V5 are controlled P9 ablations: patch_size must be 9 so "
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


    class _DualInputPatchCNN3D(nn.Module):
        """Shared input adapter for the V5 controlled ablation family."""

        spatial_channels = PatchCNN3DV4.spatial_channels
        goal_channels = PatchCNN3DV4.goal_channels

        def _init_input_contract(self, in_channels, patch_size):
            _validate_model_input(in_channels, patch_size, odd_aligned=True)
            self.in_channels = int(in_channels)
            self.patch_size = int(patch_size)
            self.spatial_in_channels = len(self.spatial_channels)
            self.condition_features = len(self.goal_channels)

        def split_patch(self, patch):
            if patch.ndim != 5 or patch.shape[1] != N_CHANNELS:
                raise ValueError(
                    f"Automatic V5 adaptation expects (B,{N_CHANNELS},P,P,P), "
                    f"got {tuple(patch.shape)}."
                )
            center = self.patch_size // 2
            return (
                patch[:, self.spatial_channels],
                patch[:, self.goal_channels, center, center, center],
            )

        def _adapt_inputs(self, environment, goal_condition):
            if goal_condition is None:
                environment, goal_condition = self.split_patch(environment)
            if environment.ndim != 5 or environment.shape[1] != self.spatial_in_channels:
                raise ValueError("Explicit V5 spatial input must have shape (B,8,P,P,P).")
            if goal_condition.ndim != 2 or goal_condition.shape[1] != 4:
                raise ValueError("Explicit V5 goal condition must have shape (B,4).")
            if environment.shape[0] != goal_condition.shape[0]:
                raise ValueError("V5 spatial and goal-condition batch sizes must match.")
            return environment, goal_condition


    class _V5AlignedEnvironmentBackbone(nn.Module):
        """The effective V1 odd-aligned backbone, restricted to environment channels."""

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


    class GoalConditionedAttention3D(nn.Module):
        """Use the goal embedding to select spatial evidence from the aligned 5^3 grid."""

        def __init__(self, channels=32, goal_features=16, heads=2, grid_size=5):
            super().__init__()
            axis = torch.linspace(-1.0, 1.0, grid_size)
            coords = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
            self.register_buffer("relative_coordinates", coords.reshape(1, -1, 3))
            self.position = nn.Linear(3, channels, bias=False)
            self.goal_query = nn.Linear(goal_features, channels, bias=False)
            self.center_query = nn.Linear(channels, channels, bias=False)
            self.attention = nn.MultiheadAttention(
                channels, heads, dropout=0.0, batch_first=True,
            )
            self.norm = nn.LayerNorm(channels)

        def forward(self, features, goal_embedding):
            tokens = features.flatten(2).transpose(1, 2)
            tokens = tokens + self.position(self.relative_coordinates).to(tokens.dtype)
            center = _center_feature(features)
            query = (
                self.center_query(center) + self.goal_query(goal_embedding)
            ).unsqueeze(1)
            context, _ = self.attention(query, tokens, tokens, need_weights=False)
            return self.norm(query + context).squeeze(1)


    class PatchCNN3DV5A(_DualInputPatchCNN3D):
        architecture = "v5a"

        def __init__(self, in_channels=N_CHANNELS, patch_size=9):
            super().__init__()
            self._init_input_contract(in_channels, patch_size)
            self.backbone = _V5AlignedEnvironmentBackbone(self.spatial_in_channels)
            self.goal_encoder = nn.Sequential(
                nn.Linear(4, 16), nn.GELU(), nn.LayerNorm(16),
            )
            self.head = nn.Sequential(
                nn.Linear(80, 32), nn.ReLU(inplace=True),
                nn.Dropout(0.20), nn.Linear(32, 1),
            )

        def forward(self, environment, goal_condition=None):
            environment, goal_condition = self._adapt_inputs(environment, goal_condition)
            features = self.backbone(environment)
            goal = self.goal_encoder(goal_condition)
            representation = torch.cat((
                _center_feature(features), features.mean(dim=(2, 3, 4)), goal,
            ), dim=1)
            return self.head(representation)


    class PatchCNN3DV5B(_DualInputPatchCNN3D):
        architecture = "v5b"

        def __init__(self, in_channels=N_CHANNELS, patch_size=9):
            super().__init__()
            self._init_input_contract(in_channels, patch_size)
            self.backbone = _V5AlignedEnvironmentBackbone(self.spatial_in_channels)
            self.goal_encoder = nn.Sequential(
                nn.Linear(4, 16), nn.GELU(), nn.LayerNorm(16),
            )
            self.context = GoalConditionedAttention3D(goal_features=16)
            self.head = nn.Sequential(
                nn.Linear(80, 32), nn.ReLU(inplace=True),
                nn.Dropout(0.20), nn.Linear(32, 1),
            )

        def representation(self, environment, goal_condition=None):
            environment, goal_condition = self._adapt_inputs(environment, goal_condition)
            features = self.backbone(environment)
            goal = self.goal_encoder(goal_condition)
            return torch.cat((
                _center_feature(features), self.context(features, goal), goal,
            ), dim=1)

        def forward(self, environment, goal_condition=None):
            return self.head(self.representation(environment, goal_condition))


    class PatchCNN3DV5C(PatchCNN3DV5B):
        architecture = "v5c"


    class PatchCNN3DV5D(PatchCNN3DV5B):
        architecture = "v5d"

        def __init__(self, in_channels=N_CHANNELS, patch_size=9):
            super().__init__(in_channels, patch_size)
            self.ranking_head = self.head
            del self.head
            self.feasibility_head = nn.Linear(80, 1)
            self.energy_head = nn.Sequential(nn.Linear(80, 32), nn.GELU(), nn.Linear(32, 1))
            self.progress_head = nn.Sequential(nn.Linear(80, 16), nn.GELU(), nn.Linear(16, 1))

        def forward_outputs(self, environment, goal_condition=None):
            representation = self.representation(environment, goal_condition)
            ranking_logit = self.ranking_head(representation)
            feasibility_logit = self.feasibility_head(representation)
            energy = torch.sigmoid(self.energy_head(representation))
            progress = torch.sigmoid(self.progress_head(representation))
            # Interpretable online fusion: infeasibility and energy penalise a
            # candidate while goal progress rewards it.  Auxiliary heads remain
            # separately supervised and available for diagnostics.
            score_logit = (
                ranking_logit + 0.25 * F.logsigmoid(feasibility_logit)
                - 0.25 * energy + 0.10 * progress
            )
            return {
                "score_logit": score_logit, "ranking_logit": ranking_logit,
                "feasibility_logit": feasibility_logit,
                "energy": energy, "progress": progress,
            }

        def forward(self, environment, goal_condition=None):
            # Runtime samplers retain the historical scalar-logit interface.
            return self.forward_outputs(environment, goal_condition)["score_logit"]


    class PatchCNN3DV5E(PatchCNN3DV5D):
        architecture = "v5e"


    class _SplitGoalEncoder3D(nn.Module):
        """Encode goal direction and remaining distance on separate scales."""

        def __init__(self):
            super().__init__()
            self.direction = nn.Sequential(
                nn.Linear(3, 8), nn.GELU(), nn.LayerNorm(8),
            )
            self.distance = nn.Sequential(
                nn.Linear(1, 8), nn.GELU(), nn.LayerNorm(8),
            )

        def forward(self, condition):
            delta = condition[:, :3]
            unit_direction = F.normalize(delta, dim=1, eps=1e-6)
            return torch.cat((
                self.direction(unit_direction), self.distance(condition[:, 3:4]),
            ), dim=1)


    class _V5ARefinementBase(_DualInputPatchCNN3D):
        """Controlled V5-A refinements with an invariant 80D score-head input."""

        use_split_goal = False
        use_local_context = False
        use_directional_context = False
        use_residual_film = False

        def __init__(self, in_channels=N_CHANNELS, patch_size=9):
            super().__init__()
            self._init_input_contract(in_channels, patch_size)
            self.backbone = _V5AlignedEnvironmentBackbone(self.spatial_in_channels)
            self.goal_encoder = (
                _SplitGoalEncoder3D() if self.use_split_goal else
                nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.LayerNorm(16))
            )
            if self.use_local_context:
                self.local_gate = nn.Parameter(torch.zeros(()))
            if self.use_directional_context:
                axis = torch.linspace(-1.0, 1.0, 5)
                coordinates = torch.stack(
                    torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1,
                ).reshape(1, -1, 3)
                self.register_buffer("relative_coordinates", coordinates)
                self.direction_gate = nn.Parameter(torch.zeros(()))
                self.direction_log_scale = nn.Parameter(torch.tensor(math.log(2.0)))
            if self.use_residual_film:
                self.film = nn.Linear(16, 64)
                # Exact V5-A3 behaviour at initialisation while retaining a
                # non-zero gradient for the final FiLM projection.
                nn.init.zeros_(self.film.weight)
                nn.init.zeros_(self.film.bias)
            self.head = nn.Sequential(
                nn.Linear(80, 32), nn.ReLU(inplace=True),
                nn.Dropout(0.20), nn.Linear(32, 1),
            )

        @staticmethod
        def _unit_goal_direction(goal_condition):
            return F.normalize(goal_condition[:, :3], dim=1, eps=1e-6)

        def _condition_features(self, features, goal, goal_condition):
            if not self.use_residual_film:
                return features
            gamma, beta = self.film(goal).chunk(2, dim=1)
            return features + gamma[:, :, None, None, None] * features + beta[:, :, None, None, None]

        def _context(self, features, goal_condition):
            global_context = features.mean(dim=(2, 3, 4))
            context = global_context
            if self.use_local_context:
                local_context = features[:, :, 1:4, 1:4, 1:4].mean(dim=(2, 3, 4))
                context = context + torch.tanh(self.local_gate) * (
                    local_context - global_context
                )
            if self.use_directional_context:
                direction = self._unit_goal_direction(goal_condition)
                coordinates = self.relative_coordinates.to(
                    device=features.device, dtype=features.dtype,
                )
                alignment = torch.sum(coordinates * direction[:, None, :], dim=-1)
                scale = torch.exp(self.direction_log_scale).clamp(0.25, 8.0)
                weights = torch.softmax(scale * alignment, dim=1)
                tokens = features.flatten(2).transpose(1, 2)
                directional = torch.sum(tokens * weights[:, :, None], dim=1)
                context = context + torch.tanh(self.direction_gate) * (
                    directional - global_context
                )
            return context

        def representation(self, environment, goal_condition=None):
            environment, goal_condition = self._adapt_inputs(environment, goal_condition)
            features = self.backbone(environment)
            goal = self.goal_encoder(goal_condition)
            features = self._condition_features(features, goal, goal_condition)
            return torch.cat((
                _center_feature(features), self._context(features, goal_condition), goal,
            ), dim=1)

        def forward(self, environment, goal_condition=None):
            return self.head(self.representation(environment, goal_condition))


    class PatchCNN3DV5A0(_V5ARefinementBase):
        architecture = "v5a0"


    class PatchCNN3DV5A1(_V5ARefinementBase):
        architecture = "v5a1"
        use_split_goal = True


    class PatchCNN3DV5A2(PatchCNN3DV5A1):
        architecture = "v5a2"
        use_local_context = True


    class PatchCNN3DV5A3(PatchCNN3DV5A2):
        architecture = "v5a3"
        use_directional_context = True


    class PatchCNN3DV5A4(PatchCNN3DV5A3):
        architecture = "v5a4"
        use_residual_film = True


    class PatchCNN3DV5A5(PatchCNN3DV5A4):
        """A4 weights with post-hoc temperature stored in model_config."""

        architecture = "v5a5"

        def __init__(self, in_channels=N_CHANNELS, patch_size=9):
            super().__init__(in_channels, patch_size)
            self.register_buffer("score_temperature", torch.ones(()))

        def forward(self, environment, goal_condition=None):
            temperature = self.score_temperature.clamp_min(1e-3)
            return super().forward(environment, goal_condition) / temperature


    # Backward-compatible public name: old checkpoints without an architecture
    # field must continue to instantiate the exact historical V0 network.
    PatchCNN3D = PatchCNN3DV0


    _ARCHITECTURE_CLASSES = {
        "v0": PatchCNN3DV0,
        "v1": PatchCNN3DV1,
        "v2": PatchCNN3DV2,
        "v3": PatchCNN3DV3,
        "v4": PatchCNN3DV4,
        "v5a": PatchCNN3DV5A,
        "v5b": PatchCNN3DV5B,
        "v5c": PatchCNN3DV5C,
        "v5d": PatchCNN3DV5D,
        "v5e": PatchCNN3DV5E,
        "v5a0": PatchCNN3DV5A0,
        "v5a1": PatchCNN3DV5A1,
        "v5a2": PatchCNN3DV5A2,
        "v5a3": PatchCNN3DV5A3,
        "v5a4": PatchCNN3DV5A4,
        "v5a5": PatchCNN3DV5A5,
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
    PatchCNN3DV5A = PatchCNN3DV5B = PatchCNN3DV5C = None  # type: ignore
    PatchCNN3DV5D = PatchCNN3DV5E = None  # type: ignore
    PatchCNN3DV5A0 = PatchCNN3DV5A1 = PatchCNN3DV5A2 = None  # type: ignore
    PatchCNN3DV5A3 = PatchCNN3DV5A4 = PatchCNN3DV5A5 = None  # type: ignore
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
    "SUPPORTED_PATCH_SIZES", "ARCHITECTURE_NAMES", "LEGACY_ARCHITECTURE_NAMES",
    "V5_ARCHITECTURE_NAMES", "V5A_REFINEMENT_ARCHITECTURE_NAMES",
    "ARCHITECTURE_DESCRIPTIONS",
    "PatchCNN3D", "PatchCNN3DV0", "PatchCNN3DV1", "PatchCNN3DV2",
    "PatchCNN3DV3", "PatchCNN3DV4", "PatchCNN3DV5A", "PatchCNN3DV5B",
    "PatchCNN3DV5C", "PatchCNN3DV5D", "PatchCNN3DV5E", "build_patch_cnn_3d",
    "PatchCNN3DV5A0", "PatchCNN3DV5A1", "PatchCNN3DV5A2",
    "PatchCNN3DV5A3", "PatchCNN3DV5A4", "PatchCNN3DV5A5",
    "PatchFeatureExtractor3D", "PatchCNNSampler3D", "load_patch_cnn_checkpoint",
]

"""Online, tree-conditioned candidate rankers for energy-aware RRT* ablations."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    CHANNEL_NAMES,
    FEATURE_VERSION,
    N_CHANNELS,
    PatchFeatureExtractor3D,
)

SPATIAL_CHANNEL_INDICES = tuple(
    CHANNEL_NAMES.index(name) for name in (
        "traversable", "clearance", "wind_x", "wind_y", "wind_z",
        "wind_goal_alignment", "z_relative", "vertical_clearance",
    )
)
GOAL_CHANNEL_INDICES = tuple(
    CHANNEL_NAMES.index(name) for name in (
        "goal_dx", "goal_dy", "goal_dz", "goal_distance",
    )
)

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


STATE_FEATURE_NAMES = (
    "parent_g_norm", "edge_energy_norm", "goal_distance_norm",
    "best_goal_distance_norm", "stagnation_norm", "has_solution",
    "incumbent_energy_norm", "candidate_distance_norm",
    "edge_dir_x", "edge_dir_y", "edge_dir_z", "rewire_gain_norm",
)
STATE_FEATURES = len(STATE_FEATURE_NAMES)
GLOBAL_CHANNEL_INDICES = tuple(
    CHANNEL_NAMES.index(name) for name in (
        "traversable", "clearance", "wind_x", "wind_y", "wind_z",
        "wind_goal_alignment", "z_relative", "vertical_clearance",
    )
)


def extract_coarse_patch(full_features, point, size=9, stride=4):
    """Extract a zero-padded, low-resolution spatial context cube."""
    selected = np.asarray(full_features[list(GLOBAL_CHANNEL_INDICES)], dtype=np.float32)
    output = np.zeros((len(GLOBAL_CHANNEL_INDICES), size, size, size), dtype=np.float32)
    center = np.rint(np.asarray(point, dtype=float)).astype(int)
    offsets = (np.arange(size) - size // 2) * int(stride)
    shape = np.asarray(selected.shape[1:], dtype=int)
    for ix, dx in enumerate(offsets):
        x = center[0] + dx
        if not 0 <= x < shape[0]:
            continue
        for iy, dy in enumerate(offsets):
            y = center[1] + dy
            if not 0 <= y < shape[1]:
                continue
            for iz, dz in enumerate(offsets):
                z = center[2] + dz
                if 0 <= z < shape[2]:
                    output[:, ix, iy, iz] = selected[:, x, y, z]
    return output


if nn is not None:
    class _PatchEncoder(nn.Module):
        def __init__(self, in_channels, width=32):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv3d(in_channels, 24, 3, padding=1, bias=False),
                nn.GroupNorm(6, 24), nn.GELU(),
                nn.Conv3d(24, width, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, width), nn.GELU(),
                nn.Conv3d(width, width, 3, padding=1, bias=False),
                nn.GroupNorm(8, width), nn.GELU(),
            )

        def forward(self, patch):
            features = self.features(patch)
            center = features[:, :, features.shape[2] // 2, features.shape[3] // 2, features.shape[4] // 2]
            context = features.mean(dim=(2, 3, 4))
            return torch.cat((center, context), dim=1)


    class EnergyCandidateRanker3D(nn.Module):
        """Score the realised RRT* extension, optionally with tree/global state."""

        def __init__(self, use_state=False, use_global=False):
            super().__init__()
            self.use_state = bool(use_state)
            self.use_global = bool(use_global)
            self.local = _PatchEncoder(N_CHANNELS, 32)
            dimensions = 64
            if self.use_state:
                self.state = nn.Sequential(
                    nn.Linear(STATE_FEATURES, 32), nn.GELU(), nn.LayerNorm(32),
                )
                dimensions += 32
            if self.use_global:
                self.global_context = _PatchEncoder(len(GLOBAL_CHANNEL_INDICES), 16)
                dimensions += 32
            self.head = nn.Sequential(
                nn.Linear(dimensions, 64), nn.GELU(), nn.Dropout(0.15),
                nn.Linear(64, 1),
            )

        def forward(self, local_patch, state=None, global_patch=None):
            pieces = [self.local(local_patch)]
            if self.use_state:
                if state is None:
                    raise ValueError("Tree-conditioned ranker requires a state tensor")
                pieces.append(self.state(state))
            if self.use_global:
                if global_patch is None:
                    raise ValueError("Multi-scale ranker requires a global patch tensor")
                pieces.append(self.global_context(global_patch))
            return self.head(torch.cat(pieces, dim=1))


    class _V5AEnvironmentEncoder(nn.Module):
        """Exact V5-A four-layer odd-aligned spatial backbone."""

        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv3d(8, 24, 3, padding=1, bias=False),
                nn.GroupNorm(6, 24), nn.GELU(),
                nn.Conv3d(24, 32, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv3d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv3d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.GELU(),
            )

        def forward(self, patch):
            features = self.features(patch)
            center = features[
                :, :, features.shape[2] // 2, features.shape[3] // 2,
                features.shape[4] // 2,
            ]
            context = features.mean(dim=(2, 3, 4))
            return torch.cat((center, context), dim=1)


    class V6CandidateSetRanker3D(nn.Module):
        """Lightweight planner-aligned ranker for the V6 cumulative ablation.

        The model keeps V5-A's dual-input centre/context encoder, optionally
        conditions it on live tree state, adds a bounded correction to an
        analytic energy lower-bound score, and optionally compares candidates
        with one small set-attention layer.
        """

        def __init__(self, use_state=True, use_physics_residual=False, use_set_attention=False):
            super().__init__()
            self.use_state = bool(use_state)
            self.use_physics_residual = bool(use_physics_residual)
            self.use_set_attention = bool(use_set_attention)
            self.environment = _V5AEnvironmentEncoder()
            self.goal = nn.Sequential(
                nn.Linear(4, 16), nn.GELU(), nn.LayerNorm(16),
            )
            dimensions = 80
            if self.use_state:
                self.state = nn.Sequential(
                    nn.Linear(STATE_FEATURES, 16), nn.GELU(), nn.LayerNorm(16),
                )
                dimensions += 16
            self.fusion = nn.Sequential(
                nn.Linear(dimensions, 64), nn.GELU(), nn.LayerNorm(64),
            )
            if self.use_set_attention:
                self.set_attention = nn.MultiheadAttention(
                    64, num_heads=2, dropout=0.0, batch_first=True,
                )
                self.set_norm = nn.LayerNorm(64)
            self.residual_head = nn.Sequential(
                nn.Linear(64, 32), nn.GELU(), nn.Dropout(0.10), nn.Linear(32, 1),
            )
            self.feasibility_head = nn.Linear(64, 1)

        @staticmethod
        def _split_patch(local_patch):
            center = local_patch.shape[-1] // 2
            environment = local_patch[:, SPATIAL_CHANNEL_INDICES]
            goal = local_patch[
                :, GOAL_CHANNEL_INDICES, center, center, center,
            ]
            return environment, goal

        @staticmethod
        def _physics_score(state):
            # All terms use the normalisations documented by STATE_FEATURE_NAMES.
            # Higher score means lower estimated energy-to-go.
            cost = (
                state[:, 0]
                + 0.10 * state[:, 1]
                + state[:, 2]
                - 0.025 * state[:, 11]
            )
            return -cost[:, None]

        def encode(self, local_patch, state=None):
            environment, goal_condition = self._split_patch(local_patch)
            pieces = [self.environment(environment), self.goal(goal_condition)]
            if self.use_state:
                if state is None:
                    raise ValueError("V6 tree-conditioned ranker requires state")
                pieces.append(self.state(state))
            return self.fusion(torch.cat(pieces, dim=1))

        def _score_embeddings(self, embeddings, state=None):
            residual = self.residual_head(embeddings)
            if self.use_physics_residual:
                if state is None:
                    raise ValueError("V6 physics residual requires state")
                # The bounded correction prevents an uncalibrated network from
                # completely overriding the analytic fallback.
                score = self._physics_score(state) + 0.25 * torch.tanh(residual)
            else:
                score = residual
            # Keep the learned feasibility correction bounded as well. Exact
            # collision-invalid candidates are still hard-masked by the planner.
            feasibility = torch.sigmoid(self.feasibility_head(embeddings))
            return score - 0.25 * (1.0 - feasibility)

        def forward(self, local_patch, state=None, global_patch=None):
            del global_patch
            embeddings = self.encode(local_patch, state)
            return self._score_embeddings(embeddings, state)

        def score_group(self, local_patch, state=None, global_patch=None):
            """Score (B,K,C,P,P,P) candidate groups and preserve set context."""
            del global_patch
            groups, candidates = local_patch.shape[:2]
            flat_local = local_patch.reshape(-1, *local_patch.shape[2:])
            flat_state = None if state is None else state.reshape(-1, state.shape[-1])
            embeddings = self.encode(flat_local, flat_state).reshape(groups, candidates, 64)
            if self.use_set_attention:
                attended, _ = self.set_attention(
                    embeddings, embeddings, embeddings, need_weights=False,
                )
                embeddings = self.set_norm(embeddings + attended)
            scored = self._score_embeddings(
                embeddings.reshape(-1, 64), flat_state,
            )
            return scored.reshape(groups, candidates)


def build_energy_candidate_ranker(architecture):
    architecture = str(architecture).lower()
    options = {
        "energy_q_local": (False, False),
        "energy_q_state": (True, False),
        "energy_q_global": (True, True),
    }
    if architecture in options:
        return EnergyCandidateRanker3D(*options[architecture])
    v6_options = {
        "v6_listwise": (False, False, False),
        "v6_state": (True, False, False),
        "v6_residual": (True, True, False),
        "v6_set": (True, True, True),
    }
    if architecture in v6_options:
        return V6CandidateSetRanker3D(*v6_options[architecture])
    raise ValueError(f"Unknown energy candidate architecture: {architecture}")


def load_energy_candidate_checkpoint(model_path, device="cpu"):
    if torch is None:
        raise ImportError("PyTorch is required")
    checkpoint = torch.load(Path(model_path), map_location=device, weights_only=False)
    config = checkpoint.get("model_config", {}) if isinstance(checkpoint, dict) else {}
    if config.get("model_family") != "energy_candidate_ranker3d":
        raise ValueError("Not an energy-candidate-ranker checkpoint")
    if config.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Candidate ranker feature version is incompatible")
    model = build_energy_candidate_ranker(config["architecture"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    extractor = PatchFeatureExtractor3D(
        patch_size=int(config.get("patch_size", 9)),
        wind_reference_speed=float(config.get("wind_reference_speed", 15.0)),
    )
    return model, extractor, config


__all__ = [
    "STATE_FEATURE_NAMES", "STATE_FEATURES", "GLOBAL_CHANNEL_INDICES",
    "SPATIAL_CHANNEL_INDICES", "GOAL_CHANNEL_INDICES",
    "EnergyCandidateRanker3D", "V6CandidateSetRanker3D",
    "build_energy_candidate_ranker",
    "extract_coarse_patch", "load_energy_candidate_checkpoint",
]

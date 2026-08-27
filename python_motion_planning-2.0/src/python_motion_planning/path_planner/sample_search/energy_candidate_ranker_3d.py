"""Production V7-3 planner-aligned energy candidate ranker."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    CHANNEL_NAMES,
    FEATURE_VERSION,
    PatchFeatureExtractor3D,
)

SPATIAL_CHANNEL_INDICES = tuple(CHANNEL_NAMES.index(name) for name in (
    "traversable", "clearance", "wind_x", "wind_y", "wind_z",
    "wind_goal_alignment", "z_relative", "vertical_clearance",
))
GOAL_CHANNEL_INDICES = tuple(CHANNEL_NAMES.index(name) for name in (
    "goal_dx", "goal_dy", "goal_dz", "goal_distance",
))
GLOBAL_CHANNEL_INDICES = SPATIAL_CHANNEL_INDICES

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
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
SCORE_MODES = ("full", "physics_only", "neural_only")


def extract_coarse_patch(full_features, point, size=9, stride=4):
    """Retained for the generic planner API; V7-3 does not consume it."""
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
    class PhysicsOnlyCandidateScorer3D(nn.Module):
        """Four-weight production scorer with no learned residual network."""

        def __init__(self, physics_raw_weights):
            super().__init__()
            weights = torch.as_tensor(physics_raw_weights, dtype=torch.float32)
            if tuple(weights.shape) != (4,):
                raise ValueError("physics_raw_weights must contain four values")
            self.register_buffer("physics_raw_weights", weights.detach().clone())
            self.score_mode = "physics_only"
            self.use_state = True
            self.use_physics_residual = False

        def score_group(self, local_patch=None, state=None, global_patch=None):
            del local_patch, global_patch
            if state is None or state.ndim != 3 or state.shape[-1] != STATE_FEATURES:
                raise ValueError(
                    f"Physics scorer requires (groups,candidates,{STATE_FEATURES}) state"
                )
            weights = F.softplus(self.physics_raw_weights)
            return -(
                weights[0] * state[..., 0]
                + weights[1] * state[..., 1]
                + weights[2] * state[..., 2]
                - weights[3] * state[..., 11]
            )

        def forward(self, local_patch=None, state=None, global_patch=None):
            if state is None:
                raise ValueError("Physics scorer requires candidate state")
            if state.ndim == 2:
                return self.score_group(
                    local_patch, state[:, None], global_patch,
                ).squeeze(1)[:, None]
            return self.score_group(local_patch, state, global_patch)


    class _V5AEnvironmentEncoder(nn.Module):
        """The selected odd-aligned local environment encoder."""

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


    class V7CandidateRanker3D(nn.Module):
        """V7-3: relative candidate state plus bounded physics residual."""

        def __init__(self, score_mode="full"):
            super().__init__()
            if score_mode not in SCORE_MODES:
                raise ValueError(f"score_mode must be one of {SCORE_MODES}")
            self.score_mode = str(score_mode)
            self.use_state = True
            self.use_physics_residual = True
            self.use_set_attention = False
            self.use_relative_state = True
            self.dual_phase = False
            self.confidence_gate = False
            self.environment = _V5AEnvironmentEncoder()
            self.goal = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.LayerNorm(16))
            self.state = nn.Sequential(
                nn.Linear(STATE_FEATURES, 16), nn.GELU(), nn.LayerNorm(16),
            )
            self.relative = nn.Sequential(
                nn.Linear(STATE_FEATURES, 16), nn.GELU(), nn.LayerNorm(16),
            )
            self.fusion = nn.Sequential(
                nn.Linear(112, 64), nn.GELU(), nn.LayerNorm(64),
            )
            self.pre_solution_head = nn.Sequential(
                nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1),
            )
            # Kept because it is part of the selected checkpoint state.  V7-3
            # deliberately fixes confidence to one during scoring.
            self.post_solution_head = None
            self.feasibility_head = nn.Linear(64, 1)
            self.confidence_head = nn.Linear(64, 1)
            self.physics_raw_weights = nn.Parameter(
                torch.tensor((0.54, -1.50, 0.54, -2.25))
            )
            self.residual_scale_raw = nn.Parameter(torch.tensor(-1.10))

        @staticmethod
        def _split_patch(local_patch):
            center = local_patch.shape[-1] // 2
            environment = local_patch[:, SPATIAL_CHANNEL_INDICES]
            goal = local_patch[:, GOAL_CHANNEL_INDICES, center, center, center]
            return environment, goal

        @staticmethod
        def _relative_state(state_groups):
            median = state_groups.median(dim=1, keepdim=True).values
            lower = torch.quantile(state_groups, 0.25, dim=1, keepdim=True)
            upper = torch.quantile(state_groups, 0.75, dim=1, keepdim=True)
            return torch.clamp(
                (state_groups - median) / (upper - lower + 1e-3), -4.0, 4.0
            )

        def _physics_score(self, state):
            weights = F.softplus(self.physics_raw_weights)
            cost = (
                weights[0] * state[:, 0]
                + weights[1] * state[:, 1]
                + weights[2] * state[:, 2]
                - weights[3] * state[:, 11]
            )
            return -cost[:, None]

        def group_outputs(self, local_patch, state):
            groups, candidates = local_patch.shape[:2]
            flat_local = local_patch.reshape(-1, *local_patch.shape[2:])
            flat_state = state.reshape(-1, state.shape[-1])
            relative = self._relative_state(state).reshape(-1, state.shape[-1])
            environment, goal = self._split_patch(flat_local)
            embedding = self.fusion(torch.cat((
                self.environment(environment), self.goal(goal),
                self.state(flat_state), self.relative(relative),
            ), dim=1))
            advantage = self.pre_solution_head(embedding)
            feasibility_logits = self.feasibility_head(embedding)
            confidence = torch.ones_like(self.confidence_head(embedding))
            residual_scale = 0.50 * torch.sigmoid(self.residual_scale_raw)
            learned_score = (
                residual_scale * confidence * torch.tanh(advantage)
                - 0.25 * (1.0 - torch.sigmoid(feasibility_logits))
            )
            if self.score_mode == "full":
                score = self._physics_score(flat_state) + learned_score
            elif self.score_mode == "physics_only":
                score = self._physics_score(flat_state)
            else:
                score = learned_score
            shape = (groups, candidates)
            return {
                "score": score.reshape(shape),
                "advantage": advantage.reshape(shape),
                "feasibility_logits": feasibility_logits.reshape(shape),
                "confidence": confidence.reshape(shape),
            }

        def score_group(self, local_patch, state=None, global_patch=None):
            del global_patch
            if state is None:
                raise ValueError("V7-3 requires candidate state")
            return self.group_outputs(local_patch, state)["score"]

        def forward(self, local_patch, state=None, global_patch=None):
            del global_patch
            if state is None:
                raise ValueError("V7-3 requires candidate state")
            return self.score_group(
                local_patch[:, None], state[:, None]
            ).squeeze(1)[:, None]
else:
    PhysicsOnlyCandidateScorer3D = V7CandidateRanker3D = None  # type: ignore


def build_energy_candidate_ranker(architecture="v7_relative", score_mode="full"):
    architecture = str(architecture).lower()
    if architecture != "v7_relative":
        raise ValueError(
            f"Architecture {architecture!r} was retired; use 'v7_relative'."
        )
    return V7CandidateRanker3D(score_mode=score_mode)


def load_energy_candidate_checkpoint(model_path, device="cpu"):
    if torch is None:
        raise ImportError("PyTorch is required")
    checkpoint = torch.load(Path(model_path), map_location=device, weights_only=False)
    config = checkpoint.get("model_config", {}) if isinstance(checkpoint, dict) else {}
    if config.get("model_family") != "energy_candidate_ranker3d":
        raise ValueError("Not an energy-candidate-ranker checkpoint")
    if config.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Candidate ranker feature version is incompatible")
    model = build_energy_candidate_ranker(
        config["architecture"], score_mode=config.get("score_mode", "full")
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    extractor = PatchFeatureExtractor3D(
        patch_size=int(config.get("patch_size", 9)),
        wind_reference_speed=float(config.get("wind_reference_speed", 15.0)),
        masked_channels=tuple(config.get("masked_channels", ())),
    )
    return model, extractor, config


def load_physics_only_candidate_checkpoint(model_path, device="cpu"):
    """Load only the explicit physical branch from a V7 checkpoint."""
    if torch is None:
        raise ImportError("PyTorch is required")
    checkpoint = torch.load(Path(model_path), map_location="cpu", weights_only=False)
    config = checkpoint.get("model_config", {}) if isinstance(checkpoint, dict) else {}
    if config.get("model_family") != "energy_candidate_ranker3d":
        raise ValueError("Not an energy-candidate-ranker checkpoint")
    if config.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Candidate ranker feature version is incompatible")
    raw_weights = checkpoint.get("state_dict", {}).get("physics_raw_weights")
    if raw_weights is None:
        raise ValueError("Checkpoint does not contain the explicit physics weights")
    model = PhysicsOnlyCandidateScorer3D(raw_weights).to(device).eval()
    extractor = PatchFeatureExtractor3D(
        patch_size=int(config.get("patch_size", 9)),
        wind_reference_speed=float(config.get("wind_reference_speed", 15.0)),
        masked_channels=tuple(config.get("masked_channels", ())),
    )
    config = dict(config)
    config.update({
        "score_mode": "physics_only",
        "runtime_score_mode": "physics_only",
        "physics_only_lightweight": True,
        "use_state": True,
        "use_global": False,
        "use_physics_residual": False,
        "groupwise": True,
        "cheap_state": True,
    })
    return model, extractor, config


__all__ = [
    "STATE_FEATURE_NAMES", "STATE_FEATURES", "SCORE_MODES", "GLOBAL_CHANNEL_INDICES",
    "SPATIAL_CHANNEL_INDICES", "GOAL_CHANNEL_INDICES",
    "PhysicsOnlyCandidateScorer3D", "V7CandidateRanker3D",
    "build_energy_candidate_ranker", "extract_coarse_patch",
    "load_energy_candidate_checkpoint", "load_physics_only_candidate_checkpoint",
]

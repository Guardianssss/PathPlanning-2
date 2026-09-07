"""Frozen runtime contract for every manuscript CNN-RRT* experiment."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALGORITHM_ID = "final_cnn_rrt_star_v1"
CHECKPOINT_RELATIVE = Path("3D/models/final_cnn_rrt_star/prefilter_v5a0.pt")
CHECKPOINT_SHA256 = "5322C21031A59B595FB339E09CB1184A990D1FF9464E8D30E9E143705562EED1"

GOAL_RATE = 0.05
CNN_RATE = 0.80
DIRECT_FRONTIER_RATE = 0.0
GLOBAL_RATE = 0.15
STAGNATION_STEPS = 100
STAGNATION_GLOBAL_RATE = 0.30
CANDIDATES = 30
TOP_K = 8
QUEUE_SIZE = 6
CANDIDATE_EXECUTION = "requested"
FRONTIER_MODE = "euclidean"
COLLISION_CACHE_SIZE = 100_000
EDGE_ENERGY_CACHE_SIZE = 100_000
CONTEXT_WINDOW_SIZE = 9
CONTEXT_WINDOW_SENSITIVITY = (3, 6, 9, 12, 15)
RATE_SENSITIVITY = (0.50, 0.65, 0.80, 0.95)


def checkpoint_path(project_root: Path = PROJECT_ROOT) -> Path:
    return project_root / CHECKPOINT_RELATIVE


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def validate_checkpoint(project_root: Path = PROJECT_ROOT) -> Path:
    path = checkpoint_path(project_root)
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = file_sha256(path)
    if actual != CHECKPOINT_SHA256:
        raise ValueError(
            f"Final V5A-0 checkpoint hash mismatch: {actual} != {CHECKPOINT_SHA256}"
        )
    return path


def cli_args(
    project_root: Path = PROJECT_ROOT,
    *,
    cnn_rate: float = CNN_RATE,
    global_rate: float = GLOBAL_RATE,
    stagnation_global_rate: float = STAGNATION_GLOBAL_RATE,
    context_window_size: int = CONTEXT_WINDOW_SIZE,
    checkpoint: str | Path | None = None,
) -> list[str]:
    """Return explicit arguments for the frozen sampler and runtime.

    Sensitivity experiments may override the three rate arguments or the
    physical context span. The checkpoint and every planner mechanism remain
    identical to the final algorithm.
    """
    if not math.isclose(
        GOAL_RATE + cnn_rate + DIRECT_FRONTIER_RATE + global_rate,
        1.0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "Final CNN-RRT* sampling probabilities must sum to one: "
            f"goal={GOAL_RATE}, cnn={cnn_rate}, frontier={DIRECT_FRONTIER_RATE}, "
            f"global={global_rate}"
        )
    if not global_rate <= stagnation_global_rate <= 1.0:
        raise ValueError("stagnation_global_rate must be at least global_rate")
    if context_window_size not in CONTEXT_WINDOW_SENSITIVITY:
        raise ValueError(
            "context_window_size must be one of "
            f"{CONTEXT_WINDOW_SENSITIVITY}"
        )
    model = Path(checkpoint) if checkpoint is not None else checkpoint_path(project_root)
    return [
        "--cnn-prefilter-model", str(model),
        "--cnn-context-window-size", str(context_window_size),
        "--goal-rate", f"{GOAL_RATE:.2f}",
        "--cnn-rate", f"{cnn_rate:.2f}",
        "--cnn-direct-frontier-rate", f"{DIRECT_FRONTIER_RATE:.1f}",
        "--global-rate", f"{global_rate:.2f}",
        "--stagnation-steps", str(STAGNATION_STEPS),
        "--stagnation-global-rate", f"{stagnation_global_rate:.2f}",
        "--candidates", str(CANDIDATES),
        "--cnn-two-stage-top-k", str(TOP_K),
        "--queue-size", str(QUEUE_SIZE),
        "--cnn-candidate-execution", CANDIDATE_EXECUTION,
        "--cnn-frontier-mode", FRONTIER_MODE,
        "--cnn-admissible-neighbor-prefilter",
        "--cnn-collision-cache-size", str(COLLISION_CACHE_SIZE),
        "--cnn-edge-energy-cache-size", str(EDGE_ENERGY_CACHE_SIZE),
    ]


def metadata_contract(arguments: dict[str, Any], project_root: Path = PROJECT_ROOT) -> dict:
    """Describe the CNN runtime recorded beside each benchmark result."""
    model_value = arguments.get("cnn_prefilter_model", "")
    model_path = Path(model_value)
    if not model_path.is_absolute():
        model_path = project_root / model_path
    model_hash = file_sha256(model_path) if model_path.is_file() else None
    return {
        "algorithm_id": ALGORITHM_ID,
        "checkpoint": str(model_path.resolve()) if model_path.exists() else str(model_path),
        "checkpoint_sha256": model_hash,
        "architecture": "v5a0",
        "context_window_size": int(
            arguments.get("cnn_context_window_size", CONTEXT_WINDOW_SIZE)
        ),
        "candidate_pool": {
            "count": int(arguments.get("candidates", CANDIDATES)),
            "split": {"local": 14, "medium": 8, "long_range": 4, "global": 4},
            "mode": "tree_crown_multiscale",
            "frontier_mode": arguments.get("cnn_frontier_mode", FRONTIER_MODE),
        },
        "top_k": int(arguments.get("cnn_two_stage_top_k", TOP_K)),
        "queue_size": int(arguments.get("queue_size", QUEUE_SIZE)),
        "candidate_execution": arguments.get(
            "cnn_candidate_execution", CANDIDATE_EXECUTION
        ),
        "sampling": {
            "goal_rate": float(arguments.get("goal_rate", GOAL_RATE)),
            "cnn_rate": float(arguments.get("cnn_rate", CNN_RATE)),
            "direct_frontier_rate": float(
                arguments.get("cnn_direct_frontier_rate", DIRECT_FRONTIER_RATE)
            ),
            "global_rate": float(arguments.get("global_rate", GLOBAL_RATE)),
            "stagnation_steps": int(
                arguments.get("stagnation_steps", STAGNATION_STEPS)
            ),
            "stagnation_global_rate": float(
                arguments.get("stagnation_global_rate", STAGNATION_GLOBAL_RATE)
            ),
        },
        "energy_parent_selection": True,
        "energy_rewiring": True,
        "runtime": {
            "admissible_neighbor_prefilter": bool(
                arguments.get("cnn_admissible_neighbor_prefilter", True)
            ),
            "collision_cache_size": int(
                arguments.get("cnn_collision_cache_size", COLLISION_CACHE_SIZE)
            ),
            "edge_energy_cache_size": int(
                arguments.get("cnn_edge_energy_cache_size", EDGE_ENERGY_CACHE_SIZE)
            ),
            "phase_aware": bool(arguments.get("cnn_phase_aware", False)),
            "ranking_mode": arguments.get("cnn_ranking_mode", "cnn"),
        },
    }


def assert_final_metadata(
    metadata: dict[str, Any],
    *,
    allow_rate_override: bool = False,
    allow_context_window_override: bool = False,
    allow_checkpoint_override: bool = False,
) -> dict[str, Any]:
    """Reject outputs that were not generated by the final runtime contract."""
    contract = metadata.get("cnn_algorithm")
    if not isinstance(contract, dict):
        raise ValueError("Result metadata lacks cnn_algorithm; rerun with final CNN-RRT*")
    if contract.get("algorithm_id") != ALGORITHM_ID:
        raise ValueError(
            f"Unexpected CNN algorithm: {contract.get('algorithm_id')!r}; "
            f"expected {ALGORITHM_ID!r}"
        )
    if not allow_checkpoint_override and contract.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise ValueError("Result does not use the frozen V5A-0 checkpoint")
    if contract.get("architecture") != "v5a0":
        raise ValueError("Result does not use the V5A-0 architecture")
    # Metadata written before context-scale sensitivity existed can only have
    # used the production P9 extractor, so absence is backward-compatible P9.
    context_window_size = contract.get(
        "context_window_size", CONTEXT_WINDOW_SIZE,
    )
    if context_window_size not in CONTEXT_WINDOW_SENSITIVITY:
        raise ValueError("Result uses an unsupported physical context window")
    if (
        not allow_context_window_override
        and context_window_size != CONTEXT_WINDOW_SIZE
    ):
        raise ValueError(
            f"Result violates final context_window_size={CONTEXT_WINDOW_SIZE}"
        )
    candidate_pool = contract.get("candidate_pool", {})
    if candidate_pool.get("count") != CANDIDATES:
        raise ValueError("Result does not use the 30-candidate pool")
    if candidate_pool.get("split") != {
        "local": 14, "medium": 8, "long_range": 4, "global": 4,
    }:
        raise ValueError("Result does not use the frozen multiscale candidate split")
    if (
        candidate_pool.get("mode") != "tree_crown_multiscale"
        or candidate_pool.get("frontier_mode") != FRONTIER_MODE
    ):
        raise ValueError("Result does not use Euclidean tree-crown anchors")
    if contract.get("top_k") != TOP_K or contract.get("queue_size") != QUEUE_SIZE:
        raise ValueError("Result does not use Top-8 screening and the Top-6 queue")
    if contract.get("candidate_execution") != CANDIDATE_EXECUTION:
        raise ValueError("Result does not re-steer queued requested targets")
    sampling = contract.get("sampling", {})
    fixed_sampling = {
        "goal_rate": GOAL_RATE,
        "direct_frontier_rate": DIRECT_FRONTIER_RATE,
        "stagnation_steps": STAGNATION_STEPS,
    }
    for key, expected in fixed_sampling.items():
        if sampling.get(key) != expected:
            raise ValueError(f"Result violates final sampling field {key}={expected}")
    if not allow_rate_override:
        expected_rates = {
            "cnn_rate": CNN_RATE,
            "global_rate": GLOBAL_RATE,
            "stagnation_global_rate": STAGNATION_GLOBAL_RATE,
        }
        for key, expected in expected_rates.items():
            if sampling.get(key) != expected:
                raise ValueError(f"Result violates final sampling field {key}={expected}")
    if not contract.get("energy_parent_selection") or not contract.get("energy_rewiring"):
        raise ValueError("Result lacks energy parent selection or energy rewiring")
    runtime = contract.get("runtime", {})
    expected_runtime = {
        "admissible_neighbor_prefilter": True,
        "collision_cache_size": COLLISION_CACHE_SIZE,
        "edge_energy_cache_size": EDGE_ENERGY_CACHE_SIZE,
        "phase_aware": False,
        "ranking_mode": "cnn",
    }
    if runtime != expected_runtime:
        raise ValueError(
            f"Result violates final runtime contract: {runtime!r} != "
            f"{expected_runtime!r}"
        )
    return contract


def load_baseline_config(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = project_root / "3D/models/final_cnn_rrt_star/baseline_config.json"
    return json.loads(path.read_text(encoding="utf-8"))

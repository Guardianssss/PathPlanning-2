"""Tests for memory-bounded, quality-aware 3D CNN shard streaming."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


MODULE_PATH = Path(__file__).parents[1] / "3D" / "train_patch_cnn_3d.py"
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location("train_patch_cnn_3d_streaming", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
trainer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = trainer
SPEC.loader.exec_module(trainer)


def test_quality_keep_probabilities_reach_target_without_oversampling() -> None:
    counts = (10, 30, 90)
    target = [0.25, 0.30, 0.45]
    keep = trainer.quality_keep_probabilities(counts, target)
    assert keep is not None
    retained = np.asarray(counts) * np.asarray(keep)
    assert np.all(np.asarray(keep) <= 1.0)
    assert np.allclose(retained / retained.sum(), target)


def test_streaming_dataset_reads_one_shard_and_preserves_shapes(tmp_path: Path) -> None:
    features = np.zeros((12, 12, 9, 9, 9), dtype=np.float32)
    labels = np.tile(np.asarray([0, 0, 0, 1], dtype=np.float32), 3)
    quality = np.tile(np.asarray([0, 1, 2], dtype=np.int8), 4)
    shard = tmp_path / "shard-0000.npz"
    np.savez_compressed(
        shard, features=features, labels=labels, quality_codes=quality
    )

    stats = trainer.inspect_split([shard])
    assert stats.sample_count == 12
    assert stats.positive_count == 3
    assert stats.quality_counts == (4, 4, 4)

    dataset = trainer.StreamingShardDataset(
        [shard], augment=False, shuffle=False, seed=42
    )
    samples = list(dataset)
    assert len(samples) == 12
    assert tuple(samples[0][0].shape) == (12, 9, 9, 9)
    assert samples[0][1].ndim == 0


def test_streaming_dataset_masks_wind_channels_without_mutating_others(tmp_path: Path) -> None:
    features = np.ones((1, 12, 9, 9, 9), dtype=np.float32)
    labels = np.ones(1, dtype=np.float32)
    shard = tmp_path / "shard-0000.npz"
    np.savez_compressed(shard, features=features, labels=labels)
    masked = tuple(
        trainer.CHANNEL_NAMES.index(name) for name in trainer.NO_WIND_CHANNELS
    )
    dataset = trainer.StreamingShardDataset(
        [shard], augment=False, shuffle=False, seed=42, masked_channels=masked
    )
    patch, _label = next(iter(dataset))
    assert np.all(patch.numpy()[list(masked)] == 0.0)
    assert np.all(patch.numpy()[0] == 1.0)


def test_binary_metrics_use_exact_tie_aware_linear_memory_ranks() -> None:
    labels = np.asarray([0, 1, 0, 1], dtype=np.float32)
    scores = np.asarray([0.1, 0.4, 0.4, 0.9], dtype=np.float32)
    roc_auc, pr_auc, _accuracy, _ece = trainer.binary_metrics(labels, scores)
    assert roc_auc == pytest.approx(0.875)
    assert pr_auc == pytest.approx(5.0 / 6.0)


def test_binary_metrics_handle_full_validation_scale_without_pair_matrix() -> None:
    sample_count = 150_000
    labels = np.zeros(sample_count, dtype=np.float32)
    labels[::4] = 1.0
    scores = np.linspace(0.0, 1.0, sample_count, dtype=np.float64)
    roc_auc, pr_auc, accuracy, ece = trainer.binary_metrics(labels, scores)
    assert all(np.isfinite(value) for value in (roc_auc, pr_auc, accuracy, ece))
    assert 0.0 <= roc_auc <= 1.0
    assert 0.0 <= pr_auc <= 1.0

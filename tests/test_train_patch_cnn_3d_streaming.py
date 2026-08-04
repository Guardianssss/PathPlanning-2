"""Tests for memory-bounded, quality-aware 3D CNN shard streaming."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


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

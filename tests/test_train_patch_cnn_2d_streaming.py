from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TWO_D_ROOT = PROJECT_ROOT / "2D"
sys.path.insert(0, str(TWO_D_ROOT))
spec = importlib.util.spec_from_file_location(
    "train_patch_cnn_2d", TWO_D_ROOT / "train_patch_cnn_2d.py"
)
trainer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = trainer
spec.loader.exec_module(trainer)


def write_shard(path: Path, start_value: int, count: int = 4):
    features = np.zeros((count, 8, 9, 9), dtype=np.float32)
    for index in range(count):
        features[index, 0] = start_value + index
    labels = np.asarray([(start_value + index) % 2 for index in range(count)], dtype=np.float32)
    np.savez_compressed(path, features=features, labels=labels)


def test_streaming_dataset_loads_each_shard_once(tmp_path, monkeypatch):
    paths = [tmp_path / "shard-0000.npz", tmp_path / "shard-0001.npz"]
    write_shard(paths[0], 0)
    write_shard(paths[1], 10)
    stats = trainer.scan_shards(paths, log_every=0)
    assert stats.sample_count == 8
    assert stats.positive_count == 4

    real_load = trainer.np.load
    calls = []

    def tracked_load(path, *args, **kwargs):
        calls.append(Path(path).name)
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(trainer.np, "load", tracked_load)
    dataset = trainer.StreamingShardDataset(
        paths, shuffle=True, seed=42, stats=stats
    )
    samples = list(dataset)
    assert len(samples) == 8
    assert sorted(calls) == sorted(path.name for path in paths)


def test_streaming_shuffle_is_reproducible_by_epoch(tmp_path):
    paths = [tmp_path / "shard-0000.npz", tmp_path / "shard-0001.npz"]
    write_shard(paths[0], 0)
    write_shard(paths[1], 10)
    stats = trainer.scan_shards(paths, log_every=0)
    dataset = trainer.StreamingShardDataset(paths, True, 7, stats)

    def order(epoch):
        dataset.set_epoch(epoch)
        return [int(features[0, 0, 0].item()) for features, _ in dataset]

    assert order(1) == order(1)
    assert order(1) != order(2)

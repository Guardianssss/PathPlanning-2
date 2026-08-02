"""Quality-aware patch extraction tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


MODULE_PATH = Path(__file__).parents[1] / "3D" / "extract_shards.py"
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location("extract_shards_quality", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
extractor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extractor)


def test_path_subsampling_caps_count_and_preserves_endpoints() -> None:
    path = [(index, 0, 0) for index in range(20)]
    features = np.zeros((12, 20, 1, 1), dtype=np.float32)
    features[1, :, 0, 0] = np.linspace(0.0, 1.0, 20)
    features[2, :, 0, 0] = np.linspace(0.0, 1.0, 20)
    sampled = extractor._subsample_path_points(path, features, 8)
    assert len(sampled) == 8
    assert sampled[0] == path[0]
    assert sampled[-1] == path[-1]
    assert len(set(sampled)) == len(sampled)

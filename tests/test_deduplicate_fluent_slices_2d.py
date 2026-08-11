from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "2D"))

from deduplicate_fluent_slices_2d import (  # noqa: E402
    apply_deletions,
    find_duplicates,
    read_slice_record,
)


def write_slice(path: Path, case_id: str, altitude: float, obstacle: np.ndarray):
    np.savez_compressed(
        path,
        case_id=np.asarray(case_id),
        geometry_id=np.asarray(case_id.split("__u", 1)[0]),
        slice_altitude_m=np.asarray(altitude),
        obstacle_map=np.asarray(obstacle, dtype=np.uint8),
    )


def test_dry_run_finds_only_same_case_duplicates(tmp_path):
    obstacle_a = np.zeros((5, 5), dtype=np.uint8)
    obstacle_a[2, 2] = 1
    obstacle_b = obstacle_a.copy()
    obstacle_b[3, 3] = 1
    paths = [
        tmp_path / "city__u2__z10.npz",
        tmp_path / "city__u2__z20.npz",
        tmp_path / "city__u2__z30.npz",
        tmp_path / "city__u5__z20.npz",
    ]
    write_slice(paths[0], "city__u2", 10, obstacle_a)
    write_slice(paths[1], "city__u2", 20, obstacle_a)
    write_slice(paths[2], "city__u2", 30, obstacle_b)
    write_slice(paths[3], "city__u5", 20, obstacle_a)
    duplicates = find_duplicates([read_slice_record(path) for path in paths])
    assert len(duplicates) == 1
    assert Path(duplicates[0]["kept_file"]).name == paths[0].name
    assert Path(duplicates[0]["removed_file"]).name == paths[1].name
    assert all(path.is_file() for path in paths)  # detection itself is non-destructive


def test_apply_deletes_targets_and_updates_manifest(tmp_path):
    obstacle = np.zeros((4, 4), dtype=np.uint8)
    low = tmp_path / "city__u2__z10.npz"
    high = tmp_path / "city__u2__z20.npz"
    write_slice(low, "city__u2", 10, obstacle)
    write_slice(high, "city__u2", 20, obstacle)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": [str(low), str(high)]}), encoding="utf-8")
    duplicates = find_duplicates([read_slice_record(low), read_slice_record(high)])
    deleted, updated = apply_deletions(tmp_path, duplicates, "manifest.json")
    assert deleted == 1 and updated
    assert low.is_file() and not high.exists()
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["files"] == [str(low)]
    assert payload["deduplication"]["removed_count"] == 1

"""Dependency-free preflight checks for the stage-2 main-table rerun."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "3D"))

FROZEN_PLANNERS = [
    "distance_astar", "rrt", "rrt_connect", "rrt_star",
    "energy_rrt_star", "energy_frontier_rrt_star", "cnn_rrt_star",
]
RERUN_PLANNERS = [
    "heuristic_bidirectional_rrt_star", "rrt_sharp", "vfrrt", "cnn_rrt_star",
]


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> int:
    wide_path = PROJECT_ROOT / "3D/benchmark_results/planner_suite.csv"
    runs_path = PROJECT_ROOT / "3D/benchmark_results/planner_suite_runs.csv"
    rows = read_csv(wide_path)
    if len(rows) != 270:
        raise AssertionError(f"Frozen main table must have 270 scenarios, got {len(rows)}")
    keys = {(row["map"], row["wind"], row["scenario"]) for row in rows}
    if len(keys) != 270:
        raise AssertionError("Frozen main table contains duplicate scenario keys")
    for planner in FROZEN_PLANNERS:
        if not any(key.startswith(f"{planner}_") for key in rows[0]):
            raise AssertionError(f"Frozen source has no {planner} columns")

    run_counts = Counter(row["planner"] for row in read_csv(runs_path))
    expected = {planner: 810 for planner in FROZEN_PLANNERS}
    expected["distance_astar"] = 270
    if any(run_counts[name] != count for name, count in expected.items()):
        raise AssertionError(f"Frozen run counts differ from the main protocol: {run_counts}")

    config_path = PROJECT_ROOT / "3D/models/optimized_v73/baseline_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for key in ("ranker", "prefilter"):
        model = PROJECT_ROOT / config[key]["path"]
        if not model.is_file():
            raise FileNotFoundError(model)
        if file_sha256(model) != config[key]["sha256"].upper():
            raise AssertionError(f"Checkpoint hash mismatch: {model}")

    spec = importlib.util.spec_from_file_location(
        "benchmark_planner_suite_3d_stage2_check",
        PROJECT_ROOT / "3D/benchmark_planner_suite_3d.py",
    )
    suite = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = suite
    spec.loader.exec_module(suite)
    missing = sorted(set(RERUN_PLANNERS) - set(suite.PLANNERS))
    if missing:
        raise AssertionError(f"Stage-2 planners missing from registry: {missing}")
    print("Stage-2 preflight passed: 270 scenarios, frozen counts, registry and checkpoint hashes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

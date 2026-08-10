from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "analyze_sensitivity_stress_3d",
    ROOT / "3D" / "analyze_sensitivity_stress_3d.py",
)
ANALYZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYZER)


def test_analyzer_writes_map_level_paired_outputs(tmp_path, monkeypatch):
    configurations = []
    for index, label in enumerate(("low", "default", "high")):
        rows = []
        for map_index in range(3):
            rows.append({
                "map": f"m{map_index}",
                "wind": f"m{map_index}__u5",
                "scenario": f"m{map_index}_pair_0",
                "start": "(1, 1, 1)",
                "goal": "(8, 8, 8)",
                "cnn_rrt_star_attempts": 3,
                "cnn_rrt_star_successes": 3,
                "cnn_rrt_star_energy": 100.0 + index + map_index,
                "cnn_rrt_star_length": 10.0 + index + map_index,
                "cnn_rrt_star_search_time": 1.0 + index,
            })
        output = tmp_path / f"{label}.csv"
        pd.DataFrame(rows).to_csv(output, index=False)
        configurations.append({
            "family": "demo",
            "label": label,
            "is_reference": label == "default",
            "planners": ["cnn_rrt_star"],
            "reference_planner": "cnn_rrt_star",
            "output": str(output),
        })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"configurations": configurations}), encoding="utf-8"
    )
    prefix = tmp_path / "analysis"
    monkeypatch.setattr(sys, "argv", [
        "analyze_sensitivity_stress_3d.py",
        "--manifest", str(manifest),
        "--family", "demo",
        "--output-prefix", str(prefix),
        "--bootstrap-samples", "100",
    ])
    assert ANALYZER.main() == 0
    paired = pd.read_csv(tmp_path / "analysis_paired.csv")
    assert set(paired["reference"]) == {"default"}
    assert set(paired["configuration"]) == {"low", "high"}
    assert set(paired["n_maps"]) == {3}
    assert (tmp_path / "analysis_omnibus.csv").is_file()
    assert (tmp_path / "analysis_metadata.json").is_file()

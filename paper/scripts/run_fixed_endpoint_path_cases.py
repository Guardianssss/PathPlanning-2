#!/usr/bin/env python3
"""Run three illustrative fixed-endpoint cases for the manuscript path figure."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
from scipy.ndimage import distance_transform_edt
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
RERUN = ROOT / "3D" / "benchmark_results" / "paper_rerun_2026"
OUTPUT = RERUN / "fixed_endpoint_path_cases_runs.csv"
ENDPOINTS = ((2, 2, 25), (97, 97, 25))
CASES = (
    ("sparse", "building_sparse_0015", 8),
    ("normal", "building_normal_0003", 8),
    ("dense", "building_dense_0044", 8),
)
PLANNERS = (
    "energy_frontier_rrt_star",
    "wind_cone_rrt_star",
    "cnn_rrt_star",
)


def _load_benchmark():
    module_path = ROOT / "3D" / "benchmark_planner_suite_3d.py"
    sys.path.insert(0, str(module_path.parent))
    spec = importlib.util.spec_from_file_location("fixed_endpoint_benchmark", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _arguments() -> SimpleNamespace:
    metadata = json.loads(
        (RERUN / "representative_paths__path_archive_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    values = metadata["arguments"]
    values["model"] = str(ROOT / values["model"])
    values["sample_steps"] = 1000
    values["stop_policy"] = "budget"
    values["save_paths"] = True
    return SimpleNamespace(**values)


def _run_case(case_index: int, family: str, map_name: str, speed: int) -> list[dict]:
    benchmark = _load_benchmark()
    args = _arguments()
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    geometry_path = ROOT / "3D" / "fluent_batch" / f"geometry_{family}" / f"{map_name}.json"
    wind_path = ROOT / "3D" / "fluent_batch" / "wind_fields" / f"{map_name}__u{speed}.npy"
    buildings = json.loads(geometry_path.read_text(encoding="utf-8"))["buildings"]
    map_ = benchmark.build_map(buildings, wind_path)
    start, goal = ENDPOINTS
    if not map_.is_expandable(start) or not map_.is_expandable(goal):
        raise ValueError(f"Fixed endpoints are occupied in {map_name}")
    free_mask = map_.type_map.data == benchmark.TYPES.FREE
    clearance = distance_transform_edt(free_mask)
    scenario = f"fixed_endpoint__{family}__{map_name}__u{speed}"
    records = []
    for planner in PLANNERS:
        seed = 9042 + case_index * 100
        record = benchmark.run_planner(
            planner,
            lambda name=planner, run_seed=seed: benchmark.make_planner(
                name, map_, start, goal, args, run_seed=run_seed
            ),
            map_, clearance, 0, seed, fail_fast=True, save_path=True,
        )
        record.update({
            "scenario": scenario,
            "density": family,
            "map": map_name,
            "wind": wind_path.stem,
            "start": str(start),
            "goal": str(goal),
            "sample_steps": args.sample_steps,
            "selection_role": "fixed_endpoint_density_comparison",
        })
        records.append(record)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    print(f"Output: {OUTPUT}")
    print(f"Endpoints: {ENDPOINTS[0]} -> {ENDPOINTS[1]}; wind: 8 m/s")
    print(f"Cases: {len(CASES)}; planners per case: {len(PLANNERS)}; budget: 1,000")
    if not args.execute:
        print("Dry run only. Add --execute to run the nine planner cases.")
        return 0
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_run_case, index, *case): case
            for index, case in enumerate(CASES)
        }
        with tqdm(total=len(futures), desc="Fixed-endpoint maps", unit="map") as progress:
            for future in as_completed(futures):
                records.extend(future.result())
                pd.DataFrame(records).to_csv(OUTPUT, index=False)
                progress.update(1)
    frame = pd.DataFrame(records).sort_values(["density", "planner"])
    if len(frame) != len(CASES) * len(PLANNERS) or not frame["success"].all():
        raise RuntimeError("The fixed-endpoint path archive is incomplete")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    print(f"Saved {len(frame)} successful runs to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

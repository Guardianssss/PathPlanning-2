#!/usr/bin/env python3
"""Run three illustrative fixed-endpoint cases for the manuscript path figure."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
from scipy.ndimage import distance_transform_edt
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "3D"))
from final_cnn_rrt_star_config import (  # noqa: E402
    cli_args as final_cnn_cli_args,
    metadata_contract,
    validate_checkpoint,
)

RERUN = ROOT / "3D" / "benchmark_results" / "paper_final_2026"
LEGACY_OUTPUT = (
    ROOT / "3D" / "benchmark_results" / "paper_rerun_2026"
    / "fixed_endpoint_path_cases_runs.csv"
)
OUTPUT = RERUN / "fixed_endpoint_path_cases_runs.csv"
OUTPUT_METADATA = RERUN / "fixed_endpoint_path_cases_metadata.json"
ENDPOINTS = ((2, 2, 25), (97, 97, 25))
CASES = (
    ("sparse", "building_sparse_0015", 8),
    ("normal", "building_normal_0003", 8),
    ("dense", "building_dense_0044", 8),
)
RERUN_PLANNERS = ("cnn_rrt_star",)
FIGURE_PLANNERS = (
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


def _arguments(benchmark):
    return benchmark.parse_args([
        *final_cnn_cli_args(ROOT),
        "--planners", *RERUN_PLANNERS,
        "--reference", "cnn_rrt_star",
        "--sample-steps", "1000",
        "--stop-policy", "budget",
        "--device", "cpu",
        "--save-paths",
    ])


def _run_case(case_index: int, family: str, map_name: str, speed: int) -> list[dict]:
    benchmark = _load_benchmark()
    args = _arguments(benchmark)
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
    for planner in RERUN_PLANNERS:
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
    validate_checkpoint(ROOT)
    print(f"Output: {OUTPUT}")
    print(f"Endpoints: {ENDPOINTS[0]} -> {ENDPOINTS[1]}; wind: 8 m/s")
    print(
        f"Cases: {len(CASES)}; rerun planners per case: {len(RERUN_PLANNERS)}; "
        "reusing unchanged Frontier/Wind-Cone records; budget: 1,000"
    )
    if not args.execute:
        print("Dry run only. Add --execute to run the three final-CNN cases.")
        return 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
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
    final_cnn = pd.DataFrame(records)
    if (
        len(final_cnn) != len(CASES) * len(RERUN_PLANNERS)
        or not final_cnn["success"].all()
    ):
        raise RuntimeError("The final CNN fixed-endpoint rerun is incomplete")
    if not LEGACY_OUTPUT.is_file():
        raise FileNotFoundError(LEGACY_OUTPUT)
    legacy = pd.read_csv(LEGACY_OUTPUT)
    controls = legacy.loc[
        legacy["planner"].isin(
            set(FIGURE_PLANNERS) - set(RERUN_PLANNERS)
        )
    ].copy()
    expected_controls = len(CASES) * (len(FIGURE_PLANNERS) - len(RERUN_PLANNERS))
    if len(controls) != expected_controls or not controls["success"].all():
        raise RuntimeError("Reusable fixed-endpoint control paths are incomplete")
    expected_scenarios = set(final_cnn["scenario"])
    for planner in set(FIGURE_PLANNERS) - set(RERUN_PLANNERS):
        planner_scenarios = set(controls.loc[controls["planner"].eq(planner), "scenario"])
        if planner_scenarios != expected_scenarios:
            raise RuntimeError(f"Reusable {planner} fixed-endpoint scenarios do not match")
    frame = pd.concat([controls, final_cnn], ignore_index=True).sort_values(
        ["density", "planner"]
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    benchmark = _load_benchmark()
    planner_args = _arguments(benchmark)
    OUTPUT_METADATA.write_text(
        json.dumps(
            {
                "arguments": vars(planner_args),
                "cnn_algorithm": metadata_contract(vars(planner_args), ROOT),
                "cases": [list(case) for case in CASES],
                "endpoints": [list(ENDPOINTS[0]), list(ENDPOINTS[1])],
                "merge": {
                    "policy": "rerun final CNN only; reuse unchanged path controls",
                    "rerun_planners": list(RERUN_PLANNERS),
                    "reused_planners": sorted(
                        set(FIGURE_PLANNERS) - set(RERUN_PLANNERS)
                    ),
                    "legacy_source": str(LEGACY_OUTPUT.resolve()),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {len(frame)} successful runs to {OUTPUT}")
    print(f"Saved metadata to {OUTPUT_METADATA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate geometry-disjoint 2D distance/energy-teacher scenarios from slices."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path

import numpy as np

from planning_common_2d import (
    build_grid_from_slice,
    compute_energy_2d,
    free_cells,
    load_slice,
    save_json,
    scalar_value,
)
from energy_dijkstra_teacher_2d import DistanceAStarTeacher2D, EnergyAStarTeacher2D


def split_geometry_ids(ids: list[str], val_fraction: float, test_fraction: float, seed: int) -> dict[str, str]:
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Validation/test fractions must be non-negative and sum to less than 1.")
    ids = sorted(set(ids))
    rng = np.random.default_rng(seed)
    shuffled = list(np.asarray(ids)[rng.permutation(len(ids))])
    n_test = int(round(len(ids) * test_fraction))
    n_val = int(round(len(ids) * val_fraction))
    if n_test + n_val >= len(ids) and ids:
        n_val = max(0, len(ids) - n_test - 1)
    assignment = {geometry_id: "train" for geometry_id in ids}
    for geometry_id in shuffled[:n_test]:
        assignment[str(geometry_id)] = "test"
    for geometry_id in shuffled[n_test:n_test + n_val]:
        assignment[str(geometry_id)] = "val"
    return assignment


def _stable_seed(seed: int, text: str) -> int:
    digest = hashlib.sha256(f"{seed}:{text}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _pick_pair(cells: np.ndarray, rng: np.random.Generator, min_distance: float):
    for _ in range(500):
        selected = cells[rng.choice(len(cells), size=2, replace=False)]
        if np.linalg.norm(selected[1] - selected[0]) >= min_distance:
            return tuple(map(int, selected[0])), tuple(map(int, selected[1]))
    raise RuntimeError("Could not sample a sufficiently separated endpoint pair.")


def _expected_scenario_paths(
    slice_path: Path, split: str, output: Path, pairs_per_slice: int
) -> list[Path]:
    return [
        output / split / f"{slice_path.stem}__pair{index:03d}.npz"
        for index in range(pairs_per_slice)
    ]


def _existing_scenarios_compatible(
    paths: list[Path], slice_path: Path, seed: int, min_endpoint_distance: float
) -> bool:
    if not paths or not all(path.is_file() for path in paths):
        return False
    for path in paths:
        try:
            with np.load(path, allow_pickle=False) as existing:
                if (
                    int(scalar_value(existing.get("generation_seed", -1), -1)) != seed
                    or not np.isclose(
                        float(scalar_value(existing.get("min_endpoint_distance", -1.0), -1.0)),
                        min_endpoint_distance,
                    )
                    or Path(str(scalar_value(existing.get("source_slice", "")))).resolve()
                    != slice_path.resolve()
                ):
                    return False
        except (OSError, ValueError, KeyError):
            return False
    return True


def generate_for_slice(
    slice_path: Path,
    split: str,
    output: Path,
    pairs_per_slice: int,
    seed: int,
    min_endpoint_distance: float,
    max_attempts_per_pair: int,
    resume: bool = False,
) -> list[Path]:
    expected = _expected_scenario_paths(slice_path, split, output, pairs_per_slice)
    if resume and _existing_scenarios_compatible(
        expected, slice_path, seed, min_endpoint_distance
    ):
        return expected
    data = load_slice(slice_path)
    map_ = build_grid_from_slice(data)
    cells = free_cells(map_, clearance=max(1.0, map_.inflation_radius))
    if len(cells) < 2:
        return []
    rng = np.random.default_rng(_stable_seed(seed, slice_path.stem))
    written = []
    attempts = 0
    while len(written) < pairs_per_slice and attempts < pairs_per_slice * max_attempts_per_pair:
        attempts += 1
        start, goal = _pick_pair(cells, rng, min_endpoint_distance)
        distance_path, distance_info = DistanceAStarTeacher2D(
            map_=map_, start=start, goal=goal
        ).plan()
        if not distance_info["success"]:
            continue
        energy_path, energy_info = EnergyAStarTeacher2D(
            map_=map_, start=start, goal=goal
        ).plan()
        if not energy_info["success"]:
            continue
        distance_energy = compute_energy_2d(distance_path, map_)
        energy = compute_energy_2d(energy_path, map_)
        improvement = (distance_energy - energy) / max(distance_energy, 1e-12)
        benefit_class = "weak" if improvement < 0.05 else "medium" if improvement < 0.15 else "strong"
        scenario_id = f"{slice_path.stem}__pair{len(written):03d}"
        destination = output / split / f"{scenario_id}.npz"
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            scenario_version=np.asarray("energy_teacher_2d_v1"),
            teacher_algorithm=np.asarray("energy_astar_8_neighbor_v1"),
            generation_seed=np.asarray(seed, dtype=np.int64),
            min_endpoint_distance=np.asarray(min_endpoint_distance, dtype=np.float32),
            scenario_id=np.asarray(scenario_id),
            split=np.asarray(split),
            geometry_id=np.asarray(str(scalar_value(data.get("geometry_id", "unknown")))),
            case_id=np.asarray(str(scalar_value(data.get("case_id", slice_path.stem)))),
            slice_altitude_m=np.asarray(float(scalar_value(data.get("slice_altitude_m", 0.0))), dtype=np.float32),
            resolution_m=np.asarray(float(scalar_value(data.get("resolution_m", 1.0))), dtype=np.float32),
            bounds=np.asarray(data.get("bounds"), dtype=np.float32),
            obstacle_map=np.asarray(data["obstacle_map"], dtype=np.uint8),
            valid_mask=np.asarray(data["valid_mask"], dtype=np.uint8),
            wind_x=np.asarray(data["wind_x"], dtype=np.float32),
            wind_y=np.asarray(data["wind_y"], dtype=np.float32),
            start=np.asarray(start, dtype=np.int16),
            goal=np.asarray(goal, dtype=np.int16),
            distance_path=np.asarray(distance_path, dtype=np.int16),
            energy_path=np.asarray(energy_path, dtype=np.int16),
            distance_length=np.asarray(distance_info["length"], dtype=np.float32),
            energy_length=np.asarray(energy_info["length"], dtype=np.float32),
            distance_path_energy=np.asarray(distance_energy, dtype=np.float32),
            energy_path_energy=np.asarray(energy, dtype=np.float32),
            energy_improvement=np.asarray(improvement, dtype=np.float32),
            benefit_class=np.asarray(benefit_class),
            source_slice=np.asarray(str(slice_path.resolve())),
        )
        written.append(destination)
    return written


def _read_geometry_id(path: Path) -> str:
    with np.load(path, allow_pickle=False) as data:
        return str(scalar_value(data.get("geometry_id", "unknown")))


def _generate_slice_task(task: dict) -> dict:
    path = Path(task["path"])
    written = generate_for_slice(
        path,
        task["split"],
        Path(task["output"]),
        task["pairs_per_slice"],
        task["seed"],
        task["min_endpoint_distance"],
        task["max_attempts_per_pair"],
        task["resume"],
    )
    return {
        "index": task["index"],
        "path": str(path),
        "split": task["split"],
        "files": [str(item.resolve()) for item in written],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slices", required=True)
    parser.add_argument("--pairs-per-slice", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--min-endpoint-distance", type=float, default=30.0)
    parser.add_argument("--max-attempts-per-pair", type=int, default=20)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Parallel worker processes; use 1 for sequential execution.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse slices whose complete pair set already exists.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1.")
    slices = sorted(Path(args.slices).rglob("*.npz"))
    if not slices:
        raise FileNotFoundError(f"No slice files found below {args.slices}.")
    geometry_by_file = {}
    for path in slices:
        geometry_by_file[path] = _read_geometry_id(path)
    assignment = split_geometry_ids(
        list(geometry_by_file.values()), args.val_fraction, args.test_fraction, args.seed
    )
    output = Path(args.output)
    print(
        f"Energy A* dataset generation: slices={len(slices)}, "
        f"workers={args.workers}, resume={args.resume}",
        flush=True,
    )
    tasks = [
        {
            "index": index,
            "path": str(path),
            "split": assignment[geometry_by_file[path]],
            "output": str(output),
            "pairs_per_slice": args.pairs_per_slice,
            "seed": args.seed,
            "min_endpoint_distance": args.min_endpoint_distance,
            "max_attempts_per_pair": args.max_attempts_per_pair,
            "resume": args.resume,
        }
        for index, path in enumerate(slices, 1)
    ]
    results, pending_tasks = [], []
    for task in tasks:
        task_path = Path(task["path"])
        expected = _expected_scenario_paths(
            task_path, task["split"], output, args.pairs_per_slice
        )
        if args.resume and _existing_scenarios_compatible(
            expected, task_path, args.seed, args.min_endpoint_distance
        ):
            results.append({
                "index": task["index"],
                "path": task["path"],
                "split": task["split"],
                "files": [str(path.resolve()) for path in expected],
            })
        else:
            pending_tasks.append(task)
    if results:
        print(f"Resume: reused {len(results)} complete slice result(s).", flush=True)

    if args.workers == 1:
        iterator = map(_generate_slice_task, pending_tasks)
        for result in iterator:
            results.append(result)
            print(
                f"[{result['index']}/{len(slices)}] {Path(result['path']).name}: "
                f"{len(result['files'])} scenario(s) -> {result['split']}",
                flush=True,
            )
    elif pending_tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(_generate_slice_task, task) for task in pending_tasks]
            completed = len(results)
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                completed += 1
                print(
                    f"[{completed}/{len(slices)}] {Path(result['path']).name}: "
                    f"{len(result['files'])} scenario(s) -> {result['split']}",
                    flush=True,
                )
    records = sorted(file for result in results for file in result["files"])
    save_json(output / "dataset_manifest.json", {
        "seed": args.seed,
        "workers": args.workers,
        "resume": args.resume,
        "energy_teacher": "EnergyAStarTeacher2D",
        "geometry_split": assignment,
        "scenario_count": len(records),
        "files": records,
    })


if __name__ == "__main__":
    main()

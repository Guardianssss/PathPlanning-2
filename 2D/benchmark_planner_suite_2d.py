"""Benchmark distance, energy and CNN-guided RRT* variants on 2D slices."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time
import warnings
from tqdm import tqdm

import numpy as np

from planning_common_2d import (
    build_grid_from_slice,
    compute_energy_2d,
    free_cells,
    load_slice,
    path_length_2d,
    scalar_value,
)

from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.rrt_star_guided_2d import (
    InformedRRTStar2D,
)
from python_motion_planning.path_planner.sample_search.rrt_star_cnn_2d_fluent import (
    CNNRRTStar2DFluent,
    EnergyRRTStar2D,
    GlobalNeuralRRTStar2D,
    first_solution_stop,
    fixed_budget_stop,
)
from energy_dijkstra_teacher_2d import DistanceAStarTeacher2D, EnergyAStarTeacher2D


PLANNER_CHOICES = (
    "distance_astar",
    "energy_astar",
    "rrt_star",
    "informed_rrt_star",
    "energy_rrt_star",
    "global_neural_rrt_star",
    "neural_rrt_star",
    "cnn_rrt_star_no_queue",
    "cnn_rrt_star",
)

PLANNER_METADATA = {
    "distance_astar": ("Distance A*", "grid reference", "length"),
    "energy_astar": ("Energy A*", "grid energy reference", "energy"),
    "rrt_star": ("RRT*", "external sampling baseline", "length"),
    "informed_rrt_star": ("Informed RRT*", "external convergence baseline", "length"),
    "energy_rrt_star": ("Energy RRT*", "energy-objective ablation", "energy"),
    "global_neural_rrt_star": (
        "Global Neural RRT* (PatchCNN-adapted)",
        "learned global-sampling baseline",
        "energy",
    ),
    "neural_rrt_star": (
        "CNN RRT* no queue (legacy alias)",
        "candidate-queue ablation",
        "energy",
    ),
    "cnn_rrt_star_no_queue": (
        "CNN RRT* no queue",
        "candidate-queue ablation",
        "energy",
    ),
    "cnn_rrt_star": ("CNN RRT*", "proposed method", "energy"),
}

RESULT_COLUMNS = (
    "case",
    "geometry_id",
    "planner",
    "planner_label",
    "comparison_role",
    "objective",
    "pair_index",
    "run",
    "seed",
    "stop_policy",
    "success",
    "runtime_s",
    "path_length",
    "path_energy",
    "first_success_step",
    "best_step",
    "total_step",
    "expanded_nodes",
    "informed_sample_count",
    "cnn_inference_calls",
)


def _result_key(item: dict) -> tuple:
    return (
        str(item["planner"]),
        int(item["seed"]),
        int(item["pair_index"]),
        int(item["run"]),
        str(item["stop_policy"]),
    )


def _read_checkpoint(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    integer_fields = {
        "pair_index",
        "run",
        "seed",
        "success",
        "first_success_step",
        "best_step",
        "total_step",
        "expanded_nodes",
        "informed_sample_count",
        "cnn_inference_calls",
    }
    float_fields = {"runtime_s", "path_length", "path_energy"}
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            for name in integer_fields:
                value = row.get(name, "")
                row[name] = int(value) if value not in {"", None} else None
            for name in float_fields:
                value = row.get(name, "")
                row[name] = float(value) if value not in {"", None} else np.nan
            rows.append(row)
    return rows


def _write_summary(output: Path, rows: list[dict], planners: list[str]) -> dict:
    summary = {}
    for planner in planners:
        selected = [row for row in rows if row["planner"] == planner]
        successful = [row for row in selected if int(row["success"]) == 1]
        runtimes = np.asarray([row["runtime_s"] for row in selected], dtype=float)
        energies = np.asarray([row["path_energy"] for row in successful], dtype=float)
        lengths = np.asarray([row["path_length"] for row in successful], dtype=float)
        expanded = np.asarray([row["expanded_nodes"] for row in selected], dtype=float)
        summary[planner] = {
            "label": PLANNER_METADATA[planner][0],
            "comparison_role": PLANNER_METADATA[planner][1],
            "objective": PLANNER_METADATA[planner][2],
            "runs": len(selected),
            "success_rate": len(successful) / max(1, len(selected)),
            "mean_runtime_s": float(np.mean(runtimes)),
            "std_runtime_s": float(np.std(runtimes, ddof=1)) if len(runtimes) > 1 else 0.0,
            "mean_path_energy_success": float(np.mean(energies)) if successful else None,
            "std_path_energy_success": float(np.std(energies, ddof=1)) if len(energies) > 1 else 0.0,
            "mean_path_length_success": float(np.mean(lengths)) if successful else None,
            "std_path_length_success": float(np.std(lengths, ddof=1)) if len(lengths) > 1 else 0.0,
            "mean_expanded_nodes": float(np.mean(expanded)),
        }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _expanded_node_count(expand) -> int:
    if isinstance(expand, dict):
        return len(expand)
    if isinstance(expand, (list, tuple)):
        return sum(_expanded_node_count(item) for item in expand)
    return 0


def _random_pairs(data: dict, count: int, seed: int, min_distance: float = 30.0):
    if "start" in data and "goal" in data:
        return [(tuple(map(int, data["start"])), tuple(map(int, data["goal"])))]
    map_ = build_grid_from_slice(data)
    cells = free_cells(map_, clearance=max(1.0, map_.inflation_radius))
    rng = np.random.default_rng(seed)
    pairs = []
    for _ in range(count):
        for _ in range(1000):
            selected = cells[rng.choice(len(cells), 2, replace=False)]
            if np.linalg.norm(selected[1] - selected[0]) >= min_distance:
                pairs.append((tuple(map(int, selected[0])), tuple(map(int, selected[1]))))
                break
    return pairs


def _run_one(task: dict) -> dict:
    random.seed(task["seed"])
    np.random.seed(task["seed"])
    data = load_slice(task["case"])
    map_ = build_grid_from_slice(data)
    stop_func = first_solution_stop if task["stop_policy"] == "first_solution" else fixed_budget_stop
    endpoints = {
        "map_": map_,
        "start": tuple(task["start"]),
        "goal": tuple(task["goal"]),
    }
    rrt_common = {
        **endpoints,
        "max_dist": task["max_dist"],
        "max_sample_step": task["budget"],
        "stop_func": stop_func,
        "use_faiss": False,
    }
    if task["planner"] == "distance_astar":
        planner = DistanceAStarTeacher2D(**endpoints)
    elif task["planner"] == "energy_astar":
        planner = EnergyAStarTeacher2D(**endpoints)
    elif task["planner"] == "rrt_star":
        planner = RRTStar(**rrt_common)
    elif task["planner"] == "informed_rrt_star":
        planner = InformedRRTStar2D(**rrt_common)
    elif task["planner"] == "energy_rrt_star":
        planner = EnergyRRTStar2D(**rrt_common)
    elif task["planner"] == "global_neural_rrt_star":
        planner = GlobalNeuralRRTStar2D(
            model_path=task["checkpoint"],
            seed=task["seed"],
            **rrt_common,
        )
    elif task["planner"] in {
        "neural_rrt_star",
        "cnn_rrt_star_no_queue",
        "cnn_rrt_star",
    }:
        planner = CNNRRTStar2DFluent(
            model_path=task["checkpoint"],
            seed=task["seed"],
            candidate_queue_size=(
                1
                if task["planner"] in {"neural_rrt_star", "cnn_rrt_star_no_queue"}
                else 6
            ),
            **rrt_common,
        )
    else:
        raise ValueError(f"Unknown planner: {task['planner']}")
    started = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - started
    success = bool(info["success"])
    planner_label, comparison_role, objective = PLANNER_METADATA[task["planner"]]
    return {
        "case": Path(task["case"]).name,
        "geometry_id": str(scalar_value(data.get("geometry_id", "unknown"))),
        "planner": task["planner"],
        "planner_label": planner_label,
        "comparison_role": comparison_role,
        "objective": objective,
        "pair_index": task["pair_index"],
        "run": task["run"],
        "seed": task["seed"],
        "stop_policy": task["stop_policy"],
        "success": int(success),
        "runtime_s": elapsed,
        "path_length": path_length_2d(path, map_) if success else np.nan,
        "path_energy": compute_energy_2d(path, map_) if success else np.nan,
        "first_success_step": info.get("first_success_step"),
        "best_step": info.get("best_step"),
        "total_step": info.get("total_step"),
        "expanded_nodes": _expanded_node_count(info.get("expand", {})),
        "informed_sample_count": info.get("informed_sample_count", 0),
        "cnn_inference_calls": info.get("cnn_inference_calls", 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True)
    parser.add_argument(
        "--planners",
        nargs="+",
        choices=PLANNER_CHOICES,
        default=("rrt_star", "energy_rrt_star", "cnn_rrt_star"),
    )
    parser.add_argument("--cnn-checkpoint")
    parser.add_argument("--endpoint-pairs", type=int, default=3)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--stop-policy", choices=("first_solution", "fixed_budget"), default="first_solution")
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--max-dist", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--chunksize",
        type=int,
        default=0,
        help="Multiprocessing chunk size; 0 groups one scenario's planner runs.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=25,
        help="Flush runs.partial.csv after this many completed tasks.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume completed task keys from runs.partial.csv or runs.csv.",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.workers < 1 or args.runs < 1:
        raise ValueError("--workers and --runs must be positive.")
    if args.chunksize < 0 or args.checkpoint_every < 1:
        raise ValueError("--chunksize must be non-negative and --checkpoint-every positive.")
    if any("neural" in name or "cnn" in name for name in args.planners) and not args.cnn_checkpoint:
        raise ValueError("--cnn-checkpoint is required for neural/cnn planners.")
    if args.stop_policy == "first_solution" and "informed_rrt_star" in args.planners:
        warnings.warn(
            "Informed RRT* is identical to RRT* before the first solution; "
            "use --stop-policy fixed_budget for an informative convergence comparison.",
            stacklevel=2,
        )
    case_root = Path(args.cases)
    cases = [case_root] if case_root.is_file() else sorted(case_root.rglob("*.npz"))
    cases = [path for path in cases if path.name != "manifest.npz"]
    if not cases:
        raise FileNotFoundError(f"No NPZ cases found below {case_root}.")
    tasks = []
    for case_index, case in enumerate(cases):
        data = load_slice(case)
        pairs = _random_pairs(data, args.endpoint_pairs, args.seed + case_index)
        for pair_index, (start, goal) in enumerate(pairs):
            for planner in args.planners:
                for run in range(args.runs):
                    tasks.append({
                        "case": str(case), "start": start, "goal": goal,
                        "pair_index": pair_index, "planner": planner, "run": run,
                        "seed": args.seed + case_index * 10000 + pair_index * 100 + run,
                        "stop_policy": args.stop_policy, "budget": args.budget,
                        "max_dist": args.max_dist, "checkpoint": args.cnn_checkpoint,
                    })
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    partial_path = output / "runs.partial.csv"
    final_path = output / "runs.csv"
    checkpoint_source = partial_path if partial_path.is_file() else final_path
    rows = _read_checkpoint(checkpoint_source) if args.resume else []
    completed = {_result_key(row) for row in rows}
    pending = [task for task in tasks if _result_key(task) not in completed]
    if rows:
        print(f"Resuming: completed={len(rows)}, pending={len(pending)}", flush=True)

    if pending:
        mode = "a" if rows and partial_path.is_file() else "w"
        if rows and not partial_path.is_file():
            with partial_path.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=RESULT_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            mode = "a"
        chunksize = args.chunksize or max(1, len(args.planners) * args.runs)
        with partial_path.open(mode, newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=RESULT_COLUMNS)
            if mode == "w":
                writer.writeheader()
            if args.workers > 1:
                with ProcessPoolExecutor(max_workers=args.workers) as executor:
                    iterator = executor.map(_run_one, pending, chunksize=chunksize)
                    progress = tqdm(
                        iterator,
                        total=len(pending),
                        desc="Running benchmarks",
                        unit="task",
                    )
                    for index, row in enumerate(progress, 1):
                        rows.append(row)
                        writer.writerow(row)
                        if index % args.checkpoint_every == 0:
                            stream.flush()
            else:
                for index, task in enumerate(
                    tqdm(pending, desc="Running benchmarks", unit="task"), 1
                ):
                    row = _run_one(task)
                    rows.append(row)
                    writer.writerow(row)
                    if index % args.checkpoint_every == 0:
                        stream.flush()
            stream.flush()
        partial_path.replace(final_path)
    elif partial_path.is_file():
        partial_path.replace(final_path)

    summary = _write_summary(output, rows, list(args.planners))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

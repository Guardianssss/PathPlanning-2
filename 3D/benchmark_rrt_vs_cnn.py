"""
批处理实验：RRT* vs CNN-RRT* 多地图多起终点对比

统计维度：
  - 成功率（路径是否找到）
  - 综合能耗（风场感知）
  - 路径欧氏距离
  - 规划时间

Usage:
  python 3D/benchmark_rrt_vs_cnn.py --num-maps 10 --pairs-per-map 5
  python 3D/benchmark_rrt_vs_cnn.py --num-maps 50 --pairs-per-map 8 -o benchmark_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import rankdata, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from energy_dijkstra_teacher_3d import EnergyDijkstraTeacher3D  # noqa: E402
from planning_common_3d import build_cfd_grid_map, compute_energy_3d  # noqa: E402
from python_motion_planning.common import TYPES, Grid  # noqa: E402
from python_motion_planning.common.wind.uav_energy_3d import (  # noqa: E402
    DEFAULT_UAV_ENERGY_MODEL_3D,
)
from python_motion_planning.path_planner.graph_search.a_star import AStar  # noqa: E402
from python_motion_planning.path_planner.sample_search.rrt_star import (  # noqa: E402
    RRTStar,
)
from python_motion_planning.path_planner.sample_search.rrt_star_cnn_3d import (  # noqa: E402
    CNNRRTStar3D,
)

# ═══════════════════════════════════════════════════════════════
# 地图
# ═══════════════════════════════════════════════════════════════

def build_map(buildings: list, wind_npy_path: Path) -> Grid:
    """构建 Grid 地图（含风场）。"""
    return build_cfd_grid_map(buildings, wind_npy_path)


def generate_sg_pair(map_: Grid, rng: np.random.RandomState,
                     max_tries: int = 50) -> tuple | None:
    """随机生成一个有效的起终点对。"""
    height_pool = [(3, 6), (20, 30), (50, 70)]
    dir_pool = [
        ((0, 4), (0, 99), (95, 99), (0, 99)),
        ((95, 99), (0, 99), (0, 4), (0, 99)),
        ((0, 99), (0, 4), (0, 99), (95, 99)),
        ((0, 4), (0, 4), (95, 99), (95, 99)),
        ((95, 99), (95, 99), (0, 4), (0, 4)),
    ]
    for _ in range(max_tries):
        h_min, h_max = height_pool[rng.randint(0, len(height_pool))]
        s_x, s_y, g_x, g_y = dir_pool[rng.randint(0, len(dir_pool))]
        sx, sy, sz = (rng.randint(s_x[0], s_x[1] + 1),
                      rng.randint(s_y[0], s_y[1] + 1),
                      rng.randint(h_min, h_max))
        gx, gy, gz = (rng.randint(g_x[0], g_x[1] + 1),
                      rng.randint(g_y[0], g_y[1] + 1),
                      rng.randint(h_min, h_max))
        if not map_.is_expandable((sx, sy, sz)):
            continue
        if not map_.is_expandable((gx, gy, gz)):
            continue
        if (sx, sy, sz) == (gx, gy, gz):
            continue
        dist = math.hypot(sx - gx, sy - gy, sz - gz)
        if dist < 80:
            continue
        return (sx, sy, sz), (gx, gy, gz)
    return None


# ═══════════════════════════════════════════════════════════════
# 运行
# ═══════════════════════════════════════════════════════════════

PLANNER_LABELS = {"rrt": "RRT*", "cnn": "CNN-RRT*", "astar": "A*", "teacher": "能耗 Dijkstra 教师"}

DETAILED_TIMING_METRICS = (
    "full_feature_build_time", "candidate_generation_time",
    "candidate_projection_time", "candidate_nearest_search_time",
    "candidate_near_search_time", "candidate_selection_time",
    "ranker_inference_time", "sampling_time", "main_nearest_search_time",
    "steer_time", "initial_collision_time", "near_search_time",
    "parent_selection_time", "tree_insertion_time", "rewiring_time",
    "cost_propagation_time", "goal_connection_time", "collision_check_time",
    "energy_evaluation_time", "candidate_refill_count", "collision_check_count",
    "energy_evaluation_count", "near_node_count", "parent_candidate_count",
    "rewire_candidate_count", "successful_rewire_count", "cost_propagation_count",
)

PATH_QUALITY_METRICS = (
    "energy", "length", "min_clearance", "mean_clearance", "total_turn_deg",
    "max_turn_deg", "turn_count", "cumulative_climb", "cumulative_descent",
    "max_climb_angle_deg", "flight_time", "aerodynamic_energy", "climb_energy",
    "descent_energy", "headwind_exposure", "crosswind_exposure", "raw_waypoints",
    "simplified_waypoints",
)

FIRST_SOLUTION_METRICS = tuple(
    f"first_solution_{metric}" for metric in PATH_QUALITY_METRICS
) + ("first_solution_expanded_nodes",)

PATH_METRICS = (
    "energy", "length", "search_time", "first_solution_time", "expanded_nodes",
    "min_clearance", "mean_clearance", "total_turn_deg", "max_turn_deg",
    "turn_count", "cumulative_climb", "cumulative_descent", "max_climb_angle_deg",
    "flight_time", "aerodynamic_energy", "climb_energy", "descent_energy",
    "headwind_exposure", "crosswind_exposure", "raw_waypoints", "simplified_waypoints",
    "first_success_step", "total_steps", "init_time", "total_time",
    "cnn_inference_calls", "cnn_inference_time", "feature_extraction_time",
    "prefilter_inference_time", "candidate_projection_count",
    "stagnation_event_count", "stagnation_active_steps",
) + FIRST_SOLUTION_METRICS + DETAILED_TIMING_METRICS

MAIN_TABLE_METRICS = (
    "energy", "length", "search_time", "first_solution_time", "expanded_nodes", "min_clearance",
)


def _enabled_planners(run_astar: bool, run_teacher: bool) -> list[str]:
    return ["rrt", "cnn"] + (["astar"] if run_astar else []) + (["teacher"] if run_teacher else [])


def _sample_path(path, spacing: float = 0.5) -> np.ndarray:
    samples = []
    for index in range(len(path) - 1):
        start, end = np.asarray(path[index], float), np.asarray(path[index + 1], float)
        count = max(2, int(np.ceil(np.linalg.norm(end - start) / spacing)) + 1)
        segment = np.linspace(start, end, count, endpoint=index == len(path) - 2)
        samples.extend(segment)
    return np.asarray(samples if samples else path, dtype=float)


def _path_metrics(raw_path, map_, clearance_field: np.ndarray) -> dict:
    path = list(raw_path)
    vectors = np.diff(np.asarray(path, dtype=float), axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    valid = lengths > 1e-9
    total_length = float(lengths.sum())

    turns = []
    for index in range(len(vectors) - 1):
        if lengths[index] > 1e-9 and lengths[index + 1] > 1e-9:
            cosine = (
                np.dot(vectors[index], vectors[index + 1])
                / (lengths[index] * lengths[index + 1])
            )
            turns.append(math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0)))))

    sampled = _sample_path(path)
    upper = np.asarray(clearance_field.shape) - 1
    indices = np.clip(np.rint(sampled).astype(int), 0, upper)
    clearances = clearance_field[tuple(indices.T)]

    aerodynamic = climb_energy = descent_energy = flight_time = 0.0
    headwind_exposure = crosswind_exposure = 0.0
    cumulative_climb = cumulative_descent = max_climb_angle = 0.0
    for index, length in enumerate(lengths):
        if not valid[index]:
            continue
        start, end = np.asarray(path[index], float), np.asarray(path[index + 1], float)
        dz = float(end[2] - start[2])
        horizontal = float(np.linalg.norm((end - start)[:2]))
        max_climb_angle = max(max_climb_angle, math.degrees(math.atan2(abs(dz), horizontal)))
        components = DEFAULT_UAV_ENERGY_MODEL_3D.edge_components(start, end, map_)
        segment_time = components["flight_time"]
        along = components["along_wind"]
        crosswind = components["crosswind"]
        aerodynamic += components["aerodynamic_energy"]
        climb_energy += components["climb_energy"]
        flight_time += segment_time
        headwind_exposure += max(0.0, -along) * segment_time
        crosswind_exposure += crosswind * segment_time
        if dz > 0:
            cumulative_climb += dz
        else:
            cumulative_descent += abs(dz)

    return {
        "energy": compute_energy_3d(path, map_), "length": total_length,
        "raw_waypoints": len(raw_path), "simplified_waypoints": len(path),
        "min_clearance": float(np.min(clearances)), "mean_clearance": float(np.mean(clearances)),
        "total_turn_deg": float(sum(turns)), "max_turn_deg": float(max(turns, default=0.0)),
        "turn_count": int(sum(turn > 5.0 for turn in turns)),
        "cumulative_climb": cumulative_climb, "cumulative_descent": cumulative_descent,
        "max_climb_angle_deg": max_climb_angle, "flight_time": flight_time,
        "aerodynamic_energy": aerodynamic, "climb_energy": climb_energy,
        "descent_energy": descent_energy, "headwind_exposure": headwind_exposure,
        "crosswind_exposure": crosswind_exposure,
    }


def _run_planner(
    planner_name, planner_factory, map_, clearance_field, run_index: int, run_seed: int,
) -> dict:
    random.seed(run_seed)
    np.random.seed(run_seed)
    init_t0 = time.perf_counter()
    planner = planner_factory()
    init_time = time.perf_counter() - init_t0
    search_t0 = time.perf_counter()
    raw, info = planner.plan()
    search_time = time.perf_counter() - search_t0
    info = dict(info)
    record = {
        "planner": planner_name, "run": run_index, "seed": run_seed,
        "success": bool(info.get("success")),
        "init_time": init_time, "search_time": search_time,
        "first_solution_time": info.get("first_solution_time", float("nan")),
        "total_time": init_time + search_time,
        "expanded_nodes": len(info.get("expand", {})),
        "first_success_step": info.get("first_success_step", float("nan")),
        "total_steps": info.get("total_step", float("nan")),
        "cnn_inference_calls": getattr(planner, "cnn_inference_calls", 0),
        "cnn_inference_time": getattr(planner, "cnn_inference_time", 0.0),
        "feature_extraction_time": getattr(planner, "feature_extraction_time", 0.0),
        "stagnation_event_count": getattr(planner, "stagnation_event_count", 0),
        "stagnation_active_steps": getattr(planner, "stagnation_active_steps", 0),
    }
    for metric in DETAILED_TIMING_METRICS:
        record[metric] = getattr(planner, metric, 0)
    if record["success"]:
        record.update(_path_metrics(raw, map_, clearance_field))
        first_path = info.get("first_solution_path")
        if first_path:
            record.update({
                f"first_solution_{metric}": value
                for metric, value in _path_metrics(
                    first_path, map_, clearance_field
                ).items()
            })
            record["first_solution_expanded_nodes"] = info.get(
                "first_solution_expanded_nodes", float("nan")
            )
    return record


def _aggregate_runs(records: list[dict]) -> dict:
    successful = [record for record in records if record["success"]]
    aggregate = {
        "ok": bool(successful), "attempts": len(records), "successes": len(successful),
        "success_rate": len(successful) / max(1, len(records)),
    }
    if not successful:
        return aggregate
    for metric in PATH_METRICS:
        values = np.asarray([record.get(metric, np.nan) for record in successful], dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size:
            aggregate[metric] = float(np.mean(finite))
            aggregate[f"{metric}_sd"] = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
    finite_energies = np.asarray(
        [record.get("energy", np.nan) for record in successful], dtype=float
    )
    finite_energies = finite_energies[np.isfinite(finite_energies)]
    if finite_energies.size:
        aggregate["best_energy"] = float(np.min(finite_energies))
    return aggregate


def run_one(map_, start, goal, model_path, rrt_steps, cnn_steps, clearance_field,
            runs=3, run_astar=False, run_teacher=False,
            scenario_seed: int = 0) -> tuple[dict, list[dict]]:
    factories = {
        "rrt": lambda: RRTStar(map_=map_, start=start, goal=goal, max_sample_step=rrt_steps),
        "cnn": lambda: CNNRRTStar3D(
            model_path=model_path, n_candidates=30, candidate_queue_size=6,
            cnn_rate=0.80, frontier_rate=0.0, global_rate=0.15, stagnation_steps=100,
            stagnation_global_rate=0.30, map_=map_, start=start, goal=goal,
            max_sample_step=cnn_steps,
        ),
    }
    if run_astar:
        factories["astar"] = lambda: AStar(map_=map_, start=start, goal=goal, diagonal=True)
    if run_teacher:
        factories["teacher"] = lambda: EnergyDijkstraTeacher3D(
            map_=map_, start=start, goal=goal,
        )

    run_records = []
    for planner, factory in factories.items():
        planner_runs = runs if planner in {"rrt", "cnn"} else 1
        run_records.extend(
            _run_planner(
                planner, factory, map_, clearance_field, run_index,
                scenario_seed + run_index,
            )
            for run_index in range(planner_runs)
        )

    result = {"start": str(start), "goal": str(goal)}
    for planner in factories:
        aggregate = _aggregate_runs([r for r in run_records if r["planner"] == planner])
        result.update({f"{planner}_{key}": value for key, value in aggregate.items()})
    return result, run_records


def _is_finite_metric(row: dict, planner: str, metric: str) -> bool:
    try:
        return bool(np.isfinite(float(row[f"{planner}_{metric}"])))
    except (KeyError, TypeError, ValueError):
        return False


def _paired_finite_rows(
    rows: list[dict], planners: list[str], metrics: tuple[str, ...]
) -> list[dict]:
    """Return rows where every planner succeeded and all metrics are finite."""
    return [
        row for row in rows
        if all(row.get(f"{planner}_ok") for planner in planners)
        and all(
            _is_finite_metric(row, planner, metric)
            for planner in planners
            for metric in metrics
        )
    ]


def _bootstrap_ci(rows: list[dict], planner: str, metric: str, seed: int,
                  samples: int = 2000) -> tuple[float, float]:
    valid_rows = [row for row in rows if _is_finite_metric(row, planner, metric)]
    if not valid_rows:
        return float("nan"), float("nan")
    by_map: dict[str, list[dict]] = {}
    for row in valid_rows:
        by_map.setdefault(row["map"], []).append(row)
    maps = list(by_map)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(samples):
        values = []
        for map_name in rng.choice(maps, size=len(maps), replace=True):
            group = by_map[str(map_name)]
            chosen = rng.choice(len(group), size=len(group), replace=True)
            values.extend(group[int(index)][f"{planner}_{metric}"] for index in chosen)
        estimates.append(np.mean(values))
    return tuple(float(value) for value in np.percentile(estimates, [2.5, 97.5]))


def _holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[int(index)])
        adjusted[int(index)] = min(1.0, running)
    return adjusted.tolist()


def build_statistics(
    rows: list[dict], planners: list[str], seed: int,
) -> tuple[list[dict], list[dict]]:
    common = _paired_finite_rows(rows, planners, MAIN_TABLE_METRICS)
    summary = []
    for planner in planners:
        entry = {"planner": PLANNER_LABELS[planner], "n_scenarios": len(common)}
        entry["success_rate"] = float(np.mean([row[f"{planner}_success_rate"] for row in rows]))
        if not common:
            summary.append(entry)
            continue
        for metric in PATH_METRICS:
            metric_rows = _paired_finite_rows(common, planners, (metric,))
            values = np.asarray(
                [row[f"{planner}_{metric}"] for row in metric_rows], dtype=float
            )
            if not values.size:
                continue
            entry[f"{metric}_mean"] = float(np.mean(values))
            entry[f"{metric}_sd"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
            entry[f"{metric}_median"] = float(np.median(values))
            entry[f"{metric}_q1"], entry[f"{metric}_q3"] = (
                float(value) for value in np.percentile(values, [25, 75])
            )
            entry[f"{metric}_p95"] = float(np.percentile(values, 95))
            low, high = _bootstrap_ci(metric_rows, planner, metric, seed)
            entry[f"{metric}_ci95_low"], entry[f"{metric}_ci95_high"] = low, high
        summary.append(entry)

    tests = []
    if not common:
        return summary, tests
    for metric in ("energy", "length", "search_time"):
        metric_rows = _paired_finite_rows(common, planners, (metric,))
        map_names = sorted({row["map"] for row in metric_rows})
        if not map_names:
            continue
        family = []
        for first, second in combinations(planners, 2):
            first_values = np.asarray([
                np.mean([row[f"{first}_{metric}"] for row in metric_rows if row["map"] == map_name])
                for map_name in map_names
            ])
            second_values = np.asarray([
                np.mean([row[f"{second}_{metric}"] for row in metric_rows if row["map"] == map_name])
                for map_name in map_names
            ])
            differences = first_values - second_values
            bootstrap_rng = np.random.default_rng(seed + len(tests) + len(family))
            bootstrap_differences = np.asarray([
                np.mean(bootstrap_rng.choice(differences, size=len(differences), replace=True))
                for _ in range(5000)
            ])
            difference_ci_low, difference_ci_high = (
                float(value) for value in np.percentile(bootstrap_differences, [2.5, 97.5])
            )
            nonzero = differences[np.abs(differences) > 1e-12]
            if nonzero.size:
                ranks = rankdata(np.abs(nonzero))
                rank_biserial = float(
                    (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum()
                )
            else:
                rank_biserial = 0.0
            try:
                statistic, p_value = wilcoxon(first_values, second_values, method="auto")
            except ValueError:
                statistic, p_value = 0.0, 1.0
            relative = np.divide(
                differences,
                second_values,
                out=np.full_like(differences, np.nan),
                where=np.abs(second_values) > 1e-12,
            )
            family.append({
                "metric": metric, "planner_a": PLANNER_LABELS[first],
                "planner_b": PLANNER_LABELS[second], "n_maps": len(map_names),
                "n_scenarios": len(metric_rows), "analysis_unit": "map mean (paired)",
                "mean_paired_difference": float(np.mean(differences)),
                "median_paired_difference": float(np.median(differences)),
                "mean_difference_ci95_low": difference_ci_low,
                "mean_difference_ci95_high": difference_ci_high,
                "mean_relative_difference": float(np.nanmean(relative)),
                "matched_rank_biserial": rank_biserial,
                "wilcoxon_statistic": float(statistic), "p_raw": float(p_value),
            })
        adjusted = _holm_adjust([entry["p_raw"] for entry in family])
        for entry, p_adjusted in zip(family, adjusted, strict=True):
            entry["p_holm"] = p_adjusted
        tests.extend(family)
    return summary, tests


def build_main_table(rows: list[dict], planners: list[str], summary: list[dict]) -> list[dict]:
    common = _paired_finite_rows(rows, planners, MAIN_TABLE_METRICS)
    if not common:
        return [{"algorithm": PLANNER_LABELS[planner],
                 "success_rate": stats["success_rate"], "n_scenarios": 0}
                for planner, stats in zip(planners, summary, strict=True)]
    reference = "teacher" if "teacher" in planners else "rrt"
    table = []
    for planner, stats in zip(planners, summary, strict=True):
        energy_gap = float(np.mean([
            (row[f"{planner}_energy"] - row[f"{reference}_energy"])
            / row[f"{reference}_energy"] for row in common
        ]))
        entry = {
            "algorithm": PLANNER_LABELS[planner], "n_scenarios": len(common),
            "success_rate": stats["success_rate"], "energy_gap": energy_gap,
            "energy_reference": PLANNER_LABELS[reference],
        }
        for metric in MAIN_TABLE_METRICS:
            for suffix in ("mean", "sd", "ci95_low", "ci95_high"):
                entry[f"{metric}_{suffix}"] = stats[f"{metric}_{suffix}"]
        table.append(entry)
    return table


def print_main_table(rows: list[dict], planners: list[str], summary: list[dict]) -> None:
    common = _paired_finite_rows(rows, planners, MAIN_TABLE_METRICS)
    print(f"\n{'=' * 150}\n总计: {len(rows)} 个配对场景；共同成功场景: {len(common)}")
    if not common:
        for planner, stats in zip(planners, summary, strict=True):
            print(f"{PLANNER_LABELS[planner]:<12} 成功率: {stats['success_rate']:.1%}")
        print("没有所有算法共同成功的场景，未生成条件路径质量主表。")
        return
    print("算法          成功率       综合能耗(mean±SD)       能耗差距       路径长度(mean±SD)     "
          "搜索时间(mean±SD)      首解时间      扩展节点    最小净空(格)")
    teacher_available = "teacher" in planners
    for planner, stats in zip(planners, summary, strict=True):
        reference = "teacher" if teacher_available else "rrt"
        gap = float(np.mean([
            (row[f"{planner}_energy"] - row[f"{reference}_energy"])
            / row[f"{reference}_energy"]
            for row in common
        ]))
        print(
            f"{PLANNER_LABELS[planner]:<12}{stats['success_rate']:>7.1%}"
            f" {stats['energy_mean']:>9.1f}±{stats['energy_sd']:<8.1f}{gap:>10.1%}"
            f" {stats['length_mean']:>9.1f}±{stats['length_sd']:<8.1f}"
            f" {stats['search_time_mean']:>8.2f}±{stats['search_time_sd']:<7.2f}"
            f" {stats['first_solution_time_mean']:>10.2f}s"
            f" {stats['expanded_nodes_mean']:>11.0f}"
            f" {stats['min_clearance_mean']:>11.2f}"
        )
    print(
        "注：能耗差距以能耗 Dijkstra 教师为参考；未启用教师时以 RRT* 为参考。"
        "95% CI、IQR、P95 和检验结果见 summary/tests CSV。"
    )


def _write_csv_records(path: Path, records: list[dict]) -> None:
    """Atomically replace a CSV so an interrupted run keeps its last checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        if records:
            fieldnames = list(
                dict.fromkeys(key for record in records for key in record)
            )
            writer = csv.DictWriter(
                file, fieldnames=fieldnames, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(records)
    # On Windows, Excel, Explorer preview, Defender, or the indexing service can
    # briefly hold the destination between close() and os.replace().  Treat that
    # as a transient checkpoint-write condition instead of losing a long batch.
    for attempt in range(12):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(0.25 * (2 ** attempt), 2.0))


def _save_raw_checkpoint(
    output_path: Path, rows: list[dict], run_records: list[dict]
) -> tuple[Path, Path]:
    runs_path = output_path.with_name(
        f"{output_path.stem}_runs{output_path.suffix}"
    )
    _write_csv_records(output_path, rows)
    _write_csv_records(runs_path, run_records)
    return output_path, runs_path


# ═══════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="RRT* vs CNN-RRT* 批量实验")
    parser.add_argument("--geometry", type=str, default="3D/fluent_batch/geometry")
    parser.add_argument("--wind", type=str, default="3D/fluent_batch/wind_fields")
    parser.add_argument(
        "--model", type=str,
        default="3D/models/final_cnn_rrt_star/prefilter_v5a0.pt",
        help="Final V5A-0 candidate-ranking checkpoint.",
    )
    parser.add_argument("--map-list", type=str, required=True,
                        help="独立测试建筑清单，例如数据集目录中的 test_maps.txt")
    parser.add_argument("--num-maps", type=int, default=10)
    parser.add_argument("--pairs-per-map", type=int, default=5)
    parser.add_argument("--rrt-steps", type=int, default=5000)
    parser.add_argument("--cnn-steps", type=int, default=3000)
    parser.add_argument("-o", "--output", type=str, default="benchmark_results.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=3,
                        help="每对起终点重复次数，取最优能耗（默认 3，越大越稳定）")
    parser.add_argument("--astar", action=argparse.BooleanOptionalAction, default=False,
                        help="启用普通 3D A* 对比（可用 --no-astar 关闭）")
    parser.add_argument("--teacher", action=argparse.BooleanOptionalAction, default=False,
                        help="启用全局能耗最优 Dijkstra 教师对比（可用 --no-teacher 关闭）")
    parser.add_argument("--all-planners", action="store_true",
                        help="同时启用普通 A* 和能耗 Dijkstra 教师")
    args = parser.parse_args()

    if args.all_planners:
        args.astar = True
        args.teacher = True
    planners = _enabled_planners(args.astar, args.teacher)

    if not Path(args.model).exists():
        raise FileNotFoundError(f"模型文件不存在: {args.model}")

    allowed_maps = {
        line.strip() for line in Path(args.map_list).read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if not allowed_maps:
        raise ValueError("--map-list is empty; final benchmark requires an explicit test split.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 只加载显式测试清单中的建筑；同一建筑的全部风场工况保持在测试分区。
    pairs: list[tuple[Path, Path]] = []
    geometries = [
        path for path in sorted(Path(args.geometry).glob("building_*json"))
        if path.stem in allowed_maps
    ][:args.num_maps]
    for jf in geometries:
        exact = Path(args.wind) / f"{jf.stem}.npy"
        winds = ([exact] if exact.exists() else []) + sorted(
            Path(args.wind).glob(f"{jf.stem}__*.npy")
        )
        pairs.extend((jf, wind) for wind in winds)

    print(f"\n地图: {len(pairs)} 个")
    print(f"每地图: {args.pairs_per_map} 组起终点")
    print(f"RRT* steps: {args.rrt_steps}, CNN steps: {args.cnn_steps}")
    print(f"模型: {args.model}")
    print("对比算法: " + ", ".join(PLANNER_LABELS[name] for name in planners))

    rng = np.random.RandomState(args.seed)
    rows: list[dict] = []
    all_run_records: list[dict] = []

    for map_i, (json_path, wind_path) in enumerate(pairs):
        with json_path.open() as f:
            buildings = json.load(f).get("buildings", [])
        map_ = build_map(buildings, wind_path)
        free_mask = map_.type_map.data == TYPES.FREE
        clearance_field = distance_transform_edt(free_mask)
        n_obs = int(np.count_nonzero(map_.type_map.data == TYPES.OBSTACLE))
        obstacle_density = n_obs / map_.type_map.data.size
        print(f"\n[{map_i + 1}/{len(pairs)}] {json_path.stem}/{wind_path.stem}  obs={n_obs}")

        for pair_i in range(args.pairs_per_map):
            sg = generate_sg_pair(map_, rng)
            if sg is None:
                continue
            start, goal = sg
            scenario_id = f"{json_path.stem}__{wind_path.stem}_pair_{pair_i:03d}"
            straight_distance = math.dist(start, goal)
            row = {"map": json_path.stem, "wind": wind_path.stem, "scenario": scenario_id,
                   "obstacle_density": obstacle_density,
                   "straight_distance": straight_distance}
            result, run_records = run_one(
                map_, start, goal, args.model, args.rrt_steps, args.cnn_steps,
                clearance_field, args.runs,
                run_astar=args.astar, run_teacher=args.teacher,
                scenario_seed=args.seed + map_i * 100_000 + pair_i * 100,
            )
            row.update(result)
            rows.append(row)
            for record in run_records:
                record.update({"map": json_path.stem, "scenario": scenario_id,
                               "start": str(start), "goal": str(goal),
                               "obstacle_density": obstacle_density,
                               "straight_distance": straight_distance})
            all_run_records.extend(run_records)
            _save_raw_checkpoint(output_path, rows, all_run_records)

            # 打印
            def fmt(v, unit=""):
                if v is None:
                    return "FAIL"
                return f"{v:.1f}{unit}"

            rrt_e = row.get("rrt_energy") if row.get("rrt_ok") else None
            cnn_e = row.get("cnn_energy") if row.get("cnn_ok") else None
            rrt_l = row.get("rrt_length") if row.get("rrt_ok") else None
            cnn_l = row.get("cnn_length") if row.get("cnn_ok") else None

            if rrt_e and cnn_e:
                imp = (rrt_e - cnn_e) / max(1e-9, rrt_e)
                print(f"  [{pair_i + 1}] E: RRT*={fmt(rrt_e)}  CNN={fmt(cnn_e)}  "
                      f"imp={imp:+.1%}  "
                      f"Len: RRT*={fmt(rrt_l)}  CNN={fmt(cnn_l)}")
            else:
                print(f"  [{pair_i + 1}] RRT*={fmt(rrt_e)}  CNN={fmt(cnn_e)}")

            optional_results = []
            if args.astar:
                astar_e = row.get("astar_energy") if row.get("astar_ok") else None
                optional_results.append(
                    f"A*={fmt(astar_e)} ({row.get('astar_search_time', 0):.2f}s)"
                )
            if args.teacher:
                teacher_e = row.get("teacher_energy") if row.get("teacher_ok") else None
                optional_results.append(
                    f"能耗Dijkstra教师={fmt(teacher_e)} ({row.get('teacher_search_time', 0):.2f}s)"
                )
            if optional_results:
                print("      " + "  ".join(optional_results))

    raw_path, runs_path = _save_raw_checkpoint(
        output_path, rows, all_run_records
    )
    print(f"原始结果检查点已保存: {raw_path}")
    print(f"逐次运行检查点已保存: {runs_path}")

    summary, tests = build_statistics(rows, planners, args.seed)
    main_table = build_main_table(rows, planners, summary)
    print_main_table(rows, planners, summary)

    outputs = {
        output_path: rows,
        output_path.with_name(f"{output_path.stem}_runs{output_path.suffix}"): all_run_records,
        output_path.with_name(f"{output_path.stem}_summary{output_path.suffix}"): summary,
        output_path.with_name(f"{output_path.stem}_main_table{output_path.suffix}"): main_table,
        output_path.with_name(f"{output_path.stem}_tests{output_path.suffix}"): tests,
    }
    for path, data in outputs.items():
        _write_csv_records(path, data)
        print(f"结果已保存: {path}")


if __name__ == "__main__":
    main()



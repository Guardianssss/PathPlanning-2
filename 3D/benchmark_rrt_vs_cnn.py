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
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from astar_wind_teacher_3d import (
    GRID_BOUNDS,
    GRID_RESOLUTION,
    WindAStarTeacher3D,
    compute_energy_3d,
    simplify_path_3d,
)
from python_motion_planning.common import TYPES, Grid
from python_motion_planning.path_planner.graph_search.a_star import AStar
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.rrt_star_cnn_3d import CNNRRTStar3D

# ═══════════════════════════════════════════════════════════════
# 地图
# ═══════════════════════════════════════════════════════════════

def build_map(buildings: list, wind_npy_path: Path) -> Grid:
    """构建 Grid 地图（含风场）。"""
    map_ = Grid(bounds=GRID_BOUNDS, resolution=GRID_RESOLUTION)
    W, H, D = map_.shape
    for b in buildings:
        cx, cz = float(b["x"]), float(b["z"])
        w, d, h = float(b["width"]), float(b["depth"]), float(b["height"])
        gx0 = max(0, min(W - 1, int(cx - w / 2.0 - GRID_BOUNDS[0][0])))
        gx1 = max(gx0 + 1, min(W, int(cx + w / 2.0 - GRID_BOUNDS[0][0])))
        gy0 = max(0, min(H - 1, int(cz - d / 2.0 - GRID_BOUNDS[1][0])))
        gy1 = max(gy0 + 1, min(H, int(cz + d / 2.0 - GRID_BOUNDS[1][0])))
        gz0, gz1 = 0, max(1, min(D, int(h)))
        map_.type_map[gx0:gx1, gy0:gy1, gz0:gz1] = TYPES.OBSTACLE
    map_.inflate_obstacles(radius=1)
    wind_model = np.load(wind_npy_path).astype(np.float64)
    wind_grid = wind_model.transpose(0, 2, 1, 3).copy()
    wind_grid[..., [0, 1, 2]] = wind_grid[..., [0, 2, 1]]
    obs_mask = map_.type_map.data[..., None] == TYPES.OBSTACLE
    wind_grid = np.where(obs_mask, 0.0, wind_grid)
    map_.set_dense_wind_3d(wind_grid)
    return map_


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

def _path_metrics(raw_path, map_) -> dict:
    path = simplify_path_3d(raw_path, map_=map_)
    return {
        "energy": compute_energy_3d(path, map_),
        "length": sum(math.dist(path[i], path[i + 1]) for i in range(len(path) - 1)),
        "nodes": len(path),
    }


def _run_astar(map_, start, goal, teacher: bool) -> dict:
    planner_class = WindAStarTeacher3D if teacher else AStar
    t0 = time.perf_counter()
    raw, info = planner_class(map_=map_, start=start, goal=goal, diagonal=True).plan()
    elapsed = time.perf_counter() - t0
    if not dict(info).get("success"):
        return {"ok": False, "energy": float("inf"), "length": 0,
                "nodes": 0, "time": elapsed}
    return {"ok": True, "time": elapsed, **_path_metrics(raw, map_)}


def run_one(
    map_, start, goal, model_path, rrt_steps, cnn_steps, runs=3,
    run_astar=False, run_teacher=False,
) -> dict:
    """对一组起终点运行规划器多次，取最优能耗。"""
    result = {"start": str(start), "goal": str(goal)}

    best_rrt = {"ok": False, "energy": float("inf"), "length": 0, "nodes": 0, "time": 0}
    best_cnn = {"ok": False, "energy": float("inf"), "length": 0, "nodes": 0, "time": 0}

    for _ in range(runs):
        # —— RRT* ——
        t0 = time.time()
        planner = RRTStar(map_=map_, start=start, goal=goal, max_sample_step=rrt_steps)
        raw, info = planner.plan()
        info = dict(info)
        dt = time.time() - t0
        if info.get("success"):
            metrics = _path_metrics(raw, map_)
            e = metrics["energy"]
            if e < best_rrt["energy"]:
                best_rrt = {"ok": True, "time": dt, **metrics}

        # —— CNN-RRT* ——
        t0 = time.time()
        planner2 = CNNRRTStar3D(
            model_path=model_path,
            n_candidates=30,
            candidate_queue_size=6,
            wind_weight=0.3,
            cnn_rate=0.60,
            frontier_rate=0.20,
            global_rate=0.15,
            stagnation_steps=100,
            stagnation_global_rate=0.30,
            map_=map_, start=start, goal=goal, max_sample_step=cnn_steps,
        )
        raw2, info2 = planner2.plan()
        info2 = dict(info2)
        dt = time.time() - t0
        if info2.get("success"):
            metrics = _path_metrics(raw2, map_)
            e2 = metrics["energy"]
            if e2 < best_cnn["energy"]:
                best_cnn = {"ok": True, "time": dt, **metrics}

    result["rrt_ok"] = best_rrt["ok"]
    result["rrt_energy"] = best_rrt["energy"]
    result["rrt_length"] = best_rrt["length"]
    result["rrt_nodes"] = best_rrt["nodes"]
    result["rrt_time"] = best_rrt["time"]

    result["cnn_ok"] = best_cnn["ok"]
    result["cnn_energy"] = best_cnn["energy"]
    result["cnn_length"] = best_cnn["length"]
    result["cnn_nodes"] = best_cnn["nodes"]
    result["cnn_time"] = best_cnn["time"]

    if run_astar:
        for key, value in _run_astar(map_, start, goal, teacher=False).items():
            result[f"astar_{key}"] = value
    if run_teacher:
        for key, value in _run_astar(map_, start, goal, teacher=True).items():
            result[f"teacher_{key}"] = value

    return result


PLANNER_LABELS = {
    "rrt": "RRT*",
    "cnn": "CNN-RRT*",
    "astar": "A*",
    "teacher": "A*教师",
}


def _enabled_planners(run_astar: bool, run_teacher: bool) -> list[str]:
    planners = ["rrt", "cnn"]
    if run_astar:
        planners.append("astar")
    if run_teacher:
        planners.append("teacher")
    return planners


def print_summary(rows: list[dict], planners: list[str]) -> None:
    print(f"\n{'=' * 72}")
    print(f"总计: {len(rows)} 组尝试")
    for planner in planners:
        successes = sum(bool(row.get(f"{planner}_ok")) for row in rows)
        rate = 100 * successes / max(1, len(rows))
        print(f"{PLANNER_LABELS[planner]:<10} 成功: {successes}/{len(rows)} ({rate:.0f}%)")

    common = [row for row in rows if all(row.get(f"{planner}_ok") for planner in planners)]
    if not common:
        return

    print(f"\n—— 所有已启用算法均成功的 {len(common)} 组 ——")
    label_width, column_width = 14, 13
    print(f"{'指标':<{label_width}}" + "".join(
        f"{PLANNER_LABELS[planner]:>{column_width}}" for planner in planners
    ))
    print("─" * (label_width + column_width * len(planners)))

    metrics = (("综合能耗", "energy", ".1f", ""),
               ("路径长度", "length", ".1f", ""),
               ("规划时间", "time", ".2f", "s"))
    means: dict[tuple[str, str], float] = {}
    for metric_label, metric, number_format, unit in metrics:
        values = []
        for planner in planners:
            mean = float(np.mean([row[f"{planner}_{metric}"] for row in common]))
            means[(planner, metric)] = mean
            values.append(f"{format(mean, number_format)}{unit}")
        print(f"{metric_label:<{label_width}}" + "".join(
            f"{value:>{column_width}}" for value in values
        ))

    for comparison_label, metric in (("能耗 vs RRT*", "energy"),
                                     ("长度 vs RRT*", "length"),
                                     ("时间 vs RRT*", "time")):
        baseline = means[("rrt", metric)]
        print(f"{comparison_label:<{label_width}}" + "".join(
            f"{((means[(planner, metric)] - baseline) / baseline):>{column_width}.1%}"
            for planner in planners
        ))


# ═══════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="RRT* vs CNN-RRT* 批量实验")
    parser.add_argument("--geometry", type=str, default="3D/fluent_batch/geometry")
    parser.add_argument("--wind", type=str, default="3D/fluent_batch/wind_fields")
    parser.add_argument("--model", type=str, default="models/patch_cnn_3d_v2.pt")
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
                        help="启用风场 A* 教师对比（可用 --no-teacher 关闭）")
    parser.add_argument("--all-planners", action="store_true",
                        help="同时启用普通 A* 和风场 A* 教师")
    args = parser.parse_args()

    if args.all_planners:
        args.astar = True
        args.teacher = True
    planners = _enabled_planners(args.astar, args.teacher)

    if not Path(args.model).exists():
        raise FileNotFoundError(f"模型文件不存在: {args.model}")

    # 加载地图对
    pairs: list[tuple[Path, Path]] = []
    for jf in sorted(Path(args.geometry).glob("building_*json"))[:args.num_maps]:
        wf = Path(args.wind) / f"{jf.stem}.npy"
        if wf.exists():
            pairs.append((jf, wf))

    print(f"\n地图: {len(pairs)} 个")
    print(f"每地图: {args.pairs_per_map} 组起终点")
    print(f"RRT* steps: {args.rrt_steps}, CNN steps: {args.cnn_steps}")
    print(f"模型: {args.model}")
    print("对比算法: " + ", ".join(PLANNER_LABELS[name] for name in planners))

    rng = np.random.RandomState(args.seed)
    rows: list[dict] = []

    for map_i, (json_path, wind_path) in enumerate(pairs):
        with json_path.open() as f:
            buildings = json.load(f).get("buildings", [])
        map_ = build_map(buildings, wind_path)
        n_obs = int(np.count_nonzero(map_.type_map.data == TYPES.OBSTACLE))
        print(f"\n[{map_i + 1}/{len(pairs)}] {json_path.stem}  obs={n_obs}")

        for pair_i in range(args.pairs_per_map):
            sg = generate_sg_pair(map_, rng)
            if sg is None:
                continue
            start, goal = sg
            row = {"map": json_path.stem}
            row.update(run_one(
                map_, start, goal, args.model, args.rrt_steps, args.cnn_steps, args.runs,
                run_astar=args.astar, run_teacher=args.teacher,
            ))
            rows.append(row)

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
                    f"A*={fmt(astar_e)} ({row.get('astar_time', 0):.2f}s)"
                )
            if args.teacher:
                teacher_e = row.get("teacher_energy") if row.get("teacher_ok") else None
                optional_results.append(
                    f"A*教师={fmt(teacher_e)} ({row.get('teacher_time', 0):.2f}s)"
                )
            if optional_results:
                print("      " + "  ".join(optional_results))

    print_summary(rows, planners)

    # 保存 CSV
    fieldnames = ["map", "start", "goal",
                  "rrt_ok", "rrt_energy", "rrt_length", "rrt_nodes", "rrt_time",
                  "cnn_ok", "cnn_energy", "cnn_length", "cnn_nodes", "cnn_time",
                  "astar_ok", "astar_energy", "astar_length", "astar_nodes", "astar_time",
                  "teacher_ok", "teacher_energy", "teacher_length", "teacher_nodes", "teacher_time"]
    with Path(args.output).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\n结果已保存: {args.output}")


if __name__ == "__main__":
    main()



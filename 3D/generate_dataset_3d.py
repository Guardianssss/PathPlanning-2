#!/usr/bin/env python3
"""
3D 数据集生成 v2 — 高多样性 + 场景文件 + 可重提取

流程:
  Step 1 [本脚本]: A* 教师 → 保存场景文件 (.npz + metadata)
  Step 2 [extract_shards.py]: 读场景文件 → 提取 patch → 导出 shard

Step 2 可在模型结构改变后重新运行, 无需重跑 A*。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.graph_search.a_star import AStar
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    PatchFeatureExtractor3D,
)
from astar_wind_teacher_3d import (
    WindAStarTeacher3D,
    GRID_BOUNDS,
    GRID_RESOLUTION,
    simplify_path_3d,
    compute_energy_3d,
    refine_path_3d,
)

# ── 方向 & 高度配置 (10 × 5 = 50 种组合) ──────────────

HEIGHTS = [
    ("verylow", 2, 4), ("low", 5, 10), ("mid", 15, 25),
    ("midhigh", 30, 45), ("high", 55, 75),
]

DIR_CFG = [
    ("tailwind",    (0, 4), (0, 99), (95, 99), (0, 99)),
    ("headwind",    (95, 99), (0, 99), (0, 4), (0, 99)),
    ("crosswind",   (0, 99), (0, 4), (0, 99), (95, 99)),
    ("crosswind_r", (0, 99), (95, 99), (0, 99), (0, 4)),
    ("diag_tail",   (0, 4), (0, 4), (95, 99), (95, 99)),
    ("diag_head",   (95, 99), (95, 99), (0, 4), (0, 4)),
    ("diag_x1",     (0, 4), (95, 99), (95, 99), (0, 4)),
    ("diag_x2",     (95, 99), (0, 4), (0, 4), (95, 99)),
    ("short_tail",  (0, 4), (45, 54), (40, 60), (45, 54)),
    ("short_head",  (95, 99), (45, 54), (40, 60), (45, 54)),
]


# ── 地图构建 ───────────────────────────────────────────────

def build_map(buildings: list, wind_npy_path: Path) -> Grid:
    """从 Fluent 数据构建 Grid 地图（含风场）。"""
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


# ── 起终点生成 ─────────────────────────────────────────────

def generate_sg_pair(map_: Grid, rng: np.random.RandomState,
                     max_tries: int = 50) -> tuple[str, tuple, tuple] | None:
    """返回 (label, start_grid, goal_grid)。"""
    d_idx = rng.randint(0, len(DIR_CFG))
    label_d, s_x, s_y, g_x, g_y = DIR_CFG[d_idx]
    h_label, h_min, h_max = HEIGHTS[rng.randint(0, len(HEIGHTS))]
    label = f"{label_d}_{h_label}"
    min_d = 40 if "short" in label_d else 80

    for _ in range(max_tries):
        sx = rng.randint(s_x[0], s_x[1] + 1)
        sy = rng.randint(s_y[0], s_y[1] + 1)
        sz = rng.randint(h_min, h_max)
        gx = rng.randint(g_x[0], g_x[1] + 1)
        gy = rng.randint(g_y[0], g_y[1] + 1)
        gz = rng.randint(h_min, h_max)
        if not (map_.is_expandable((sx, sy, sz)) and map_.is_expandable((gx, gy, gz))):
            continue
        if (sx, sy, sz) == (gx, gy, gz):
            continue
        d = math.sqrt((sx - gx)**2 + (sy - gy)**2 + (sz - gz)**2)
        if d < min_d or map_.in_collision((sx, sy, sz), (gx, gy, gz)):
            continue
        return label, (sx, sy, sz), (gx, gy, gz)
    return None


# ── 规划 ───────────────────────────────────────────────────

def run_teacher(map_, start, goal, refine):
    planner = WindAStarTeacher3D(map_=map_, start=start, goal=goal, diagonal=True)
    raw, info = planner.plan()
    info = dict(info)
    if not info.get("success"):
        return None, float("inf"), False
    path = simplify_path_3d(raw, map_=map_)
    energy = compute_energy_3d(path, map_)
    if refine:
        ref_pt, ref_info = refine_path_3d(path, map_)
        if ref_info["success"] and compute_energy_3d(ref_pt, map_) <= energy * 1.02:
            path, energy = ref_pt, compute_energy_3d(ref_pt, map_)
    return path, energy, True


def run_baseline(map_, start, goal):
    planner = AStar(map_=map_, start=start, goal=goal, diagonal=True)
    raw, info = planner.plan()
    info = dict(info)
    if not info.get("success"):
        return None, float("inf"), False
    return compute_energy_3d(simplify_path_3d(raw, map_=map_), map_)


# ── 单地图处理（可并行） ─────────────────────────────────

def _process_one_map(json_path_str: str, wind_path_str: str, cfg: dict, is_val: bool):
    """返回 (scenario_list, csv_rows)。scenario_list 为可保存的路径数据。"""
    import json as _j
    jp, wp = Path(json_path_str), Path(wind_path_str)
    try:
        with jp.open() as f:
            buildings = _j.load(f).get("buildings", [])
    except Exception:
        return [], []
    if not buildings:
        return [], []

    map_ = build_map(buildings, wp)
    rng = np.random.RandomState(cfg["seed"] + hash(jp.stem) % 2**31)

    scenarios, csv_rows = [], []
    accepted = 0
    T = cfg["cost_threshold"]
    refine = cfg["refine"]
    goal_n = cfg["accepted_per_map"]
    max_t = cfg["max_tries"]

    # 将 wind 和 obstacle 数据保存一次（每 map）
    wind_3d = map_._dense_wind_3d
    obs_3d = (map_.type_map.data == TYPES.OBSTACLE).astype(np.int8)

    for _ in range(max_t):
        if accepted >= goal_n:
            break
        sg = generate_sg_pair(map_, rng)
        if sg is None:
            continue
        label, start, goal = sg

        teacher_path, teacher_e, t_ok = run_teacher(map_, start, goal, refine)
        if not t_ok:
            continue
        base_e = run_baseline(map_, start, goal)
        if base_e is None:
            continue

        imp = (base_e - teacher_e) / max(1e-9, base_e)
        if imp < T:
            continue

        accepted += 1
        scenarios.append({
            "map_name": jp.stem, "label": label,
            "start": list(start), "goal": list(goal),
            "teacher_path": np.asarray(teacher_path, dtype=float),
            "wind_map": wind_3d, "obstacle_map": obs_3d,
            "energy_teacher": float(teacher_e),
            "energy_baseline": float(base_e),
            "improvement": float(imp),
            "is_val": is_val,
        })
        csv_rows.append({
            "map": jp.stem, "label": label,
            "start": str(start), "goal": str(goal),
            "teacher_energy": f"{teacher_e:.1f}",
            "baseline_energy": f"{base_e:.1f}",
            "improvement": f"{imp:.3f}",
            "train_val": "val" if is_val else "train",
        })

    print(f"  [{jp.stem}] accepted={accepted}/{goal_n}")
    return scenarios, csv_rows


# ── 主流程 ─────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="3D dataset generation v2")
    p.add_argument("--geometry", type=str, default="3D/fluent_batch/geometry")
    p.add_argument("--wind", type=str, default="3D/fluent_batch/wind_fields")
    p.add_argument("-n", "--num-maps", type=int, default=50)
    # 将 --output 的默认值改为 None，由程序自动生成
    p.add_argument("--output", type=str, default=None,
                   help="输出目录（若不指定，自动生成带阈值和种子的名称）")
    p.add_argument("--accepted-per-map", type=int, default=12)
    p.add_argument("--cost-threshold", type=float, default=0.10)
    p.add_argument("--refine", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tries-per-map", type=int, default=300)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()

    # 自动生成输出目录（若未指定）
    if args.output is None:
        out_dir = Path(
            f"datasets/scenarios_3d_thr{args.cost_threshold:.2f}_seed{args.seed}"
        )
    else:
        out_dir = Path(args.output)

    scenario_dir = out_dir / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenario_dir.mkdir(exist_ok=True)

    # 更新 config.json 内容
    config = {
        "stage": "scenario_generation",                     # 标明当前阶段
        "dataset": "scenarios_3d",                          # 更贴切
        "grid_bounds": GRID_BOUNDS,
        "grid_shape": (100, 100, 100),
        "cost_threshold": args.cost_threshold,
        "seed": args.seed,                                 # 新增
        "refine": args.refine,                             # 新增（记录是否使用后处理）
        "n_directions": len(DIR_CFG),
        "n_heights": len(HEIGHTS),
        "patch_size": 9,
        "n_channels": 8,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with (out_dir / "config.json").open("w") as f:
        json.dump(config, f, indent=2)

    pairs = [(Path(args.geometry) / f"building_{i:04d}.json",
              Path(args.wind) / f"building_{i:04d}.npy")
             for i in range(args.num_maps)
             if (Path(args.geometry) / f"building_{i:04d}.json").exists()
             and (Path(args.wind) / f"building_{i:04d}.npy").exists()]
    pairs = pairs[:args.num_maps]

    print(f"\nFound {len(pairs)} pairs")
    print(f"Output: {out_dir}")
    print(f"Scenarios: {scenario_dir}")

    val_i: set[int] = set()
    if len(pairs) >= 5:
        val_i = set(range(len(pairs) - max(1, len(pairs) // 5), len(pairs)))

    cfg = {"cost_threshold": args.cost_threshold, "refine": args.refine,
           "accepted_per_map": args.accepted_per_map,
           "max_tries": args.max_tries_per_map, "seed": args.seed}

    t0 = time.time()
    all_csv = []
    scenario_files = []

    if args.workers <= 1:
        for idx, (jf, wf) in enumerate(pairs):
            print(f"\n[{idx + 1}/{len(pairs)}] {jf.stem}")
            sc, csv_r = _process_one_map(str(jf), str(wf), cfg, idx in val_i)
            all_csv.extend(csv_r)
            if sc:
                sf = scenario_dir / f"{jf.stem}.npz"
                np.savez_compressed(sf, scenarios=sc)
                scenario_files.append(sf)
                print(f"  Saved {sf.name} ({len(sc)} scenarios)")
    else:
        tasks = [(str(jf), str(wf), cfg, idx in val_i) for idx, (jf, wf) in enumerate(pairs)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            fut_map = {ex.submit(_process_one_map, *t): t for t in tasks}
            for fut in as_completed(fut_map):
                jpath, _, _, _ = fut_map[fut]
                try:
                    sc, csv_r = fut.result()
                except Exception as e:
                    print(f"  [{Path(jpath).stem}] FAIL: {e}")
                    continue
                all_csv.extend(csv_r)
                if sc:
                    sf = scenario_dir / f"{Path(jpath).stem}.npz"
                    np.savez_compressed(sf, scenarios=sc)
                    scenario_files.append(sf)
                    print(f"  [{Path(jpath).stem}] Saved {len(sc)} scenarios")

    # CSV summary
    if all_csv:
        with (out_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_csv[0].keys()))
            w.writeheader()
            w.writerows(all_csv)

    elapsed = time.time() - t0
    n_sc = sum(len(np.load(f, allow_pickle=True)["scenarios"]) for f in scenario_files) if scenario_files else 0
    print(f"\n{'=' * 60}")
    print(f"Done! {elapsed:.0f}s  Maps: {len(pairs)}  Scenarios: {n_sc}")
    print(f"Next: python 3D/extract_shards.py -i {scenario_dir} -o {out_dir}")
    print(f"       (重新提取 shard 无需重跑 A*)")


if __name__ == "__main__":
    main()



"""
CNN 引导采样 vs 其他采样策略 对比实验

对比四种配置（全部关闭后处理）：
  1. 原版 RRT*（欧几里得距离）
  2. 趋顺风 + 梯度引导（教师规划器）
  3. CNN 引导采样
  4. CNN + 趋顺风 + 梯度引导（全混合）

地图：map2D-2, map2D-3, map2D-4，LBM 左→右风场，每组 20 次
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.corridor_wind import generate_lbm_wind_for_map
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D


# ── 能耗计算 ────────────────────────────────────────────

DRAG_FACTOR = 0.5 * 1.225 * 0.3 * 0.04 / 0.6
CRUISE_SPEED = 7.0
MIN_GROUND_SPEED = 1.8


def compute_energy(path, map_):
    if len(path) < 2:
        return 0.0
    total = 0.0
    for i in range(len(path) - 1):
        p0 = np.asarray(path[i][:2], dtype=float)
        p1 = np.asarray(path[i + 1][:2], dtype=float)
        d = p1 - p0
        length = float(np.linalg.norm(d))
        if length < 1e-9:
            continue
        unit = d / length
        mid = tuple(((p0 + p1) / 2.0).tolist())
        w = np.asarray(map_.wind_at_point(mid)[:2], dtype=float)
        along = float(np.dot(w, unit))
        headwind = max(0.0, -along)
        tailwind = max(0.0, along)
        crosswind = float(np.linalg.norm(w - along * unit))
        gs = max(MIN_GROUND_SPEED, CRUISE_SPEED - 0.75 * headwind + 0.45 * tailwind)
        t = length / gs
        airspeed = math.sqrt(gs**2 + crosswind**2)
        total += DRAG_FACTOR * airspeed**3 * t
    return total


# ── 地图准备 ────────────────────────────────────────────

def prepare_map(map_name):
    import importlib.util
    fname = map_name.replace("D", "D-")
    path = PROJECT_ROOT / "maps" / "2D" / f"{fname}.py"
    spec = importlib.util.spec_from_file_location(map_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    map_ = mod.build_map()

    W, H = int(map_.shape[0]), int(map_.shape[1])
    for x in range(W):
        for y in range(H):
            if x == 0 or x == W - 1 or y == 0 or y == H - 1:
                if not map_.is_expandable((x, y)):
                    map_.type_map[x, y] = TYPES.FREE
    for x in range(W):
        map_.type_map[x, 0] = TYPES.OBSTACLE
        map_.type_map[x, H - 1] = TYPES.OBSTACLE

    generate_lbm_wind_for_map(map_, wind_speed=5.0, direction="right",
                              n_steps=15000, verbose=False)
    return map_


# ── 实验配置 ────────────────────────────────────────────

EXPERIMENTS = [
    {
        "name": "RRT*",
        "builder": lambda: dict(
            use_wind_aware_sample=False,
            use_wind_gradient_sample=False,
            use_nn_patch_sample=False,
            post_optimize=False,
        ),
    },
    {
        "name": "趋顺风+梯度",
        "builder": lambda: dict(
            use_wind_aware_sample=True,
            wind_aware_sample_rate=0.30,
            use_wind_gradient_sample=True,
            wind_gradient_sample_rate=0.30,
            wind_gradient_stride=8,
            use_nn_patch_sample=False,
            post_optimize=False,
        ),
    },
    {
        "name": "CNN引导",
        "builder": lambda: dict(
            use_wind_aware_sample=False,
            use_wind_gradient_sample=False,
            use_nn_patch_sample=True,
            nn_patch_sample_rate=0.60,
            nn_patch_model_path=str(PROJECT_ROOT / "models" / "patch_cnn_v8.pt"),
            nn_patch_num_candidates=20,
            nn_patch_use_wind_gradient=True,
            post_optimize=False,
        ),
    },
    {
        "name": "CNN+趋顺风+梯度",
        "builder": lambda: dict(
            use_wind_aware_sample=True,
            wind_aware_sample_rate=0.20,
            use_wind_gradient_sample=True,
            wind_gradient_sample_rate=0.20,
            wind_gradient_stride=8,
            use_nn_patch_sample=True,
            nn_patch_sample_rate=0.25,
            nn_patch_model_path=str(PROJECT_ROOT / "models" / "patch_cnn_v8.pt"),
            nn_patch_num_candidates=20,
            nn_patch_use_wind_gradient=True,
            post_optimize=False,
        ),
    },
]

N_RUNS = 5
START = (5, 5)
GOAL = (95, 95)
MAX_STEP = 3000
MAPS = ["map2D2"]


# ── 主流程 ──────────────────────────────────────────────

def run_once(map_, exp_params, max_step):
    planner = WindAwareRRTStar2D(
        map_=map_, start=START, goal=GOAL,
        max_sample_step=max_step, **exp_params,
    )
    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0
    info = dict(info)
    if not info.get("success", False) or len(path) < 2:
        return None
    energy = compute_energy(path, map_)
    return {
        "energy": energy,
        "length": info.get("length", 0.0),
        "headwind": info.get("headwind_cost", 0.0),
        "tailwind": info.get("tailwind_credit", 0.0),
        "nodes": len(info.get("expand", {})) if info.get("expand") else 0,
        "time": elapsed,
        "points": len(path),
    }


def run_rrt_star(map_, max_step):
    planner = RRTStar(map_=map_, start=START, goal=GOAL, max_sample_step=max_step)
    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0
    info = dict(info)
    if not info.get("success", False) or len(path) < 2:
        return None
    energy = compute_energy(path, map_)
    return {
        "energy": energy,
        "length": info.get("length", 0.0),
        "headwind": 0, "tailwind": 0,
        "nodes": len(info.get("expand", {})) if info.get("expand") else 0,
        "time": elapsed,
        "points": len(path),
    }


def main():
    print(f"实验: 四种采样策略对比 (关闭后处理)")
    print(f"地图: {MAPS}  每组: {N_RUNS}次  起点: {START}  终点: {GOAL}")
    print(f"CNN模型: models/patch_cnn_v8.pt (7通道, AUC=0.878)")
    print()

    for map_name in MAPS:
        map_ = prepare_map(map_name)
        print(f"{'='*95}")
        print(f"地图: {map_name}")
        print(f"{'='*95}")

        all_results = {}

        # RRT* 基线
        rrt_results = []
        for _ in range(N_RUNS):
            r = run_rrt_star(map_, MAX_STEP)
            if r:
                rrt_results.append(r)
        all_results["RRT*"] = rrt_results

        # 三种 WindAware 配置
        for exp in EXPERIMENTS[1:]:
            results = []
            for _ in range(N_RUNS):
                r = run_once(map_, exp["builder"](), MAX_STEP)
                if r:
                    results.append(r)
            all_results[exp["name"]] = results

        # 汇总
        header = f"{'策略':<16s} {'成功率':>6s} {'能耗':>14s} {'路径长':>14s} {'逆风':>10s} {'顺风':>10s} {'节点数':>8s} {'时间(s)':>8s}"
        print(header)
        print("-" * 95)

        for name, results in all_results.items():
            n = len(results)
            sr = f"{100*n/N_RUNS:.0f}%"
            if n == 0:
                print(f"{name:<16s} {sr:>6s}  (all failed)")
                continue
            e = [r["energy"] for r in results]
            l = [r["length"] for r in results]
            h = [r["headwind"] for r in results]
            t = [r["tailwind"] for r in results]
            nd = [r["nodes"] for r in results]
            tm = [r["time"] for r in results]
            print(f"{name:<16s} {sr:>6s} "
                  f"{np.mean(e):7.1f}±{np.std(e):5.1f} "
                  f"{np.mean(l):7.1f}±{np.std(l):5.1f} "
                  f"{np.mean(h):5.1f}±{np.std(h):4.1f} "
                  f"{np.mean(t):5.1f}±{np.std(t):4.1f} "
                  f"{np.mean(nd):5.0f}±{np.std(nd):4.0f} "
                  f"{np.mean(tm):5.2f}±{np.std(tm):4.2f}")

        # 与 RRT* 的对比
        rrt_e = np.mean([r["energy"] for r in all_results["RRT*"]])
        print()
        for name in ["趋顺风+梯度", "CNN引导", "CNN+趋顺风+梯度"]:
            r = all_results.get(name, [])
            if r:
                e = np.mean([x["energy"] for x in r])
                diff = (rrt_e - e) / rrt_e * 100
                print(f"  {name} vs RRT*: 能耗 {'降低' if diff > 0 else '增加'} {abs(diff):.1f}%")
        print()


if __name__ == "__main__":
    main()

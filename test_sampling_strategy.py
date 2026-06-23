"""
风场梯度引导采样 vs 趋顺风采样 有效性对比实验

对比三种采样策略在同一地图+风场下的路径规划表现：
  1. 仅趋顺风采样 (favorability only)
  2. 仅梯度引导采样 (gradient only)
  3. 两者混合 (favorability + gradient)

每组跑 20 次，报告均值±标准差。
"""

import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.corridor_wind import generate_lbm_wind_for_map
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D


# ── 地图与风场 ──────────────────────────────────────────

def prepare_map(map_name: str, wind_speed: float = 5.0):
    """加载地图，清除边界+水平墙，生成 LBM 风场。"""
    import importlib.util
    path = PROJECT_ROOT / "maps" / "2D" / f"{map_name.replace('D', 'D-')}.py"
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

    generate_lbm_wind_for_map(map_, wind_speed=wind_speed, direction="right",
                              n_steps=15000, verbose=False)
    return map_


# ── 单次实验 ────────────────────────────────────────────

def run_once(map_, start, goal, max_sample_step, **kwargs):
    """运行一次规划，返回结果 dict。"""
    planner = WindAwareRRTStar2D(
        map_=map_, start=start, goal=goal,
        max_sample_step=max_sample_step,
        post_optimize=False,       # 关闭后处理，只看采样策略效果
        **kwargs,
    )
    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0
    info = dict(info)
    return {
        "success": info.get("success", False),
        "time": elapsed,
        "path_length": info.get("length", 0.0),
        "headwind": info.get("headwind_cost", 0.0),
        "crosswind": info.get("crosswind_cost", 0.0),
        "tailwind": info.get("tailwind_credit", 0.0),
        "turn_cost": info.get("turn_cost", 0.0),
        "total_cost": info.get("energy_like_cost", 0.0),
        "nodes": len(info.get("expand", {})) if info.get("expand") else 0,
        "path_points": len(path),
    }


# ── 实验配置 ────────────────────────────────────────────

EXPERIMENTS = [
    {
        "name": "仅趋顺风采样",
        "params": {
            "use_wind_aware_sample": True,
            "wind_aware_sample_rate": 0.35,
            "use_wind_gradient_sample": False,
            "use_nn_patch_sample": False,
        },
    },
    {
        "name": "仅梯度引导采样",
        "params": {
            "use_wind_aware_sample": False,
            "use_wind_gradient_sample": True,
            "wind_gradient_sample_rate": 0.35,
            "wind_gradient_stride": 8,
            "use_nn_patch_sample": False,
        },
    },
    {
        "name": "两者混合",
        "params": {
            "use_wind_aware_sample": True,
            "wind_aware_sample_rate": 0.20,
            "use_wind_gradient_sample": True,
            "wind_gradient_sample_rate": 0.20,
            "wind_gradient_stride": 8,
            "use_nn_patch_sample": False,
        },
    },
]

N_RUNS = 20
START = (5, 5)
GOAL = (95, 95)
MAX_STEP = 3000


# ── 主流程 ──────────────────────────────────────────────

def main():
    map_ = prepare_map("map2D2", wind_speed=5.0)
    print(f"地图: map2D2  起点: {START}  终点: {GOAL}  迭代上限: {MAX_STEP}")
    print(f"每组实验: {N_RUNS} 次  后处理: 关闭")
    print()

    all_results = {}

    for exp in EXPERIMENTS:
        name = exp["name"]
        params = exp["params"]
        results = []
        for i in range(N_RUNS):
            r = run_once(map_, START, GOAL, MAX_STEP, **params)
            results.append(r)
            status = "OK" if r["success"] else "FAIL"
            print(f"  [{name}] run {i+1:2d}/{N_RUNS}: {status}  "
                  f"cost={r['total_cost']:7.1f}  time={r['time']:.2f}s")
        all_results[name] = results
        print()

    # ── 汇总表 ──
    print("=" * 90)
    print(f"{'策略':<16s} {'成功率':>6s} {'总代价':>12s} {'逆风':>10s} {'顺风':>10s} "
          f"{'路径长':>10s} {'节点数':>8s} {'时间(s)':>8s}")
    print("-" * 90)

    for name, results in all_results.items():
        ok = [r for r in results if r["success"]]
        n = len(ok)
        if n == 0:
            print(f"{name:<16s} {'0%':>6s}")
            continue
        metrics = ["total_cost", "headwind", "tailwind", "path_length", "nodes", "time"]
        vals = {m: [r[m] for r in ok] for m in metrics}
        succ_rate = f"{100*n/N_RUNS:.0f}%"
        print(f"{name:<16s} {succ_rate:>6s} "
              f"{np.mean(vals['total_cost']):7.1f}±{np.std(vals['total_cost']):5.1f} "
              f"{np.mean(vals['headwind']):6.1f}±{np.std(vals['headwind']):4.1f} "
              f"{np.mean(vals['tailwind']):6.1f}±{np.std(vals['tailwind']):4.1f} "
              f"{np.mean(vals['path_length']):6.1f}±{np.std(vals['path_length']):5.1f} "
              f"{np.mean(vals['nodes']):5.0f}±{np.std(vals['nodes']):4.0f} "
              f"{np.mean(vals['time']):5.2f}±{np.std(vals['time']):4.2f}")
    print("=" * 90)


if __name__ == "__main__":
    main()

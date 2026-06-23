"""
趋顺风混合采样 vs 原版RRT* 综合代价对比实验

对比：原版RRT*(欧几里得距离) vs 风场感知混合采样(趋顺风+梯度引导, 关闭后处理)
地图：map2D-2, map2D-3, map2D-4
目标：验证风场感知路径"虽非最短，但综合代价更低"
"""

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


def prepare_map(map_name: str, wind_speed: float = 5.0):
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

    generate_lbm_wind_for_map(map_, wind_speed=wind_speed, direction="right",
                              n_steps=15000, verbose=False)
    return map_


def run_rrt_star(map_, start, goal, max_step):
    """原版 RRT*，欧几里得距离代价。"""
    planner = RRTStar(
        map_=map_, start=start, goal=goal,
        max_sample_step=max_step,
    )
    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0
    info = dict(info)
    return {
        "success": info.get("success", False),
        "time": elapsed,
        "path_length": info.get("length", 0.0),
        "path_points": len(path),
    }


def run_wind_aware(map_, start, goal, max_step):
    """风场感知 RRT*（混合采样，关闭后处理），计算风场代价。"""
    planner = WindAwareRRTStar2D(
        map_=map_, start=start, goal=goal,
        max_sample_step=max_step,
        post_optimize=False,
        use_nn_patch_sample=False,
        use_wind_aware_sample=True,
        wind_aware_sample_rate=0.20,
        use_wind_gradient_sample=True,
        wind_gradient_sample_rate=0.20,
        wind_gradient_stride=8,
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
        "path_points": len(path),
    }


def compute_wind_cost_for_path(path, map_):
    """为原版 RRT* 的路径计算风场代价。"""
    if len(path) < 2:
        return {"headwind": 0, "tailwind": 0, "crosswind": 0, "total": 0}

    cruise_speed = 7.0
    headwind_pen = 1.35
    tailwind_cred = 0.30
    crosswind_w = 0.85

    total_head = 0.0; total_tail = 0.0; total_cross = 0.0
    for i in range(len(path) - 1):
        p0 = np.asarray(path[i][:2], dtype=float)
        p1 = np.asarray(path[i + 1][:2], dtype=float)
        delta = p1 - p0
        length = float(np.linalg.norm(delta))
        if length < 1e-9:
            continue
        unit = delta / length
        mid = tuple(((p0 + p1) / 2.0).tolist())
        w = map_.wind_at_point(mid)
        w = np.asarray(w[:2], dtype=float)
        along = float(np.dot(w, unit))
        head = max(0.0, -along)
        tail = max(0.0, along)
        cross = float(np.linalg.norm(w - along * unit))
        v_ground = max(1.8, cruise_speed - 0.75 * head + 0.45 * tail)
        t = length / v_ground
        total_head += headwind_pen * head * t
        total_tail += tailwind_cred * tail * t
        total_cross += crosswind_w * cross * t

    return {
        "headwind": total_head,
        "tailwind": total_tail,
        "crosswind": total_cross,
        "total": total_head + total_cross - total_tail,
    }


N_RUNS = 20
START = (5, 5)
GOAL = (95, 95)
MAX_STEP = 3000
MAPS = ["map2D2", "map2D3", "map2D4"]


def main():
    print(f"实验: 原版RRT* vs 风场感知混合采样(关闭后处理)")
    print(f"地图: {MAPS}  每组: {N_RUNS}次  起点: {START}  终点: {GOAL}")
    print()

    for map_name in MAPS:
        map_ = prepare_map(map_name, wind_speed=5.0)
        print(f"{'='*80}")
        print(f"地图: {map_name}")
        print(f"{'='*80}")

        # ── 原版 RRT* ──
        rrt_results = []
        for i in range(N_RUNS):
            r = run_rrt_star(map_, START, GOAL, MAX_STEP)
            if r["success"]:
                wc = compute_wind_cost_for_path(
                    [(START[0], START[1])] + [START] + [GOAL],  # placeholder
                    map_
                )
                # Actually need the real path - let's get it from the planner
                pass
            rrt_results.append(r)

        # Re-run to capture actual paths for wind cost calculation
        rrt_results = []
        for i in range(N_RUNS):
            planner = RRTStar(map_=map_, start=START, goal=GOAL, max_sample_step=MAX_STEP)
            t0 = time.perf_counter()
            path, info = planner.plan()
            elapsed = time.perf_counter() - t0
            info = dict(info)
            if info.get("success", False) and len(path) > 1:
                wc = compute_wind_cost_for_path(path, map_)
                rrt_results.append({
                    "success": True, "time": elapsed,
                    "path_length": info.get("length", 0.0),
                    "path_points": len(path),
                    "headwind": wc["headwind"],
                    "tailwind": wc["tailwind"],
                    "wind_cost": wc["total"],
                    "total_cost": info.get("length", 0.0) + wc["total"],
                })
            else:
                rrt_results.append({"success": False, "time": elapsed,
                                    "path_length": 0, "path_points": 0,
                                    "headwind": 0, "tailwind": 0,
                                    "wind_cost": 0, "total_cost": 0})

        # ── 风场感知 RRT* ──
        wa_results = []
        for i in range(N_RUNS):
            r = run_wind_aware(map_, START, GOAL, MAX_STEP)
            if r["success"]:
                r["wind_cost"] = r["headwind"] + r["crosswind"] - r["tailwind"]
                r["total_cost"] = r["path_length"] + r["wind_cost"]
            else:
                r["wind_cost"] = 0
                r["total_cost"] = 0
            wa_results.append(r)

        # ── 汇总 ──
        print(f"\n{'策略':<20s} {'成功率':>6s} {'路径长度':>14s} {'逆风代价':>12s} "
              f"{'顺风收益':>12s} {'风场代价':>12s} {'综合代价':>14s}")
        print("-" * 95)

        for name, results in [("原版RRT*", rrt_results), ("风场感知混合采样", wa_results)]:
            ok = [r for r in results if r["success"]]
            n = len(ok)
            if n == 0:
                print(f"{name:<20s}  0%")
                continue
            sr = f"{100*n/N_RUNS:.0f}%"
            pl = [r["path_length"] for r in ok]
            hw = [r["headwind"] for r in ok]
            tw = [r["tailwind"] for r in ok]
            wc = [r["wind_cost"] for r in ok]
            tc = [r["total_cost"] for r in ok]
            print(f"{name:<20s} {sr:>6s} "
                  f"{np.mean(pl):7.1f}±{np.std(pl):5.1f} "
                  f"{np.mean(hw):6.2f}±{np.std(hw):4.2f} "
                  f"{np.mean(tw):6.2f}±{np.std(tw):4.2f} "
                  f"{np.mean(wc):6.1f}±{np.std(wc):5.1f} "
                  f"{np.mean(tc):7.1f}±{np.std(tc):5.1f}")

        # 差异分析
        rrt_ok = [r for r in rrt_results if r["success"]]
        wa_ok = [r for r in wa_results if r["success"]]
        if rrt_ok and wa_ok:
            rrt_tc = np.mean([r["total_cost"] for r in rrt_ok])
            wa_tc = np.mean([r["total_cost"] for r in wa_ok])
            rrt_pl = np.mean([r["path_length"] for r in rrt_ok])
            wa_pl = np.mean([r["path_length"] for r in wa_ok])
            print(f"\n  综合代价: 风场感知 {'更低' if wa_tc < rrt_tc else '更高'} "
                  f"({abs(rrt_tc - wa_tc):.1f}, {abs(rrt_tc - wa_tc)/rrt_tc*100:.1f}%)")
            print(f"  路径长度: 风场感知 {'更短' if wa_pl < rrt_pl else '更长'} "
                  f"({abs(rrt_pl - wa_pl):.1f}, {abs(rrt_pl - wa_pl)/rrt_pl*100:.1f}%)")
        print()


if __name__ == "__main__":
    main()

"""
@file: demo-2D-wind-teacher-compare.py
@brief: Compare teacher algorithm variants for WindAwareRRTStar2D.

Three configurations side-by-side:
  1. Baseline   — global start→goal direction favorability (original)
  2. +Local Dir — Navigation Function + ESDF gradient blended direction
  3. +Local+Adaptive — local direction + tree-topology adaptive sampling

Usage:
  python demo-2D-wind-teacher-compare.py
  python demo-2D-wind-teacher-compare.py --seeds 20 --no-show
  python demo-2D-wind-teacher-compare.py --map map2D4 --max-step 5000
"""

import argparse
import importlib.util
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D

Point2D = Tuple[int, int]

MAP_FILES = {
    "map2D2": PROJECT_ROOT / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "map2D-5.py",
}

# Wind field presets: "mild" = mostly tailwind, "headwind" = strong headwind zone
WIND_PRESETS = ["mild", "headwind"]


# ---------------------------------------------------------------------------
# Wind field (dense 2D arrays — same model as demo-2D-wind-nn-compare.py)
# ---------------------------------------------------------------------------

def configure_wind_field(map_: Grid, preset: str = "mild") -> None:
    bounds = map_.bounds
    x0, x1 = float(bounds[0, 0]), float(bounds[0, 1])
    y0, y1 = float(bounds[1, 0]), float(bounds[1, 1])
    cx, cy = x0 + 0.52 * (x1 - x0), y0 + 0.48 * (y1 - y0)
    w, h = x1 - x0, y1 - y0

    W, H = int(map_.shape[0]), int(map_.shape[1])
    base_wx, base_wy = 1.2, 0.25
    wx = np.full((W, H), base_wx, dtype=np.float32)
    wy = np.full((W, H), base_wy, dtype=np.float32)

    if preset == "mild":
        # Original model: base + prevailing flow + corridor assist
        layers = [
            {"bounds": ((x0 + 0.20 * w, x0 + 0.82 * w), (y0 + 0.18 * h, y0 + 0.82 * h)),
             "vector": (0.55, 0.15)},
            {"bounds": ((cx - 0.16 * w, cx + 0.16 * w), (cy - 0.15 * h, cy + 0.15 * h)),
             "vector": (-1.85, 0.70)},
            {"bounds": ((x0 + 0.10 * w, x0 + 0.92 * w), (cy - 0.08 * h, cy + 0.08 * h)),
             "vector": (0.85, 0.0)},
        ]
    else:
        # Headwind: strong headwind band across the center, forcing detour
        # Base wind opposes start→goal direction (goal is at +x,+y, wind is -x)
        base_wx, base_wy = -0.8, 0.1
        wx = np.full((W, H), base_wx, dtype=np.float32)
        wy = np.full((W, H), base_wy, dtype=np.float32)
        layers = [
            # Strong headwind band across the middle (blocks direct path)
            {"bounds": ((x0 + 0.25 * w, x0 + 0.75 * w), (y0 + 0.30 * h, y0 + 0.70 * h)),
             "vector": (-3.5, 0.5)},
            # Secondary headwind zone at the diagonal
            {"bounds": ((x0 + 0.15 * w, x0 + 0.55 * w), (y0 + 0.55 * h, y0 + 0.85 * h)),
             "vector": (-2.0, -1.5)},
            # Tailwind corridor along the bottom edge (alternative route)
            {"bounds": ((x0 + 0.05 * w, x0 + 0.95 * w), (y0 + 0.02 * h, y0 + 0.22 * h)),
             "vector": (2.5, 0.3)},
        ]

    for ix in range(W):
        for iy in range(H):
            for layer in layers:
                bx, by = layer["bounds"]
                if bx[0] <= ix <= bx[1] and by[0] <= iy <= by[1]:
                    vx, vy = layer["vector"]
                    wx[ix, iy] += vx
                    wy[ix, iy] += vy

    map_.set_dense_wind_2d(wx, wy)
    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray((base_wx, base_wy), dtype=float)
    map_.wind2d_layers = [
        {"bounds": l["bounds"], "vector": l["vector"], "label": ""}
        for l in layers
    ]
    map_.wind2d_metadata = {"default_stride": 10, "speed_unit": "m/s"}


# ---------------------------------------------------------------------------
# Map preparation
# ---------------------------------------------------------------------------

def prepare_map(map_name: str, start: Point2D, goal: Point2D, wind_preset: str = "mild") -> Grid:
    map_file = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location("map_module", str(map_file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    map_ = mod.build_map()
    map_.type_map[start] = TYPES.START
    map_.type_map[goal] = TYPES.GOAL
    configure_wind_field(map_, preset=wind_preset)
    return map_


# ---------------------------------------------------------------------------
# Planner configurations
# ---------------------------------------------------------------------------

SCHEMES = {
    "Baseline": {
        "use_wind_aware_sample": True,
        "use_local_favorability": False,
        "use_tree_adaptive_sample": False,
        "use_adaptive_wind_sampling": True,
        "use_informed_sampling": False,
        "use_adaptive_steer": False,
    },
    "+Local Dir": {
        "use_wind_aware_sample": True,
        "use_local_favorability": True,
        "use_tree_adaptive_sample": False,
        "use_adaptive_wind_sampling": True,
        "use_informed_sampling": False,
        "use_adaptive_steer": False,
    },
    "+Adapt Steer": {
        "use_wind_aware_sample": True,
        "use_local_favorability": False,
        "use_tree_adaptive_sample": False,
        "use_adaptive_wind_sampling": True,
        "use_informed_sampling": False,
        "use_adaptive_steer": True,
        "adaptive_min_step": 1.5,
    },
    "+All Combined": {
        "use_wind_aware_sample": True,
        "use_local_favorability": True,
        "use_tree_adaptive_sample": True,
        "use_adaptive_wind_sampling": True,
        "tree_adaptive_interval": 200,
        "use_informed_sampling": False,
        "use_adaptive_steer": True,
        "adaptive_min_step": 1.5,
    },
}


def make_planner(
    scheme_name: str,
    map_: Grid,
    start: Point2D,
    goal: Point2D,
    max_step: int,
) -> WindAwareRRTStar2D:
    cfg = SCHEMES[scheme_name]
    return WindAwareRRTStar2D(
        map_=map_,
        start=start,
        goal=goal,
        max_sample_step=max_step,
        max_dist=5.0,
        goal_sample_rate=0.05,
        rewire_radius=10.0,
        post_optimize=False,  # isolate raw planner performance
        **cfg,
    )


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------

def run_single(
    scheme_name: str,
    map_name: str,
    start: Point2D,
    goal: Point2D,
    seed: int,
    max_step: int,
    wind_preset: str = "mild",
) -> Dict[str, float]:
    seed_everything(seed)
    map_ = prepare_map(map_name, start, goal, wind_preset)
    planner = make_planner(scheme_name, map_, start, goal, max_step)

    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0

    return {
        "success": float(bool(info.get("success", bool(path)))),
        "cost": float(info.get("cost", 0.0)),
        "length": float(info.get("length", 0.0)),
        "headwind_cost": float(info.get("headwind_cost", 0.0)),
        "crosswind_cost": float(info.get("crosswind_cost", 0.0)),
        "turn_cost": float(info.get("turn_cost", 0.0)),
        "flight_time": float(info.get("flight_time", 0.0)),
        "time": elapsed,
        "tree_size": float(len(info.get("expand", {}))),
        "first_success_step": float(info.get("first_success_step", 0)),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Teacher algorithm comparison for WindAwareRRTStar2D.")
    p.add_argument("--map", default="map2D2", choices=sorted(MAP_FILES.keys()))
    p.add_argument("--wind", default="mild", choices=WIND_PRESETS, help="Wind preset: mild or headwind.")
    p.add_argument("--seeds", type=int, default=20, help="Number of random seeds to test.")
    p.add_argument("--start", nargs=2, type=int, default=(5, 5))
    p.add_argument("--goal", nargs=2, type=int, default=(95, 95))
    p.add_argument("--max-step", type=int, default=4000)
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_stats(results: List[Dict[str, float]]) -> Dict[str, Tuple[float, float]]:
    """Return {metric: (mean, std)} over successful runs."""
    if not results:
        return {}
    successful = [r for r in results if r["success"] > 0.5]
    keys = ["cost", "length", "headwind_cost", "crosswind_cost", "turn_cost",
            "flight_time", "time", "tree_size", "first_success_step"]
    stats = {}
    for k in keys:
        vals = [r[k] for r in successful] if successful else [0.0]
        stats[k] = (float(np.mean(vals)), float(np.std(vals)))
    stats["success_rate"] = (len(successful) / len(results), 0.0)
    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    start = tuple(args.start)
    goal = tuple(args.goal)
    schemes = list(SCHEMES.keys())

    # Generate seed list
    base_seeds = [42, 0, 1, 7, 13, 23, 37, 47, 61, 73, 89, 97, 101, 113, 127, 137, 149, 163, 179, 191]
    seeds = base_seeds[: args.seeds]

    print(f"Teacher Algorithm Comparison")
    print(f"Map: {args.map}  |  Wind: {args.wind}  |  Start: {start}  |  Goal: {goal}  |  Max step: {args.max_step}")
    print(f"Seeds: {len(seeds)}  |  Schemes: {schemes}")
    print("=" * 90)

    # Collect results
    all_results: Dict[str, List[Dict[str, float]]] = {s: [] for s in schemes}

    for seed_idx, seed in enumerate(seeds):
        print(f"\nSeed {seed_idx + 1}/{len(seeds)} (seed={seed})")
        for scheme in schemes:
            res = run_single(scheme, args.map, start, goal, seed, args.max_step, args.wind)
            all_results[scheme].append(res)
            status = "OK" if res["success"] > 0.5 else "FAIL"
            print(f"  {scheme:<16s}  {status}  cost={res['cost']:.1f}  "
                  f"len={res['length']:.1f}  hw={res['headwind_cost']:.1f}  "
                  f"time={res['time']:.2f}s  tree={int(res['tree_size'])}")

    # Summary
    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)

    header = f"{'Scheme':<16s} {'Success%':>9s} {'Cost':>12s} {'Length':>12s} {'Headwind':>12s} {'Time(s)':>12s} {'TreeSize':>12s}"
    print(header)
    print("-" * 90)

    all_stats = {}
    for scheme in schemes:
        stats = compute_stats(all_results[scheme])
        all_stats[scheme] = stats
        sr = stats["success_rate"][0] * 100
        c = stats["cost"]
        l = stats["length"]
        hw = stats["headwind_cost"]
        t = stats["time"]
        ts = stats["tree_size"]
        print(f"{scheme:<16s} {sr:>8.1f}% {c[0]:>7.1f}±{c[1]:<4.1f} "
              f"{l[0]:>7.1f}±{l[1]:<4.1f} {hw[0]:>7.1f}±{hw[1]:<4.1f} "
              f"{t[0]:>7.2f}±{t[1]:<4.2f} {ts[0]:>7.0f}±{ts[1]:<4.0f}")

    # Improvement analysis
    if "Baseline" in all_stats and len(all_stats) > 1:
        base = all_stats["Baseline"]
        print("\n--- Improvement vs Baseline ---")
        for scheme in schemes[1:]:
            s = all_stats[scheme]
            cost_delta = (base["cost"][0] - s["cost"][0]) / max(base["cost"][0], 1e-9) * 100
            time_delta = (base["time"][0] - s["time"][0]) / max(base["time"][0], 1e-9) * 100
            sr_delta = (s["success_rate"][0] - base["success_rate"][0]) * 100
            print(f"  {scheme:<16s}  cost: {cost_delta:+.1f}%  time: {time_delta:+.1f}%  "
                  f"success: {sr_delta:+.1f}pp")

    # Plot
    if not args.no_show:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
        metrics = [("cost", "Path Cost"), ("time", "Planning Time (s)"), ("success_rate", "Success Rate")]
        colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b2"]

        for ax, (metric_key, title) in zip(axes, metrics):
            vals = []
            errs = []
            for scheme in schemes:
                s = all_stats[scheme]
                if metric_key == "success_rate":
                    vals.append(s[metric_key][0])
                    errs.append(0.0)
                else:
                    vals.append(s[metric_key][0])
                    errs.append(s[metric_key][1])

            bars = ax.bar(range(len(schemes)), vals, yerr=errs,
                          color=colors[: len(schemes)], capsize=4, edgecolor="black", linewidth=0.5)
            ax.set_xticks(range(len(schemes)))
            ax.set_xticklabels(schemes, fontsize=9)
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.grid(axis="y", alpha=0.3)

            # Value labels on bars
            for bar, v in zip(bars, vals):
                label = f"{v:.1f}" if metric_key != "success_rate" else f"{v * 100:.0f}%"
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        label, ha="center", va="bottom", fontsize=9)

        fig.suptitle(f"Teacher Algorithm Comparison — {args.map} ({args.wind} wind)", fontsize=14, fontweight="bold")
        out_path = PROJECT_ROOT / f"teacher_compare_{args.map}_{args.wind}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved to {out_path}")
        plt.show()


if __name__ == "__main__":
    main()

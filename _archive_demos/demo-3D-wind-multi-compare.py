"""
@file: demo-3D-wind-multi-compare.py
@brief: 3D multi-goal wind-aware ordering comparison.

Map: 100x100x60 urban scene with dividing plane at y=50.
  - y > 50: wind -> (+4, 0, +0.5)  rightward + slight updraft
  - y < 50: wind <- (-4, 0, -0.5)  leftward + slight downdraft
  - Obstacle wall on y=50 blocks the direct path from Start to G2.
  - Start on dividing plane (left), G2 on dividing plane (right),
    G3 in the front half.

The geometric TSP and wind-aware TSP should pick different visiting
orders because wind makes some corridors cheap and others expensive.

Usage:
  python demo-3D-wind-multi-compare.py
  python demo-3D-wind-multi-compare.py --seed 42 --max-step 3000
  python demo-3D-wind-multi-compare.py --no-show
"""

import argparse
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer3D
from python_motion_planning.path_planner.sample_search.rrt_star_uav3d_wind_multi import (
    RRTStarUAV3DWindMulti,
)

OBS = TYPES.OBSTACLE

# ---------------------------------------------------------------------------
# Map + Wind
# ---------------------------------------------------------------------------


def build_map() -> Grid:
    """100x100x60 urban scene.

    - Boundary obstacles on all 6 faces.
    - A central wall on the dividing plane (y=48:52) blocking
      direct travel along y=50.
    - A few scattered buildings to create corridor choices.
    """
    map_ = Grid(bounds=[[0, 100], [0, 100], [0, 60]], resolution=1.0)


    # --- dividing-plane wall (blocks direct Start->G2 route) ---
    map_.type_map[44:58, 48:52, 0:25] = OBS

    # --- buildings in the front half (y > 50) ---
    map_.type_map[20:34, 60:74, 0:20] = OBS   # front-left low block
    map_.type_map[66:80, 62:76, 0:28] = OBS   # front-right taller block

    # --- buildings in the back half (y < 50) ---
    map_.type_map[18:32, 26:40, 0:18] = OBS   # back-left low block
    map_.type_map[68:82, 24:38, 0:22] = OBS   # back-right block

    # --- scattered pillars ---
    map_.type_map[48:54, 34:40, 0:35] = OBS
    map_.type_map[48:54, 60:66, 0:30] = OBS

    return map_


def configure_wind(map_: Grid) -> None:
    """Opposing horizontal winds in front vs back halves."""
    map_.set_wind_field(
        wind_base=(0.0, 0.0, 0.0),
        reference_altitude=16.0,
        wind_layers=[
            {
                "bounds": ((0.0, 100.0), (50.0, 100.0), (0.0, 60.0)),
                "vector": (6.0, 0.0, 0.3),
                "label": "Front half — rightward + updraft (6 m/s)",
            },
            {
                "bounds": ((0.0, 100.0), (0.0, 50.0), (0.0, 60.0)),
                "vector": (-6.0, 0.0, -0.3),
                "label": "Back half — leftward + downdraft (6 m/s)",
            },
        ],
        metadata={
            "default_stride": (10, 10, 8),
            "default_z_levels": [12, 24, 36],
            "speed_unit": "m/s",
        },
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="3D multi-goal wind-order comparison.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-step", type=int, default=4000, help="Max RRT* steps per pair")
    p.add_argument("--start", nargs=3, type=int, metavar=("X", "Y", "Z"),
                   default=(25, 50, 15))
    p.add_argument("--goals", nargs="+", type=int,
                   default=(88, 50, 12, 65, 22, 22),
                   help="Goal coords: x1 y1 z1 x2 y2 z2 ...")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--no-tree", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    start = tuple(args.start)
    flat = args.goals
    if len(flat) < 3 or len(flat) % 3 != 0:
        sys.exit("--goals needs triples of x y z coordinates.")
    goals = [(flat[i], flat[i + 1], flat[i + 2]) for i in range(0, len(flat), 3)]

    print(f"Start: {start}")
    for i, g in enumerate(goals):
        d = np.linalg.norm(np.array(g) - np.array(start))
        print(f"  G{i+1} {g}: Euclidean {d:.0f}")
    print()

    # ===== Run #1: Original (geometric — wind OFF) =====================
    map_orig = build_map()
    map_orig.type_map[start] = TYPES.START
    # no wind configured → geometric cost only

    pl_orig = RRTStarUAV3DWindMulti(
        map_=map_orig, start=start, goals=goals,
        max_sample_step=args.max_step, max_dist=5.0,
        post_optimize=True,
        use_wind_aware_sample=False,
        use_adaptive_wind_sampling=False,
        wind_post_optimize=False,
    )
    t0 = time.perf_counter()
    pth_orig, inf_orig = pl_orig.plan()
    t_orig = time.perf_counter() - t0
    inf_orig = dict(inf_orig)

    o_orig = inf_orig.get("tsp_order", [])
    os_orig = " -> ".join(["S"] + [f"G{idx}" for idx in o_orig[1:]]) if len(o_orig) >= 2 else "N/A"

    print(f"[Original RRT*]        {t_orig:.0f}s  order: {os_orig}")
    for si, seg in enumerate(inf_orig.get("segment_infos", [])):
        print(f"  Leg{si+1}: len={seg.get('length',0):.1f}  "
              f"energy={seg.get('energy_like_cost',0):.1f}  wind={seg.get('wind_cost',0):.2f}")
    print(f"  Total: cost={inf_orig.get('tsp_total_cost',0):.1f}  "
          f"len={inf_orig.get('length',0):.1f}")

    # ===== Run #2: Wind-aware (wind ON, no post-process) ===============
    map_wind = build_map()
    map_wind.type_map[start] = TYPES.START
    configure_wind(map_wind)

    pl_wind = RRTStarUAV3DWindMulti(
        map_=map_wind, start=start, goals=goals,
        max_sample_step=args.max_step, max_dist=5.0,
        post_optimize=False,
        use_wind_aware_sample=True,
        use_adaptive_wind_sampling=True,
        wind_post_optimize=False,
    )
    t0 = time.perf_counter()
    pth_wind, inf_wind = pl_wind.plan()
    t_wind = time.perf_counter() - t0
    inf_wind = dict(inf_wind)

    o_wind = inf_wind.get("tsp_order", [])
    os_wind = " -> ".join(["S"] + [f"G{idx}" for idx in o_wind[1:]]) if len(o_wind) >= 2 else "N/A"

    print(f"\n[Wind-Aware RRT*]      {t_wind:.0f}s  order: {os_wind}")
    for si, seg in enumerate(inf_wind.get("segment_infos", [])):
        print(f"  Leg{si+1}: len={seg.get('length',0):.1f}  "
              f"energy={seg.get('energy_like_cost',0):.1f}  "
              f"wind={seg.get('wind_cost',0):.1f}  hw={seg.get('headwind_cost',0):.1f}")
    print(f"  Total: cost={inf_wind.get('tsp_total_cost',0):.1f}  "
          f"len={inf_wind.get('length',0):.1f}  "
          f"wind={inf_wind.get('wind_cost',0):.1f}")

    # debug: all pairwise costs
    n_points = 1 + len(goals)
    names = ["S"] + [f"G{i}" for i in range(1, len(goals) + 1)]
    print(f"\n  [Debug] All pairwise wind-aware costs:")
    for key, (_, info) in sorted(pl_wind._pair_cache.items()):
        fi, ti = key
        print(f"    {names[fi]}->{names[ti]}: energy={info.get('energy_like_cost',0):.1f}  "
              f"len={info.get('length',0):.1f}  wind={info.get('wind_cost',0):.1f}  "
              f"hw={info.get('headwind_cost',0):.1f}")
    # hypothetical order costs
    if len(goals) == 2:
        s_g1 = pl_wind._pair_cache.get((0, 1), (None, {}))[1].get("energy_like_cost", float("inf"))
        s_g2 = pl_wind._pair_cache.get((0, 2), (None, {}))[1].get("energy_like_cost", float("inf"))
        g1_g2 = pl_wind._pair_cache.get((1, 2), (None, {}))[1].get("energy_like_cost", float("inf"))
        g2_g1 = pl_wind._pair_cache.get((2, 1), (None, {}))[1].get("energy_like_cost", float("inf"))
        print(f"\n    S->G1->G2 total = {s_g1:.1f} + {g1_g2:.1f} = {s_g1 + g1_g2:.1f}")
        print(f"    S->G2->G1 total = {s_g2:.1f} + {g2_g1:.1f} = {s_g2 + g2_g1:.1f}")

    # ===== Summary =====================================================
    print(f"\n{'='*65}")
    if o_orig != o_wind:
        print("  >>> Orders DIFFER — wind-aware cost changed the route <<<")
    else:
        print("  Orders SAME")
    print(f"  Original:    {os_orig}   cost={inf_orig.get('tsp_total_cost',0):.1f}")
    print(f"  Wind-aware:  {os_wind}   cost={inf_wind.get('tsp_total_cost',0):.1f}")
    print(f"{'='*65}")

    # ===== Visualize ===================================================
    if args.no_show:
        return

    wind_meta = getattr(map_wind, "wind_metadata", {})
    stride = tuple(wind_meta.get("default_stride", (10, 10, 8)))
    z_levels = wind_meta.get("default_z_levels")

    vis = Visualizer3D(cmap_dict={
        TYPES.FREE: "#ffffff", TYPES.OBSTACLE: "#808080",
        TYPES.START: "#ff0000", TYPES.GOAL: "#1155cc",
        TYPES.INFLATION: "#d9d9d9", TYPES.EXPAND: "#eeeeee",
        TYPES.CUSTOM: "#bbbbbb",
    })
    vis.plot_grid_map(map_wind, alpha_3d={
        TYPES.FREE: 0.0, TYPES.OBSTACLE: 0.85,
        TYPES.START: 0.8, TYPES.GOAL: 0.8,
        TYPES.INFLATION: 0.0, TYPES.EXPAND: 0.01,
        TYPES.CUSTOM: 1.0,
    })

    # wind field
    vis.plot_wind_field(map_wind, stride=stride, z_levels=z_levels,
                        scale=3.5, min_magnitude=0.1, map_frame=False)

    # original path (grey)
    if pth_orig:
        vis.plot_path(pth_orig, color="#aaaaaa", linewidth=4)
    # wind-aware path (green)
    if pth_wind:
        vis.plot_path(pth_wind, color="#13ae00", linewidth=6)

    # waypoints
    vis.plot_points([start], color="#ff0000", point_size=24)
    for g in goals:
        vis.plot_points([g], color="#1155cc", point_size=20)

    vis.set_title(f"3D Multi-Goal: Original (grey) vs Wind-Aware (green)  [{os_wind}]")

    if not args.no_tree and inf_wind.get("segment_infos"):
        for seg in inf_wind["segment_infos"]:
            expand = seg.get("expand", {})
            if expand:
                vis.plot_expand_tree(expand)
                break  # only first segment's tree to avoid clutter

    vis.show()
    vis.close()


if __name__ == "__main__":
    main()

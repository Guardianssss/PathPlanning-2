"""
@file: generate_gnn_dataset.py
@brief: Generate GNN training data from teacher RRT* trees.

Runs WindAwareRRTStar2D as teacher, extracts the full tree topology,
and saves each tree as a graph (node features + edge index + labels)
for training a GAT sampling guide.

Usage:
  python scripts/generate_gnn_dataset.py -n 100 -o datasets/gnn_rrt_v1
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.sample_search.nn_sampling_gnn import (
    build_training_graph,
)
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import (
    WindAwareRRTStar2D,
)
from python_motion_planning.common.wind.corridor_wind import (
    generate_corridor_wind,
    generate_multi_source_wind,
)

TEMPLATE_NAMES = ["map2D-2", "map2D-3", "map2D-4", "map2D-5"]

# ---------------------------------------------------------------------------
# Map / Wind / Start-Goal (same as generate_sampling_patch_dataset.py)
# ---------------------------------------------------------------------------


def make_random_map(seed: int) -> Grid:
    rng = np.random.RandomState(seed)
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    map_.fill_boundary_with_obstacles()
    style = rng.randint(0, 4)
    if style == 0:
        # Dense scattered (like map2D-2)
        for _ in range(rng.randint(15, 30)):
            w = rng.randint(3, 14)
            h = rng.randint(3, 14)
            x0 = rng.randint(2, 98 - w)
            y0 = rng.randint(2, 98 - h)
            map_.type_map[x0 : x0 + w, y0 : y0 + h] = TYPES.OBSTACLE
    elif style == 1:
        # Corridor-style (horizontal bars with gaps, like map2D-1)
        n_bars = rng.randint(3, 7)
        for i in range(n_bars):
            y = 10 + i * (80 // n_bars) + rng.randint(-2, 3)
            gap_x = rng.randint(20, 80)
            gap_w = rng.randint(8, 20)
            for x in range(2, 98):
                if not (gap_x <= x < gap_x + gap_w):
                    map_.type_map[x, y:y + rng.randint(3, 6)] = TYPES.OBSTACLE
    elif style == 2:
        # Clustered (obstacles grouped in regions)
        n_clusters = rng.randint(2, 5)
        for _ in range(n_clusters):
            cx = rng.randint(15, 85)
            cy = rng.randint(15, 85)
            n_obs = rng.randint(4, 10)
            for _ in range(n_obs):
                w = rng.randint(2, 8)
                h = rng.randint(2, 8)
                x0 = cx + rng.randint(-12, 12)
                y0 = cy + rng.randint(-12, 12)
                x0 = max(2, min(x0, 96 - w))
                y0 = max(2, min(y0, 96 - h))
                map_.type_map[x0 : x0 + w, y0 : y0 + h] = TYPES.OBSTACLE
    else:
        # Sparse with large obstacles
        for _ in range(rng.randint(5, 12)):
            w = rng.randint(8, 22)
            h = rng.randint(8, 22)
            x0 = rng.randint(2, 98 - w)
            y0 = rng.randint(2, 98 - h)
            map_.type_map[x0 : x0 + w, y0 : y0 + h] = TYPES.OBSTACLE
    return map_


def make_template_map(name: str) -> Grid:
    import importlib.util
    map_path = PROJECT_ROOT / "maps" / "2D" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"gnn_dsgen_{name}", map_path)
    if spec is None or spec.loader is None:
        return make_random_map(0)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map()


WIND_CONFIGS = [
    # Corridor winds — various directions and strengths
    {"type": "corridor", "base": (5.0, 0.0),   "open": 12.0, "venturi": 2.0},
    {"type": "corridor", "base": (-4.0, 0.0),  "open": 12.0, "venturi": 2.0},
    {"type": "corridor", "base": (0.0, 5.0),   "open": 12.0, "venturi": 2.0},
    {"type": "corridor", "base": (0.0, -4.0),  "open": 12.0, "venturi": 2.0},
    {"type": "corridor", "base": (3.0, 3.0),   "open": 10.0, "venturi": 2.5},
    {"type": "corridor", "base": (-3.0, 3.0),  "open": 10.0, "venturi": 2.5},
    {"type": "corridor", "base": (3.0, -3.0),  "open": 10.0, "venturi": 2.5},
    {"type": "corridor", "base": (-3.0, -3.0), "open": 10.0, "venturi": 2.5},
    {"type": "corridor", "base": (7.0, 0.0),   "open": 15.0, "venturi": 3.0},
    {"type": "corridor", "base": (1.5, 1.0),   "open": 8.0,  "venturi": 1.5},
    {"type": "corridor", "base": (4.0, -3.0),  "open": 14.0, "venturi": 2.0},
    {"type": "corridor", "base": (2.0, 2.0),   "open": 6.0,  "venturi": 3.5},
    {"type": "corridor", "base": (3.0, 0.5),   "open": 18.0, "venturi": 1.0},
    {"type": "corridor", "base": (8.0, 1.0),   "open": 10.0, "venturi": 4.0},  # strong right
    {"type": "corridor", "base": (0.5, 6.0),   "open": 8.0,  "venturi": 3.0},  # strong up
    {"type": "corridor", "base": (-6.0, -2.0), "open": 12.0, "venturi": 2.5},  # strong left-down
    {"type": "corridor", "base": (1.0, 0.0),   "open": 20.0, "venturi": 1.0},  # gentle right
    {"type": "multi", "sources": [
        {"zone": ((0, 100), (0, 50)), "vector": (5, 0)},
        {"zone": ((0, 50), (0, 100)), "vector": (0, -5)},
    ], "blend": 12.0, "corridor_str": 0.6},
    {"type": "multi", "sources": [
        {"zone": ((0, 50), (0, 100)),  "vector": (4, 0)},
        {"zone": ((50, 100), (0, 100)), "vector": (0, -4)},
    ], "blend": 15.0, "corridor_str": 0.5},
    {"type": "multi", "sources": [
        {"zone": ((0, 100), (0, 40)), "vector": (3, 3)},
        {"zone": ((0, 100), (60, 100)), "vector": (-3, -3)},
    ], "blend": 10.0, "corridor_str": 0.7},
    {"type": "multi", "sources": [
        {"zone": ((0, 50), (0, 50)),   "vector": (6, 0)},
        {"zone": ((50, 100), (0, 50)), "vector": (0, 6)},
        {"zone": ((0, 100), (50, 100)), "vector": (-4, 0)},
    ], "blend": 10.0, "corridor_str": 0.5},
    {"type": "multi", "sources": [
        {"zone": ((0, 100), (0, 30)), "vector": (0, 8)},
        {"zone": ((0, 100), (70, 100)), "vector": (0, -6)},
    ], "blend": 12.0, "corridor_str": 0.6},
    {"type": "multi", "sources": [
        {"zone": ((0, 30), (0, 100)),  "vector": (7, 1)},
        {"zone": ((70, 100), (0, 100)), "vector": (-5, 2)},
    ], "blend": 15.0, "corridor_str": 0.4},
]


def make_random_wind(map_: Grid, seed: int) -> None:
    rng = np.random.RandomState(seed)
    cfg = WIND_CONFIGS[rng.randint(0, len(WIND_CONFIGS) - 1)]

    if cfg["type"] == "corridor":
        vx, vy = cfg["base"]
        angle_noise = rng.uniform(-0.3, 0.3)
        cos_a, sin_a = np.cos(angle_noise), np.sin(angle_noise)
        pvx = vx * cos_a - vy * sin_a
        pvy = vx * sin_a + vy * cos_a
        open_th = cfg["open"] * rng.uniform(0.8, 1.3)
        venturi = cfg["venturi"] * rng.uniform(0.8, 1.3)
        wx, wy = generate_corridor_wind(
            map_, base_wind=(pvx, pvy),
            open_threshold=open_th, venturi_factor=venturi,
        )
    else:
        sources = []
        for src in cfg["sources"]:
            vx, vy = src["vector"]
            pvx = vx * rng.uniform(0.7, 1.4)
            pvy = vy * rng.uniform(0.7, 1.4)
            sources.append({"zone": src["zone"], "vector": (pvx, pvy)})
        blend = cfg["blend"] * rng.uniform(0.8, 1.3)
        cs = cfg["corridor_str"] * rng.uniform(0.8, 1.3)
        wx, wy = generate_multi_source_wind(
            map_, sources=sources,
            blend_width=blend, corridor_strength=cs,
        )
    map_.set_dense_wind_2d(wx, wy)


MIN_SG_DIST = 50.0


def make_start_goal(map_: Grid, seed: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    rng = np.random.RandomState(seed)
    direction = rng.randint(0, 4)  # 0=left->right, 1=right->left, 2=bottom->top, 3=diagonal
    for _ in range(300):
        if direction == 0:  # left -> right
            sx = rng.randint(3, 40); sy = rng.randint(3, 97)
            gx = rng.randint(60, 97); gy = rng.randint(3, 97)
        elif direction == 1:  # right -> left
            sx = rng.randint(60, 97); sy = rng.randint(3, 97)
            gx = rng.randint(3, 40); gy = rng.randint(3, 97)
        elif direction == 2:  # bottom -> top
            sx = rng.randint(3, 97); sy = rng.randint(3, 40)
            gx = rng.randint(3, 97); gy = rng.randint(60, 97)
        else:  # diagonal
            sx = rng.randint(5, 35); sy = rng.randint(5, 35)
            gx = rng.randint(65, 95); gy = rng.randint(65, 95)
        s = map_.point_float_to_int((sx, sy))
        g = map_.point_float_to_int((gx, gy))
        if not (map_.within_bounds(s) and map_.is_expandable(s)):
            continue
        if not (map_.within_bounds(g) and map_.is_expandable(g)):
            continue
        if np.linalg.norm(np.array((gx, gy)) - np.array((sx, sy))) < MIN_SG_DIST:
            continue
        return (sx, sy), (gx, gy)
    free_cells = [(x, y) for x in range(3, 98) for y in range(3, 98) if map_.is_expandable((x, y))]
    if len(free_cells) < 2:
        return (10, 10), (90, 90)
    for _ in range(1000):
        a, b = rng.choice(len(free_cells), size=2, replace=False)
        sa, sb = free_cells[a], free_cells[b]
        if np.linalg.norm(np.array(sb) - np.array(sa)) >= MIN_SG_DIST:
            return sa, sb
    return free_cells[0], free_cells[-1]


def unique_path_points(path: List[Tuple[float, ...]]) -> List[Tuple[float, float]]:
    seen: Set[Tuple[int, int]] = set()
    out: List[Tuple[float, float]] = []
    for p in path:
        ix, iy = int(p[0]), int(p[1])
        if (ix, iy) not in seen:
            seen.add((ix, iy))
            out.append((float(p[0]), float(p[1])))
    return out


# ---------------------------------------------------------------------------
# CLI & Main
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Generate GNN training data from teacher RRT* trees.")
    p.add_argument("-n", "--num-maps", type=int, default=100)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--max-step", type=int, default=3000)
    p.add_argument("-o", "--output", type=str,
                   default=str(PROJECT_ROOT / "datasets" / "gnn_rrt_v1"))
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    out_root = Path(args.output)
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    num_val = max(1, int(args.num_maps * args.val_ratio))
    num_train = args.num_maps - num_val

    global_collected = 0
    global_skipped = 0
    t_start = time.time()

    for split, target in [("train", num_train), ("val", num_val)]:
        out_dir = train_dir if split == "train" else val_dir
        collected = 0
        skipped = 0
        map_idx = 0
        graph_idx = 0
        split_start = time.time()

        print(f"\n{'='*55}")
        print(f"  Split: {split}  |  target: {target} maps")
        print(f"{'='*55}")

        while collected < target:
            seed = args.seed * 10000 + map_idx
            map_idx += 1

            # Build map (mix template + diverse random)
            if map_idx % 4 == 0 and TEMPLATE_NAMES:
                tpl = TEMPLATE_NAMES[map_idx % len(TEMPLATE_NAMES)]
                map_ = make_template_map(tpl)
            else:
                map_ = make_random_map(seed)

            # Wind
            make_random_wind(map_, seed + 1)

            # Start/goal
            start, goal = make_start_goal(map_, seed + 2)
            map_.type_map[start] = TYPES.START
            map_.type_map[goal] = TYPES.GOAL

            # Teacher planner
            t_step = time.time()
            try:
                planner = WindAwareRRTStar2D(
                    map_, start, goal,
                    max_sample_step=args.max_step, max_dist=5.0,
                    post_optimize=True,          # use optimized path for quality filtering
                    use_wind_aware_sample=True,
                    use_adaptive_wind_sampling=True,
                )
                path, info = planner.plan()
            except Exception:
                skipped += 1; global_skipped += 1; continue

            info_d = dict(info)
            if not info_d.get("success") or not path:
                skipped += 1; global_skipped += 1; continue

            raw_path = info_d.get("raw_path", path)
            opt_path = info_d.get("optimized_path", path)
            if len(raw_path) < 3:
                skipped += 1; global_skipped += 1; continue

            # Build graph from the planner tree
            graph_data = build_training_graph(planner, map_, start, goal, raw_path)
            if graph_data is None:
                skipped += 1; global_skipped += 1; continue

            # Save as NPZ
            out_path = out_dir / f"graph-{graph_idx:04d}.npz"
            np.savez_compressed(
                out_path,
                node_features=graph_data.x.numpy(),
                edge_index=graph_data.edge_index.numpy(),
                node_labels=graph_data.y.numpy(),
                start_idx=np.array(graph_data.start_idx),
                goal_idx=np.array(graph_data.goal_idx),
            )
            graph_idx += 1
            collected += 1
            global_collected += 1

            step_time = time.time() - t_step
            n_nodes = graph_data.x.shape[0]
            n_edges = graph_data.edge_index.shape[1]
            pct = min(1.0, collected / max(1, target))
            print(f"\r  [{collected}/{target}] {pct*100:.0f}%  "
                  f"#{map_idx} nodes={n_nodes} edges={n_edges} "
                  f"cost={info_d.get('cost',0):.0f} {step_time:.1f}s skip={skipped}",
                  end="", flush=True)

        print()
        split_elapsed = time.time() - split_start
        print(f"  [{split}] done {split_elapsed:.0f}s  collected={collected}  skipped={skipped}")

    total_elapsed = time.time() - t_start
    print(f"\n{'='*55}")
    print(f"  Done. {total_elapsed:.0f}s ({total_elapsed/60:.1f}m)  "
          f"graphs={global_collected}  skipped={global_skipped}")
    print(f"  Output: {out_root}")


if __name__ == "__main__":
    main()

"""
@file: generate_sampling_patch_dataset.py
@brief: Generate 25x25 patch training data for PatchCNN v6.

Builds on the 10-map preview styles with corridor-aware dense wind,
random start/goal pairs, and teacher RRT* paths (no post-processing).

Usage:
  python scripts/generate_sampling_patch_dataset.py -n 200 -o datasets/sampling_patch_v6
"""

from __future__ import annotations

import argparse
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
from python_motion_planning.path_planner.sample_search.nn_sampling_patch import PatchFeatureExtractor
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D, _wind_at_point_2d
from python_motion_planning.common.wind.corridor_wind import (
    generate_corridor_wind,
    generate_multi_source_wind,
)

TEMPLATE_NAMES = ["map2D-2", "map2D-3", "map2D-4", "map2D-5"]

# ---------------------------------------------------------------------------
# Map builders (same 10 styles as demo_dataset_maps_preview.py)
# ---------------------------------------------------------------------------


def make_random_map(seed: int) -> Grid:
    """Random rectangles, 8-24 obstacles of varying sizes."""
    rng = np.random.RandomState(seed)
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    map_.fill_boundary_with_obstacles()
    for _ in range(rng.randint(8, 24)):
        w = rng.randint(4, 16)
        h = rng.randint(4, 16)
        x0 = rng.randint(2, 98 - w)
        y0 = rng.randint(2, 98 - h)
        map_.type_map[x0 : x0 + w, y0 : y0 + h] = TYPES.OBSTACLE
    return map_


def make_template_map(name: str) -> Grid:
    import importlib.util
    map_path = PROJECT_ROOT / "maps" / "2D" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"dsgen_{name}", map_path)
    if spec is None or spec.loader is None:
        return make_random_map(0)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map()


# ---------------------------------------------------------------------------
# Wind (10 config styles — matching demo_dataset_maps_preview.py)
# ---------------------------------------------------------------------------

WIND_CONFIGS = [
    {"type": "corridor", "base": (5.0, 0.0),   "open": 12.0, "venturi": 2.0},
    {"type": "corridor", "base": (-4.0, 0.0),  "open": 12.0, "venturi": 2.0},
    {"type": "corridor", "base": (0.0, 5.0),   "open": 12.0, "venturi": 2.0},
    {"type": "corridor", "base": (3.0, 3.0),   "open": 10.0, "venturi": 2.5},
    {"type": "corridor", "base": (-3.0, 3.0),  "open": 10.0, "venturi": 2.5},
    {"type": "corridor", "base": (7.0, 0.0),   "open": 15.0, "venturi": 3.0},
    {"type": "corridor", "base": (1.5, 1.0),   "open": 8.0,  "venturi": 1.5},
    {"type": "corridor", "base": (4.0, -3.0),  "open": 14.0, "venturi": 2.0},
    {"type": "corridor", "base": (2.0, 2.0),   "open": 6.0,  "venturi": 3.5},
    {"type": "corridor", "base": (3.0, 0.5),   "open": 18.0, "venturi": 1.0},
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
]


def make_random_wind(map_: Grid, seed: int) -> None:
    """Pick a random wind config and apply corridor-aware dense wind."""
    rng = np.random.RandomState(seed)
    cfg = WIND_CONFIGS[rng.randint(0, len(WIND_CONFIGS) - 1)]

    if cfg["type"] == "corridor":
        vx, vy = cfg["base"]
        # Add moderate random perturbation to base direction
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
    else:  # multi-source
        # Perturb source vectors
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


# ---------------------------------------------------------------------------
# Random start/goal (guaranteed free, with minimum separation)
# ---------------------------------------------------------------------------

MIN_SG_DIST = 50.0


def make_start_goal(map_: Grid, seed: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    rng = np.random.RandomState(seed)
    for _ in range(300):
        sx = rng.randint(3, 40)
        sy = rng.randint(3, 97)
        gx = rng.randint(60, 97)
        gy = rng.randint(3, 97)
        s = map_.point_float_to_int((sx, sy))
        g = map_.point_float_to_int((gx, gy))
        if not (map_.within_bounds(s) and map_.is_expandable(s)):
            continue
        if not (map_.within_bounds(g) and map_.is_expandable(g)):
            continue
        if np.linalg.norm(np.array((gx, gy)) - np.array((sx, sy))) < MIN_SG_DIST:
            continue
        return (sx, sy), (gx, gy)
    # Fallback: brute-force search for any valid pair
    free_cells = [(x, y) for x in range(3, 98) for y in range(3, 98) if map_.is_expandable((x, y))]
    if len(free_cells) < 2:
        return (10, 10), (90, 90)
    for _ in range(1000):
        a, b = rng.choice(len(free_cells), size=2, replace=False)
        sa, sb = free_cells[a], free_cells[b]
        if np.linalg.norm(np.array(sb) - np.array(sa)) >= MIN_SG_DIST:
            return sa, sb
    return free_cells[0], free_cells[-1]


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def path_point_set(path: List[Tuple[float, ...]], margin: int = 3) -> Set[Tuple[int, int]]:
    pts: Set[Tuple[int, int]] = set()
    for p in path:
        x, y = int(p[0]), int(p[1])
        for dx in range(-margin, margin + 1):
            for dy in range(-margin, margin + 1):
                pts.add((x + dx, y + dy))
    return pts


def random_free_point(map_: Grid, rng: np.random.RandomState) -> Tuple[int, int]:
    for _ in range(200):
        x = rng.randint(1, int(map_.shape[0]) - 2)
        y = rng.randint(1, int(map_.shape[1]) - 2)
        if map_.is_expandable((x, y)):
            return (x, y)
    return (50, 50)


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
    p = argparse.ArgumentParser(description="Generate 25x25 patch dataset for PatchCNN v6.")
    p.add_argument("-n", "--num-maps", type=int, default=200)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--max-step", type=int, default=3000)
    p.add_argument("--pos-neg-ratio", type=float, default=3.0)
    p.add_argument("--shard-size", type=int, default=500)
    p.add_argument("-o", "--output", type=str,
                   default=str(PROJECT_ROOT / "datasets" / "sampling_patch_v6"))
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _progress_bar(current, total, start_time, width=28):
    pct = min(1.0, current / max(1, total))
    filled = int(width * pct)
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.time() - start_time
    if pct > 0.01:
        eta_s = elapsed / pct * (1 - pct)
        eta_str = f"ETA {eta_s:.0f}s" if eta_s < 120 else f"ETA {eta_s/60:.1f}m"
    else:
        eta_str = ""
    return f"\r  [{bar}] {current}/{total} ({pct*100:.1f}%)  {elapsed:.0f}s  {eta_str}"


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    out_root = Path(args.output)
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    extractor = PatchFeatureExtractor(wind_scale=1.5, use_sampling_history=False, use_wind_gradient=True)
    num_val = max(1, int(args.num_maps * args.val_ratio))
    num_train = args.num_maps - num_val

    global_collected = 0
    global_skipped = 0
    global_samples = 0
    t_start = time.time()

    for split, target in [("train", num_train), ("val", num_val)]:
        out_dir = train_dir if split == "train" else val_dir
        shard_idx = 0
        buf_feats: List[np.ndarray] = []
        buf_labels: List[float] = []
        collected = 0
        skipped = 0
        map_idx = 0
        split_start = time.time()

        print(f"\n{'='*55}")
        print(f"  Split: {split}  |  target: {target} maps  |  shard_size: {args.shard_size}")
        print(f"{'='*55}")

        while collected < target:
            seed = args.seed * 10000 + map_idx
            map_idx += 1

            # Build map (mix template + random, same style as preview)
            if map_idx % 3 == 0 and TEMPLATE_NAMES:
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
                    post_optimize=False,
                    use_wind_aware_sample=True,
                    use_adaptive_wind_sampling=True,
                )
                path, info = planner.plan()
            except Exception:
                skipped += 1; global_skipped += 1; continue

            info_d = dict(info)
            if not info_d.get("success") or not path:
                skipped += 1; global_skipped += 1; continue

            best_path = info_d.get("optimized_path", path)
            uniq = unique_path_points(best_path)
            if len(uniq) < 3:
                skipped += 1; global_skipped += 1; continue

            pset = path_point_set(best_path)
            collected += 1; global_collected += 1
            step_time = time.time() - t_step

            # ---- Labels: headwind-based continuous ----
            sg = np.asarray(goal, dtype=float) - np.asarray(start, dtype=float)
            sg_unit = sg / max(1e-6, float(np.linalg.norm(sg)))
            path_headwind = []
            for cx, cy in uniq:
                w = _wind_at_point_2d(map_, (cx, cy), map_frame=True)
                along = float(np.dot(w, sg_unit))
                path_headwind.append(max(0.0, -along))
            max_hw = max(path_headwind) if path_headwind else 1.0

            for idx, (cx, cy) in enumerate(uniq):
                hw = path_headwind[idx]
                label = 1.0 - min(1.0, hw / max(1e-6, max_hw))
                buf_feats.append(extractor.extract(map_, start, goal, cx, cy))
                buf_labels.append(label)

            # Negative: random free non-path
            n_neg_random = int(len(uniq) * args.pos_neg_ratio * 0.6)
            neg_rng = np.random.RandomState(seed + 3)
            neg_count = 0
            for _ in range(n_neg_random * 5):
                if neg_count >= n_neg_random: break
                nx, ny = random_free_point(map_, neg_rng)
                if (nx, ny) not in pset:
                    buf_feats.append(extractor.extract(map_, start, goal, float(nx), float(ny)))
                    buf_labels.append(0.0)
                    neg_count += 1

            # Negative: hard (high-favorability but non-path)
            n_neg_hard = int(len(uniq) * args.pos_neg_ratio * 0.4)
            hard_rng = np.random.RandomState(seed + 4)
            hard_count = 0
            for _ in range(n_neg_hard * 10):
                if hard_count >= n_neg_hard: break
                nx, ny = random_free_point(map_, hard_rng)
                if (nx, ny) not in pset:
                    w = _wind_at_point_2d(map_, (nx, ny), map_frame=True)
                    w_norm = float(np.linalg.norm(w))
                    if w_norm > 0.1 and float(np.dot(w, sg_unit)) / (w_norm + 0.01) > 0.3:
                        buf_feats.append(extractor.extract(map_, start, goal, float(nx), float(ny)))
                        buf_labels.append(0.0)
                        hard_count += 1

            # Flush shard
            while len(buf_feats) >= args.shard_size:
                chunk_f = np.stack(buf_feats[:args.shard_size], axis=0).astype(np.float32)
                chunk_l = np.array(buf_labels[:args.shard_size], dtype=np.float32)
                del buf_feats[:args.shard_size]; del buf_labels[:args.shard_size]
                sp = out_dir / f"shard-{shard_idx:04d}.npz"
                np.savez_compressed(sp, features=chunk_f, labels=chunk_l)
                global_samples += len(chunk_f); shard_idx += 1

            bar = _progress_bar(collected, target, split_start)
            print(f"{bar}  #{map_idx} {step_time:.1f}s cost={info_d.get('cost',0):.0f} "
                  f"pts={len(uniq)} skip={skipped} buf={len(buf_feats)} shard={shard_idx}",
                  end="", flush=True)

        print()
        if buf_feats:
            chunk_f = np.stack(buf_feats, axis=0).astype(np.float32)
            chunk_l = np.array(buf_labels, dtype=np.float32)
            sp = out_dir / f"shard-{shard_idx:04d}.npz"
            np.savez_compressed(sp, features=chunk_f, labels=chunk_l)
            global_samples += len(chunk_f)

        split_elapsed = time.time() - split_start
        print(f"  [{split}] done {split_elapsed:.0f}s  collected={collected}  skipped={skipped}")

    total_elapsed = time.time() - t_start
    print(f"\n{'='*55}")
    print(f"  Done. {total_elapsed:.0f}s ({total_elapsed/60:.1f}m)  "
          f"maps={global_collected}  skipped={global_skipped}  samples={global_samples}")
    for s in ["train", "val"]:
        sd = out_root / s
        files = sorted(sd.glob("shard-*.npz"))
        total = pos = 0
        for f in files:
            with np.load(f) as d:
                total += len(d["labels"])
                pos += int(np.sum(d["labels"] > 0.5))
        print(f"  {s}: {total} samples ({pos} pos, {total - pos} neg) in {len(files)} shards")
    print(f"  Output: {out_root}")


if __name__ == "__main__":
    main()

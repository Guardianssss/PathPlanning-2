"""
@file: generate_sampling_patch_dataset.py
@brief: Generate 25x25 patch training data for lightweight PatchCNN from scratch.

Excludes map2D-1. Uses map2D-2 through map2D-5 as templates, plus
randomly generated maps with random wind configurations.

For each (map, wind, start, goal):
  1. Run WindAwareRRTStar2D to obtain the optimal path.
  2. Extract 25x25 patches centred on path points -> label 1.
  3. Extract 25x25 patches centred on random free non-path points -> label 0.
  4. Save sharded NPZ files (500 samples per shard).

Usage:
  python scripts/generate_sampling_patch_dataset.py -n 200 -o datasets/sampling_patch_v1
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
from python_motion_planning.path_planner.sample_search.nn_sampling_patch import PatchFeatureExtractor
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D, _wind_at_point_2d

TEMPLATE_NAMES = ["map2D-2", "map2D-3", "map2D-4", "map2D-5"]

# ---------------------------------------------------------------------------
# Map builders
# ---------------------------------------------------------------------------


def make_random_map(seed: int) -> Grid:
    rng = np.random.RandomState(seed)
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    map_.fill_boundary_with_obstacles()
    for _ in range(rng.randint(8, 20)):
        w = rng.randint(4, 14)
        h = rng.randint(4, 14)
        x0 = rng.randint(2, 98 - w)
        y0 = rng.randint(2, 98 - h)
        map_.type_map[x0 : x0 + w, y0 : y0 + h] = TYPES.OBSTACLE
    return map_


def make_template_map(name: str) -> Grid:
    import importlib.util
    map_path = PROJECT_ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"patch_gen_{name}", map_path)
    if spec is None or spec.loader is None:
        return make_random_map(0)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map()


# ---------------------------------------------------------------------------
# Wind
# ---------------------------------------------------------------------------


def make_random_wind(map_: Grid, seed: int) -> None:
    """Generate diverse wind fields so the CNN learns headwind/tailwind discrimination.

    Mixes four configuration types (all axis-aligned for standard wind API):
      - random rectangular layers (40%)
      - vertical/horizontal bands with alternating opposing winds (30%)
      - quadrant-based opposing winds (20%)
      - single global uniform wind (10%)
    """
    rng = np.random.RandomState(seed)

    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray((0.0, 0.0), dtype=float)
    layers = []
    roll = rng.random()

    if roll < 0.4:
        # Random rectangular overlapping layers
        n = rng.randint(2, 4)
        for _ in range(n):
            x0 = float(rng.randint(0, 60))
            x1 = float(rng.randint(int(x0) + 20, 100))
            y0 = float(rng.randint(0, 60))
            y1 = float(rng.randint(int(y0) + 20, 100))
            layers.append({
                "bounds": ((x0, x1), (y0, y1)),
                "vector": (rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0)),
            })

    elif roll < 0.7:
        # Alternating horizontal or vertical bands: strong opposing winds
        n_bands = 2
        if rng.random() < 0.5:  # horizontal
            split = float(rng.randint(30, 70))
            layers.append({
                "bounds": ((0.0, 100.0), (0.0, split)),
                "vector": (rng.uniform(3.0, 6.0), rng.uniform(-1.0, 1.0)),
            })
            layers.append({
                "bounds": ((0.0, 100.0), (split, 100.0)),
                "vector": (-rng.uniform(3.0, 6.0), rng.uniform(-1.0, 1.0)),
            })
        else:  # vertical
            split = float(rng.randint(30, 70))
            layers.append({
                "bounds": ((0.0, split), (0.0, 100.0)),
                "vector": (rng.uniform(-1.0, 1.0), rng.uniform(3.0, 6.0)),
            })
            layers.append({
                "bounds": ((split, 100.0), (0.0, 100.0)),
                "vector": (rng.uniform(-1.0, 1.0), -rng.uniform(3.0, 6.0)),
            })

    elif roll < 0.9:
        # Quadrant: 2x2 grid with alternating wind directions
        cx = float(rng.randint(35, 65))
        cy = float(rng.randint(35, 65))
        vx = rng.uniform(3.0, 6.0)
        vy = rng.uniform(3.0, 6.0)
        layers.append({"bounds": ((0.0, cx), (0.0, cy)), "vector": (vx, vy)})        # lower-left
        layers.append({"bounds": ((cx, 100.0), (0.0, cy)), "vector": (-vx, vy)})      # lower-right
        layers.append({"bounds": ((0.0, cx), (cy, 100.0)), "vector": (vx, -vy)})      # upper-left
        layers.append({"bounds": ((cx, 100.0), (cy, 100.0)), "vector": (-vx, -vy)})   # upper-right

    else:
        # Single global uniform wind
        map_.wind2d_base = np.asarray((
            rng.uniform(-5.0, 5.0),
            rng.uniform(-5.0, 5.0),
        ), dtype=float)

    map_.wind2d_layers = layers
    map_.wind2d_metadata = {"default_stride": 10}


# ---------------------------------------------------------------------------
# S/G
# ---------------------------------------------------------------------------


def make_start_goal(map_: Grid, seed: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    rng = np.random.RandomState(seed)
    for _ in range(100):
        sx, sy = rng.randint(5, 25), rng.randint(5, 25)
        gx, gy = rng.randint(75, 95), rng.randint(75, 95)
        s = map_.point_float_to_int((sx, sy))
        g = map_.point_float_to_int((gx, gy))
        if map_.within_bounds(s) and map_.is_expandable(s) and map_.within_bounds(g) and map_.is_expandable(g):
            return (sx, sy), (gx, gy)
    return (10, 10), (90, 90)


# ---------------------------------------------------------------------------
# Helpers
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
# Main
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Generate 25x25 patch dataset for PatchCNN.")
    p.add_argument("-n", "--num-maps", type=int, default=200)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--max-step", type=int, default=3000)
    p.add_argument("--pos-neg-ratio", type=float, default=3.0)
    p.add_argument("--shard-size", type=int, default=500)
    p.add_argument("-o", "--output", type=str,
                   default=str(PROJECT_ROOT / "datasets" / "sampling_patch_v1"))
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _progress_bar(current, total, start_time, width=30):
    pct = min(1.0, current / max(1, total))
    filled = int(width * pct)
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.time() - start_time
    if pct > 0.01:
        eta = elapsed / pct * (1 - pct)
        eta_str = f"ETA {eta:.0f}s" if eta < 120 else f"ETA {eta/60:.1f}m"
    else:
        eta_str = ""
    return f"\r  [{bar}] {current}/{total} ({pct*100:.1f}%)  elapsed {elapsed:.0f}s  {eta_str}"


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    out_root = Path(args.output)
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    extractor = PatchFeatureExtractor(wind_scale=1.5)
    num_val = max(1, int(args.num_maps * args.val_ratio))
    num_train = args.num_maps - num_val
    total_target = num_train + num_val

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

        print(f"\n{'='*60}")
        print(f"  Split: {split}  |  target: {target} maps")
        print(f"{'='*60}")

        while collected < target:
            seed = args.seed * 10000 + map_idx
            map_idx += 1

            # Build map
            if map_idx % 3 == 0:
                tpl = TEMPLATE_NAMES[map_idx % len(TEMPLATE_NAMES)]
                map_ = make_template_map(tpl)
            else:
                map_ = make_random_map(seed)

            make_random_wind(map_, seed + 1)
            start, goal = make_start_goal(map_, seed + 2)
            map_.type_map[start] = TYPES.START
            map_.type_map[goal] = TYPES.GOAL

            # Run teacher planner (post_optimize OFF so raw tree path preserves wind-aware shape)
            t_step = time.time()
            try:
                planner = WindAwareRRTStar2D(
                    map_, start, goal,
                    max_sample_step=args.max_step, max_dist=5.0,
                    post_optimize=False,             # <-- off: raw wind-aware path
                    use_wind_aware_sample=True,
                    use_adaptive_wind_sampling=True,
                )
                path, info = planner.plan()
            except Exception:
                skipped += 1
                global_skipped += 1
                continue

            info_d = dict(info)
            if not info_d.get("success") or not path:
                skipped += 1
                global_skipped += 1
                continue

            best_path = info_d.get("optimized_path", path)
            uniq = unique_path_points(best_path)
            if len(uniq) < 3:
                skipped += 1
                global_skipped += 1
                continue

            pset = path_point_set(best_path)
            collected += 1
            global_collected += 1
            step_time = time.time() - t_step

            # ---- Improvement #1: continuous labels based on HEADWIND (directional) ----
            sg = np.asarray(goal, dtype=float) - np.asarray(start, dtype=float)
            sg_unit = sg / max(1e-6, float(np.linalg.norm(sg)))

            path_headwind = []
            for cx, cy in uniq:
                w = _wind_at_point_2d(map_, (cx, cy), map_frame=True)
                along = float(np.dot(w, sg_unit))  # + = tailwind, - = headwind
                hw = max(0.0, -along)  # headwind magnitude only
                path_headwind.append(hw)
            max_hw = max(path_headwind) if path_headwind else 1.0

            for idx, (cx, cy) in enumerate(uniq):
                hw = path_headwind[idx]
                # Label: 1.0 = no headwind (ideal), 0.0 = max headwind (worst)
                label = 1.0 - min(1.0, hw / max(1e-6, max_hw))
                buf_feats.append(extractor.extract(map_, start, goal, cx, cy))
                buf_labels.append(label)

            # ---- Improvement #2: hard negative samples ----
            # (a) random non-path points (low wind-cost avoidance)
            n_neg_random = int(len(uniq) * args.pos_neg_ratio * 0.6)
            neg_rng = np.random.RandomState(seed + 3)
            neg_count = 0
            for _ in range(n_neg_random * 5):
                if neg_count >= n_neg_random:
                    break
                nx, ny = random_free_point(map_, neg_rng)
                if (nx, ny) not in pset:
                    buf_feats.append(extractor.extract(map_, start, goal, float(nx), float(ny)))
                    buf_labels.append(0.0)
                    neg_count += 1

            # (b) hard negatives: high-favorability but non-path points
            n_neg_hard = int(len(uniq) * args.pos_neg_ratio * 0.4)
            sg = np.asarray(goal, dtype=float) - np.asarray(start, dtype=float)
            sg_unit = sg / max(1e-6, float(np.linalg.norm(sg)))
            hard_neg_rng = np.random.RandomState(seed + 4)
            hard_count = 0
            for _ in range(n_neg_hard * 10):
                if hard_count >= n_neg_hard:
                    break
                nx, ny = random_free_point(map_, hard_neg_rng)
                if (nx, ny) not in pset:
                    w = _wind_at_point_2d(map_, (nx, ny), map_frame=True)
                    w_norm = float(np.linalg.norm(w))
                    if w_norm > 0.1:
                        fav = float(np.dot(w, sg_unit)) / (w_norm + 0.01)
                        if fav > 0.3:  # high favorability but NOT on path = hard negative
                            buf_feats.append(extractor.extract(map_, start, goal, float(nx), float(ny)))
                            buf_labels.append(0.0)
                            hard_count += 1

            # Flush shard when full
            while len(buf_feats) >= args.shard_size:
                chunk_f = np.stack(buf_feats[:args.shard_size], axis=0).astype(np.float32)
                chunk_l = np.array(buf_labels[:args.shard_size], dtype=np.float32)
                del buf_feats[:args.shard_size]
                del buf_labels[:args.shard_size]
                sp = out_dir / f"shard-{shard_idx:04d}.npz"
                np.savez_compressed(sp, features=chunk_f, labels=chunk_l)
                global_samples += len(chunk_f)
                shard_idx += 1

            # Progress line (every map)
            bar_line = _progress_bar(collected, target, split_start)
            cost_str = f"cost={info_d.get('cost', 0):.0f}"
            pts_str = f"pts={len(uniq)}"
            print(f"{bar_line}  map#{map_idx} {step_time:.1f}s {cost_str} {pts_str}  "
                  f"skipped:{skipped}  samples:{len(buf_feats)}  shard:{shard_idx}",
                  end="", flush=True)

        print()  # newline after progress bar

        # Final flush for this split
        if buf_feats:
            chunk_f = np.stack(buf_feats, axis=0).astype(np.float32)
            chunk_l = np.array(buf_labels, dtype=np.float32)
            sp = out_dir / f"shard-{shard_idx:04d}.npz"
            np.savez_compressed(sp, features=chunk_f, labels=chunk_l)
            global_samples += len(chunk_f)
            print(f"  [{split}] final shard {shard_idx:04d}: {len(chunk_f)} samples -> {sp}")

        split_elapsed = time.time() - split_start
        print(f"  [{split}] done in {split_elapsed:.0f}s ({split_elapsed/60:.1f}m)  "
              f"collected={collected}  skipped={skipped}")

    # Summary
    total_elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  Generation Complete")
    print(f"{'='*60}")
    print(f"  Total time    : {total_elapsed:.0f}s ({total_elapsed/60:.1f}m)")
    print(f"  Maps collected: {global_collected}  |  skipped: {global_skipped}")
    print(f"  Total samples : {global_samples}")
    print(f"  Output        : {out_root}")
    print()

    for s in ["train", "val"]:
        sd = out_root / s
        files = sorted(sd.glob("shard-*.npz"))
        total = 0
        pos = 0
        for f in files:
            with np.load(f) as d:
                total += len(d["labels"])
                pos += int(np.sum(d["labels"] > 0.5))
        print(f"  {s}: {total} samples ({pos} pos, {total - pos} neg) in {len(files)} shards")


if __name__ == "__main__":
    main()

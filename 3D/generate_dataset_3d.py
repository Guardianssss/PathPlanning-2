"""
3D 数据集生成 v1 — 基于 Fluent 建筑 + 风场实际数据的高质量训练集

核心理念（与 2D generate_dataset_v10.py 一致）：
  1. 同一个地图 + 风场 → 多组多样化起终点
  2. 教师（风场感知 A*）vs 基线（无风 A*）同时跑
  3. 只有教师能耗 < 基线能耗 × (1-阈值) 才接受
  4. 提取路径上的正样本 + 随机负样本 → 保存 shard

数据来源：
  - geometry/building_XXXX.json   → 建筑障碍物
  - wind_fields/building_XXXX.npy → Fluent 风场 (100,100,100,3)

输出:
  datasets/sampling_patch_3d_v1/
  ├── train/shard-{0000}.npz
  ├── val/shard-{0000}.npz
  └── summary.csv

Usage:
  python 3D/generate_dataset_3d.py --geometry 3D/fluent_batch/geometry \\
      --wind 3D/fluent_batch/wind_fields -n 50 --shard-size 2000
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


# ── 常量 ───────────────────────────────────────────────────

# 高度层 (Grid Z 索引)
HEIGHT_LEVELS = [
    ("low", 3, 5),
    ("mid", 20, 30),
    ("high", 50, 70),
]

# 水平方向配置 (风场主方向沿 +X)
DIR_CONFIGS = [
    ("tailwind",   (0, 4, 0, 99), (95, 99, 0, 99)),
    ("headwind",   (95, 99, 0, 99), (0, 4, 0, 99)),
    ("crosswind",  (0, 99, 0, 4), (0, 99, 95, 99)),
    ("diag_tail",  (0, 4, 0, 4), (95, 99, 95, 99)),
    ("diag_head",  (95, 99, 95, 99), (0, 4, 0, 4)),
]


# ── 地图构建 ───────────────────────────────────────────────

def build_map_from_fluent_json(buildings: list, wind_npy_path: Path) -> Grid:
    """从建筑列表和风场 .npy 构建 Grid 地图。"""
    map_ = Grid(bounds=GRID_BOUNDS, resolution=GRID_RESOLUTION)
    W, H, D = map_.shape

    for b in buildings:
        cx, cz = float(b["x"]), float(b["z"])
        w, d, h = float(b["width"]), float(b["depth"]), float(b["height"])
        gx0 = max(0, min(W - 1, int(cx - w / 2.0 - GRID_BOUNDS[0][0])))
        gx1 = max(gx0 + 1, min(W, int(cx + w / 2.0 - GRID_BOUNDS[0][0])))
        gy0 = max(0, min(H - 1, int(cz - d / 2.0 - GRID_BOUNDS[1][0])))
        gy1 = max(gy0 + 1, min(H, int(cz + d / 2.0 - GRID_BOUNDS[1][0])))
        gz0 = 0
        gz1 = max(1, min(D, int(h)))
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

def _free_zones() -> list[dict]:
    """5 种起终点区域配置（按方向类型）。"""
    return [
        {"label": "tailwind",  "s_x": (0, 4), "s_y": (0, 99), "g_x": (95, 99), "g_y": (0, 99)},
        {"label": "headwind",  "s_x": (95, 99), "s_y": (0, 99), "g_x": (0, 4), "g_y": (0, 99)},
        {"label": "crosswind",  "s_x": (0, 99), "s_y": (0, 4), "g_x": (0, 99), "g_y": (95, 99)},
        {"label": "diag_tail",  "s_x": (0, 4), "s_y": (0, 4), "g_x": (95, 99), "g_y": (95, 99)},
        {"label": "diag_head",  "s_x": (95, 99), "s_y": (95, 99), "g_x": (0, 4), "g_y": (0, 4)},
    ]


def generate_sg_pair(map_: Grid, rng: np.random.RandomState,
                     max_tries: int = 50) -> tuple[str, tuple, tuple] | None:
    """生成一个随机起终点对（随机高度层 × 随机方向组合）。"""
    h_label, h_min, h_max = HEIGHT_LEVELS[rng.randint(0, len(HEIGHT_LEVELS))]
    cfg = _free_zones()[rng.randint(0, len(_free_zones()))]
    label = f"{cfg['label']}_{h_label}"

    for _ in range(max_tries):
        sx = rng.randint(cfg["s_x"][0], cfg["s_x"][1] + 1)
        sy = rng.randint(cfg["s_y"][0], cfg["s_y"][1] + 1)
        sz = rng.randint(h_min, h_max)
        gx = rng.randint(cfg["g_x"][0], cfg["g_x"][1] + 1)
        gy = rng.randint(cfg["g_y"][0], cfg["g_y"][1] + 1)
        gz = rng.randint(h_min, h_max)

        if not map_.is_expandable((sx, sy, sz)):
            continue
        if not map_.is_expandable((gx, gy, gz)):
            continue
        if (sx, sy, sz) == (gx, gy, gz):
            continue

        dist = math.sqrt((sx - gx)**2 + (sy - gy)**2 + (sz - gz)**2)
        if dist < 80:
            continue
        if map_.in_collision((sx, sy, sz), (gx, gy, gz)):
            continue

        return label, (sx, sy, sz), (gx, gy, gz)

    return None


# ── 规划 ───────────────────────────────────────────────────

def run_teacher(map_: Grid, start: tuple, goal: tuple,
                refine: bool = False) -> tuple:
    """运行风场感知 A* 教师规划器，可选连续精调。"""
    planner = WindAStarTeacher3D(map_=map_, start=start, goal=goal, diagonal=True)
    raw_path, info = planner.plan()
    info = dict(info)
    if not info.get("success"):
        return None, float("inf"), False

    path = simplify_path_3d(raw_path, map_=map_)
    energy = compute_energy_3d(path, map_)

    if refine:
        refined_path, refine_info = refine_path_3d(path, map_)
        if refine_info["success"]:
            refined_energy = compute_energy_3d(refined_path, map_)
            if refined_energy <= energy * 1.02:
                path = refined_path
                energy = refined_energy

    return path, energy, True


def run_baseline(map_: Grid, start: tuple, goal: tuple) -> tuple:
    """运行无风 A* 基线。"""
    planner = AStar(map_=map_, start=start, goal=goal, diagonal=True)
    raw_path, info = planner.plan()
    info = dict(info)
    if not info.get("success"):
        return None, float("inf"), False

    path = simplify_path_3d(raw_path, map_=map_)
    energy = compute_energy_3d(path, map_)
    return path, energy, True


def validate_path(path: list | np.ndarray, map_: Grid) -> bool:
    """快速验证路径是否穿过障碍物。"""
    if len(path) < 2:
        return True
    for pt in path:
        idx = tuple(int(round(v)) for v in pt[:3])
        if not map_.is_expandable(idx):
            return False
    return True


# ── 样本提取 ───────────────────────────────────────────────

def extract_samples(path: list, map_: Grid, extractor: PatchFeatureExtractor3D,
                    free_cache: list[tuple],
                    rng: np.random.RandomState,
                    pos_neg_ratio: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """提取路径上的正样本和随机负样本。"""
    # 正样本
    pos_pts = {}
    for pt in path:
        x, y, z = int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))
        if map_.is_expandable((x, y, z)):
            pos_pts[(x, y, z)] = True
    pos_pts_list = list(pos_pts.keys())
    if not pos_pts_list:
        return np.empty((0, 8, 9, 9, 9), dtype=np.float32), np.empty(0, dtype=np.float32)

    patches = []
    labels = []

    for x, y, z in pos_pts_list:
        patches.append(extractor.extract_patch(float(x), float(y), float(z)))
        labels.append(1.0)

    # 负样本
    n_neg = int(len(pos_pts_list) * pos_neg_ratio)
    rng.shuffle(free_cache)
    for x, y, z in free_cache[:n_neg]:
        if (x, y, z) in pos_pts:
            continue
        patches.append(extractor.extract_patch(float(x), float(y), float(z)))
        labels.append(0.0)

    return np.stack(patches, axis=0).astype(np.float32), np.array(labels, dtype=np.float32)


# ── 单地图处理（可被多进程调用） ─────────────────────────

def _process_one_map(json_path_str: str, wind_path_str: str, args_dict: dict, is_val: bool):
    """处理单个地图，返回 (features, labels, csv_rows)。"""
    import json as _j
    json_path = Path(json_path_str)
    wind_path = Path(wind_path_str)

    try:
        with json_path.open() as f:
            buildings = _j.load(f).get("buildings", [])
    except Exception:
        return None, None, None
    if not buildings:
        return None, None, None

    map_ = build_map_from_fluent_json(buildings, wind_path)
    rng = np.random.RandomState(args_dict["seed"] + hash(json_path_str) % 2**31)

    extractor = PatchFeatureExtractor3D(wind_scale=1.5, use_wind_gradient=True)
    free_cache = [(x, y, z) for x in range(0, 100, 2) for y in range(0, 100, 2)
                  for z in range(1, 100, 2) if map_.is_expandable((x, y, z))]

    all_feats, all_labels = [], []
    csv_rows = []
    accepted = 0
    threshold = args_dict.get("cost_threshold", 0.10)
    refine = args_dict.get("refine", False)
    accepted_per_map = args_dict.get("accepted_per_map", 8)
    max_tries = args_dict.get("max_tries_per_map", 200)

    for _ in range(max_tries):
        if accepted >= accepted_per_map:
            break
        sg = generate_sg_pair(map_, rng)
        if sg is None:
            continue
        label, start, goal = sg

        teacher_path, teacher_energy, t_ok = run_teacher(map_, start, goal, refine=refine)
        if not t_ok or not validate_path(teacher_path, map_):
            continue
        _, base_energy, b_ok = run_baseline(map_, start, goal)
        if not b_ok:
            continue

        improvement = (base_energy - teacher_energy) / max(1e-9, base_energy)
        if improvement < threshold:
            continue

        accepted += 1
        extractor.build_full_features(map_, start, goal)
        feats, labs = extract_samples(teacher_path, map_, extractor, free_cache, rng)
        if len(feats) > 0:
            all_feats.append(feats)
            all_labels.append(labs)

        csv_rows.append({
            "map": json_path.stem, "label": label,
            "start": str(start), "goal": str(goal),
            "teacher_energy": f"{teacher_energy:.1f}",
            "baseline_energy": f"{base_energy:.1f}",
            "improvement": f"{improvement:.3f}",
            "teacher_path_len": len(teacher_path),
            "train_val": "val" if is_val else "train",
            "accepted": accepted,
        })

    if accepted < accepted_per_map:
        print(f"  [{json_path.stem}] accepted={accepted}/{accepted_per_map} (tried={max_tries})")
    else:
        print(f"  [{json_path.stem}] accepted={accepted}/{accepted_per_map} OK")

    if not all_feats:
        return None, None, csv_rows
    return np.concatenate(all_feats, 0), np.concatenate(all_labels, 0), csv_rows


# ── 主流程 ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="3D dataset generation v1")
    parser.add_argument("--geometry", type=str, default="3D/fluent_batch/geometry")
    parser.add_argument("--wind", type=str, default="3D/fluent_batch/wind_fields")
    parser.add_argument("-n", "--num-maps", type=int, default=50)
    parser.add_argument("--output", type=str, default="datasets/sampling_patch_3d_v1")
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--accepted-per-map", type=int, default=8,
                        help="每个地图至少接受的路径数")
    parser.add_argument("--cost-threshold", type=float, default=0.10,
                        help="教师提升率阈值 (默认 10%)")
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tries-per-map", type=int, default=200,
                        help="每个地图最大尝试次数")
    parser.add_argument("--workers", type=int, default=1,
                        help="并行进程数（建议=CPU核数，默认1串行）")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    out_dir = Path(args.output)
    train_dir = out_dir / "train"
    val_dir = out_dir / "val"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(exist_ok=True)
    val_dir.mkdir(exist_ok=True)

    config = {
        "dataset": "sampling_patch_3d_v1",
        "grid_bounds": GRID_BOUNDS,
        "grid_shape": (100, 100, 100),
        "cost_threshold": args.cost_threshold,
        "accepted_per_map": args.accepted_per_map,
        "n_layers": 3,
        "n_directions": 5,
        "patch_size": 9,
        "n_channels": 8,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with (out_dir / "config.json").open("w") as f:
        json.dump(config, f, indent=2)

    # 配对 json + npy
    pairs: list[tuple[Path, Path]] = []
    for jf in sorted(Path(args.geometry).glob("building_*.json")):
        wf = Path(args.wind) / f"{jf.stem}.npy"
        if wf.exists():
            pairs.append((jf, wf))
    pairs = pairs[:args.num_maps]

    print(f"\nFound {len(pairs)} pairs")
    print(f"Output: {out_dir}")
    print(f"Threshold: {args.cost_threshold:.0%}, Min accepted/map: {args.accepted_per_map}")

    val_indices: set[int] = set()
    if len(pairs) >= 5:
        val_count = max(1, len(pairs) // 5)
        val_indices = set(range(len(pairs) - val_count, len(pairs)))

    shard_buf_f: list[np.ndarray] = []
    shard_buf_l: list[np.ndarray] = []
    shard_idx_train = 0
    shard_idx_val = 0
    csv_rows: list[dict] = []
    n_total = 0
    n_veto = 0

    def _flush_shard(is_val: bool):
        nonlocal shard_idx_train, shard_idx_val, shard_buf_f, shard_buf_l
        if not shard_buf_f:
            return
        f_out = np.concatenate(shard_buf_f, axis=0)
        l_out = np.concatenate(shard_buf_l, axis=0)
        if is_val:
            np.savez_compressed(val_dir / f"shard-{shard_idx_val:04d}.npz",
                                features=f_out, labels=l_out)
            shard_idx_val += 1
        else:
            np.savez_compressed(train_dir / f"shard-{shard_idx_train:04d}.npz",
                                features=f_out, labels=l_out)
            shard_idx_train += 1
        shard_buf_f, shard_buf_l = [], []

    for pair_idx, (json_path, wind_path) in enumerate(pairs):
        is_val = pair_idx in val_indices
        print(f"\n[{pair_idx + 1}/{len(pairs)}] {json_path.stem} "
              f"{'(val)' if is_val else '(train)'}")

        # 加载 + 构建
        try:
            with json_path.open() as f:
                buildings = json.load(f).get("buildings", [])
        except Exception as exc:
            print(f"  [SKIP] {exc}")
            continue
        if not buildings:
            continue

        map_ = build_map_from_fluent_json(buildings, wind_path)
        obs_count = int(np.count_nonzero(map_.type_map.data == TYPES.OBSTACLE))
        print(f"  Shape: {map_.shape}, Obstacles: {obs_count}")

        # 特征提取器（每个地图只创建一次，build_full_features 会在首次调用时缓存）
        extractor = PatchFeatureExtractor3D(wind_scale=1.5, use_wind_gradient=True)

        # 预缓存负样本列表
        free_cache = [
            (x, y, z) for x in range(0, 100, 2) for y in range(0, 100, 2)
            for z in range(1, 100, 2)
            if map_.is_expandable((x, y, z))
        ]
        print(f"  Free cells: {len(free_cache)}")

        # 循环生成起终点直到达到目标数
        accepted_this_map = 0
        tried_this_map = 0

        while accepted_this_map < args.accepted_per_map and tried_this_map < args.max_tries_per_map:
            tried_this_map += 1

            sg = generate_sg_pair(map_, rng, max_tries=30)
            if sg is None:
                continue
            label, start, goal = sg

            # 教师
            teacher_path, teacher_energy, t_ok = run_teacher(
                map_, start, goal, refine=args.refine
            )
            if not t_ok:
                continue

            if not validate_path(teacher_path, map_):
                continue

            # 基线
            _, base_energy, b_ok = run_baseline(map_, start, goal)
            if not b_ok:
                continue

            # 对比
            improvement = (base_energy - teacher_energy) / max(1e-9, base_energy)
            if improvement < args.cost_threshold:
                n_veto += 1
                continue

            n_total += 1
            accepted_this_map += 1

            print(f"  [{label}] ACCEPTED({accepted_this_map}/{args.accepted_per_map}) "
                  f"imp={improvement:+.1%} teacher={teacher_energy:.0f} base={base_energy:.0f}")

            # 构建特征（每个起终点对调用一次，内部缓存会加速后续调用）
            extractor.build_full_features(map_, start, goal)

            # 提取样本
            features, labels_arr = extract_samples(
                teacher_path, map_, extractor, free_cache, rng
            )
            if len(features) == 0:
                continue

            shard_buf_f.append(features)
            shard_buf_l.append(labels_arr)

            csv_rows.append({
                "map": json_path.stem, "label": label,
                "start": str(start), "goal": str(goal),
                "teacher_energy": f"{teacher_energy:.1f}",
                "baseline_energy": f"{base_energy:.1f}",
                "improvement": f"{improvement:.3f}",
                "teacher_path_len": len(teacher_path),
                "train_val": "val" if is_val else "train",
            })

            # 达到 shard 阈值时写出
            total_buf = sum(f.shape[0] for f in shard_buf_f)
            if total_buf >= args.shard_size:
                _flush_shard(is_val)

        if accepted_this_map < args.accepted_per_map:
            print(f"  [WARN] 仅接受 {accepted_this_map}/{args.accepted_per_map} "
                  f"(尝试 {tried_this_map} 次)")

    # 剩余 shard
    _flush_shard(False if len(csv_rows) % 2 == 0 else True)

    if csv_rows:
        with (out_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    print(f"\n{'=' * 60}")
    print(f"Done! Accepted: {n_total}, Threshold vetoed: {n_veto}")
    print(f"Train shards: {shard_idx_train}, Val shards: {shard_idx_val}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()

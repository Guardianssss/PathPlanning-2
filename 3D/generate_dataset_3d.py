#!/usr/bin/env python3
"""
3D 数据集生成 v2 — 高多样性 + 场景文件 + 可重提取

流程:
  Step 1 [本脚本]: 能耗 Dijkstra 教师 → 保存场景文件 (.npz + metadata)
  Step 2 [extract_shards.py]: 读场景文件 → 提取 patch → 导出 shard

Step 2 可在模型结构改变后重新运行, 无需重跑 Dijkstra 教师。
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES  # noqa: E402
from python_motion_planning.common.wind.uav_energy_3d import (  # noqa: E402
    DEFAULT_UAV_ENERGY_MODEL_3D,
)
from energy_dijkstra_teacher_3d import EnergyDijkstraTeacher3D  # noqa: E402
from planning_common_3d import (  # noqa: E402
    GRID_BOUNDS,
    GRID_RESOLUTION,
    compute_energy_3d,
)


BATCH_ROOT = PROJECT_ROOT / "3D" / "fluent_batch"
CASE_RE = re.compile(
    r"^building_(?:(?P<family>sparse|normal|dense)_)?(?P<index>\d+)"
    r"(?:__u(?P<speed>[-+]?\d+(?:\.\d+)?))?(?:__.*)?$"
)
FAMILIES = ("legacy", "sparse", "normal", "dense")


@dataclass(frozen=True)
class DatasetCase:
    """一个几何模型与一个风速工况组成的数据集输入。"""

    geometry_path: Path
    wind_path: Path
    case_id: str
    geometry_id: str
    family: str
    index: int
    wind_speed: float | None


def _parse_wind_name(path: Path) -> tuple[str, str, int, float | None] | None:
    match = CASE_RE.match(path.stem)
    if match is None:
        return None
    family = match.group("family") or "legacy"
    geometry_id = path.stem.split("__", 1)[0]
    speed_text = match.group("speed")
    return (
        geometry_id,
        family,
        int(match.group("index")),
        float(speed_text) if speed_text is not None else None,
    )


def _stable_case_seed(master_seed: int, case_id: str) -> int:
    """生成不受Python哈希随机化和进程数量影响的工况种子。"""
    digest = hashlib.blake2b(
        f"{master_seed}:{case_id}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little") % (2**32 - 1)


def _velocity_qc_usable(qc_path: Path, policy: str) -> bool:
    if policy == "all":
        return True
    if not qc_path.is_file():
        return False
    try:
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if policy == "passed":
        return qc.get("status") == "passed"

    export = qc.get("export", {})
    mass = qc.get("mass_balance", {})
    residual = qc.get("residual_history", {})
    values = (residual.get("final") or {}).get("residuals") or {}
    threshold = float(residual.get("threshold", 1e-3))
    mass_limit = float(
        qc.get("quality_control", {})
        .get("thresholds", {})
        .get("max_relative_mass_imbalance", 0.01)
    )
    return bool(
        export.get("row_count", 0) > 0
        and export.get("finite_fraction") == 1.0
        and mass.get("available") is True
        and isinstance(mass.get("relative_error"), (int, float))
        and mass["relative_error"] <= mass_limit
        and residual.get("available") is True
        and all(
            isinstance(values.get(name), (int, float))
            and values[name] <= threshold
            for name in ("x_velocity", "y_velocity", "z_velocity")
        )
    )


def _geometry_candidates(
    batch_root: Path,
    geometry_dirs: tuple[Path, ...],
    geometry_id: str,
    family: str,
) -> list[Path]:
    candidates = [directory / f"{geometry_id}.json" for directory in geometry_dirs]
    if family == "legacy":
        candidates.append(batch_root / "geometry" / f"{geometry_id}.json")
    else:
        candidates.append(batch_root / f"geometry_{family}" / f"{geometry_id}.json")
    candidates.append(batch_root / "geometry" / f"{geometry_id}.json")
    return list(dict.fromkeys(candidates))


def discover_dataset_cases(
    batch_root: Path,
    wind_dir: Path,
    geometry_dirs: tuple[Path, ...],
    families: list[str],
    wind_speeds: list[float] | None,
    start_index: int | None,
    end_index: int | None,
    qc_policy: str,
) -> tuple[list[DatasetCase], dict[str, int]]:
    """发现风场并精确匹配几何元数据和QC记录。"""
    selected_families = set(FAMILIES if "all" in families else families)
    counters = {
        "wind_files": 0,
        "unrecognized": 0,
        "family_filtered": 0,
        "index_filtered": 0,
        "speed_filtered": 0,
        "missing_geometry": 0,
        "qc_filtered": 0,
        "selected": 0,
    }
    cases: list[DatasetCase] = []
    for wind_path in sorted(wind_dir.glob("*.npy")):
        counters["wind_files"] += 1
        parsed = _parse_wind_name(wind_path)
        if parsed is None:
            counters["unrecognized"] += 1
            continue
        geometry_id, family, index, wind_speed = parsed
        if family not in selected_families:
            counters["family_filtered"] += 1
            continue
        if (start_index is not None and index < start_index) or (
            end_index is not None and index > end_index
        ):
            counters["index_filtered"] += 1
            continue
        if wind_speeds is not None and (
            wind_speed is None
            or not any(math.isclose(wind_speed, value) for value in wind_speeds)
        ):
            counters["speed_filtered"] += 1
            continue
        geometry_path = next(
            (
                path
                for path in _geometry_candidates(
                    batch_root, geometry_dirs, geometry_id, family
                )
                if path.is_file()
            ),
            None,
        )
        if geometry_path is None:
            counters["missing_geometry"] += 1
            continue
        qc_path = batch_root / "results" / "qc" / f"{wind_path.stem}.json"
        if not _velocity_qc_usable(qc_path, qc_policy):
            counters["qc_filtered"] += 1
            continue
        cases.append(
            DatasetCase(
                geometry_path=geometry_path,
                wind_path=wind_path,
                case_id=wind_path.stem,
                geometry_id=geometry_id,
                family=family,
                index=index,
                wind_speed=wind_speed,
            )
        )
    counters["selected"] = len(cases)
    return cases, counters


def select_geometry_groups(
    cases: list[DatasetCase], num_maps: int | None
) -> list[DatasetCase]:
    """按类别轮询选择几何模型，并保留其全部指定风速工况。"""
    groups: dict[str, list[DatasetCase]] = {}
    for case in cases:
        groups.setdefault(case.geometry_id, []).append(case)
    if num_maps is None or num_maps >= len(groups):
        selected_ids = set(groups)
    else:
        by_family: dict[str, list[str]] = {}
        for geometry_id, group in groups.items():
            by_family.setdefault(group[0].family, []).append(geometry_id)
        queues = {family: sorted(ids) for family, ids in by_family.items()}
        selected: list[str] = []
        while len(selected) < num_maps and any(queues.values()):
            for family in FAMILIES:
                if queues.get(family) and len(selected) < num_maps:
                    selected.append(queues[family].pop(0))
        selected_ids = set(selected)
    return sorted(
        (case for case in cases if case.geometry_id in selected_ids),
        key=lambda case: (case.family, case.index, case.wind_speed or -1.0),
    )


def filter_complete_wind_groups(
    cases: list[DatasetCase], required_speeds: list[float]
) -> tuple[list[DatasetCase], set[str]]:
    """移除缺少任一指定风速的几何模型。"""
    groups: dict[str, list[DatasetCase]] = {}
    for case in cases:
        groups.setdefault(case.geometry_id, []).append(case)
    incomplete = {
        geometry_id
        for geometry_id, group in groups.items()
        if any(
            not any(
                case.wind_speed is not None
                and math.isclose(case.wind_speed, required_speed)
                for case in group
            )
            for required_speed in required_speeds
        )
    }
    return [case for case in cases if case.geometry_id not in incomplete], incomplete


def split_geometry_ids(
    cases: list[DatasetCase], validation_fraction: float,
    test_fraction: float, seed: int,
) -> tuple[set[str], set[str]]:
    """按几何族划分验证/测试集，同一建筑的全部风场保持在同一分区。"""
    by_family: dict[str, list[str]] = {}
    for case in cases:
        by_family.setdefault(case.family, []).append(case.geometry_id)
    validation: set[str] = set()
    test: set[str] = set()
    for family, raw_ids in sorted(by_family.items()):
        ids = sorted(set(raw_ids))
        if len(ids) <= 1:
            continue
        rng = np.random.default_rng(_stable_case_seed(seed, f"split:{family}"))
        rng.shuffle(ids)
        n_test = max(1, round(len(ids) * test_fraction)) if test_fraction > 0 else 0
        n_validation = (
            max(1, round(len(ids) * validation_fraction))
            if validation_fraction > 0 else 0
        )
        while n_test + n_validation >= len(ids):
            if n_validation >= n_test and n_validation > 0:
                n_validation -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                break
        test.update(ids[:n_test])
        validation.update(ids[n_test:n_test + n_validation])
    return validation, test


def validation_geometry_ids(
    cases: list[DatasetCase], fraction: float, seed: int,
) -> set[str]:
    """Compatibility helper returning the geometry-level validation subset."""
    validation, _ = split_geometry_ids(cases, fraction, 0.0, seed)
    return validation


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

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
    width, depth, height = map_.shape
    model_x = GRID_BOUNDS[0][0] + np.arange(width) * GRID_RESOLUTION
    model_z = GRID_BOUNDS[1][0] + np.arange(depth) * GRID_RESOLUTION
    model_y = GRID_BOUNDS[2][0] + np.arange(height) * GRID_RESOLUTION
    x_col = model_x[:, None, None]
    z_col = model_z[None, :, None]
    y_col = model_y[None, None, :]
    obstacle_mask = np.zeros(map_.shape, dtype=bool)
    for b in buildings:
        cx, cz = float(b["x"]), float(b["z"])
        w, d, h = float(b["width"]), float(b["depth"]), float(b["height"])
        obstacle_mask |= (
            (np.abs(x_col - cx) <= w / 2.0)
            & (np.abs(z_col - cz) <= d / 2.0)
            & (y_col >= 0.0)
            & (y_col <= h)
        )
    map_.type_map.data[obstacle_mask] = TYPES.OBSTACLE
    map_.inflate_obstacles(radius=1)

    wind_model = np.load(wind_npy_path)
    expected = (100, 100, 100, 3)
    if wind_model.shape != expected:
        raise ValueError(
            f"风场shape不匹配：{wind_npy_path.name}: {wind_model.shape} != {expected}"
        )
    wind_model = np.asarray(wind_model, dtype=np.float32)
    wind_grid = wind_model.transpose(0, 2, 1, 3).copy()
    wind_grid[..., [0, 1, 2]] = wind_grid[..., [0, 2, 1]]
    nonfinite = ~np.isfinite(wind_grid).all(axis=-1)
    unexpected = nonfinite & ~obstacle_mask
    if np.any(unexpected):
        raise ValueError(
            f"{wind_npy_path.name} 在建筑掩码外有 {int(unexpected.sum())} 个非有限格"
        )
    wind_grid = np.where(np.isfinite(wind_grid), wind_grid, 0.0)
    wind_grid[obstacle_mask] = 0.0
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
        # Obstacle-blocked pairs are essential training cases; only endpoint
        # occupancy and separation are constrained here.  The teacher decides
        # whether a route exists.
        if d < min_d:
            continue
        return label, (sx, sy, sz), (gx, gy, gz)
    return None


# ── 规划 ───────────────────────────────────────────────────

def run_teacher(map_, start, goal):
    # Dataset labels deliberately use h=0: exact global minimum on the finite
    # 26-neighbour directed grid graph under the shared UAV energy edge model.
    planner = EnergyDijkstraTeacher3D(
        map_=map_, start=start, goal=goal, diagonal=True,
    )
    raw, info = planner.plan()
    info = dict(info)
    if not info.get("success"):
        return None, float("inf"), False
    energy = compute_energy_3d(raw, map_)
    if not math.isclose(energy, float(info["cost"]), rel_tol=1e-10, abs_tol=1e-10):
        raise RuntimeError("Teacher search cost and forward path energy disagree.")
    return raw, energy, True


# ── 单地图处理（可并行） ─────────────────────────────────

def _process_one_map(json_path_str: str, wind_path_str: str, cfg: dict, split: str):
    """返回 (scenario_list, csv_rows)。scenario_list 为可保存的路径数据。"""
    import json as _j
    jp, wp = Path(json_path_str), Path(wind_path_str)
    with jp.open(encoding="utf-8") as f:
        buildings = _j.load(f).get("buildings", [])
    if not buildings:
        raise ValueError(f"几何元数据没有建筑：{jp}")

    parsed = _parse_wind_name(wp)
    if parsed is None:
        raise ValueError(f"无法解析风场工况名：{wp.name}")
    geometry_id, family, _, wind_speed = parsed
    case_id = wp.stem

    map_ = build_map(buildings, wp)
    case_seed = _stable_case_seed(cfg["seed"], case_id)
    rng = np.random.RandomState(case_seed)

    scenarios, csv_rows = [], []
    accepted = 0
    goal_n = cfg["accepted_per_map"]
    max_t = cfg["max_tries"]

    # 将 wind 和 obstacle 数据保存一次（每 map）
    wind_3d = map_._dense_wind_3d
    obs_3d = (map_.type_map.data != TYPES.FREE).astype(np.int8)

    for _ in range(max_t):
        if accepted >= goal_n:
            break
        sg = generate_sg_pair(map_, rng)
        if sg is None:
            continue
        label, start, goal = sg

        teacher_path, teacher_e, t_ok = run_teacher(map_, start, goal)
        if not t_ok:
            continue
        accepted += 1
        scenarios.append({
            "map_name": case_id,
            "geometry_id": geometry_id,
            "mesh_family": family,
            "wind_speed_mps": wind_speed,
            "case_seed": case_seed,
            "label": label,
            "start": list(start), "goal": list(goal),
            "teacher_raw_path": np.asarray(teacher_path, dtype=float),
            "wind_map": wind_3d, "obstacle_map": obs_3d,
            "energy_teacher": float(teacher_e),
            "teacher_energy": float(teacher_e),
            "teacher_objective": "pure_uav_energy",
            "teacher_search": "dijkstra_h0_26_neighbor_grid",
            "teacher_global_optimum_scope": "finite_directed_26_neighbor_grid_graph",
            "split": split,
        })
        csv_rows.append({
            "map": case_id,
            "geometry_id": geometry_id,
            "mesh_family": family,
            "wind_speed_mps": wind_speed,
            "label": label,
            "start": str(start), "goal": str(goal),
            "teacher_energy": f"{teacher_e:.1f}",
            "split": split,
        })

    print(f"  [{case_id}] accepted={accepted}/{goal_n}, seed={case_seed}")
    return scenarios, csv_rows


# ── 主流程 ─────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser(description="从新版CFD风场生成3D教师场景数据集")
    p.add_argument("--batch-root", default=str(BATCH_ROOT), help="fluent_batch目录")
    p.add_argument("--geometry", action="append", default=[], help="额外几何JSON目录，可重复")
    p.add_argument("--wind", default=str(BATCH_ROOT / "wind_fields"))
    p.add_argument(
        "--mesh-family",
        nargs="+",
        choices=["all", *FAMILIES],
        default=["sparse", "normal", "dense"],
    )
    p.add_argument("--wind-speeds", nargs="+", type=float, default=[2.0, 5.0, 8.0])
    p.add_argument(
        "--require-complete-winds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="要求每个几何模型具备全部指定风速",
    )
    p.add_argument("--start-index", type=int)
    p.add_argument("--end-index", type=int)
    p.add_argument(
        "--qc-policy",
        choices=["all", "passed", "velocity-usable"],
        default="velocity-usable",
    )
    p.add_argument(
        "-n",
        "--num-maps",
        type=int,
        default=50,
        help="几何模型数量；每个模型保留全部选定风速，0表示全部",
    )
    p.add_argument("--output", default=None)
    p.add_argument(
        "--accepted-per-map",
        "--accepted-per-case",
        dest="accepted_per_map",
        type=int,
        default=12,
        help="每个几何-风速工况接受的场景数",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tries-per-map", type=int, default=300)
    p.add_argument("--validation-fraction", type=float, default=0.2)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()

    if "all" in args.mesh_family and len(args.mesh_family) > 1:
        raise ValueError("--mesh-family all不能与其他类别组合")
    if args.num_maps < 0:
        raise ValueError("--num-maps不能为负数")
    if args.accepted_per_map <= 0 or args.max_tries_per_map <= 0:
        raise ValueError("场景数量和最大尝试次数必须大于0")
    if args.workers <= 0:
        raise ValueError("--workers必须大于0")
    if not 0.0 <= args.validation_fraction < 1.0:
        raise ValueError("--validation-fraction必须位于[0,1)")
    if not 0.0 <= args.test_fraction < 1.0:
        raise ValueError("--test-fraction必须位于[0,1)")
    if args.validation_fraction + args.test_fraction >= 1.0:
        raise ValueError("验证集与测试集比例之和必须小于1")
    if args.start_index is not None and args.end_index is not None:
        if args.start_index > args.end_index:
            raise ValueError("--start-index不能大于--end-index")

    batch_root = Path(args.batch_root)
    wind_dir = Path(args.wind)
    if not wind_dir.is_dir():
        raise FileNotFoundError(f"风场目录不存在：{wind_dir}")
    discovered, inventory = discover_dataset_cases(
        batch_root=batch_root,
        wind_dir=wind_dir,
        geometry_dirs=tuple(Path(path) for path in args.geometry),
        families=args.mesh_family,
        wind_speeds=args.wind_speeds,
        start_index=args.start_index,
        end_index=args.end_index,
        qc_policy=args.qc_policy,
    )
    incomplete_geometries: set[str] = set()
    if args.require_complete_winds:
        discovered, incomplete_geometries = filter_complete_wind_groups(
            discovered, args.wind_speeds
        )
    cases = select_geometry_groups(
        discovered, None if args.num_maps == 0 else args.num_maps
    )
    geometry_ids = sorted({case.geometry_id for case in cases})
    validation_ids, test_ids = split_geometry_ids(
        cases, args.validation_fraction, args.test_fraction, args.seed
    )
    def split_for(case: DatasetCase) -> str:
        if case.geometry_id in test_ids:
            return "test"
        return "val" if case.geometry_id in validation_ids else "train"
    family_counts = {
        family: len({case.geometry_id for case in cases if case.family == family})
        for family in FAMILIES
        if any(case.family == family for case in cases)
    }
    print(f"inventory={inventory}")
    if incomplete_geometries:
        print(
            f"dropped incomplete wind groups={len(incomplete_geometries)}: "
            f"{sorted(incomplete_geometries)[:10]}"
        )
    print(
        f"selected geometries={len(geometry_ids)} {family_counts}, "
        f"CFD cases={len(cases)}, validation geometries={len(validation_ids)}, "
        f"test geometries={len(test_ids)}"
    )
    if not cases:
        print("[ERROR] 没有满足文件名、几何元数据和QC条件的风场")
        return 1
    if args.plan_only:
        for case in cases:
            split = split_for(case)
            print(f"  {case.case_id}: {split} <- {case.geometry_path}")
        return 0

    out_dir = (
        Path(args.output)
        if args.output is not None
        else Path(f"datasets/scenarios_3d_energy_teacher_seed{args.seed}")
    )
    scenario_dir = out_dir / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenario_dir.mkdir(exist_ok=True)

    config = {
        "schema_version": 3,
        "stage": "scenario_generation",
        "dataset": "scenarios_3d",
        "grid_bounds": GRID_BOUNDS,
        "grid_shape": [100, 100, 100],
        "grid_resolution_m": GRID_RESOLUTION,
        "grid_max_bounds_exclusive": True,
        "teacher_objective": "pure_uav_energy",
        "teacher_search": "dijkstra_h0_26_neighbor_grid",
        "teacher_path_field": "teacher_raw_path",
        "seed": args.seed,
        "mesh_families": args.mesh_family,
        "wind_speeds_mps": args.wind_speeds,
        "require_complete_winds": args.require_complete_winds,
        "dropped_incomplete_geometry_count": len(incomplete_geometries),
        "qc_policy": args.qc_policy,
        "geometry_count": len(geometry_ids),
        "cfd_case_count": len(cases),
        "validation_geometry_count": len(validation_ids),
        "validation_fraction": args.validation_fraction,
        "test_geometry_count": len(test_ids),
        "test_fraction": args.test_fraction,
        "split_unit": "building_geometry",
        "accepted_per_case": args.accepted_per_map,
        "n_directions": len(DIR_CFG),
        "n_heights": len(HEIGHTS),
        "energy_model": vars(DEFAULT_UAV_ENERGY_MODEL_3D),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest = [
        {
            "case_id": case.case_id,
            "geometry_id": case.geometry_id,
            "mesh_family": case.family,
            "wind_speed_mps": case.wind_speed,
            "geometry_path": str(case.geometry_path),
            "wind_path": str(case.wind_path),
            "geometry_sha256": _file_sha256(case.geometry_path),
            "wind_sha256": _file_sha256(case.wind_path),
            "split": split_for(case),
        }
        for case in cases
    ]
    (out_dir / "case_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for split_name in ("train", "val", "test"):
        ids = sorted({case.geometry_id for case in cases if split_for(case) == split_name})
        (out_dir / f"{split_name}_maps.txt").write_text(
            "\n".join(ids), encoding="utf-8"
        )

    cfg = {
        "accepted_per_map": args.accepted_per_map,
        "max_tries": args.max_tries_per_map,
        "seed": args.seed,
    }
    pending: list[DatasetCase] = []
    skipped = 0
    for case in cases:
        scenario_path = scenario_dir / f"{case.case_id}.npz"
        if args.skip_existing and scenario_path.is_file():
            skipped += 1
        else:
            pending.append(case)

    print(f"Output: {out_dir}")
    print(f"Pending cases={len(pending)}, skipped_existing={skipped}")
    started = time.time()
    all_csv: list[dict] = []
    summary_path = out_dir / "summary.csv"
    if args.skip_existing and summary_path.is_file():
        with summary_path.open(newline="", encoding="utf-8-sig") as stream:
            all_csv.extend(csv.DictReader(stream))
    generated_files: list[Path] = []
    generated_counts: list[int] = []
    failed: list[tuple[str, str]] = []

    def save_result(case: DatasetCase, scenarios: list, rows: list[dict]) -> None:
        all_csv.extend(rows)
        if not scenarios:
            return
        scenario_path = scenario_dir / f"{case.case_id}.npz"
        np.savez_compressed(scenario_path, scenarios=np.asarray(scenarios, dtype=object))
        generated_files.append(scenario_path)
        generated_counts.append(len(scenarios))
        print(f"  Saved {scenario_path.name} ({len(scenarios)} scenarios)")

    if args.workers == 1:
        for position, case in enumerate(pending, 1):
            print(f"\n[{position}/{len(pending)}] {case.case_id}")
            try:
                scenarios, rows = _process_one_map(
                    str(case.geometry_path),
                    str(case.wind_path),
                    cfg,
                    split_for(case),
                )
                save_result(case, scenarios, rows)
            except Exception as exc:
                failed.append((case.case_id, str(exc)))
                print(f"  [FAIL] {exc}")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    _process_one_map,
                    str(case.geometry_path),
                    str(case.wind_path),
                    cfg,
                    split_for(case),
                ): case
                for case in pending
            }
            for future in as_completed(futures):
                case = futures[future]
                try:
                    scenarios, rows = future.result()
                    save_result(case, scenarios, rows)
                except Exception as exc:
                    failed.append((case.case_id, str(exc)))
                    print(f"  [{case.case_id}] FAIL: {exc}")

    if all_csv:
        with summary_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_csv[0]))
            writer.writeheader()
            writer.writerows(all_csv)

    scenario_count = sum(generated_counts)
    print(f"\n{'=' * 60}")
    print(
        f"Done! {time.time() - started:.0f}s  Generated cases: {len(generated_files)}  "
        f"Scenarios: {scenario_count}  Failed: {len(failed)}"
    )
    for case_id, error in failed:
        print(f"  [FAILED] {case_id}: {error}")
    print(f"Next: python 3D/extract_shards.py -i {scenario_dir} -o {out_dir / 'shards'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())



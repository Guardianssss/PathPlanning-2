#!/usr/bin/env python3
"""
3D 数据集生成 v2 — 高多样性 + 场景文件 + 可重提取

流程:
  Step 1 [本脚本]: 精确能耗 A* 教师 → 保存场景文件 (.npz + metadata)
  Step 2 [extract_shards.py]: 读场景文件 → 提取 patch → 导出 shard

Step 2 可在模型结构改变后重新运行, 无需重跑能耗教师。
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
from energy_dijkstra_teacher_3d import (  # noqa: E402
    DistanceAStarTeacher3D,
    EnergyAStarTeacher3D,
)
from planning_common_3d import (  # noqa: E402
    GRID_BOUNDS,
    GRID_RESOLUTION,
    build_cfd_grid_map,
    compute_energy_3d,
)


BATCH_ROOT = PROJECT_ROOT / "3D" / "fluent_batch"
CASE_RE = re.compile(
    r"^building_(?:(?P<family>sparse|normal|dense)_)?(?P<index>\d+)"
    r"(?:__u(?P<speed>[-+]?\d+(?:\.\d+)?))?(?:__.*)?$"
)
FAMILIES = ("legacy", "sparse", "normal", "dense")
SUMMARY_FIELDS = (
    "map", "geometry_id", "mesh_family", "wind_speed_mps", "pair_id",
    "label", "start", "goal", "teacher_energy", "distance_path_energy",
    "energy_saving_ratio", "path_identical", "path_jaccard",
    "path_max_deviation", "quality_class", "split",
)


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


def _scenario_summary_row(scenario: dict, case_id: str | None = None) -> dict:
    """Reconstruct one summary row from the authoritative scenario payload."""
    return {
        "map": case_id or scenario["map_name"],
        "geometry_id": scenario["geometry_id"],
        "mesh_family": scenario["mesh_family"],
        "wind_speed_mps": scenario["wind_speed_mps"],
        "pair_id": scenario["pair_id"],
        "label": scenario["label"],
        "start": str(tuple(scenario["start"])),
        "goal": str(tuple(scenario["goal"])),
        "teacher_energy": f'{scenario["teacher_energy"]:.6f}',
        "distance_path_energy": f'{scenario["distance_path_energy"]:.6f}',
        "energy_saving_ratio": f'{scenario["energy_saving_ratio"]:.8f}',
        "path_identical": scenario["path_identical"],
        "path_jaccard": f'{scenario["path_jaccard"]:.8f}',
        "path_max_deviation": f'{scenario["path_max_deviation"]:.6f}',
        "quality_class": scenario["quality_class"],
        "split": scenario["split"],
    }


def _summary_rows_from_scenario_file(
    scenario_path: Path, expected_case_id: str | None = None
) -> list[dict]:
    """Load summary rows from a scenario file without trusting summary.csv."""
    with np.load(scenario_path, allow_pickle=True) as payload:
        if "scenarios" not in payload:
            raise ValueError(f"{scenario_path} has no 'scenarios' array")
        rows = []
        for raw in payload["scenarios"]:
            scenario = raw.item() if hasattr(raw, "item") else raw
            if not isinstance(scenario, dict):
                raise TypeError(f"Invalid scenario payload in {scenario_path}")
            rows.append(
                _scenario_summary_row(
                    scenario, expected_case_id or scenario_path.stem
                )
            )
    return rows


def _write_summary_csv(summary_path: Path, rows: list[dict]) -> None:
    """Write a deterministic summary atomically to survive interruptions."""
    ordered = sorted(rows, key=lambda row: (str(row["map"]), str(row["pair_id"])))
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)
    temporary.replace(summary_path)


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
    return build_cfd_grid_map(buildings, wind_npy_path)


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
    # The conservative aerodynamic/climb lower bound keeps A* globally exact
    # on the same finite directed graph while avoiding many Dijkstra expansions.
    planner = EnergyAStarTeacher3D(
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


# ── 距离基线与质量分层 ───────────────────────────────────

QUALITY_CLASSES = ("neutral", "weak", "strong")


def run_distance_teacher(map_, start, goal):
    planner = DistanceAStarTeacher3D(
        map_=map_, start=start, goal=goal, diagonal=True,
    )
    raw, info = planner.plan()
    info = dict(info)
    if not info.get("success"):
        return None, float("inf"), False
    return raw, float(info["length"]), True


def classify_quality(
    energy_saving_ratio: float,
    neutral_max_saving: float,
    strong_min_saving: float,
) -> str:
    if energy_saving_ratio < neutral_max_saving:
        return "neutral"
    if energy_saving_ratio < strong_min_saving:
        return "weak"
    return "strong"


def path_quality_metrics(
    teacher_path, distance_path, map_, teacher_energy: float,
    neutral_max_saving: float, strong_min_saving: float,
) -> dict[str, float | bool | str]:
    teacher = np.asarray(teacher_path, dtype=float)
    distance = np.asarray(distance_path, dtype=float)
    distance_energy = compute_energy_3d(distance, map_)
    tolerance = 1e-7 * max(1.0, distance_energy)
    if teacher_energy > distance_energy + tolerance:
        raise RuntimeError(
            "Energy teacher is worse than the distance baseline under the same wind."
        )
    saving = max(0.0, distance_energy - teacher_energy)
    saving_ratio = saving / max(distance_energy, 1e-12)
    teacher_voxels = {tuple(int(round(v)) for v in point[:3]) for point in teacher}
    distance_voxels = {tuple(int(round(v)) for v in point[:3]) for point in distance}
    union = teacher_voxels | distance_voxels
    jaccard = len(teacher_voxels & distance_voxels) / max(1, len(union))
    if len(teacher) and len(distance):
        distances = np.linalg.norm(
            teacher[:, None, :3] - distance[None, :, :3], axis=-1
        )
        max_deviation = float(
            max(np.min(distances, axis=1).max(), np.min(distances, axis=0).max())
        )
    else:
        max_deviation = float("inf")
    return {
        "distance_path_energy": float(distance_energy),
        "energy_saving": float(saving),
        "energy_saving_ratio": float(saving_ratio),
        "path_identical": bool(np.array_equal(teacher, distance)),
        "path_jaccard": float(jaccard),
        "path_max_deviation": max_deviation,
        "teacher_path_length": float(
            np.linalg.norm(np.diff(teacher[:, :3], axis=0), axis=1).sum()
        ),
        "quality_class": classify_quality(
            saving_ratio, neutral_max_saving, strong_min_saving
        ),
    }


def ratio_targets(
    total: int,
    ratios: tuple[float, float, float],
    allocation_key: str | None = None,
) -> dict[str, int]:
    """Integer quotas with deterministic cross-case stochastic rounding."""
    raw = np.asarray(ratios, dtype=float) * total
    counts = np.floor(raw).astype(int)
    remainder = total - int(counts.sum())
    fractions = raw - counts
    if allocation_key is None:
        order = np.argsort(-fractions, kind="stable")
        for index in order[:remainder]:
            counts[index] += 1
    else:
        rng = np.random.RandomState(_stable_case_seed(0, allocation_key))
        available = fractions.copy()
        for _ in range(remainder):
            probabilities = available / available.sum()
            index = int(rng.choice(len(counts), p=probabilities))
            counts[index] += 1
            available[index] = 0.0
    return dict(zip(QUALITY_CLASSES, (int(value) for value in counts), strict=True))


def select_paired_candidates(
    candidates: list[dict[str, dict]],
    case_ids: list[str],
    target: int,
    ratios: tuple[float, float, float],
    policy: str,
) -> list[dict[str, dict]]:
    """Greedily satisfy each wind case's quality quotas with paired endpoints."""
    if policy == "annotate" or len(candidates) <= target:
        return candidates[:target]
    desired = {
        case_id: ratio_targets(target, ratios, allocation_key=case_id)
        for case_id in case_ids
    }
    actual = {
        case_id: {quality: 0 for quality in QUALITY_CLASSES}
        for case_id in case_ids
    }
    remaining = list(candidates)
    selected: list[dict[str, dict]] = []
    while remaining and len(selected) < target:
        def score(candidate: dict[str, dict]) -> tuple[int, float]:
            unmet = 0
            gain = 0.0
            for case_id in case_ids:
                scenario = candidate[case_id]
                quality = str(scenario["quality_class"])
                unmet += int(actual[case_id][quality] < desired[case_id][quality])
                gain += float(scenario["energy_saving_ratio"])
            return unmet, gain

        best_index = max(range(len(remaining)), key=lambda index: score(remaining[index]))
        chosen = remaining.pop(best_index)
        selected.append(chosen)
        for case_id in case_ids:
            actual[case_id][str(chosen[case_id]["quality_class"])] += 1
    return selected


# ── 单建筑多风速处理（可并行） ───────────────────────────

def _process_geometry_group(
    case_payloads: list[dict], cfg: dict, split: str,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]], dict[str, dict[str, int]]]:
    first = case_payloads[0]
    geometry_path = Path(first["geometry_path"])
    with geometry_path.open(encoding="utf-8") as stream:
        buildings = json.load(stream).get("buildings", [])
    if not buildings:
        raise ValueError(f"几何元数据没有建筑：{geometry_path}")

    geometry_id = str(first["geometry_id"])
    family = str(first["family"])
    maps = {
        str(payload["case_id"]): build_map(buildings, Path(payload["wind_path"]))
        for payload in case_payloads
    }
    case_ids = [str(payload["case_id"]) for payload in case_payloads]
    case_seed = _stable_case_seed(cfg["seed"], geometry_id)
    rng = np.random.RandomState(case_seed)
    target = int(cfg["accepted_per_case"])
    effective_quality_policy = (
        "annotate"
        if split != "train" and cfg["quality_stratify_train_only"]
        else cfg["quality_policy"]
    )
    pool_target = (
        target
        if effective_quality_policy == "annotate"
        else max(target, int(math.ceil(target * cfg["candidate_multiplier"])))
    )
    candidates: list[dict[str, dict]] = []
    attempts = 0
    reference_map = maps[case_ids[0]]
    obstacle_maps = {
        case_id: (map_.type_map.data != TYPES.FREE).astype(np.int8)
        for case_id, map_ in maps.items()
    }

    while attempts < cfg["max_tries"] and len(candidates) < pool_target:
        attempts += 1
        sg = generate_sg_pair(reference_map, rng)
        if sg is None:
            continue
        label, start, goal = sg
        distance_path, distance_length, distance_ok = run_distance_teacher(
            reference_map, start, goal
        )
        if not distance_ok:
            continue
        paired: dict[str, dict] = {}
        pair_id = f"{geometry_id}__pair{len(candidates):04d}"
        complete = True
        for payload in case_payloads:
            case_id = str(payload["case_id"])
            map_ = maps[case_id]
            teacher_path, teacher_energy, teacher_ok = run_teacher(map_, start, goal)
            if not teacher_ok:
                complete = False
                break
            metrics = path_quality_metrics(
                teacher_path,
                distance_path,
                map_,
                teacher_energy,
                cfg["neutral_max_saving"],
                cfg["strong_min_saving"],
            )
            paired[case_id] = {
                "map_name": case_id,
                "geometry_id": geometry_id,
                "mesh_family": family,
                "wind_speed_mps": payload["wind_speed"],
                "case_seed": case_seed,
                "pair_id": pair_id,
                "label": label,
                "start": list(start),
                "goal": list(goal),
                "teacher_raw_path": np.asarray(teacher_path, dtype=np.float32),
                "distance_raw_path": np.asarray(distance_path, dtype=np.float32),
                "distance_path_length": float(distance_length),
                "wind_map": map_._dense_wind_3d,
                "obstacle_map": obstacle_maps[case_id],
                "energy_teacher": float(teacher_energy),
                "teacher_energy": float(teacher_energy),
                **metrics,
                "teacher_objective": "pure_uav_energy",
                "teacher_search": "astar_admissible_energy_26_neighbor_grid",
                "teacher_global_optimum_scope": (
                    "finite_directed_26_neighbor_grid_graph"
                ),
                "distance_search": "astar_26_neighbor_grid",
                "split": split,
            }
        if complete:
            candidates.append(paired)

    selected = select_paired_candidates(
        candidates,
        case_ids,
        target,
        tuple(cfg["quality_ratios"]),
        effective_quality_policy,
    )
    scenarios_by_case = {
        case_id: [candidate[case_id] for candidate in selected]
        for case_id in case_ids
    }
    rows_by_case: dict[str, list[dict]] = {}
    quality_counts: dict[str, dict[str, int]] = {}
    for case_id, scenarios in scenarios_by_case.items():
        counts = {quality: 0 for quality in QUALITY_CLASSES}
        rows = []
        for scenario in scenarios:
            counts[str(scenario["quality_class"])] += 1
            rows.append(_scenario_summary_row(scenario, case_id))
        rows_by_case[case_id] = rows
        quality_counts[case_id] = counts
        print(
            f"  [{case_id}] selected={len(scenarios)}/{target}, quality={counts}, "
            f"paired_pool={len(candidates)}, seed={case_seed}"
        )
    return scenarios_by_case, rows_by_case, quality_counts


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
        default=0,
        help="几何模型数量；每个模型保留全部选定风速，0表示全部",
    )
    p.add_argument("--output", default=None)
    p.add_argument(
        "--accepted-per-map",
        "--accepted-per-case",
        dest="accepted_per_map",
        type=int,
        default=8,
        help="每个几何-风速工况接受的场景数",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--max-tries-per-map",
        type=int,
        default=300,
        help="每个建筑生成完整多风速候选组的最大尝试次数",
    )
    p.add_argument(
        "--quality-policy",
        choices=["annotate", "stratified"],
        default="stratified",
        help="仅标注质量，或从候选池按质量比例选择配对场景",
    )
    p.add_argument(
        "--quality-ratios",
        nargs=3,
        type=float,
        metavar=("NEUTRAL", "WEAK", "STRONG"),
        default=[0.25, 0.30, 0.45],
    )
    p.add_argument(
        "--quality-stratify-train-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="仅平衡训练集质量；验证集和测试集保留自然分布",
    )
    p.add_argument("--neutral-max-saving", type=float, default=0.005)
    p.add_argument("--strong-min-saving", type=float, default=0.02)
    p.add_argument(
        "--candidate-multiplier",
        type=float,
        default=2.0,
        help="分层选择前生成的配对候选数倍数；越大越接近目标比例但越耗时",
    )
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
    if args.candidate_multiplier < 1.0:
        raise ValueError("--candidate-multiplier不能小于1")
    if any(value < 0 for value in args.quality_ratios) or not math.isclose(
        sum(args.quality_ratios), 1.0, abs_tol=1e-9
    ):
        raise ValueError("--quality-ratios必须非负且总和为1")
    if not 0 <= args.neutral_max_saving < args.strong_min_saving:
        raise ValueError("质量阈值必须满足0 <= neutral < strong")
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
    train_pool_per_geometry = (
        args.accepted_per_map
        if args.quality_policy == "annotate"
        else int(math.ceil(args.accepted_per_map * args.candidate_multiplier))
    )
    split_counts = {
        split: len([case for case in cases if split_for(case) == split])
        for split in ("train", "val", "test")
    }
    split_geometry_counts = {
        split: len({
            case.geometry_id for case in cases if split_for(case) == split
        })
        for split in ("train", "val", "test")
    }
    planned_energy_runs = split_counts["train"] * train_pool_per_geometry
    planned_distance_runs = split_geometry_counts["train"] * train_pool_per_geometry
    for split in ("val", "test"):
        multiplier = (
            args.accepted_per_map
            if args.quality_stratify_train_only else train_pool_per_geometry
        )
        planned_energy_runs += split_counts[split] * multiplier
        planned_distance_runs += split_geometry_counts[split] * multiplier
    print(
        f"planned selected scenarios={len(cases) * args.accepted_per_map}, "
        f"train paired candidates/geometry={train_pool_per_geometry}, "
        f"planned energy teacher runs={planned_energy_runs}, "
        f"distance baseline runs={planned_distance_runs}"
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
        "schema_version": 4,
        "stage": "scenario_generation",
        "dataset": "scenarios_3d",
        "grid_bounds": GRID_BOUNDS,
        "grid_shape": [100, 100, 100],
        "grid_resolution_m": GRID_RESOLUTION,
        "grid_max_bounds_exclusive": True,
        "teacher_objective": "pure_uav_energy",
        "teacher_search": "astar_admissible_energy_26_neighbor_grid",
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
        "paired_wind_endpoints": True,
        "distance_baseline": "astar_26_neighbor_grid",
        "quality_policy": args.quality_policy,
        "quality_stratify_train_only": args.quality_stratify_train_only,
        "quality_classes": list(QUALITY_CLASSES),
        "quality_ratios": dict(zip(QUALITY_CLASSES, args.quality_ratios, strict=True)),
        "neutral_max_energy_saving_ratio": args.neutral_max_saving,
        "strong_min_energy_saving_ratio": args.strong_min_saving,
        "candidate_multiplier": args.candidate_multiplier,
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
        "accepted_per_case": args.accepted_per_map,
        "max_tries": args.max_tries_per_map,
        "seed": args.seed,
        "quality_policy": args.quality_policy,
        "quality_stratify_train_only": args.quality_stratify_train_only,
        "quality_ratios": args.quality_ratios,
        "neutral_max_saving": args.neutral_max_saving,
        "strong_min_saving": args.strong_min_saving,
        "candidate_multiplier": args.candidate_multiplier,
    }
    cases_by_geometry: dict[str, list[DatasetCase]] = {}
    for case in cases:
        cases_by_geometry.setdefault(case.geometry_id, []).append(case)
    pending_case_ids: set[str] = set()
    all_csv: list[dict] = []
    skipped = 0
    for case in cases:
        scenario_path = scenario_dir / f"{case.case_id}.npz"
        if args.skip_existing and scenario_path.is_file():
            try:
                rows = _summary_rows_from_scenario_file(
                    scenario_path, expected_case_id=case.case_id
                )
                if len(rows) != args.accepted_per_map:
                    raise ValueError(
                        f"expected {args.accepted_per_map} scenarios, found {len(rows)}"
                    )
                expected_split = split_for(case)
                if any(
                    row["geometry_id"] != case.geometry_id
                    or row["mesh_family"] != case.family
                    or (
                        case.wind_speed is not None
                        and float(row["wind_speed_mps"]) != float(case.wind_speed)
                    )
                    or row["split"] != expected_split
                    for row in rows
                ):
                    raise ValueError("saved scenarios do not match the current manifest")
            except Exception as exc:
                print(f"  [{case.case_id}] existing file will be regenerated: {exc}")
                pending_case_ids.add(case.case_id)
            else:
                all_csv.extend(rows)
                skipped += 1
        else:
            pending_case_ids.add(case.case_id)
    pending_groups = [
        sorted(group, key=lambda case: case.wind_speed or -1.0)
        for group in cases_by_geometry.values()
        if any(case.case_id in pending_case_ids for case in group)
    ]

    print(f"Output: {out_dir}")
    print(
        f"Pending geometries={len(pending_groups)}, "
        f"pending cases={len(pending_case_ids)}, skipped_existing={skipped}"
    )
    started = time.time()
    summary_path = out_dir / "summary.csv"
    generated_files: list[Path] = []
    generated_counts: list[int] = []
    failed: list[tuple[str, str]] = []
    generated_quality = {quality: 0 for quality in QUALITY_CLASSES}

    def group_payload(group: list[DatasetCase]) -> list[dict]:
        return [
            {
                "geometry_path": str(case.geometry_path),
                "wind_path": str(case.wind_path),
                "case_id": case.case_id,
                "geometry_id": case.geometry_id,
                "family": case.family,
                "wind_speed": case.wind_speed,
            }
            for case in group
        ]

    def save_group(result) -> None:
        scenarios_by_case, rows_by_case, quality_counts = result
        for case_id, scenarios in scenarios_by_case.items():
            if case_id not in pending_case_ids:
                continue
            all_csv[:] = [row for row in all_csv if row.get("map") != case_id]
            all_csv.extend(rows_by_case[case_id])
            if not scenarios:
                continue
            scenario_path = scenario_dir / f"{case_id}.npz"
            np.savez_compressed(
                scenario_path, scenarios=np.asarray(scenarios, dtype=object)
            )
            generated_files.append(scenario_path)
            generated_counts.append(len(scenarios))
            for quality, count in quality_counts[case_id].items():
                generated_quality[quality] += count
            print(f"  Saved {scenario_path.name} ({len(scenarios)} scenarios)")

    if args.workers == 1:
        for position, group in enumerate(pending_groups, 1):
            geometry_id = group[0].geometry_id
            print(f"\n[{position}/{len(pending_groups)}] {geometry_id}")
            try:
                save_group(
                    _process_geometry_group(
                        group_payload(group), cfg, split_for(group[0])
                    )
                )
            except Exception as exc:
                failed.append((geometry_id, str(exc)))
                print(f"  [FAIL] {exc}")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    _process_geometry_group,
                    group_payload(group),
                    cfg,
                    split_for(group[0]),
                ): group[0].geometry_id
                for group in pending_groups
            }
            for future in as_completed(futures):
                geometry_id = futures[future]
                try:
                    save_group(future.result())
                except Exception as exc:
                    failed.append((geometry_id, str(exc)))
                    print(f"  [{geometry_id}] FAIL: {exc}")

    if all_csv:
        _write_summary_csv(summary_path, all_csv)

    quality_distribution: dict[str, dict[str, int]] = {}
    for row in all_csv:
        quality = row.get("quality_class")
        if quality not in QUALITY_CLASSES:
            continue
        key = f'{row.get("split", "unknown")}:{row.get("mesh_family", "unknown")}:u{row.get("wind_speed_mps", "unknown")}'
        bucket = quality_distribution.setdefault(
            key, {name: 0 for name in QUALITY_CLASSES}
        )
        bucket[str(quality)] += 1
    (out_dir / "quality_distribution.json").write_text(
        json.dumps(quality_distribution, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    scenario_count = sum(generated_counts)
    print(f"\n{'=' * 60}")
    print(
        f"Done! {time.time() - started:.0f}s  Generated cases: {len(generated_files)}  "
        f"Scenarios: {scenario_count}  Quality: {generated_quality}  "
        f"Failed: {len(failed)}"
    )
    for case_id, error in failed:
        print(f"  [FAILED] {case_id}: {error}")
    print(f"Next: python 3D/extract_shards.py -i {scenario_dir} -o {out_dir / 'shards'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())



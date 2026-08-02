"""批量把 Fluent 速度场映射到规则 3D Grid。

默认目标区域为 X=[155, 255)、Y=[0, 100)、Z=[155, 255)，分辨率为
1 m，因此输出形状为 ``(100, 100, 100, 3)``。数组索引 ``[i, j, k]``
对应模型坐标 ``(155+i, j, 155+k)``；上界不作为独立格点采样。

程序支持三种插值方法：

``linear``
    三维 Delaunay 重心线性插值。按建筑模型分组后，同一网格的多个风速工况
    复用单元编号和重心权重，适合需要严格线性插值的正式数据。
``idw``
    KDTree 邻点反距离加权。速度远快于三维 Delaunay，适合通过误差验证后的
    大规模映射。
``nearest``
    最近邻，仅建议用于快速检查。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError, cKDTree


CASE_RE = re.compile(
    r"^building_(?:(?P<family>sparse|normal|dense)_)?(?P<index>\d+)"
    r"(?:__u(?P<speed>[-+]?\d+(?:\.\d+)?))?(?:__.*)?$"
)
FAMILIES = ("legacy", "sparse", "normal", "dense")


@dataclass(frozen=True)
class DomainBounds:
    """模型坐标系中的目标区域，最大边界采用半开区间。"""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def spans(self) -> tuple[float, float, float]:
        return (
            self.x_max - self.x_min,
            self.y_max - self.y_min,
            self.z_max - self.z_min,
        )

    def validate(self) -> None:
        if any(not math.isfinite(value) for value in self.__dict__.values()):
            raise ValueError("目标区域边界必须是有限数")
        if any(span <= 0 for span in self.spans()):
            raise ValueError("目标区域各方向最大值必须大于最小值")


@dataclass(frozen=True)
class InterpolationConfig:
    """插值、输出和元数据配置。"""

    bounds: DomainBounds
    grid_size: int | None = 100
    resolution: float | None = None
    metadata_dirs: tuple[Path, ...] = ()
    save_npz: bool = False
    method: str = "linear"
    neighbors: int = 4
    idw_power: float = 2.0
    source_padding: float = 5.0
    output_dtype: str = "float32"
    query_workers: int = -1
    chunk_size: int = 200_000

    def validate(self) -> None:
        self.bounds.validate()
        if self.resolution is not None and self.resolution <= 0:
            raise ValueError("--resolution 必须大于0")
        if self.resolution is None and (self.grid_size is None or self.grid_size <= 0):
            raise ValueError("--grid-size 必须大于0")
        if self.method not in {"linear", "idw", "nearest"}:
            raise ValueError(f"未知插值方法：{self.method}")
        if self.neighbors <= 0:
            raise ValueError("--neighbors 必须大于0")
        if self.idw_power <= 0:
            raise ValueError("--idw-power 必须大于0")
        if self.source_padding < 0:
            raise ValueError("--source-padding 不能为负数")
        if self.output_dtype not in {"float32", "float64"}:
            raise ValueError("输出类型只支持 float32 或 float64")
        if self.chunk_size <= 0:
            raise ValueError("--chunk-size 必须大于0")


@dataclass(frozen=True)
class Building:
    x: float
    z: float
    width: float
    depth: float
    height: float


@dataclass(frozen=True)
class CaseFile:
    path: Path
    geometry_id: str
    family: str
    index: int
    wind_speed: float | None


@dataclass
class SpatialPlan:
    """从固定源坐标到固定目标坐标的可复用空间映射。"""

    method: str
    target_shape: tuple[int, int, int]
    indices: np.ndarray
    weights: np.ndarray | None = None
    fallback_indices: np.ndarray | None = None

    def apply(self, velocities: np.ndarray, dtype: str) -> np.ndarray:
        output_type = np.dtype(dtype)
        count = int(np.prod(self.target_shape))
        output = np.empty((count, 3), dtype=output_type)

        if self.method == "nearest":
            output[:] = velocities[self.indices].astype(output_type, copy=False)
        elif self.method == "idw":
            assert self.weights is not None
            gathered = velocities[self.indices]
            output[:] = np.einsum(
                "nk,nkc->nc", self.weights, gathered, optimize=True
            ).astype(output_type, copy=False)
        else:
            assert self.weights is not None
            valid = self.indices[:, 0] >= 0
            output[valid] = np.einsum(
                "nk,nkc->nc",
                self.weights[valid],
                velocities[self.indices[valid]],
                optimize=True,
            ).astype(output_type, copy=False)
            if np.any(~valid):
                if self.fallback_indices is None:
                    output[~valid] = np.nan
                else:
                    output[~valid] = velocities[self.fallback_indices].astype(
                        output_type, copy=False
                    )

        return output.reshape((*self.target_shape, 3))


def _detect_csv_format(columns: Iterable[Any]) -> tuple[list[Any], list[Any]]:
    """根据列名识别坐标列和速度列。"""
    columns = list(columns)
    col_map = {str(column).strip().lower(): column for column in columns}

    if all(name in col_map for name in ("x", "y", "z", "vx", "vy", "vz")):
        return (
            [col_map[name] for name in ("x", "y", "z")],
            [col_map[name] for name in ("vx", "vy", "vz")],
        )
    required = (
        "x-coordinate",
        "y-coordinate",
        "z-coordinate",
        "x-velocity",
        "y-velocity",
        "z-velocity",
    )
    if all(name in col_map for name in required):
        return (
            [col_map[name] for name in required[:3]],
            [col_map[name] for name in required[3:]],
        )
    if len(columns) == 6:
        return columns[:3], columns[3:]
    if len(columns) == 7:
        return columns[1:4], columns[4:7]
    raise ValueError(f"无法识别CSV列：{columns}")


def _read_csv_velocity(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """只读取所需的六个数值列，返回坐标和速度。"""
    try:
        with csv_path.open("r", encoding="utf-8", errors="replace") as stream:
            first_line = stream.readline()
        separator = "," if "," in first_line else r"\s+"
        header = pd.read_csv(csv_path, sep=separator, nrows=0)
        coord_cols, velocity_cols = _detect_csv_format(header.columns)
        selected = list(dict.fromkeys([*coord_cols, *velocity_cols]))
        frame = pd.read_csv(
            csv_path,
            sep=separator,
            usecols=selected,
            dtype={column: np.float64 for column in selected},
        )
    except Exception as exc:
        raise ValueError(f"CSV读取失败：{csv_path.name}: {exc}") from exc

    coords = frame[coord_cols].to_numpy(dtype=np.float64, copy=False)
    velocities = frame[velocity_cols].to_numpy(dtype=np.float64, copy=False)
    finite = np.isfinite(coords).all(axis=1) & np.isfinite(velocities).all(axis=1)
    if not np.all(finite):
        coords = coords[finite]
        velocities = velocities[finite]
    if len(coords) < 4:
        raise ValueError(f"有效CFD数据点不足：{csv_path.name}: {len(coords)}")
    return coords, velocities


def _compute_grid_dimensions(
    bounds: DomainBounds,
    grid_size: int | None,
    resolution: float | None,
) -> tuple[int, int, int]:
    """计算半开区间内的格点数；resolution优先于grid_size。"""
    bounds.validate()
    if resolution is None:
        if grid_size is None or grid_size <= 0:
            raise ValueError("必须指定正数grid_size或resolution")
        return grid_size, grid_size, grid_size
    if resolution <= 0:
        raise ValueError("resolution必须大于0")

    dimensions: list[int] = []
    for span in bounds.spans():
        exact = span / resolution
        rounded = round(exact)
        if not math.isclose(exact, rounded, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"边长 {span:g} m 不能被分辨率 {resolution:g} m 整除"
            )
        dimensions.append(int(rounded))
    return tuple(dimensions)  # type: ignore[return-value]


def _build_target_grid(
    bounds: DomainBounds,
    grid_size: int | None,
    resolution: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """创建半开区间格点轴和展平目标坐标，避免三个大型meshgrid副本。"""
    nx, ny, nz = _compute_grid_dimensions(bounds, grid_size, resolution)
    if resolution is None:
        dx, dy, dz = (
            span / size for span, size in zip(bounds.spans(), (nx, ny, nz), strict=True)
        )
    else:
        dx = dy = dz = resolution

    xi = bounds.x_min + np.arange(nx, dtype=np.float64) * dx
    yi = bounds.y_min + np.arange(ny, dtype=np.float64) * dy
    zi = bounds.z_min + np.arange(nz, dtype=np.float64) * dz

    targets = np.empty((nx * ny * nz, 3), dtype=np.float64)
    targets[:, 0] = np.repeat(xi, ny * nz)
    targets[:, 1] = np.tile(np.repeat(yi, nz), nx)
    targets[:, 2] = np.tile(zi, nx * ny)
    return xi, yi, zi, targets


def _crop_source(
    coords: np.ndarray,
    velocities: np.ndarray,
    bounds: DomainBounds,
    padding: float,
) -> tuple[np.ndarray, np.ndarray]:
    """仅保留目标区域及外侧缓冲区中的CFD点。"""
    mask = (
        (coords[:, 0] >= bounds.x_min - padding)
        & (coords[:, 0] <= bounds.x_max + padding)
        & (coords[:, 1] >= bounds.y_min - padding)
        & (coords[:, 1] <= bounds.y_max + padding)
        & (coords[:, 2] >= bounds.z_min - padding)
        & (coords[:, 2] <= bounds.z_max + padding)
    )
    cropped_coords = np.ascontiguousarray(coords[mask])
    cropped_velocities = np.ascontiguousarray(velocities[mask])
    if len(cropped_coords) < 4:
        raise ValueError(
            f"目标区域外扩 {padding:g} m 后只有 {len(cropped_coords)} 个CFD点"
        )
    return cropped_coords, cropped_velocities


def _build_linear_plan(
    coords: np.ndarray,
    targets: np.ndarray,
    target_shape: tuple[int, int, int],
    chunk_size: int,
    query_workers: int,
) -> SpatialPlan:
    """建立Delaunay映射并缓存目标点的顶点与重心权重。"""
    try:
        triangulation = Delaunay(coords)
    except QhullError as exc:
        raise ValueError(f"Delaunay构建失败：{exc}") from exc

    count = len(targets)
    vertices = np.full((count, 4), -1, dtype=np.int32)
    weights = np.zeros((count, 4), dtype=np.float32)

    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        target_chunk = targets[start:stop]
        simplex = triangulation.find_simplex(target_chunk)
        valid_local = simplex >= 0
        if not np.any(valid_local):
            continue
        simplex_valid = simplex[valid_local]
        transform = triangulation.transform[simplex_valid]
        delta = target_chunk[valid_local] - transform[:, 3, :]
        first_three = np.einsum("nij,nj->ni", transform[:, :3, :], delta)
        barycentric = np.column_stack((first_three, 1.0 - first_three.sum(axis=1)))
        positions = start + np.flatnonzero(valid_local)
        vertices[positions] = triangulation.simplices[simplex_valid].astype(
            np.int32, copy=False
        )
        weights[positions] = barycentric.astype(np.float32, copy=False)

    outside = vertices[:, 0] < 0
    fallback_indices = None
    if np.any(outside):
        tree = cKDTree(coords)
        fallback_indices = tree.query(
            targets[outside], k=1, workers=query_workers
        )[1].astype(np.int32, copy=False)
    return SpatialPlan(
        method="linear",
        target_shape=target_shape,
        indices=vertices,
        weights=weights,
        fallback_indices=fallback_indices,
    )


def _build_tree_plan(
    coords: np.ndarray,
    targets: np.ndarray,
    target_shape: tuple[int, int, int],
    method: str,
    neighbors: int,
    power: float,
    chunk_size: int,
    query_workers: int,
) -> SpatialPlan:
    """建立可复用的最近邻或IDW映射。"""
    tree = cKDTree(coords)
    if method == "nearest":
        indices = np.empty(len(targets), dtype=np.int32)
        for start in range(0, len(targets), chunk_size):
            stop = min(start + chunk_size, len(targets))
            indices[start:stop] = tree.query(
                targets[start:stop], k=1, workers=query_workers
            )[1]
        return SpatialPlan(method, target_shape, indices)

    k = min(neighbors, len(coords))
    indices = np.empty((len(targets), k), dtype=np.int32)
    weights = np.empty((len(targets), k), dtype=np.float32)
    for start in range(0, len(targets), chunk_size):
        stop = min(start + chunk_size, len(targets))
        distances, found = tree.query(
            targets[start:stop], k=k, workers=query_workers
        )
        if k == 1:
            distances = distances[:, None]
            found = found[:, None]
        exact = distances <= np.finfo(np.float64).eps
        raw = np.zeros_like(distances, dtype=np.float64)
        rows_with_exact = exact.any(axis=1)
        if np.any(rows_with_exact):
            raw[rows_with_exact] = exact[rows_with_exact] / exact[rows_with_exact].sum(
                axis=1, keepdims=True
            )
        normal = ~rows_with_exact
        if np.any(normal):
            raw[normal] = np.power(distances[normal], -power)
            raw[normal] /= raw[normal].sum(axis=1, keepdims=True)
        indices[start:stop] = found.astype(np.int32, copy=False)
        weights[start:stop] = raw.astype(np.float32, copy=False)
    return SpatialPlan(method, target_shape, indices, weights)


def _build_spatial_plan(
    coords: np.ndarray,
    targets: np.ndarray,
    target_shape: tuple[int, int, int],
    config: InterpolationConfig,
) -> SpatialPlan:
    if config.method == "linear":
        return _build_linear_plan(
            coords, targets, target_shape, config.chunk_size, config.query_workers
        )
    return _build_tree_plan(
        coords,
        targets,
        target_shape,
        config.method,
        config.neighbors,
        config.idw_power,
        config.chunk_size,
        config.query_workers,
    )


def _parse_case(csv_path: Path) -> CaseFile | None:
    match = CASE_RE.match(csv_path.stem)
    if match is None:
        return None
    family = match.group("family") or "legacy"
    geometry_id = csv_path.stem.split("__", 1)[0]
    speed_text = match.group("speed")
    return CaseFile(
        path=csv_path,
        geometry_id=geometry_id,
        family=family,
        index=int(match.group("index")),
        wind_speed=float(speed_text) if speed_text is not None else None,
    )


def _metadata_candidates(case: CaseFile, config: InterpolationConfig) -> list[Path]:
    candidates: list[Path] = []
    for directory in config.metadata_dirs:
        candidates.append(directory / f"{case.geometry_id}.json")

    batch_dir = case.path.parent.parent
    candidates.append(case.path.parent / f"{case.geometry_id}.json")
    if case.family == "legacy":
        candidates.append(batch_dir / "geometry" / f"{case.geometry_id}.json")
    else:
        candidates.append(
            batch_dir / f"geometry_{case.family}" / f"{case.geometry_id}.json"
        )
    candidates.append(batch_dir / "geometry" / f"{case.geometry_id}.json")
    return list(dict.fromkeys(candidates))


def _load_metadata_buildings(
    case: CaseFile,
    config: InterpolationConfig,
) -> tuple[list[Building] | None, Path | None]:
    """使用精确geometry_id查找元数据，避免前缀误匹配。"""
    for json_path in _metadata_candidates(case, config):
        if not json_path.is_file():
            continue
        try:
            metadata: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
            raw_buildings = metadata.get("buildings")
            if raw_buildings is not None:
                return [Building(**item) for item in raw_buildings], json_path
        except Exception as exc:
            raise ValueError(f"元数据读取失败：{json_path}: {exc}") from exc
    return None, None


def _build_obstacle_mask(
    buildings: list[Building] | None,
    xi: np.ndarray,
    yi: np.ndarray,
    zi: np.ndarray,
) -> np.ndarray:
    """在模型坐标采样点上标记建筑内部。"""
    mask = np.zeros((len(xi), len(yi), len(zi)), dtype=bool)
    if not buildings:
        return mask
    x_col = xi[:, None, None]
    y_col = yi[None, :, None]
    z_col = zi[None, None, :]
    for building in buildings:
        mask |= (
            (np.abs(x_col - building.x) <= building.width / 2.0)
            & (y_col >= 0.0)
            & (y_col <= building.height)
            & (np.abs(z_col - building.z) <= building.depth / 2.0)
        )
    return mask


def _qc_usable(csv_path: Path, policy: str) -> tuple[bool, str | None]:
    if policy == "all":
        return True, None
    qc_path = csv_path.parent / "qc" / f"{csv_path.stem}.json"
    if not qc_path.is_file():
        return False, "missing_qc"
    try:
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
    except Exception:
        return False, "invalid_qc"
    if policy == "passed":
        return qc.get("status") == "passed", "qc_not_passed"

    export = qc.get("export", {})
    mass = qc.get("mass_balance", {})
    residual = qc.get("residual_history", {})
    final = residual.get("final") or {}
    values = final.get("residuals") or {}
    threshold = float(residual.get("threshold", 1e-3))
    velocity_ok = all(
        isinstance(values.get(name), (int, float)) and values[name] <= threshold
        for name in ("x_velocity", "y_velocity", "z_velocity")
    )
    mass_limit = float(
        qc.get("quality_control", {})
        .get("thresholds", {})
        .get("max_relative_mass_imbalance", 0.01)
    )
    usable = (
        export.get("row_count", 0) > 0
        and export.get("finite_fraction") == 1.0
        and mass.get("available") is True
        and isinstance(mass.get("relative_error"), (int, float))
        and mass["relative_error"] <= mass_limit
        and residual.get("available") is True
        and velocity_ok
    )
    return usable, None if usable else "velocity_qc_not_usable"


def _save_result(
    output_npy: Path,
    wind: np.ndarray,
    mask: np.ndarray,
    xi: np.ndarray,
    yi: np.ndarray,
    zi: np.ndarray,
    save_npz: bool,
) -> None:
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_npy, wind)
    if save_npz:
        np.savez_compressed(
            output_npy.with_suffix(".npz"),
            wind=wind,
            mask=mask,
            xi=xi,
            yi=yi,
            zi=zi,
        )


def map_velocity_group(
    cases: list[CaseFile],
    output_dir: Path,
    config: InterpolationConfig,
    skip_existing: bool = False,
) -> list[tuple[str, bool, str | None, float]]:
    """映射同一建筑网格的多个风速工况，并复用空间映射。"""
    if not cases:
        return []
    config.validate()
    xi, yi, zi, targets = _build_target_grid(
        config.bounds, config.grid_size, config.resolution
    )
    target_shape = (len(xi), len(yi), len(zi))
    pending = [
        case
        for case in cases
        if not (
            skip_existing
            and (output_dir / f"{case.path.stem}.npy").is_file()
            and (
                not config.save_npz
                or (output_dir / f"{case.path.stem}.npz").is_file()
            )
        )
    ]
    skipped = [case for case in cases if case not in pending]
    results = [(case.path.name, True, "skipped_existing", 0.0) for case in skipped]
    if not pending:
        return results

    first_coords, first_velocities = _read_csv_velocity(pending[0].path)
    source_coords, first_velocities = _crop_source(
        first_coords, first_velocities, config.bounds, config.source_padding
    )
    started = time.perf_counter()
    plan = _build_spatial_plan(source_coords, targets, target_shape, config)
    plan_seconds = time.perf_counter() - started

    buildings, metadata_path = _load_metadata_buildings(pending[0], config)
    obstacle_mask = _build_obstacle_mask(buildings, xi, yi, zi)
    if metadata_path is None:
        print(f"  [WARN] {pending[0].geometry_id} 未找到建筑元数据，mask为空")
    else:
        print(
            f"  metadata={metadata_path.parent.name}/{metadata_path.name}, "
            f"buildings={len(buildings or [])}, obstacle_cells={obstacle_mask.sum()}"
        )
    print(
        f"  source={len(first_coords)} -> cropped={len(source_coords)}, "
        f"target={len(targets)}, {config.method} plan={plan_seconds:.2f}s"
    )

    for position, case in enumerate(pending):
        case_started = time.perf_counter()
        try:
            if position == 0:
                velocities = first_velocities
            else:
                coords, velocities = _read_csv_velocity(case.path)
                coords, velocities = _crop_source(
                    coords, velocities, config.bounds, config.source_padding
                )
                if coords.shape != source_coords.shape or not np.array_equal(
                    coords, source_coords
                ):
                    raise ValueError(
                        "同一geometry_id的CSV坐标不一致，不能安全复用空间映射"
                    )
            wind = plan.apply(velocities, config.output_dtype)
            wind[obstacle_mask] = np.nan
            output_npy = output_dir / f"{case.path.stem}.npy"
            _save_result(output_npy, wind, obstacle_mask, xi, yi, zi, config.save_npz)
            valid_speed = np.linalg.norm(wind, axis=-1)
            finite_speed = valid_speed[np.isfinite(valid_speed)]
            speed_text = (
                f"speed={finite_speed.min():.3f}..{finite_speed.max():.3f}m/s"
                if finite_speed.size
                else "speed=no_valid_cells"
            )
            elapsed = time.perf_counter() - case_started
            print(f"  [OK] {case.path.stem}: {elapsed:.2f}s, {speed_text}")
            results.append((case.path.name, True, None, elapsed))
        except Exception as exc:
            results.append((case.path.name, False, str(exc), time.perf_counter() - case_started))
    return results


def map_velocity_to_grid(
    csv_path: Path,
    output_npy: Path,
    config: InterpolationConfig,
) -> bool:
    """兼容原单文件API。"""
    case = _parse_case(csv_path)
    if case is None:
        raise ValueError(f"无法解析工况文件名：{csv_path.name}")
    result = map_velocity_group([case], output_npy.parent, config)
    generated = output_npy.parent / f"{csv_path.stem}.npy"
    if generated != output_npy and generated.is_file():
        generated.replace(output_npy)
    return bool(result and result[0][1])


def _group_worker(
    task: tuple[list[CaseFile], Path, InterpolationConfig, bool]
) -> list[tuple[str, bool, str | None, float]]:
    cases, output_dir, config, skip_existing = task
    try:
        return map_velocity_group(cases, output_dir, config, skip_existing)
    except Exception as exc:
        return [(case.path.name, False, str(exc), 0.0) for case in cases]


def _select_cases(
    csv_dir: Path,
    families: list[str],
    start_index: int | None,
    end_index: int | None,
    wind_speeds: list[float] | None,
    qc_policy: str,
) -> tuple[list[CaseFile], dict[str, int]]:
    selected_families = set(FAMILIES if "all" in families else families)
    counters = {
        "csv": 0,
        "unrecognized": 0,
        "family": 0,
        "index": 0,
        "wind_speed": 0,
        "qc": 0,
        "selected": 0,
    }
    selected: list[CaseFile] = []
    for csv_path in sorted(csv_dir.glob("*.csv")):
        counters["csv"] += 1
        case = _parse_case(csv_path)
        if case is None:
            counters["unrecognized"] += 1
            continue
        if case.family not in selected_families:
            counters["family"] += 1
            continue
        if start_index is not None and case.index < start_index:
            counters["index"] += 1
            continue
        if end_index is not None and case.index > end_index:
            counters["index"] += 1
            continue
        if wind_speeds is not None and (
            case.wind_speed is None
            or not any(math.isclose(case.wind_speed, speed) for speed in wind_speeds)
        ):
            counters["wind_speed"] += 1
            continue
        usable, _ = _qc_usable(csv_path, qc_policy)
        if not usable:
            counters["qc"] += 1
            continue
        selected.append(case)
    counters["selected"] = len(selected)
    return selected, counters


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="批量映射Fluent速度场到100x100x100规则Grid")
    parser.add_argument("--csv-dir", default="3D/fluent_batch/results")
    parser.add_argument("--output-dir", default="3D/fluent_batch/wind_fields")
    parser.add_argument(
        "--metadata-dir",
        action="append",
        default=[],
        help="额外元数据目录，可重复；默认自动搜索geometry及geometry_<family>",
    )
    parser.add_argument("--grid-size", type=int, default=100)
    parser.add_argument(
        "--resolution",
        type=float,
        help="格点间距(m)，指定后优先于--grid-size，并按半开边界计算形状",
    )
    parser.add_argument("--x-bounds", nargs=2, type=float, default=[155.0, 255.0])
    parser.add_argument("--y-bounds", nargs=2, type=float, default=[0.0, 100.0])
    parser.add_argument("--z-bounds", nargs=2, type=float, default=[155.0, 255.0])
    parser.add_argument("--method", choices=["linear", "idw", "nearest"], default="linear")
    parser.add_argument("--neighbors", type=int, default=4, help="IDW邻点数")
    parser.add_argument("--idw-power", type=float, default=2.0)
    parser.add_argument("--source-padding", type=float, default=5.0)
    parser.add_argument("--chunk-size", type=int, default=200_000)
    parser.add_argument(
        "--query-workers",
        type=int,
        default=-1,
        help="KDTree内部线程数，-1使用全部逻辑核",
    )
    parser.add_argument("--output-dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--save-npz", action="store_true", help="额外保存含mask和坐标的压缩NPZ")
    parser.add_argument("--no-npz", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=1, help="建筑组并行进程数")
    parser.add_argument(
        "--mesh-family",
        nargs="+",
        choices=["all", *FAMILIES],
        default=["all"],
    )
    parser.add_argument("--start-index", type=int)
    parser.add_argument("--end-index", type=int)
    parser.add_argument("--wind-speeds", nargs="+", type=float)
    parser.add_argument(
        "--qc-policy",
        choices=["all", "passed", "velocity-usable"],
        default="all",
        help="velocity-usable只要求导出、质量守恒和三项速度残差通过",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if "all" in args.mesh_family and len(args.mesh_family) > 1:
        raise ValueError("--mesh-family all不能与其他类别组合")
    if args.workers <= 0:
        raise ValueError("--workers必须大于0")
    if args.start_index is not None and args.end_index is not None:
        if args.start_index > args.end_index:
            raise ValueError("--start-index不能大于--end-index")

    config = InterpolationConfig(
        bounds=DomainBounds(
            args.x_bounds[0],
            args.x_bounds[1],
            args.y_bounds[0],
            args.y_bounds[1],
            args.z_bounds[0],
            args.z_bounds[1],
        ),
        grid_size=args.grid_size,
        resolution=args.resolution,
        metadata_dirs=tuple(Path(path) for path in args.metadata_dir),
        save_npz=args.save_npz and not args.no_npz,
        method=args.method,
        neighbors=args.neighbors,
        idw_power=args.idw_power,
        source_padding=args.source_padding,
        output_dtype=args.output_dtype,
        query_workers=args.query_workers,
        chunk_size=args.chunk_size,
    )
    config.validate()

    csv_dir = Path(args.csv_dir)
    output_dir = Path(args.output_dir)
    if not csv_dir.is_dir():
        raise FileNotFoundError(f"CSV目录不存在：{csv_dir}")
    cases, counters = _select_cases(
        csv_dir,
        args.mesh_family,
        args.start_index,
        args.end_index,
        args.wind_speeds,
        args.qc_policy,
    )
    groups: dict[str, list[CaseFile]] = {}
    for case in cases:
        groups.setdefault(case.geometry_id, []).append(case)

    nx, ny, nz = _compute_grid_dimensions(
        config.bounds, config.grid_size, config.resolution
    )
    print(f"inventory={counters}")
    print(
        f"selected={len(cases)} case(s), geometry_groups={len(groups)}, "
        f"grid={nx}x{ny}x{nz}, method={config.method}, dtype={config.output_dtype}"
    )
    print(
        f"bounds: X=[{config.bounds.x_min:g},{config.bounds.x_max:g}), "
        f"Y=[{config.bounds.y_min:g},{config.bounds.y_max:g}), "
        f"Z=[{config.bounds.z_min:g},{config.bounds.z_max:g})"
    )
    if not cases or args.plan_only:
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (group, output_dir, config, args.skip_existing)
        for _, group in sorted(groups.items())
    ]
    started = time.perf_counter()
    results: list[tuple[str, bool, str | None, float]] = []
    if args.workers == 1:
        for index, task in enumerate(tasks, 1):
            print(f"[{index}/{len(tasks)}] {task[0][0].geometry_id} ({len(task[0])} case(s))")
            results.extend(_group_worker(task))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_group_worker, task): task[0][0].geometry_id for task in tasks}
            for future in as_completed(futures):
                geometry_id = futures[future]
                group_results = future.result()
                print(f"[DONE] {geometry_id}: {sum(item[1] for item in group_results)}/{len(group_results)}")
                results.extend(group_results)

    failed = [item for item in results if not item[1]]
    skipped = sum(item[2] == "skipped_existing" for item in results)
    print(
        f"complete: success={len(results) - len(failed) - skipped}, "
        f"skipped={skipped}, failed={len(failed)}, elapsed={time.perf_counter() - started:.1f}s"
    )
    for filename, _, error, _ in failed:
        print(f"  [FAILED] {filename}: {error}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

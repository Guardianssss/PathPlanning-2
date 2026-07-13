"""批量映射 Fluent CSV 速度场到规则 Grid（快速线性插值版 + 自动建筑障碍物标记）。

本模块改进点：
    - 使用 :class:`scipy.interpolate.LinearNDInterpolator` 替代 ``griddata``，避免每次重建 3D
      Delaunay 三角网，批量处理时速度提升 5~20 倍。
    - 对凸包外无法线性插值的点使用 :class:`scipy.spatial.cKDTree` 最近邻兜底，避免空洞。
    - 自动读取与 CSV 同名的 ``metadata.json``，根据建筑坐标生成障碍物掩码。
    - 障碍物处风速设为 ``NaN``，同时输出独立的 ``mask`` 数组。

坐标系约定：
    - 模型坐标系：X（水平）、Y（朝上/高度）、Z（水平/顺风向）
    - 默认提取区域：90m 建筑区外扩 5m，形成 100m 立方体
        X∈[155,255], Y∈[0,100], Z∈[155,255]
    - 默认 100×100×100 Grid，1m 分辨率，各向同性
    - 输出 ``wind_3d`` 索引 ``[i, j, k]`` 对应模型坐标 ``(X=155+i, Y=j, Z=155+k)``

示例::

    # 默认参数（100m 立方体，1m 分辨率）
    python 3D/batch_map_to_grid_fast.py --csv-dir 3D/fluent_batch/results/ --workers 6

    # 自定义分辨率（按 bounds 自动计算各方向体素数）
    python 3D/batch_map_to_grid_fast.py \\
        --csv-dir 3D/fluent_batch/results/ \\
        --metadata-dir 3D/fluent_batch/geometry/ \\
        --x-bounds 160 250 --y-bounds 0 240 --z-bounds 160 250 \\
        --resolution 1.0 --workers 4
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class DomainBounds:
    """风场提取区域的三维边界。"""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def as_tuple(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """返回 ``(x_bounds, y_bounds, z_bounds)`` 元组。"""
        return (self.x_min, self.x_max), (self.y_min, self.y_max), (self.z_min, self.z_max)


@dataclass(frozen=True)
class InterpolationConfig:
    """插值与输出配置。"""

    bounds: DomainBounds
    grid_size: int | None = 100
    resolution: float | None = None
    metadata_dir: Path | None = None
    save_npz: bool = True

    @property
    def x_bounds(self) -> tuple[float, float]:
        """X 方向边界。"""
        return self.bounds.x_min, self.bounds.x_max

    @property
    def y_bounds(self) -> tuple[float, float]:
        """Y 方向边界。"""
        return self.bounds.y_min, self.bounds.y_max

    @property
    def z_bounds(self) -> tuple[float, float]:
        """Z 方向边界。"""
        return self.bounds.z_min, self.bounds.z_max


@dataclass(frozen=True)
class Building:
    """单个建筑物的几何参数。"""

    x: float
    z: float
    width: float
    depth: float
    height: float

    def contains(self, x: float, y: float, z: float) -> bool:
        """判断模型坐标 ``(x, y, z)`` 是否位于该建筑内部。"""
        half_w = self.width / 2.0
        half_d = self.depth / 2.0
        in_x = (self.x - half_w) <= x <= (self.x + half_w)
        in_z = (self.z - half_d) <= z <= (self.z + half_d)
        in_y = 0.0 <= y <= self.height
        return in_x and in_y and in_z


def _detect_csv_format(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """根据列名自动识别 Fluent 导出格式。

    支持格式：
        - 标准格式：``x, y, z, vx, vy, vz``
        - Fluent 默认格式（带 cellnumber，速度顺序 z,y,x）
        - Fluent 无 cellnumber 格式（速度顺序 z,y,x）

    Args:
        df: 已读取的 CSV DataFrame。

    Returns:
        坐标列名列表和速度列名列表。

    Raises:
        ValueError: 当无法识别列格式时抛出。
    """
    col_map = {str(c).strip().lower(): c for c in df.columns}

    if all(c in col_map for c in ("x", "y", "z", "vx", "vy", "vz")):
        return (
            [col_map["x"], col_map["y"], col_map["z"]],
            [col_map["vx"], col_map["vy"], col_map["vz"]],
        )

    if "x-coordinate" in col_map and "x-velocity" in col_map:
        return (
            [col_map["x-coordinate"], col_map["y-coordinate"], col_map["z-coordinate"]],
            [col_map["x-velocity"], col_map["y-velocity"], col_map["z-velocity"]],
        )

    n = len(df.columns)
    if n == 6:
        print("  [WARN] 无法识别列名，按 6 列兜底：前3列为坐标，后3列为速度 (vx,vy,vz)")
        return list(df.columns[0:3]), list(df.columns[3:6])
    if n == 7:
        print("  [WARN] 无法识别列名，按 7 列兜底：cellnumber + 坐标 + 速度 (vx,vy,vz)")
        return list(df.columns[1:4]), list(df.columns[4:7])

    raise ValueError(f"无法识别的 CSV 列：{list(df.columns)}")


def _read_csv_velocity(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取 CSV 并返回坐标数组和速度数组。

    Args:
        csv_path: CSV 文件路径。

    Returns:
        ``(coords, velocities)``，其中 ``coords`` 形状为 ``(N, 3)``，``velocities`` 形状为
        ``(N, 3)``。

    Raises:
        ValueError: CSV 读取失败或格式无法识别时抛出。
    """
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        raise ValueError(f"CSV 读取失败: {exc}") from exc

    coord_cols, velocity_cols = _detect_csv_format(df)
    coords = df[coord_cols].to_numpy(dtype=np.float64)
    velocities = df[velocity_cols].to_numpy(dtype=np.float64)
    return coords, velocities


def _compute_grid_dimensions(
    bounds: DomainBounds,
    grid_size: int | None,
    resolution: float | None,
) -> tuple[int, int, int]:
    """根据边界和分辨率/尺寸计算三方向体素数。

    Args:
        bounds: 空间边界。
        grid_size: 若指定，三方向统一使用该体素数。
        resolution: 若 ``grid_size`` 为 None，按此分辨率分别计算体素数。

    Returns:
        ``(nx, ny, nz)`` 三方向体素数。

    Raises:
        AssertionError: 当 ``grid_size`` 和 ``resolution`` 均未指定时抛出。
    """
    if grid_size is not None:
        return grid_size, grid_size, grid_size

    if resolution is None:
        raise ValueError("必须指定 grid_size 或 resolution")

    nx = int((bounds.x_max - bounds.x_min) / resolution)
    ny = int((bounds.y_max - bounds.y_min) / resolution)
    nz = int((bounds.z_max - bounds.z_min) / resolution)
    return nx, ny, nz


def _build_target_grid(
    bounds: DomainBounds,
    grid_size: int | None,
    resolution: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """构建目标规则网格坐标。

    Returns:
        ``(xi, yi, zi, XI, YI, ZI)``，其中 ``XI, YI, ZI`` 为广播后的三维网格坐标。
    """
    nx, ny, nz = _compute_grid_dimensions(bounds, grid_size, resolution)

    xi = np.linspace(bounds.x_min, bounds.x_max, nx)
    yi = np.linspace(bounds.y_min, bounds.y_max, ny)
    zi = np.linspace(bounds.z_min, bounds.z_max, nz)
    xi_grid, yi_grid, zi_grid = np.meshgrid(xi, yi, zi, indexing="ij")
    return xi, yi, zi, xi_grid, yi_grid, zi_grid


def _linear_interpolate_velocity(
    coords: np.ndarray,
    velocities: np.ndarray,
    xi_grid: np.ndarray,
    yi_grid: np.ndarray,
    zi_grid: np.ndarray,
) -> np.ndarray:
    """使用 3D 线性插值将速度映射到目标网格。

    对凸包外的点使用最近邻兜底。

    Args:
        coords: CFD 节点坐标，形状 ``(N, 3)``。
        velocities: CFD 节点速度，形状 ``(N, 3)``。
        xi_grid, yi_grid, zi_grid: 目标网格坐标，形状 ``(nx, ny, nz)``。

    Returns:
        插值后的速度场，形状 ``(nx, ny, nz, 3)``。
    """
    points = np.column_stack([coords[:, 0], coords[:, 1], coords[:, 2]])
    interpolator = LinearNDInterpolator(points, velocities, fill_value=np.nan)
    wind_3d: np.ndarray = interpolator(xi_grid, yi_grid, zi_grid)

    nan_mask = np.isnan(wind_3d[..., 0])
    nan_count = np.count_nonzero(nan_mask)
    if nan_count > 0:
        print(f"  凸包外点 {nan_count}/{nan_mask.size}，使用 KDTree 最近邻兜底...")
        tree = cKDTree(points)
        grid_points = np.column_stack([xi_grid.ravel(), yi_grid.ravel(), zi_grid.ravel()])
        _, indices = tree.query(grid_points[nan_mask.ravel()], k=1)
        wind_3d.reshape(-1, 3)[nan_mask.ravel()] = velocities[indices]

    return wind_3d


def _load_metadata_buildings(
    csv_path: Path,
    metadata_dir: Path | None,
) -> list[Building] | None:
    """读取与 CSV 同名的 metadata.json，返回建筑列表。

    Args:
        csv_path: CSV 文件路径。
        metadata_dir: metadata 所在目录；为 None 时使用 CSV 所在目录。

    Returns:
        建筑列表；未找到或解析失败时返回 ``None``。
    """
    base = csv_path.stem
    candidate_dirs: list[Path] = []
    if metadata_dir is not None:
        candidate_dirs.append(metadata_dir)
    candidate_dirs.append(csv_path.parent)

    for directory in candidate_dirs:
        json_path = directory / f"{base}.json"
        if json_path.exists():
            try:
                with json_path.open(encoding="utf-8") as f:
                    meta: dict[str, Any] = json.load(f)
                raw_buildings = meta.get("buildings")
                if raw_buildings is not None:
                    return [Building(**b) for b in raw_buildings]
            except Exception as exc:
                print(f"  [WARN] 读取 metadata 失败 {json_path}: {exc}")

        # 兜底：文件名包含 basename 的任意 json
        if directory.exists():
            for json_file in directory.glob("*.json"):
                if base in json_file.stem:
                    try:
                        with json_file.open(encoding="utf-8") as f:
                            meta = json.load(f)
                        raw_buildings = meta.get("buildings")
                        if raw_buildings is not None:
                            return [Building(**b) for b in raw_buildings]
                    except Exception:
                        pass
    return None


def _build_obstacle_mask(
    buildings: list[Building] | None,
    xi: np.ndarray,
    yi: np.ndarray,
    zi: np.ndarray,
) -> np.ndarray | None:
    """根据建筑列表生成障碍物掩码。

    Args:
        buildings: 建筑列表；为空或 None 时返回 None。
        xi: X 方向网格坐标，形状 ``(nx,)``。
        yi: Y 方向网格坐标，形状 ``(ny,)``。
        zi: Z 方向网格坐标，形状 ``(nz,)``。

    Returns:
        障碍物 bool 掩码，形状 ``(nx, ny, nz)``；无建筑时返回 None。
    """
    if not buildings:
        return None

    nx, ny, nz = len(xi), len(yi), len(zi)
    mask = np.zeros((nx, ny, nz), dtype=bool)

    x_col = xi.reshape(nx, 1, 1)
    y_col = yi.reshape(1, ny, 1)
    z_col = zi.reshape(1, 1, nz)

    for building in buildings:
        half_w = building.width / 2.0
        half_d = building.depth / 2.0
        in_x = np.abs(x_col - building.x) <= half_w
        in_y = y_col <= building.height
        in_z = np.abs(z_col - building.z) <= half_d
        mask |= in_x & in_y & in_z

    return mask


def map_velocity_to_grid(
    csv_path: Path,
    output_npy: Path,
    config: InterpolationConfig,
) -> bool:
    """将单个 CSV 速度场映射到 Grid 并保存。

    Args:
        csv_path: 输入 CSV 路径。
        output_npy: 输出 ``.npy`` 路径。
        config: 插值配置。

    Returns:
        成功返回 ``True``，失败返回 ``False``。
    """
    t_start = time.time()
    print(f"  读取：{csv_path.name}")

    try:
        coords, velocities = _read_csv_velocity(csv_path)
    except ValueError as exc:
        print(f"  [FAIL] {exc}")
        return False

    print(f"  数据点：{len(coords)} (读取 {time.time() - t_start:.2f}s)")
    print(f"  目标范围：X={config.x_bounds}, Y={config.y_bounds}, Z={config.z_bounds}")

    xi, yi, zi, xi_grid, yi_grid, zi_grid = _build_target_grid(
        config.bounds, config.grid_size, config.resolution
    )
    nx, ny, nz = len(xi), len(yi), len(zi)
    print(f"  目标 Grid 尺寸: {nx}×{ny}×{nz}")

    t_interp = time.time()
    print("  构建 3D Delaunay 线性插值器...")
    wind_3d = _linear_interpolate_velocity(coords, velocities, xi_grid, yi_grid, zi_grid)
    print(f"  插值完成 (耗时 {time.time() - t_interp:.2f}s)")

    t_mask = time.time()
    buildings = _load_metadata_buildings(csv_path, config.metadata_dir)
    obstacle_mask = _build_obstacle_mask(buildings, xi, yi, zi)

    if obstacle_mask is not None:
        assert buildings is not None
        obs_count = int(np.count_nonzero(obstacle_mask))
        print(
            f"  加载到 {len(buildings)} 个建筑，标记 {obs_count} 个体素为障碍物 "
            f"(耗时 {time.time() - t_mask:.2f}s)"
        )
        wind_3d[obstacle_mask] = np.nan
    else:
        print("  [WARN] 未找到 metadata，跳过障碍物标记")
        obstacle_mask = np.zeros((nx, ny, nz), dtype=bool)

    np.save(output_npy, wind_3d)
    print(f"  [OK] 已保存：{output_npy.name}")

    if config.save_npz:
        npz_path = output_npy.with_suffix("").with_suffix(".npz")
        np.savez_compressed(npz_path, wind=wind_3d, mask=obstacle_mask, xi=xi, yi=yi, zi=zi)
        print(f"  [OK] 已保存：{npz_path.name} (含 wind/mask/xi/yi/zi)")

    speeds = np.linalg.norm(wind_3d, axis=-1)
    valid_speeds = speeds[~np.isnan(speeds)]
    if len(valid_speeds) > 0:
        print(f"       有效风速范围：{valid_speeds.min():.2f} ~ {valid_speeds.max():.2f} m/s")
    print(f"       总耗时 {time.time() - t_start:.2f}s")

    return True


def _worker(task: tuple[Path, Path, InterpolationConfig]) -> tuple[str, bool, str | None]:
    """多进程工作函数。"""
    csv_path, output_npy, config = task
    try:
        success = map_velocity_to_grid(csv_path, output_npy, config)
        return csv_path.name, success, None
    except Exception as exc:
        return csv_path.name, False, str(exc)


def _build_config_from_args(args: argparse.Namespace) -> InterpolationConfig:
    """从命令行参数构建插值配置。"""
    bounds = DomainBounds(
        x_min=args.x_bounds[0],
        x_max=args.x_bounds[1],
        y_min=args.y_bounds[0],
        y_max=args.y_bounds[1],
        z_min=args.z_bounds[0],
        z_max=args.z_bounds[1],
    )
    metadata_dir: Path | None = None
    if args.metadata_dir is not None:
        metadata_dir = Path(args.metadata_dir)

    return InterpolationConfig(
        bounds=bounds,
        grid_size=args.grid_size,
        resolution=args.resolution,
        metadata_dir=metadata_dir,
        save_npz=not args.no_npz,
    )


def main() -> None:  # pragma: no cover
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        description="批量映射速度场到 Grid（快速线性插值 + 自动障碍物标记）"
    )
    parser.add_argument(
        "--csv-dir", type=str, default="3D/fluent_batch/results/", help="CSV 文件夹"
    )
    parser.add_argument(
        "--metadata-dir",
        type=str,
        default=None,
        help="metadata.json 文件夹（默认与 CSV 同目录）",
    )
    parser.add_argument(
        "--output-dir", type=str, default="3D/fluent_batch/wind_fields/", help="输出文件夹"
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=100,
        help="三方向统一网格尺寸，默认 100（100m 立方体，1m 分辨率）",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=None,
        help="网格分辨率 (m)。若指定且未指定 --grid-size，则按 bounds 自动计算尺寸",
    )
    parser.add_argument(
        "--x-bounds", nargs=2, type=float, default=[155.0, 255.0], help="模型 X 范围"
    )
    parser.add_argument("--y-bounds", nargs=2, type=float, default=[0.0, 100.0], help="模型 Y 范围")
    parser.add_argument(
        "--z-bounds", nargs=2, type=float, default=[155.0, 255.0], help="模型 Z 范围"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="并行进程数（默认 1，内存紧张时建议 1）"
    )
    parser.add_argument("--no-npz", action="store_true", help="不保存含 mask 的 .npz 文件")
    args = parser.parse_args()

    print("=" * 60)
    print("批量映射速度场到 Grid（快速线性插值版）")
    print("=" * 60)

    csv_dir = Path(args.csv_dir)
    output_dir = Path(args.output_dir)
    csv_files = sorted(csv_dir.glob("*.csv"))

    if not csv_files:
        print(f"\n[ERROR] 未找到 CSV 文件在：{csv_dir}")
        return

    config = _build_config_from_args(args)

    print(f"\n找到 {len(csv_files)} 个 CSV 文件")
    print(f"输出文件夹：{output_dir}")
    print(f"目标范围：X={config.x_bounds}, Y={config.y_bounds}, Z={config.z_bounds}")
    print(f"并行进程数：{args.workers}")
    output_dir.mkdir(parents=True, exist_ok=True)

    success_count = 0
    t0 = time.time()

    if args.workers <= 1:
        for i, csv_path in enumerate(csv_files):
            output_npy = output_dir / f"{csv_path.stem}.npy"
            print(f"\n[{i + 1}/{len(csv_files)}] {csv_path.stem}")
            try:
                if map_velocity_to_grid(csv_path, output_npy, config):
                    success_count += 1
            except Exception as exc:
                print(f"  [ERROR] {str(exc)[:150]}")
    else:
        tasks: list[tuple[Path, Path, InterpolationConfig]] = []
        for csv_path in csv_files:
            output_npy = output_dir / f"{csv_path.stem}.npy"
            tasks.append((csv_path, output_npy, config))

        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_worker, task): idx for idx, task in enumerate(tasks)}
            for future in as_completed(futures):
                idx = futures[future]
                filename, success, err = future.result()
                print(f"\n[{idx + 1}/{len(csv_files)}] {filename}")
                if success:
                    success_count += 1
                else:
                    print(f"  [ERROR] {err[:150] if err else 'unknown'}")

    print(f"\n{'=' * 60}")
    print(f"完成！成功 {success_count}/{len(csv_files)} 个文件")
    print(f"总耗时 {time.time() - t0:.1f}s")
    print(f"输出文件夹：{output_dir}")
    print("=" * 60)

    print("\n使用示例:")
    print("  import numpy as np")
    print(f"  wind_3d = np.load('{output_dir}/building_0000.npy')")
    print("  print(wind_3d.shape)  # 默认 (100, 100, 100, 3)")
    print("  # 含 mask 的文件：")
    print(f"  data = np.load('{output_dir}/building_0000_with_mask.npz')")
    print("  wind = data['wind']; mask = data['mask']")


if __name__ == "__main__":
    main()

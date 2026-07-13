"""从 batch_generate_geometry.py 生成的 .dsco 模型地图导出 Grid 地图，
并加载对应 Fluent 风场，使用 Visualizer3D 可视化。

坐标系映射（关键）：
  - 模型坐标系：X（水平）、Y（朝上/天空）、Z（水平）
  - Grid 坐标系：X（水平）、Y（水平）、Z（朝上）
  - 因此：模型 X → Grid X，模型 Y → Grid Z，模型 Z → Grid Y

模型地图：410m × 240m × 490m（底线配置，H=80m）
  - 壳体：X∈[0,410], Y∈[0,240], Z∈[0,490]
  - 建筑物区域：XZ 平面 X∈[160,250], Z∈[160,250]（Y=0 为地面）
  - 建筑物沿 +Y 生长

Grid：100 × 100 × 100，1 cell = 1m
  - Grid bounds: X[155,255], Y[155,255]（模型 Z）, Z[0,100]（模型 Y）
  - Grid 索引 (i,j,k) 对应模型坐标 (155+i, k, 155+j)

风场 .npy：由 batch_map_to_grid_fast.py / batch_map_to_grid.py 生成
  - 默认 shape=(100,100,100,3)，索引 (i,j,k) 对应模型坐标 (155+i, j, 155+k)
  - 导入 Grid 时需同时做：
      1) 空间轴转置：model(X,Y,Z) → grid(X,Z,Y)
      2) 矢量分量旋转：model(vx,vy,vz) → grid(vx,vz,vy)

用法：
  python 3D/visualize_fluent_building_wind.py \\
      --dsco 3D/fluent_batch/geometry/building_0000.dsco \\
      --wind-npy 3D/fluent_batch/wind_fields/building_0000.npy

注意：
  - 优先读取同目录下的 .json 元数据（building_0000.json）获取真实建筑参数。
  - 如果没有 .json，脚本通过相同的随机种子重新生成建筑物参数来建 Grid。
    .dsco 是 ZIP 包二进制格式，直接解析需要 Discovery/SpaceClaim。
  - 如果你的 batch_generate_geometry.py 使用了不同的参数，请用同样
    的参数调用本脚本。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import TYPES, Grid, Visualizer3D  # noqa: E402

# Grid 边界：X=模型X，Y=模型Z，Z=模型Y
# 对应 410×240×490 底线壳体，建筑区外扩 5m 形成 100m 立方体
GRID_BOUNDS = [[155.0, 255.0], [155.0, 255.0], [0.0, 100.0]]  # X, model-Z, model-Y
GRID_RESOLUTION = 1.0


@dataclass(frozen=True)
class GenerationParams:
    """建筑生成参数，用于从文件名复现建筑。"""

    seed: int = 42
    count_range: tuple[int, int] = (20, 50)
    area_size: float = 90.0
    min_gap: float = 6.0
    domain_x: float = 410.0
    upstream: float = 160.0


@dataclass(frozen=True)
class Building:
    """单个建筑物的几何参数。"""

    x: float
    z: float
    width: float
    depth: float
    height: float


def generate_buildings(
    rng: np.random.Generator,
    params: GenerationParams,
) -> list[Building]:
    """生成随机建筑参数（与 batch_generate_geometry.py 一致）。"""
    count = int(rng.integers(params.count_range[0], params.count_range[1] + 1))
    buildings: list[Building] = []
    attempts = 0
    max_attempts = count * 200

    center_x = params.domain_x / 2.0
    x_min_bound = center_x - (params.area_size / 2.0)
    x_max_bound = center_x + (params.area_size / 2.0)
    z_min_bound = params.upstream
    z_max_bound = params.upstream + params.area_size

    while len(buildings) < count and attempts < max_attempts:
        attempts += 1

        width = float(rng.integers(2, 21))
        depth = float(rng.integers(2, 21))
        height = float(rng.integers(5, 81))

        x_min = x_min_bound + width / 2.0
        x_max = x_max_bound - width / 2.0
        z_min = z_min_bound + depth / 2.0
        z_max = z_max_bound - depth / 2.0

        x = float(rng.integers(int(np.ceil(x_min)), int(np.floor(x_max)) + 1))
        z = float(rng.integers(int(np.ceil(z_min)), int(np.floor(z_max)) + 1))

        ok = True
        for b in buildings:
            dx = max(0, abs(x - b.x) - (width + b.width) / 2)
            dz = max(0, abs(z - b.z) - (depth + b.depth) / 2)
            dist = np.sqrt(dx**2 + dz**2)
            if dist < params.min_gap:
                ok = False
                break

        if ok:
            buildings.append(Building(x=x, z=z, width=width, depth=depth, height=height))

    return buildings


def load_buildings_from_json(dsco_path: Path) -> list[Building] | None:
    """优先读取同目录下的 building_XXXX.json 元数据。"""
    json_path = dsco_path.with_suffix(".json")
    if not json_path.exists():
        return None
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    raw_buildings = data.get("buildings", [])
    print(f"[{dsco_path.stem}] 从 {json_path.name} 读取了 {len(raw_buildings)} 个建筑")
    return [Building(**b) for b in raw_buildings]


def load_buildings_for_dsco(dsco_path: Path, params: GenerationParams) -> list[Building]:
    """根据 .dsco 文件名序号，复现生成该文件时 RNG 的状态，得到对应建筑物列表。

    batch_generate_geometry.py 用一个 RNG 顺序生成多个文件，因此
    building_0000 对应第 1 次 generate_buildings，building_0001 对应第 2 次，
    以此类推。

    Args:
        dsco_path: .dsco 文件路径。
        params: 建筑生成参数。

    Returns:
        建筑列表。

    Raises:
        ValueError: 文件名格式不为 building_XXXX 时抛出。
    """
    stem = dsco_path.stem  # e.g. building_0000
    try:
        idx = int(stem.split("_")[1])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"无法从文件名 {stem} 解析序号，请确保格式为 building_XXXX") from exc

    rng = np.random.default_rng(params.seed)
    buildings: list[Building] = []
    for _ in range(idx + 1):
        buildings = generate_buildings(rng, params)
    print(f"[{stem}] 复现了 {len(buildings)} 个建筑 (seed={params.seed}, idx={idx})")
    return buildings


def model_to_grid_indices(
    map_: Grid, x: float, y_model: float, z_model: float
) -> tuple[int, int, int]:
    """模型坐标 (X, Y_up, Z) → Grid 离散索引 (X, Y=模型Z, Z=模型Y_up)。"""
    # Grid 世界坐标 = (模型X, 模型Z, 模型Y)
    return cast(tuple[int, int, int], map_.world_to_map((x, z_model, y_model), discrete=True))


def build_grid_from_buildings(buildings: list[Building]) -> Grid:
    """将建筑物列表体素化为 100×100×100 的 Grid 地图。

    坐标映射：模型 (X,Y_up,Z) → Grid (X,Z,Y_up)。
    """
    map_ = Grid(bounds=GRID_BOUNDS, resolution=GRID_RESOLUTION)
    width, height, depth = map_.shape
    print(f"Grid shape: {map_.shape}")
    print(f"Grid bounds (X=模型X, Y=模型Z, Z=模型Y): {GRID_BOUNDS}")

    for _, b in enumerate(buildings):
        cx, cz = b.x, b.z
        b_width = int(b.width)
        b_depth = int(b.depth)
        b_height = int(b.height)

        x0_model = cx - b_width / 2.0
        z0_model = cz - b_depth / 2.0
        y0_model = 0.0

        gx0, gzy0, gyz0 = model_to_grid_indices(map_, x0_model, y0_model, z0_model)
        gx1, gzy1, gyz1 = model_to_grid_indices(
            map_, x0_model + b_width, y0_model + b_height, z0_model + b_depth
        )

        gx0 = max(0, min(width - 1, gx0))
        gzy0 = max(0, min(height - 1, gzy0))
        gyz0 = max(0, min(depth - 1, gyz0))
        gx1 = max(0, min(width, gx1))
        gzy1 = max(0, min(height, gzy1))
        gyz1 = max(0, min(depth, gyz1))

        if gx0 < gx1 and gzy0 < gzy1 and gyz0 < gyz1:
            map_.type_map[gx0:gx1, gzy0:gzy1, gyz0:gyz1] = TYPES.OBSTACLE

    return map_


def transform_wind_to_grid(wind_model: np.ndarray) -> np.ndarray:
    """将模型坐标风场 (X,Y_up,Z) 转换为 Grid 坐标风场 (X,Z,Y_up)。

    两步：
      1) 空间轴转置：model(X,Y,Z) → grid(X,Z,Y)
      2) 矢量分量旋转：model(vx,vy,vz) → grid(vx,vz,vy)
    """
    wind_grid = wind_model.transpose(0, 2, 1, 3).copy()
    wind_grid[..., [0, 1, 2]] = wind_grid[..., [0, 2, 1]]
    return wind_grid


def load_wind_npy(npy_path: Path, grid_shape: tuple[int, int, int] | None = None) -> np.ndarray:
    """加载 batch_map_to_grid_fast.py 生成的风场，并做坐标转换。

    Args:
        npy_path: 风场 .npy 文件路径。
        grid_shape: 目标 Grid 形状 (W,H,D)。默认按旧版 100×100×100 兼容。

    Returns:
        Grid 坐标系下的风场数组，形状 ``(*grid_shape, 3)``。

    Raises:
        FileNotFoundError: 文件不存在时抛出。
        ValueError: 风场 shape 与期望不符时抛出。
    """
    if not npy_path.exists():
        raise FileNotFoundError(f"风场文件不存在: {npy_path}")

    wind_model = np.load(npy_path).astype(np.float32)
    expected = grid_shape + (3,) if grid_shape is not None else (100, 100, 100, 3)
    if wind_model.shape != expected:
        raise ValueError(f"风场 shape 不匹配: 期望 {expected}, 实际 {wind_model.shape}")

    wind_grid = transform_wind_to_grid(wind_model)

    speeds = np.linalg.norm(wind_grid, axis=-1)
    print(f"风场: original_shape={wind_model.shape}, grid_shape={wind_grid.shape}")
    print(f"      speed mean={speeds.mean():.2f}, max={speeds.max():.2f}")
    return wind_grid


def plot_wind_field_uniform(  # pragma: no cover
    vis: Visualizer3D,
    grid_map: Grid,
    stride: tuple[int, int, int] = (4, 4, 4),
    arrow_scale: float = 3.0,
    arrow_opacity: float = 0.85,
    cmap: str = "YlOrRd",
    min_magnitude: float = 0.0,
) -> None:
    """在 Visualizer3D 中绘制风速箭头。

    Args:
        vis: Visualizer3D 实例。
        grid_map: 已挂载风场的 Grid 地图。
        stride: 每几个栅格显示一个箭头，默认 (4,4,4)。
        arrow_scale: 箭头统一长度。
        arrow_opacity: 箭头透明度。
        cmap: 风速颜色映射。
        min_magnitude: 最小显示风速。
    """
    points, vectors = grid_map.sample_wind_field(
        stride=stride,
        z_levels=None,
        bounds=None,
        map_frame=False,
        min_magnitude=min_magnitude,
    )

    if len(points) == 0:
        print("[WARN] 没有采样到风场点")
        return

    magnitudes = np.linalg.norm(vectors, axis=1)
    directions = vectors / (magnitudes[:, None] + 1e-9)

    cloud = pv.PolyData(points)
    cloud["direction"] = directions
    cloud["magnitude"] = magnitudes

    glyph = cloud.glyph(
        orient="direction",
        scale=False,
        factor=arrow_scale,
        geom=pv.Arrow(),
    )

    actor = vis.pv_plotter.add_mesh(
        glyph,
        scalars="magnitude",
        cmap=cmap,
        opacity=arrow_opacity,
        show_scalar_bar=True,
        scalar_bar_args={"title": "Wind Speed (m/s)"},
    )
    vis.pv_actors["wind_field_uniform"] = actor
    print(f"绘制了 {len(points)} 个均匀风速箭头 (stride={stride})")


def plot_2d_slice(  # pragma: no cover
    grid_map: Grid,
    wind_grid: np.ndarray,
    z: float,
    stride: int = 4,
    arrow_scale: float = 1.5,
    cmap: str = "YlOrRd",
    title: str | None = None,
    output_path: Path | None = None,
    show: bool = True,
) -> None:
    """绘制垂直于 Grid Z 轴的 2D 风场切片。

    Args:
        grid_map: Grid 地图。
        wind_grid: Grid 坐标风场，形状 ``(W,H,D,3)``。
        z: Grid 世界坐标 Z（对应模型 Y，即高度），范围 [0, 100]。
        stride: 箭头采样步长。
        arrow_scale: 箭头缩放系数。
        cmap: 风速颜色映射。
        title: 图像标题。
        output_path: 保存路径，为 None 则不保存。
        show: 是否显示图像窗口。
    """
    nx, ny, nz = grid_map.shape

    _, _, k = grid_map.world_to_map(
        (grid_map.bounds[0][0], grid_map.bounds[1][0], z), discrete=True
    )
    k = max(0, min(nz - 1, int(k)))
    z_actual = grid_map.map_to_world((0, 0, k))[2]

    obstacle_mask = grid_map.type_map.data[:, :, k] == TYPES.OBSTACLE
    vx = wind_grid[:, :, k, 0].copy()
    vy = wind_grid[:, :, k, 1].copy()
    speed = np.linalg.norm(wind_grid[:, :, k, :], axis=-1)

    speed = np.where(obstacle_mask, np.nan, speed)
    vx = np.where(obstacle_mask, np.nan, vx)
    vy = np.where(obstacle_mask, np.nan, vy)

    h_speed = np.hypot(vx, vy)
    h_speed_safe = np.where(h_speed > 1e-6, h_speed, 1.0)
    ux = np.where(h_speed > 1e-6, vx / h_speed_safe, 0.0)
    uy = np.where(h_speed > 1e-6, vy / h_speed_safe, 0.0)

    xs = np.linspace(grid_map.bounds[0][0], grid_map.bounds[0][1], nx)
    ys = np.linspace(grid_map.bounds[1][0], grid_map.bounds[1][1], ny)
    xs_grid, ys_grid = np.meshgrid(xs, ys, indexing="ij")

    extent = (
        grid_map.bounds[0][0],
        grid_map.bounds[0][1],
        grid_map.bounds[1][0],
        grid_map.bounds[1][1],
    )

    fig, ax = plt.subplots(figsize=(10, 10))

    im = ax.imshow(
        speed.T,
        origin="lower",
        extent=extent,
        cmap=cmap,
        alpha=0.6,
    )
    plt.colorbar(im, ax=ax, label="Wind Speed (m/s)")

    ax.imshow(
        obstacle_mask.T,
        origin="lower",
        extent=extent,
        cmap="gray",
        alpha=0.5,
    )

    stride = max(1, stride)
    valid = ~np.isnan(speed)
    xs_sub = xs_grid[::stride, ::stride]
    ys_sub = ys_grid[::stride, ::stride]
    ux_s = ux[::stride, ::stride]
    uy_s = uy[::stride, ::stride]
    speed_s = speed[::stride, ::stride]
    valid_s = valid[::stride, ::stride]
    ax.quiver(
        xs_sub[valid_s],
        ys_sub[valid_s],
        ux_s[valid_s],
        uy_s[valid_s],
        speed_s[valid_s],
        cmap=cmap,
        angles="uv",
        scale_units="width",
        scale=20.0 / max(arrow_scale, 0.01),
        width=0.003,
        headwidth=3,
        headlength=4,
        headaxislength=3.5,
        minlength=0,
        pivot="tail",
    )
    n_arrows = int(valid_s.sum())
    print(f"[2D slice] z={z_actual:.1f}m, stride={stride}, 障碍物内已 mask，箭头数={n_arrows}")

    ax.set_xlabel("model X (m)")
    ax.set_ylabel("model Z (m)")
    ax.set_title(
        title
        or f"Fluent Wind 2D Slice | model Y={z_actual:.1f}m (Grid Z={k}) | " f"X=model X, Y=model Z"
    )
    ax.set_aspect("equal")

    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"2D 切片已保存: {output_path}")

    if show:
        plt.show()

    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="从 .dsco 模型地图导出 Grid 并可视化 Fluent 风场")
    p.add_argument(
        "--dsco", type=str, required=True, help="batch_generate_geometry.py 生成的 .dsco 文件路径"
    )
    p.add_argument("--wind-npy", type=str, required=True, help="对应风场 .npy 文件路径")
    p.add_argument("--seed", type=int, default=42, help="batch_generate_geometry.py 使用的随机种子")
    p.add_argument("--buildings", nargs=2, type=int, default=[20, 50], help="建筑数量范围")
    p.add_argument("--area-size", type=float, default=90.0, help="建筑分布区域边长")
    p.add_argument("--domain-x", type=float, default=410.0, help="壳体 X 方向尺寸 (m)")
    p.add_argument("--upstream", type=float, default=160.0, help="建筑区前缘距入口距离 (m)")
    p.add_argument("--min-gap", type=float, default=6.0, help="建筑最小间距")
    p.add_argument("--stride", nargs=3, type=int, default=[2, 2, 2], help="风场箭头采样步长")
    p.add_argument("--arrow-scale", type=float, default=0.5, help="箭头统一长度")
    p.add_argument("--cmap", type=str, default="YlOrRd", help="风速颜色映射")
    p.add_argument("--off-screen", action="store_true", help="离屏渲染，不显示窗口")
    p.add_argument("--screenshot", type=str, default=None, help="保存 3D 截图路径")
    p.add_argument(
        "--slice-z",
        type=float,
        default=None,
        help="垂直于 Grid Z 轴的 2D 切片高度（模型 Y / 世界坐标 Z），范围 [0,100]",
    )
    p.add_argument("--slice-stride", type=int, default=4, help="2D 切片箭头采样步长")
    p.add_argument("--slice-output", type=str, default=None, help="2D 切片保存路径")
    return p.parse_args()


def _build_generation_params(args: argparse.Namespace) -> GenerationParams:
    """从命令行参数构建 GenerationParams。"""
    return GenerationParams(
        seed=args.seed,
        count_range=(args.buildings[0], args.buildings[1]),
        area_size=args.area_size,
        min_gap=args.min_gap,
        domain_x=args.domain_x,
        upstream=args.upstream,
    )


def main() -> None:  # pragma: no cover
    """命令行入口。"""
    args = _parse_args()
    dsco_path = Path(args.dsco)
    wind_npy_path = Path(args.wind_npy)

    buildings = load_buildings_from_json(dsco_path)
    if buildings is None:
        params = _build_generation_params(args)
        buildings = load_buildings_for_dsco(dsco_path, params)

    map_ = build_grid_from_buildings(buildings)
    wind_grid = load_wind_npy(wind_npy_path, grid_shape=map_.shape)

    obstacle_mask_3d = map_.type_map.data[..., None] == TYPES.OBSTACLE
    wind_grid = np.where(obstacle_mask_3d, 0.0, wind_grid)
    n_masked = int(np.count_nonzero(obstacle_mask_3d))
    print(f"[wind mask] 已将 {n_masked} 个障碍物格子的风场置零")

    map_.set_dense_wind_3d(wind_grid)

    if args.slice_z is not None:
        slice_output = Path(args.slice_output) if args.slice_output else None
        plot_2d_slice(
            map_,
            wind_grid,
            z=args.slice_z,
            stride=args.slice_stride,
            arrow_scale=args.arrow_scale,
            cmap=args.cmap,
            title=f"Fluent Wind 2D Slice | {dsco_path.stem}",
            output_path=slice_output,
            show=not args.off_screen,
        )
    else:
        vis = Visualizer3D(
            window_size=(1400, 1000),
            off_screen=args.off_screen,
            show_axes=True,
            cmap_dict={
                TYPES.FREE: "#ffffff",
                TYPES.OBSTACLE: "#808080",
                TYPES.START: "#ff0000",
                TYPES.GOAL: "#1155cc",
                TYPES.INFLATION: "#d9d9d9",
                TYPES.EXPAND: "#eeeeee",
            },
        )

        vis.plot_grid_map(
            map_,
            alpha_3d={
                TYPES.FREE: 0.0,
                TYPES.OBSTACLE: 0.85,
                TYPES.START: 0.8,
                TYPES.GOAL: 0.8,
                TYPES.INFLATION: 0.0,
                TYPES.EXPAND: 0.01,
            },
        )

        plot_wind_field_uniform(
            vis,
            map_,
            stride=tuple(args.stride),
            arrow_scale=args.arrow_scale,
            cmap=args.cmap,
        )

        vis.set_title(
            f"Fluent Wind Field | {dsco_path.stem} | "
            f"Grid(X,Y,Z)=model(X,Z,Y) | stride={tuple(args.stride)}"
        )

        if args.screenshot:
            vis.savefig(args.screenshot)
            print(f"截图已保存: {args.screenshot}")

        vis.show()
        vis.close()


if __name__ == "__main__":
    main()

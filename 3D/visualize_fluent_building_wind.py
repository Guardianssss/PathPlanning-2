"""加载 batch_map_to_grid_fast.py 生成的风场并可视化建筑绕流。

坐标系映射（关键）：
  - 模型坐标系：X（水平）、Y（朝上/天空）、Z（水平）
  - Grid 坐标系：X（水平）、Y（水平）、Z（朝上）
  - 因此：模型 X → Grid X，模型 Y → Grid Z，模型 Z → Grid Y

模型地图：410m × 240m × 490m（底线配置，H=80m）
  - 壳体：X∈[0,410], Y∈[0,240], Z∈[0,490]
  - 建筑物区域：XZ 平面 X∈[160,250], Z∈[160,250]（Y=0 为地面）
  - 建筑物沿 +Y 生长

Grid：100 × 100 × 100，1 cell = 1m，最大边界不作为格点采样
  - Grid bounds: X[155,255), Y[155,255)（模型 Z）, Z[0,100)（模型 Y）
  - Grid 索引 (i,j,k) 对应模型坐标 (155+i, k, 155+j)

风场 .npy/.npz：由 batch_map_to_grid_fast.py 生成
  - 默认 shape=(100,100,100,3)，索引 (i,j,k) 对应模型坐标 (155+i, j, 155+k)
  - 导入 Grid 时需同时做：
      1) 空间轴转置：model(X,Y,Z) → grid(X,Z,Y)
      2) 矢量分量旋转：model(vx,vy,vz) → grid(vx,vz,vy)

用法：
  # 新版：按工况名自动查找风场和元数据
  python 3D/visualize_fluent_building_wind.py --case building_sparse_0011__u8 --slice-z 20

  # 二维切片改用风速热力图（默认 arrows 为箭头图）
  # 导出图片仅包含 100×100 栅格区域，不含色条、坐标轴和标题
  python 3D/visualize_fluent_building_wind.py --case building_sparse_0011__u8 --slice-z 20 --slice-wind-style heatmap --slice-output slice.png

  # 旧版兼容：直接指定文件
  python 3D/visualize_fluent_building_wind.py \\
      --dsco 3D/fluent_batch/geometry/building_0000.dsco \\
      --wind-npy 3D/fluent_batch/wind_fields/building_0000.npy

注意：
  - 自动从 geometry、geometry_sparse、geometry_normal 或 geometry_dense 查找元数据。
  - 新版风场中的建筑 NaN 会在挂载到 Grid 前安全转换为 0。
  - --dsco 仅保留用于兼容没有 JSON 元数据的旧版 legacy 模型。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
import numpy as np
import pyvista as pv

plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "3D"))

from python_motion_planning.common import TYPES, Grid, Visualizer3D  # noqa: E402
from python_motion_planning.common.wind.uav_energy_3d import (  # noqa: E402
    DEFAULT_UAV_ENERGY_MODEL_3D,
)
from python_motion_planning.path_planner.graph_search.a_star import AStar  # noqa: E402
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar  # noqa: E402

from energy_dijkstra_teacher_3d import EnergyDijkstraTeacher3D  # noqa: E402

# Grid 边界：X=模型X，Y=模型Z，Z=模型Y
# 对应 410×240×490 底线壳体，建筑区外扩 5m 形成 100m 立方体
GRID_BOUNDS = [[155.0, 255.0], [155.0, 255.0], [0.0, 100.0]]  # X, model-Z, model-Y
GRID_RESOLUTION = 1.0
BATCH_ROOT = PROJECT_ROOT / "3D" / "fluent_batch"
DEFAULT_WIND_DIR = BATCH_ROOT / "wind_fields"
CASE_RE = re.compile(
    r"^building_(?:(?P<family>sparse|normal|dense)_)?(?P<index>\d+)"
    r"(?:__u(?P<speed>[-+]?\d+(?:\.\d+)?))?(?:__.*)?$"
)

PLANNER_LABELS = {
    "astar": "A*",
    "energy_dijkstra": "Energy Dijkstra",
    "rrt_star": "RRT*",
    "cnn_rrt_star": "CNN-RRT*",
}
PATH_COLORS = {
    "astar": "#666666",
    "energy_dijkstra": "#13ae00",
    "rrt_star": "#1f77b4",
    "cnn_rrt_star": "#ff6600",
}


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


@dataclass(frozen=True)
class WindCase:
    """由风场文件名解析得到的工况信息。"""

    path: Path
    case_id: str
    geometry_id: str
    family: str
    index: int
    wind_speed: float | None


@dataclass(frozen=True)
class PlanningResult:
    """One planner run and the values needed by the comparison view."""

    path: list[tuple[float, ...]] | None
    success: bool
    elapsed_s: float
    energy: float
    error: str = ""


def parse_wind_case(path: Path) -> WindCase:
    """解析legacy或带密度、风速标签的风场文件名。"""
    match = CASE_RE.match(path.stem)
    if match is None:
        raise ValueError(
            f"无法解析风场文件名 {path.name}；应类似 building_sparse_0011__u8.npy"
        )
    family = match.group("family") or "legacy"
    speed_text = match.group("speed")
    return WindCase(
        path=path,
        case_id=path.stem,
        geometry_id=path.stem.split("__", 1)[0],
        family=family,
        index=int(match.group("index")),
        wind_speed=float(speed_text) if speed_text is not None else None,
    )


def resolve_wind_path(
    wind: str | None,
    case_id: str | None,
    family: str | None,
    index: int | None,
    wind_speed: float | None,
) -> Path:
    """从显式文件、工况名或类别参数确定唯一风场文件。"""
    source = Path(wind) if wind is not None else DEFAULT_WIND_DIR
    if source.is_file():
        return source
    if source.suffix.lower() in {".npy", ".npz"} and not source.exists():
        raise FileNotFoundError(f"风场文件不存在：{source}")
    if not source.is_dir():
        raise FileNotFoundError(f"风场目录不存在：{source}")

    requested = case_id
    if requested is None and family is not None and index is not None:
        if family == "legacy":
            requested = f"building_{index:04d}"
        else:
            if wind_speed is None:
                raise ValueError("选择sparse/normal/dense时必须同时指定--wind-speed")
            speed_tag = f"{wind_speed:g}"
            requested = f"building_{family}_{index:04d}__u{speed_tag}"
    if requested is None:
        raise ValueError(
            "风场参数是目录时，请指定--case，或同时指定--mesh-family、--index和--wind-speed"
        )
    requested = Path(requested).stem
    candidates = [source / f"{requested}.npy", source / f"{requested}.npz"]
    matches = [path for path in candidates if path.is_file()]
    if not matches:
        raise FileNotFoundError(
            f"在 {source} 中没有找到 {requested}.npy 或 {requested}.npz"
        )
    return matches[0]


def resolve_metadata_path(
    case: WindCase,
    metadata: str | None,
    batch_root: Path,
    dsco_path: Path | None,
) -> Path | None:
    """按工况类别自动查找精确匹配的建筑元数据。"""
    candidates: list[Path] = []
    if metadata is not None:
        explicit = Path(metadata)
        if not explicit.is_file():
            raise FileNotFoundError(f"指定的元数据不存在：{explicit}")
        return explicit
    if dsco_path is not None:
        candidates.append(dsco_path.with_suffix(".json"))
    if case.family == "legacy":
        candidates.append(batch_root / "geometry" / f"{case.geometry_id}.json")
    else:
        candidates.append(
            batch_root / f"geometry_{case.family}" / f"{case.geometry_id}.json"
        )
    candidates.append(batch_root / "geometry" / f"{case.geometry_id}.json")
    return next((path for path in dict.fromkeys(candidates) if path.is_file()), None)


def load_buildings_from_metadata(json_path: Path) -> list[Building]:
    """从几何生成元数据读取建筑参数。"""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    raw_buildings = data.get("buildings")
    if not isinstance(raw_buildings, list) or not raw_buildings:
        raise ValueError(f"元数据没有有效buildings列表：{json_path}")
    buildings = [Building(**item) for item in raw_buildings]
    print(f"[metadata] {json_path}: {len(buildings)}栋建筑")
    return buildings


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
    return load_buildings_from_metadata(json_path)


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
    体素判定与新版 ``batch_map_to_grid_fast.py`` 使用相同的整数模型坐标，
    保证风场中的 NaN 建筑掩码与可视化障碍物一致。
    """
    map_ = Grid(bounds=GRID_BOUNDS, resolution=GRID_RESOLUTION)
    print(f"Grid shape: {map_.shape}")
    print(f"Grid bounds (X=模型X, Y=模型Z, Z=模型Y): {GRID_BOUNDS}")

    nx, nz, ny = map_.shape
    model_x = GRID_BOUNDS[0][0] + np.arange(nx) * GRID_RESOLUTION
    model_z = GRID_BOUNDS[1][0] + np.arange(nz) * GRID_RESOLUTION
    model_y = GRID_BOUNDS[2][0] + np.arange(ny) * GRID_RESOLUTION
    x_col = model_x[:, None, None]
    z_col = model_z[None, :, None]
    y_col = model_y[None, None, :]
    obstacle_mask = np.zeros(map_.shape, dtype=bool)
    for building in buildings:
        obstacle_mask |= (
            (np.abs(x_col - building.x) <= building.width / 2.0)
            & (np.abs(z_col - building.z) <= building.depth / 2.0)
            & (y_col >= 0.0)
            & (y_col <= building.height)
        )
    map_.type_map.data[obstacle_mask] = TYPES.OBSTACLE
    print(f"Obstacle cells: {int(obstacle_mask.sum())}")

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
    """加载新版 ``.npy`` 或 ``.npz`` 风场，并做坐标转换。

    Args:
        npy_path: 风场 ``.npy`` 或 ``.npz`` 文件路径。
        grid_shape: 目标 Grid 形状 (W,H,D)。

    Returns:
        Grid 坐标系下的风场数组，形状 ``(*grid_shape, 3)``。

    Raises:
        FileNotFoundError: 文件不存在时抛出。
        ValueError: 风场 shape 与期望不符时抛出。
    """
    if not npy_path.exists():
        raise FileNotFoundError(f"风场文件不存在: {npy_path}")

    loaded = np.load(npy_path)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            if "wind" not in loaded.files:
                raise ValueError(f"NPZ缺少wind数组：{npy_path}")
            wind_model = np.asarray(loaded["wind"], dtype=np.float32)
            if all(name in loaded.files for name in ("xi", "yi", "zi")):
                expected_axes = (
                    GRID_BOUNDS[0][0] + np.arange(100) * GRID_RESOLUTION,
                    GRID_BOUNDS[2][0] + np.arange(100) * GRID_RESOLUTION,
                    GRID_BOUNDS[1][0] + np.arange(100) * GRID_RESOLUTION,
                )
                for name, expected_axis in zip(
                    ("xi", "yi", "zi"), expected_axes, strict=True
                ):
                    if not np.allclose(loaded[name], expected_axis):
                        raise ValueError(
                            f"{npy_path.name} 的{name}不是新版严格1米半开坐标，请重新映射"
                        )
        finally:
            loaded.close()
    else:
        wind_model = np.asarray(loaded, dtype=np.float32)
    expected = grid_shape + (3,) if grid_shape is not None else (100, 100, 100, 3)
    if wind_model.shape != expected:
        raise ValueError(f"风场 shape 不匹配: 期望 {expected}, 实际 {wind_model.shape}")

    wind_grid = transform_wind_to_grid(wind_model)

    speeds = np.linalg.norm(wind_grid, axis=-1)
    finite = np.isfinite(speeds)
    if not np.any(finite):
        raise ValueError(f"风场没有任何有限速度值：{npy_path}")
    print(f"风场: original_shape={wind_model.shape}, grid_shape={wind_grid.shape}")
    print(
        f"      dtype={wind_model.dtype}, finite_cells={int(finite.sum())}/{finite.size}, "
        f"speed mean={speeds[finite].mean():.2f}, max={speeds[finite].max():.2f}"
    )
    return wind_grid


def resolve_planning_endpoints(
    grid_map: Grid,
    start_values: list[int] | None,
    goal_values: list[int] | None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Validate explicit map-frame endpoints or choose a free corner pair."""
    if (start_values is None) != (goal_values is None):
        raise ValueError("--start和--goal必须同时指定")

    if start_values is not None and goal_values is not None:
        start = tuple(start_values)
        goal = tuple(goal_values)
        for label, point in (("start", start), ("goal", goal)):
            if not grid_map.is_expandable(point):
                raise ValueError(f"--{label}={point}不在可通行栅格内")
        return start, goal

    candidates = (
        ((2, 2, 5), (97, 97, 5)),
        ((2, 97, 5), (97, 2, 5)),
        ((2, 2, 20), (97, 97, 20)),
        ((2, 97, 20), (97, 2, 20)),
        ((2, 2, 85), (97, 97, 85)),
    )
    for start, goal in candidates:
        if grid_map.is_expandable(start) and grid_map.is_expandable(goal):
            return start, goal
    raise RuntimeError("无法自动找到可通行的起终点，请使用--start和--goal指定")


def run_planners(
    planner_names: list[str],
    grid_map: Grid,
    start: tuple[int, int, int],
    goal: tuple[int, int, int],
    args: argparse.Namespace,
) -> dict[str, PlanningResult]:
    """Run selected planners independently so one failure does not stop comparison."""
    results: dict[str, PlanningResult] = {}
    for name in dict.fromkeys(planner_names):
        random.seed(args.seed)
        np.random.seed(args.seed)
        started = time.perf_counter()
        try:
            common = {"map_": grid_map, "start": start, "goal": goal}
            if name == "astar":
                planner = AStar(**common, diagonal=True)
            elif name == "energy_dijkstra":
                planner = EnergyDijkstraTeacher3D(**common, diagonal=True)
            elif name == "rrt_star":
                planner = RRTStar(
                    **common,
                    max_sample_step=args.rrt_steps,
                    max_dist=args.max_dist,
                    goal_sample_rate=args.goal_rate,
                )
            elif name == "cnn_rrt_star":
                # Keep the heavy PyTorch dependency lazy for wind-only views.
                from python_motion_planning.path_planner.sample_search.rrt_star_cnn_3d import (
                    CNNRRTStar3D,
                )

                model_path = Path(args.model)
                if not model_path.is_file():
                    raise FileNotFoundError(f"CNN模型不存在: {model_path}")
                planner = CNNRRTStar3D(
                    **common,
                    model_path=model_path,
                    device=args.device,
                    max_sample_step=args.rrt_steps,
                    max_dist=args.max_dist,
                    goal_sample_rate=args.goal_rate,
                    n_candidates=args.cnn_candidates,
                )
            else:  # guarded by argparse choices
                raise ValueError(f"未知规划器: {name}")

            raw_path, info = planner.plan()
            elapsed = time.perf_counter() - started
            success = bool(dict(info).get("success"))
            if not success:
                results[name] = PlanningResult(None, False, elapsed, float("inf"))
                print(f"[planner] {PLANNER_LABELS[name]}: FAILED ({elapsed:.2f}s)")
                continue
            path = [tuple(float(value) for value in point) for point in raw_path]
            energy = float(DEFAULT_UAV_ENERGY_MODEL_3D.path_energy(path, grid_map))
            results[name] = PlanningResult(path, True, elapsed, energy)
            print(
                f"[planner] {PLANNER_LABELS[name]}: success, points={len(path)}, "
                f"energy={energy:.1f}, time={elapsed:.2f}s"
            )
        except Exception as error:
            elapsed = time.perf_counter() - started
            message = f"{type(error).__name__}: {error}"
            results[name] = PlanningResult(
                None, False, elapsed, float("inf"), message
            )
            print(f"[planner] {PLANNER_LABELS[name]}: ERROR: {message}")
    return results


def plot_planner_comparison(
    vis: Visualizer3D,
    grid_map: Grid,
    results: dict[str, PlanningResult],
    start: tuple[int, int, int],
    goal: tuple[int, int, int],
    linewidth: float,
    point_size: float,
) -> None:
    """Overlay successful paths and a labelled comparison legend."""
    successful = 0
    for name, result in results.items():
        if not result.success or not result.path:
            continue
        world_path = np.asarray(
            [grid_map.map_to_world(point) for point in result.path], dtype=float
        )
        path_mesh = pv.lines_from_points(world_path)
        label = (
            f"{PLANNER_LABELS[name]} | E={result.energy:.0f} | "
            f"t={result.elapsed_s:.2f}s"
        )
        vis.pv_plotter.add_mesh(
            path_mesh,
            color=PATH_COLORS[name],
            line_width=linewidth,
            label=label,
        )
        successful += 1

    vis.plot_points([start], color="#ff0000", point_size=point_size)
    vis.plot_points([goal], color="#1155cc", point_size=point_size)
    if successful:
        vis.pv_plotter.add_legend(bcolor="white", face="line")


def plot_coordinate_grid_planes(
    vis: Visualizer3D,
    grid_map: Grid,
) -> None:
    """Draw white XY, XZ and YZ planes with a 10 m black grid."""
    (x0, x1), (y0, y1), (z0, z1) = grid_map.bounds
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    planes = (
        pv.Plane(
            center=((x0 + x1) / 2.0, (y0 + y1) / 2.0, z0),
            direction=(0.0, 0.0, 1.0),
            i_size=dx,
            j_size=dy,
            i_resolution=max(1, round(dx / 10.0)),
            j_resolution=max(1, round(dy / 10.0)),
        ),
        pv.Plane(
            center=((x0 + x1) / 2.0, y0, (z0 + z1) / 2.0),
            direction=(0.0, 1.0, 0.0),
            i_size=dx,
            j_size=dz,
            i_resolution=max(1, round(dx / 10.0)),
            j_resolution=max(1, round(dz / 10.0)),
        ),
        pv.Plane(
            center=(x0, (y0 + y1) / 2.0, (z0 + z1) / 2.0),
            direction=(1.0, 0.0, 0.0),
            i_size=dy,
            j_size=dz,
            i_resolution=max(1, round(dy / 10.0)),
            j_resolution=max(1, round(dz / 10.0)),
        ),
    )
    for index, plane in enumerate(planes):
        vis.pv_plotter.add_mesh(
            plane,
            name=f"coordinate_grid_plane_{index}",
            color="#ffffff",
            opacity=1.0,
            show_edges=True,
            edge_color="#000000",
            line_width=1.0,
            lighting=False,
        )


def plot_scene_coordinate_axes(
    vis: Visualizer3D,
    grid_map: Grid,
    font_size: int = 10,
) -> None:
    """Draw black positive XYZ axes using the original world coordinates."""
    bounds = tuple(value for axis_bounds in grid_map.bounds for value in axis_bounds)
    vis.pv_plotter.show_bounds(
        bounds=bounds,
        xtitle="X (m)",
        ytitle="Y (m)",
        ztitle="Z (m)",
        n_xlabels=6,
        n_ylabels=6,
        n_zlabels=6,
        location="outer",
        ticks="outside",
        all_edges=False,
        font_size=font_size,
        color="#000000",
        font_family="arial",
        bold=False,
        fmt="%.0f",
        use_3d_text=False,
    )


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
    arrow_scale: float = 0.7,
    cmap: str = "YlOrRd",
    title: str | None = None,
    output_path: Path | None = None,
    show: bool = True,
    show_wind: bool = True,
    wind_style: str = "arrows",
    title_font_size: float = 10.0,
) -> None:
    """绘制垂直于 Grid Z 轴的 2D 风场切片。

    Args:
        grid_map: Grid 地图。
        wind_grid: Grid 坐标风场，形状 ``(W,H,D,3)``。
        z: Grid 世界坐标 Z（对应模型 Y，即高度），范围 [0, 100]。
        arrow_scale: 箭头长度占一个栅格边长的比例，必须小于 1。
        cmap: 风速颜色映射。
        title: 图像标题。
        output_path: 纯栅格区域图片的保存路径，为 None 则不保存。
        show: 是否显示图像窗口。
        show_wind: 是否显示风场。
        wind_style: 风场显示形式，``arrows`` 为箭头图，``heatmap`` 为热力图。
    """
    if wind_style not in {"arrows", "heatmap"}:
        raise ValueError("wind_style必须为'arrows'或'heatmap'")

    nx, ny, nz = grid_map.shape

    k = int(np.floor((z - grid_map.bounds[2][0]) / GRID_RESOLUTION))
    k = max(0, min(nz - 1, k))
    z_actual = grid_map.bounds[2][0] + k * GRID_RESOLUTION

    obstacle_mask = grid_map.type_map.data[:, :, k] == TYPES.OBSTACLE
    vx = wind_grid[:, :, k, 0].copy()
    vy = wind_grid[:, :, k, 1].copy()
    speed = np.linalg.norm(wind_grid[:, :, k, :], axis=-1)

    speed = np.where(obstacle_mask, np.nan, speed)
    vx = np.where(obstacle_mask, np.nan, vx)
    vy = np.where(obstacle_mask, np.nan, vy)

    # 两种显示形式共享颜色范围，确保同一风速在切换前后颜色一致。
    finite_speed = speed[np.isfinite(speed)]
    if finite_speed.size:
        speed_min = float(finite_speed.min())
        speed_max = float(finite_speed.max())
        if np.isclose(speed_min, speed_max):
            speed_max = speed_min + max(1e-6, abs(speed_min) * 1e-6)
    else:
        speed_min, speed_max = 0.0, 1.0
    speed_norm = Normalize(vmin=speed_min, vmax=speed_max)

    h_speed = np.hypot(vx, vy)
    h_speed_safe = np.where(h_speed > 1e-6, h_speed, 1.0)
    ux = np.where(h_speed > 1e-6, vx / h_speed_safe, 0.0)
    uy = np.where(h_speed > 1e-6, vy / h_speed_safe, 0.0)

    # 风场值表示栅格单元，因此箭头应位于单元中心，而不是栅格顶点。
    xs = grid_map.bounds[0][0] + (np.arange(nx) + 0.5) * GRID_RESOLUTION
    ys = grid_map.bounds[1][0] + (np.arange(ny) + 0.5) * GRID_RESOLUTION
    xs_grid, ys_grid = np.meshgrid(xs, ys, indexing="ij")

    extent = (
        grid_map.bounds[0][0],
        grid_map.bounds[0][1],
        grid_map.bounds[1][0],
        grid_map.bounds[1][1],
    )

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.set_facecolor("#f7f7f7")

    obstacle_overlay = np.ma.masked_where(~obstacle_mask, obstacle_mask)
    ax.imshow(
        obstacle_overlay.T,
        origin="lower",
        extent=extent,
        cmap=ListedColormap(["#555555"]),
        interpolation="nearest",
        alpha=0.9,
    )

    if show_wind and wind_style == "heatmap":
        # 与箭头图相同：直接将完整三维风速模长映射为颜色。
        heatmap = ax.imshow(
            np.ma.masked_invalid(speed.T),
            origin="lower",
            extent=extent,
            cmap=cmap,
            norm=speed_norm,
            interpolation="nearest",
        )
        plt.colorbar(heatmap, ax=ax, label="Wind Speed (m/s)")
        n_cells = int(np.isfinite(speed).sum())
        print(
            f"[2D slice] z={z_actual:.1f}m, 风速热力图，"
            f"有效栅格数={n_cells}"
        )
    elif show_wind:
        # 每个非障碍栅格绘制一个等长箭头；风速只映射为箭头颜色。
        arrow_length = arrow_scale * GRID_RESOLUTION
        valid = (
            np.isfinite(speed)
            & np.isfinite(ux)
            & np.isfinite(uy)
            & (h_speed > 1e-6)
        )
        arrows = ax.quiver(
            xs_grid[valid],
            ys_grid[valid],
            ux[valid] * arrow_length,
            uy[valid] * arrow_length,
            speed[valid],
            cmap=cmap,
            norm=speed_norm,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.0025,
            edgecolors="#222222",
            linewidths=0.2,
            headwidth=2.0,
            headlength=2.5,
            headaxislength=2.0,
            minlength=0,
            pivot="mid",
        )
        plt.colorbar(arrows, ax=ax, label="Wind Speed (m/s)")
        n_arrows = int(valid.sum())
        print(
            f"[2D slice] z={z_actual:.1f}m, 每个非障碍且非静风栅格一个箭头，"
            f"长度={arrow_length:.2f}m，箭头数={n_arrows}"
        )
    else:
        print(f"[2D slice] z={z_actual:.1f}m, 风场可视化已关闭")

    ax.set_xlabel("model X (m)")
    ax.set_ylabel("model Z (m)")
    ax.set_title(
        title
        or f"Fluent Wind 2D Slice | model Y={z_actual:.1f}m (Grid Z={k}) | " f"X=model X, Y=model Z",
        fontsize=title_font_size,
    )
    ax.set_aspect("equal")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 交互视图保留色条、坐标轴和标题；导出时只截取地图数据对应的
        # 100×100 栅格绘图区。色条位于此边界之外，因此不会进入图片。
        original_title = ax.get_title()
        axes_was_visible = ax.axison
        ax.set_title("")
        ax.set_axis_off()
        fig.canvas.draw()
        grid_bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(
            output_path,
            dpi=600,
            bbox_inches=grid_bbox,
            pad_inches=0,
        )
        if axes_was_visible:
            ax.set_axis_on()
        ax.set_title(original_title, fontsize=title_font_size)
        print(f"2D 纯栅格图片已保存: {output_path}")

    if show:
        plt.show()

    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="可视化新版100x100x100 Fluent风场")
    p.add_argument(
        "--wind",
        "--wind-npy",
        dest="wind",
        help="风场.npy/.npz文件或wind_fields目录；默认使用项目wind_fields目录",
    )
    p.add_argument("--case", help="工况名，例如building_sparse_0011__u8")
    p.add_argument(
        "--mesh-family", choices=["legacy", "sparse", "normal", "dense"]
    )
    p.add_argument("--index", type=int, help="模型编号")
    p.add_argument("--wind-speed", type=float, help="参考风速，用于组合工况名")
    p.add_argument("--batch-root", default=str(BATCH_ROOT), help="fluent_batch目录")
    p.add_argument("--metadata", help="显式指定建筑元数据JSON")
    p.add_argument(
        "--dsco",
        help="旧版兼容：没有JSON时用于按旧随机生成规则复现建筑",
    )
    p.add_argument("--seed", type=int, default=42, help="batch_generate_geometry.py 使用的随机种子")
    p.add_argument("--buildings", nargs=2, type=int, default=[20, 50], help="建筑数量范围")
    p.add_argument("--area-size", type=float, default=90.0, help="建筑分布区域边长")
    p.add_argument("--domain-x", type=float, default=410.0, help="壳体 X 方向尺寸 (m)")
    p.add_argument("--upstream", type=float, default=160.0, help="建筑区前缘距入口距离 (m)")
    p.add_argument("--min-gap", type=float, default=6.0, help="建筑最小间距")
    p.add_argument("--stride", nargs=3, type=int, default=[5, 5, 5], help="3D风场箭头采样步长")
    p.add_argument("--arrow-scale", type=float, default=2.5, help="箭头统一长度")
    p.add_argument(
        "--min-wind-speed",
        type=float,
        default=0.05,
        help="3D视图忽略低于该值的风速(m/s)",
    )
    p.add_argument("--cmap", type=str, default="YlOrRd", help="风速颜色映射")
    wind_group = p.add_mutually_exclusive_group()
    wind_group.add_argument(
        "--show-wind", dest="show_wind", action="store_true", help="显示风场箭头（默认）"
    )
    wind_group.add_argument(
        "--no-wind", dest="show_wind", action="store_false", help="隐藏风场箭头"
    )
    p.set_defaults(show_wind=True)
    p.add_argument("--off-screen", action="store_true", help="离屏渲染，不显示窗口")
    p.add_argument("--screenshot", type=str, default=None, help="保存 3D 截图路径")
    p.add_argument(
        "--planners",
        nargs="+",
        choices=tuple(PLANNER_LABELS),
        default=[],
        help="运行并同时显示一个或多个路径规划算法",
    )
    p.add_argument("--start", nargs=3, type=int, help="规划起点，Grid索引坐标")
    p.add_argument("--goal", nargs=3, type=int, help="规划终点，Grid索引坐标")
    p.add_argument("--rrt-steps", type=int, default=3000, help="RRT类最大采样次数")
    p.add_argument("--max-dist", type=float, default=5.0, help="RRT类单次最大扩展距离")
    p.add_argument("--goal-rate", type=float, default=0.05, help="RRT类目标采样概率")
    p.add_argument(
        "--model",
        default="3D/models/final_cnn_rrt_star/prefilter_v5a0.pt",
        help="CNN-RRT*模型路径",
    )
    p.add_argument("--device", default="cpu", help="CNN推理设备")
    p.add_argument("--cnn-candidates", type=int, default=30, help="CNN候选采样点数")
    p.add_argument(
        "--inflation-radius", type=int, default=1, help="规划时障碍物膨胀半径（栅格）"
    )
    p.add_argument("--path-linewidth", type=float, default=3.0, help="对比路径线宽")
    p.add_argument("--point-size", type=float, default=10.0, help="规划起终点球体大小")
    p.add_argument("--title-font-size", type=float, default=10.0, help="可视化标题字号")
    p.add_argument("--axes-font-size", type=int, default=10, help="3D坐标轴标签字号")
    p.add_argument(
        "--slice-z",
        type=float,
        default=None,
        help="垂直于 Grid Z 轴的 2D 切片高度（模型 Y / 世界坐标 Z），范围 [0,100]",
    )
    p.add_argument(
        "--slice-arrow-scale",
        type=float,
        default=0.7,
        help="2D切片箭头长度占栅格边长的比例，必须位于(0,1)",
    )
    p.add_argument(
        "--slice-wind-style",
        choices=("arrows", "heatmap"),
        default="arrows",
        help="2D切片风场显示形式：arrows（箭头图，默认）或heatmap（热力图）",
    )
    p.add_argument(
        "--slice-output",
        type=str,
        default=None,
        help=(
            "导出仅含100×100栅格区域的2D图片（无色条、坐标轴和标题；"
            "支持 .png / .tiff / .svg / .pdf）"
        ),
    )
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
    if any(step <= 0 for step in args.stride):
        raise ValueError("箭头采样步长必须大于0")
    if args.arrow_scale <= 0:
        raise ValueError("3D箭头长度系数必须大于0")
    if not 0.0 < args.slice_arrow_scale < 1.0:
        raise ValueError("--slice-arrow-scale必须位于开区间(0,1)")
    if args.min_wind_speed < 0:
        raise ValueError("--min-wind-speed不能为负数")
    if args.rrt_steps <= 0 or args.max_dist <= 0:
        raise ValueError("--rrt-steps和--max-dist必须大于0")
    if not 0.0 <= args.goal_rate <= 1.0:
        raise ValueError("--goal-rate必须位于闭区间[0,1]")
    if args.cnn_candidates <= 0:
        raise ValueError("--cnn-candidates必须大于0")
    if args.inflation_radius < 0:
        raise ValueError("--inflation-radius不能为负数")
    if (
        args.path_linewidth <= 0
        or args.point_size <= 0
        or args.title_font_size <= 0
        or args.axes_font_size <= 0
    ):
        raise ValueError("路径线宽、起终点大小、标题字号和坐标轴字号必须大于0")
    if args.slice_z is not None and not 0.0 <= args.slice_z < 100.0:
        raise ValueError("--slice-z必须位于半开区间[0,100)")
    wind_path = resolve_wind_path(
        args.wind, args.case, args.mesh_family, args.index, args.wind_speed
    )
    case = parse_wind_case(wind_path)
    dsco_path = Path(args.dsco) if args.dsco else None
    metadata_path = resolve_metadata_path(
        case, args.metadata, Path(args.batch_root), dsco_path
    )

    if metadata_path is not None:
        buildings = load_buildings_from_metadata(metadata_path)
    elif dsco_path is not None and case.family == "legacy":
        params = _build_generation_params(args)
        buildings = load_buildings_for_dsco(dsco_path, params)
    else:
        raise FileNotFoundError(
            f"没有找到 {case.geometry_id} 的建筑元数据；可使用--metadata显式指定JSON"
        )

    map_ = build_grid_from_buildings(buildings)
    wind_grid = load_wind_npy(wind_path, grid_shape=map_.shape)

    obstacle_mask = map_.type_map.data == TYPES.OBSTACLE
    nonfinite_mask = ~np.isfinite(wind_grid).all(axis=-1)
    unexpected_nonfinite = nonfinite_mask & ~obstacle_mask
    if np.any(unexpected_nonfinite):
        print(
            f"[WARN] 建筑掩码外发现 {int(unexpected_nonfinite.sum())} 个非有限风场格，已置零"
        )
    wind_grid = np.where(np.isfinite(wind_grid), wind_grid, 0.0)
    wind_grid[obstacle_mask] = 0.0
    print(
        f"[wind mask] input_nan_cells={int(nonfinite_mask.sum())}, "
        f"obstacle_cells={int(obstacle_mask.sum())}"
    )

    map_.set_dense_wind_3d(wind_grid)

    planning_results: dict[str, PlanningResult] = {}
    planning_start: tuple[int, int, int] | None = None
    planning_goal: tuple[int, int, int] | None = None
    if args.planners:
        if args.inflation_radius:
            map_.inflate_obstacles(radius=args.inflation_radius)
        planning_start, planning_goal = resolve_planning_endpoints(
            map_, args.start, args.goal
        )
        print(
            f"[planning] start={planning_start}, goal={planning_goal}, "
            f"planners={','.join(dict.fromkeys(args.planners))}"
        )
        planning_results = run_planners(
            args.planners, map_, planning_start, planning_goal, args
        )

    if args.slice_z is not None:
        slice_output = Path(args.slice_output) if args.slice_output else None
        plot_2d_slice(
            map_,
            wind_grid,
            z=args.slice_z,
            arrow_scale=args.slice_arrow_scale,
            cmap=args.cmap,
            title=f"Fluent Wind 2D Slice | {case.case_id}",
            output_path=slice_output,
            show=not args.off_screen,
            show_wind=args.show_wind,
            wind_style=args.slice_wind_style,
            title_font_size=args.title_font_size,
        )

    # A requested 2D slice remains available alongside the 3D path comparison.
    if args.slice_z is None or args.planners:
        vis = Visualizer3D(
            window_size=(1400, 1000),
            off_screen=args.off_screen,
            show_axes=False,
            cmap_dict={
                TYPES.FREE: "#ffffff",
                TYPES.OBSTACLE: "#808080",
                TYPES.START: "#ff0000",
                TYPES.GOAL: "#1155cc",
                TYPES.INFLATION: "#d9d9d9",
                TYPES.EXPAND: "#eeeeee",
            },
        )

        plot_coordinate_grid_planes(vis, map_)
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
        plot_scene_coordinate_axes(vis, map_, font_size=args.axes_font_size)

        if args.show_wind:
            plot_wind_field_uniform(
                vis,
                map_,
                stride=tuple(args.stride),
                arrow_scale=args.arrow_scale,
                cmap=args.cmap,
                min_magnitude=args.min_wind_speed,
            )

        if planning_start is not None and planning_goal is not None:
            plot_planner_comparison(
                vis,
                map_,
                planning_results,
                planning_start,
                planning_goal,
                linewidth=args.path_linewidth,
                point_size=args.point_size,
            )

        successful_labels = [
            PLANNER_LABELS[name]
            for name, result in planning_results.items()
            if result.success
        ]
        title_parts = [case.case_id]
        if successful_labels:
            title_parts.append("Paths: " + ", ".join(successful_labels))
        title_parts.append("Wind: ON" if args.show_wind else "Wind: OFF")
        vis.pv_plotter.add_text(
            " | ".join(title_parts),
            position="upper_edge",
            font_size=args.title_font_size,
            color="black",
        )

        if args.screenshot:
            Path(args.screenshot).parent.mkdir(parents=True, exist_ok=True)
            vis.savefig(args.screenshot)
            print(f"截图已保存: {args.screenshot}")

        vis.show()
        vis.close()


if __name__ == "__main__":
    main()

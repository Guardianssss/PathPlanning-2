"""批量生成建筑模型文件 (.dsco Discovery 格式).

坐标系：
- 原点 (0,0,0) 在壳体底面一角
- X 轴：0 ~ 410m (水平)
- Y 轴：0 ~ 240m (朝上/天空方向)
- Z 轴：0 ~ 650m (水平/顺风向)
- 地面：Y=0 (XZ 平面)
- 建筑区域：X 居中 90m×90m, Z: 160~250 (入口距建筑前缘 160m，即 2H)
- 建筑高度：沿 Y 轴正方向生长

壳体尺寸（底线配置，H=80m）：
  - X = 2H + 90 + 2H = 410m  （侧壁各 2H）
  - Y = H + 2H = 240m        （顶部 2H）
  - Z = 2H + 90 + 5H = 650m  （入口 2H，出口 5H）

注意：SpaceClaim V261 草图形状不能超过 500 单位，因此几何生成时
将全部尺寸缩小 100 倍（m → cm），Fluent 中导入网格时 Scale Factor=100 即可还原。
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# SpaceClaim V261 草图形状不能超过 500 单位，几何生成时缩小 100 倍（m→cm）
# 导入 Fluent 时 Scale Factor = 100 即可还原为米
SCALE = 0.01


@dataclass(frozen=True)
class DomainConfig:
    """CFD 计算域尺寸配置。"""
    domain_x: float = 410.0
    domain_y: float = 240.0
    domain_z: float = 650.0
    upstream: float = 160.0

    def __post_init__(self) -> None:
        if self.domain_x <= 0 or self.domain_y <= 0 or self.domain_z <= 0:
            raise ValueError("Domain dimensions must be positive")
        if self.upstream < 0 or self.upstream >= self.domain_z:
            raise ValueError("upstream must be in [0, domain_z)")


@dataclass(frozen=True)
class BuildingDistribution:
    """建筑分布参数。"""
    count_range: tuple[int, int] = (20, 50)
    area_size: float = 90.0
    min_gap: float = 6.0

    def __post_init__(self) -> None:
        if self.count_range[0] > self.count_range[1]:
            raise ValueError("count_range[0] must not exceed count_range[1]")
        if self.area_size <= 0:
            raise ValueError("area_size must be positive")
        if self.min_gap < 0:
            raise ValueError("min_gap must be non-negative")


@dataclass(frozen=True)
class Building:
    """单个建筑物的几何参数。"""
    x: float
    z: float
    width: float
    depth: float
    height: float

    def to_dict(self) -> dict[str, float]:
        """返回字典表示，用于 JSON 序列化。"""
        return {
            "x": self.x,
            "z": self.z,
            "width": self.width,
            "depth": self.depth,
            "height": self.height,
        }


def _generate_building_candidate(
    rng: np.random.Generator,
    x_min_bound: float,
    x_max_bound: float,
    z_min_bound: float,
    z_max_bound: float,
) -> Building:
    """生成一个候选建筑，不检查间距。"""
    width = float(rng.integers(2, 21))
    depth = float(rng.integers(2, 21))
    height = float(rng.integers(5, 81))

    x_min = x_min_bound + width / 2.0
    x_max = x_max_bound - width / 2.0
    z_min = z_min_bound + depth / 2.0
    z_max = z_max_bound - depth / 2.0

    x = float(rng.integers(int(np.ceil(x_min)), int(np.floor(x_max)) + 1))
    z = float(rng.integers(int(np.ceil(z_min)), int(np.floor(z_max)) + 1))

    return Building(x=x, z=z, width=width, depth=depth, height=height)


def _distance_between_buildings(a: Building, b: Building) -> float:
    """计算两个建筑边界框在 XZ 平面上的最短距离。"""
    dx = max(0.0, abs(a.x - b.x) - (a.width + b.width) / 2.0)
    dz = max(0.0, abs(a.z - b.z) - (a.depth + b.depth) / 2.0)
    return float(np.sqrt(dx**2 + dz**2))


def generate_buildings(
    rng: np.random.Generator,
    distribution: BuildingDistribution,
    domain: DomainConfig,
) -> list[Building]:
    """生成满足最小间距要求的随机建筑列表。"""
    count = int(rng.integers(distribution.count_range[0], distribution.count_range[1] + 1))
    buildings: list[Building] = []
    attempts = 0
    max_attempts = count * 200

    center_x = domain.domain_x / 2.0
    x_min_bound = center_x - (distribution.area_size / 2.0)
    x_max_bound = center_x + (distribution.area_size / 2.0)
    z_min_bound = domain.upstream
    z_max_bound = domain.upstream + distribution.area_size

    while len(buildings) < count and attempts < max_attempts:
        attempts += 1
        candidate = _generate_building_candidate(
            rng, x_min_bound, x_max_bound, z_min_bound, z_max_bound
        )

        if all(
            _distance_between_buildings(candidate, existing) >= distribution.min_gap
            for existing in buildings
        ):
            buildings.append(candidate)

    print(f"  生成 {len(buildings)} 个建筑 (尝试 {attempts} 次)")
    return buildings


def create_dsco(
    buildings: list[Building],
    output_path: Path,
    domain: DomainConfig,
) -> None:
    """创建单个 .dsco 文件 (建筑 + 外流场盒子)."""
    try:
        from ansys.geometry.core import launch_modeler  # type: ignore[attr-defined]
        from ansys.geometry.core.math import Plane, Point2D, Point3D  # type: ignore[attr-defined]
        from ansys.geometry.core.sketch import Sketch  # type: ignore[attr-defined]
    except ImportError as exc:
        raise ImportError(
            "创建 .dsco 需要安装 ansys-geometry-core: pip install ansys-geometry-core"
        ) from exc

    modeler = launch_modeler(transport_mode="insecure")  # type: ignore[arg-type]
    try:
        design = modeler.create_design("CFD_Domain")

        comp_enclosure = design.add_component("EnclosureComp")
        comp_buildings = design.add_component("BuildingsComp")

        # ---------------------------------------------------------
        # 先画外壳（全部缩放 SCALE 倍避免 SpaceClaim 500 单位限制）
        # ---------------------------------------------------------
        s = SCALE
        sx = domain.domain_x * s
        sy = domain.domain_y * s
        sz = domain.domain_z * s
        print(f"  创建壳体 {domain.domain_x}x{domain.domain_y}x{domain.domain_z}m"
              f" (dsco 内缩放 {sx:.3f}x{sy:.3f}x{sz:.3f})")

        # 换到 XY 平面 (Z=0 后方完全是空的)。X方向是水平，Y方向是高度。
        plane_xy = Plane(
            origin=Point3D([0, 0, 0]),
            direction_x=[1, 0, 0],
            direction_y=[0, 1, 0],
        )
        enclosure_sketch = Sketch(plane=plane_xy)
        center_x = sx / 2.0
        center_y = sy / 2.0

        # 在 XY 平面上画缩放后的矩形
        enclosure_sketch.box(Point2D([center_x, center_y]), sx, sy)

        # 沿着 Z 轴正方向拉伸
        enclosure_body = comp_enclosure.extrude_sketch("EnclosureBody", enclosure_sketch, sz)

        # ---------------------------------------------------------
        # 再画建筑（同样缩放 SCALE 倍）
        # ---------------------------------------------------------
        print("  创建建筑...")
        plane_xz = Plane(
            origin=Point3D([0, 0, 0]),
            direction_x=[1, 0, 0],
            direction_y=[0, 0, 1],
        )

        building_bodies = []
        for i, building in enumerate(buildings):
            sketch = Sketch(plane=plane_xz)
            sketch.box(
                Point2D([building.x * s, building.z * s]),
                building.width * s,
                building.depth * s,
            )

            # 向上拉伸 (平面法线默认朝下，所以负值即为向上)
            body = comp_buildings.extrude_sketch(
                f"Building_{i}", sketch, -building.height * s
            )
            if body:
                building_bodies.append(body)


        # ---------------------------------------------------------
        # 完美布尔减
        # ---------------------------------------------------------
        print("  执行布尔减操作 (挖空建筑区域)...")
        if enclosure_body is None:
            raise RuntimeError("壳体 extrude 失败，无法执行布尔减")
        
        for body in building_bodies:
            try:
                enclosure_body.subtract(body)
            except Exception as exc:
                print(f"    [WARN] 减去 {body.name} 失败: {exc}")

        print(f"  保存到：{output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _export_dsco(design, output_path)
    finally:
        modeler.close()


def _export_dsco(design: Any, output_path: Path) -> None:  # pragma: no cover
    """导出 Design 为 .dsco 文件。"""
    result = design.export_to_disco()
    print(f"  export_to_disco 返回：{result}")

    time.sleep(1)

    if result:
        result_str = str(result)
        if Path(result_str).is_dir():
            for child in Path(result_str).iterdir():
                if child.suffix == ".dsco":
                    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
                    shutil.move(str(child), str(tmp_path))
                    shutil.rmtree(result_str, ignore_errors=True)
                    tmp_path.rename(output_path)
                    break
        elif Path(result_str).is_file() and result_str != str(output_path):
            shutil.move(result_str, str(output_path))

    if output_path.exists():
        file_size = output_path.stat().st_size
        print(f"  [OK] 已保存 ({file_size / 1024:.1f} KB)")
    else:
        print("  [FAIL] 文件未创建")


def save_buildings_metadata(
    buildings: list[Building],
    dsco_path: Path,
    index: int,
    seed: int,
    distribution: BuildingDistribution,
    domain: DomainConfig,
) -> None:
    """把建筑参数保存为同名 .json 元数据。"""
    metadata = {
        "source_dsco": dsco_path.name,
        "index": index,
        "generation_params": {
            "seed": seed,
            "count_range": list(distribution.count_range),
            "area_size": distribution.area_size,
            "min_gap": distribution.min_gap,
            "domain_x": domain.domain_x,
            "domain_y": domain.domain_y,
            "domain_z": domain.domain_z,
            "upstream": domain.upstream,
        },
        "coordinate_system": {
            "x": "horizontal (m)",
            "y": "up/sky (m), building growth direction",
            "z": "horizontal (m)",
        },
        "buildings": [b.to_dict() for b in buildings],
    }
    json_path = dsco_path.with_suffix(".json")
    try:
        json_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [OK] 元数据：{json_path.name}")
    except Exception as exc:
        print(f"  [WARN] 保存元数据失败：{str(exc)[:100]}")


def _parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="批量生成建筑模型文件 (.dsco)")
    parser.add_argument("--count", type=int, default=30, help="生成文件数量")
    parser.add_argument("--buildings", nargs=2, type=int, default=[20, 50], help="建筑数量范围")
    parser.add_argument("--area-size", type=float, default=90.0, help="建筑分布区域边长 (m)")
    parser.add_argument("--domain-x", type=float, default=410.0, help="壳体 X 方向尺寸 (m)")
    parser.add_argument("--domain-y", type=float, default=240.0, help="壳体 Y 方向尺寸 (m)")
    parser.add_argument("--domain-z", type=float, default=650.0, help="壳体 Z 方向尺寸 (m)")
    parser.add_argument(
        "--upstream",
        type=float,
        default=160.0,
        help="建筑区前缘距入口距离 (m)，默认 160 (=2H)",
    )
    parser.add_argument(
        "--output", type=str, default="3D/fluent_batch/geometry/", help="输出文件夹"
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def main() -> None:  # pragma: no cover
    """命令行入口。"""
    args = _parse_args()

    print("=" * 60)
    print("批量生成建筑模型文件 (.dsco)")
    print("=" * 60)

    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    domain = DomainConfig(
        domain_x=args.domain_x,
        domain_y=args.domain_y,
        domain_z=args.domain_z,
        upstream=args.upstream,
    )
    distribution = BuildingDistribution(
        count_range=(args.buildings[0], args.buildings[1]),
        area_size=args.area_size,
        min_gap=6.0,
    )

    print("\n配置:")
    print(f"  壳体尺寸：{domain.domain_x}m × {domain.domain_y}m × {domain.domain_z}m")
    print(f"  壳体顶点：(0,0,0) 到 ({domain.domain_x},{domain.domain_y},{domain.domain_z})")
    print(f"  建筑区域：XZ 平面中心 {distribution.area_size}m×{distribution.area_size}m")
    print(
        f"  建筑范围：X: {domain.domain_x / 2 - distribution.area_size / 2:.1f}~"
        f"{domain.domain_x / 2 + distribution.area_size / 2:.1f}, "
        f"Z: {domain.upstream}~{domain.upstream + distribution.area_size} (Y=0 地面)"
    )
    print("  建筑高度：沿 Y 轴正方向 (朝上)")
    print(f"  建筑数量：{distribution.count_range[0]} ~ {distribution.count_range[1]} 个/文件")
    print("  建筑尺寸：2×2×5m ~ 20×20×80m (1m 分辨率)")
    print(f"  建筑间距：≥ {distribution.min_gap}m")
    print("  输出格式：.dsco (Discovery)")
    print(f"  输出文件夹：{output_dir}")
    print(f"  生成数量：{args.count} 个文件")

    print("\n开始生成...")
    t_start = time.time()

    for i in range(args.count):
        filename = f"building_{i:04d}.dsco"
        output_path = output_dir / filename

        print(f"\n[{i + 1}/{args.count}] {filename}")

        buildings = generate_buildings(rng, distribution, domain)

        try:
            create_dsco(buildings, output_path, domain)
            print(f"  [OK] 已完成 ({len(buildings)} 个建筑)")
            save_buildings_metadata(buildings, output_path, i, args.seed, distribution, domain)
        except Exception as exc:
            print(f"  [FAIL] {str(exc)[:100]}")

    t_elapsed = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"完成！耗时 {t_elapsed:.1f} 秒")
    print(f"输出文件夹：{output_dir}")
    print("=" * 60)

    print("\n下一步:")
    print("  1. 在 Fluent/Discovery 中打开每个 .dsco 文件")
    print("  2. 设置边界条件 (Inlet: 5 m/s, Outlet: 0 Pa)")
    print("  3. 生成网格")
    print("  4. 保存为 .msh.h5 文件到：3D/fluent_batch/meshed/")
    print("  5. 运行自动化仿真:")
    print("     python 3D/batch_run_fluent.py --mesh-dir 3D/fluent_batch/meshed/")


if __name__ == "__main__":
    main()
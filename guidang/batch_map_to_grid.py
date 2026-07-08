"""
批量映射速度场到 Grid

功能:
- 读取所有 CSV 速度场文件
- 插值到 100×100×100 Grid
- 保存为 .npy 文件

坐标系约定（与 visualize_fluent_building_wind.py 一致）：
- 模型坐标系：X（水平）、Y（朝上/高度）、Z（水平/顺风向）
- 默认提取区域：X∈[50,150], Y∈[0,100], Z∈[30,130]  （100m 正方体）
- 输出 wind_3d 索引 [i,j,k] 对应模型坐标 (X=50+i, Y=j, Z=30+k)

用法:
  # 默认范围（100m 提取区）
  python 3D/batch_map_to_grid.py --csv-dir 3D/fluent_batch/results/

  # 自定义提取范围
  python 3D/batch_map_to_grid.py \
      --csv-dir 3D/fluent_batch/results/ \
      --x-bounds 50 150 --y-bounds 0 100 --z-bounds 30 130
"""

import numpy as np
import pandas as pd
from scipy.interpolate import griddata
import os
import argparse
import glob


def _detect_csv_format(df) -> tuple:
    """
    根据列名自动识别 Fluent 导出格式，返回 (coord_cols, velocity_cols)。

    支持格式：
      - 标准格式：x,y,z,vx,vy,vz
      - Fluent 默认格式：cellnumber, x-coordinate, y-coordinate, z-coordinate, z-velocity, y-velocity, x-velocity
      - Fluent 无 cellnumber：x-coordinate, y-coordinate, z-coordinate, z-velocity, y-velocity, x-velocity
    """
    col_map = {str(c).strip().lower(): c for c in df.columns}

    if all(c in col_map for c in ["x", "y", "z", "vx", "vy", "vz"]):
        return [col_map["x"], col_map["y"], col_map["z"]], [col_map["vx"], col_map["vy"], col_map["vz"]]

    if "x-coordinate" in col_map and "x-velocity" in col_map:
        return (
            [col_map["x-coordinate"], col_map["y-coordinate"], col_map["z-coordinate"]],
            [col_map["x-velocity"], col_map["y-velocity"], col_map["z-velocity"]]
        )

    n = len(df.columns)
    if n == 6:
        print("  [WARN] 无法识别列名，按 6 列兜底：前3列为坐标，后3列为速度 (vx,vy,vz)")
        return list(df.columns[0:3]), list(df.columns[3:6])
    if n == 7:
        print("  [WARN] 无法识别列名，按 7 列兜底：cellnumber + 坐标 + 速度 (vx,vy,vz)")
        return list(df.columns[1:4]), list(df.columns[4:7])

    raise ValueError(f"无法识别的 CSV 列：{list(df.columns)}")


def map_velocity_to_grid(csv_path, output_npy, grid_size=100,
                         x_bounds=(50.0, 150.0), y_bounds=(0.0, 100.0), z_bounds=(30.0, 130.0)):
    """
    将 CSV 速度场映射到 Grid

    Parameters
    ----------
    csv_path : str
        CSV 文件路径
    output_npy : str
        输出 .npy 文件路径
    grid_size : int
        Grid 尺寸 (默认 100×100×100)
    x_bounds : tuple
        模型 X 范围 (默认 50~150)
    y_bounds : tuple
        模型 Y 范围 (默认 0~100)
    z_bounds : tuple
        模型 Z 范围 (默认 30~130)
    """
    print(f"  读取：{os.path.basename(csv_path)}")

    # 读取 CSV 并自动识别列
    try:
        df = pd.read_csv(csv_path)
        coord_cols, velocity_cols = _detect_csv_format(df)
        coords = df[coord_cols].values
        velocities = df[velocity_cols].values
        print(f"  识别列：坐标={coord_cols}, 速度={velocity_cols}")
    except Exception as e:
        print(f"  [FAIL] CSV 读取失败: {e}")
        return False

    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    vx, vy, vz = velocities[:, 0], velocities[:, 1], velocities[:, 2]

    print(f"  数据点：{len(coords)}")
    print(f"  目标范围：X={x_bounds}, Y={y_bounds}, Z={z_bounds}")

    # 创建 Grid 坐标（与 visualize_fluent_building_wind.py 的 GRID_BOUNDS 一致）
    xi = np.linspace(x_bounds[0], x_bounds[1], grid_size)
    yi = np.linspace(y_bounds[0], y_bounds[1], grid_size)
    zi = np.linspace(z_bounds[0], z_bounds[1], grid_size)
    XI, YI, ZI = np.meshgrid(xi, yi, zi, indexing='ij')

    # 插值
    points = np.column_stack([x, y, z])
    print(f"  插值到 {grid_size}×{grid_size}×{grid_size} Grid...")

    vx_grid = griddata(points, vx, (XI, YI, ZI), method='linear', fill_value=0)
    vy_grid = griddata(points, vy, (XI, YI, ZI), method='linear', fill_value=0)
    vz_grid = griddata(points, vz, (XI, YI, ZI), method='linear', fill_value=0)

    # 组合为 (grid_size, grid_size, grid_size, 3) 数组
    wind_3d = np.stack([vx_grid, vy_grid, vz_grid], axis=-1)

    # 保存
    np.save(output_npy, wind_3d)
    print(f"  [OK] 已保存：{os.path.basename(output_npy)}")

    speeds = np.linalg.norm(wind_3d, axis=-1)
    print(f"       风速范围：{speeds.min():.2f} ~ {speeds.max():.2f} m/s")

    return True


def main():
    parser = argparse.ArgumentParser(description="批量映射速度场到 Grid")
    parser.add_argument("--csv-dir", type=str, default="3D/fluent_batch/results/", help="CSV 文件夹")
    parser.add_argument("--output-dir", type=str, default="3D/fluent_batch/wind_fields/", help="输出文件夹")
    parser.add_argument("--grid-size", type=int, default=100, help="Grid 尺寸")
    parser.add_argument("--x-bounds", nargs=2, type=float, default=[50.0, 150.0], help="模型 X 范围")
    parser.add_argument("--y-bounds", nargs=2, type=float, default=[0.0, 100.0], help="模型 Y 范围")
    parser.add_argument("--z-bounds", nargs=2, type=float, default=[30.0, 130.0], help="模型 Z 范围")
    args = parser.parse_args()

    print("=" * 60)
    print("批量映射速度场到 Grid")
    print("=" * 60)

    # 查找所有 CSV 文件
    csv_files = sorted(glob.glob(os.path.join(args.csv_dir, "*.csv")))

    if not csv_files:
        print(f"\n[ERROR] 未找到 CSV 文件在：{args.csv_dir}")
        return

    print(f"\n找到 {len(csv_files)} 个 CSV 文件")
    print(f"输出文件夹：{args.output_dir}")
    print(f"目标范围：X={tuple(args.x_bounds)}, Y={tuple(args.y_bounds)}, Z={tuple(args.z_bounds)}")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n开始映射...")
    success_count = 0

    for i, csv_path in enumerate(csv_files):
        filename = os.path.basename(csv_path).replace(".csv", "")
        output_npy = os.path.join(args.output_dir, f"{filename}.npy")

        print(f"\n[{i+1}/{len(csv_files)}] {filename}")

        try:
            if map_velocity_to_grid(
                csv_path, output_npy, args.grid_size,
                x_bounds=tuple(args.x_bounds),
                y_bounds=tuple(args.y_bounds),
                z_bounds=tuple(args.z_bounds),
            ):
                success_count += 1
        except Exception as e:
            print(f"  [ERROR] {str(e)[:100]}")

    print(f"\n" + "=" * 60)
    print(f"完成！成功 {success_count}/{len(csv_files)} 个文件")
    print(f"输出文件夹：{args.output_dir}")
    print("=" * 60)

    print(f"\n使用示例:")
    print(f"  import numpy as np")
    print(f"  wind_3d = np.load('{args.output_dir}building_0000.npy')")
    print(f"  print(wind_3d.shape)  # (100, 100, 100, 3)")


if __name__ == "__main__":
    main()

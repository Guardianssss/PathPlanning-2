"""
批量映射速度场到 Grid (高性能 KDTree 版)

功能:
- 读取 Fluent 导出的 CSV 速度场文件
- 根据建筑物物理坐标截取目标区域 (外扩 5m)
- 1m 分辨率生成 3D 栅格地图
- 使用 KDTree 极速映射速度矢量并保存为 .npy
"""

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
import os
import argparse
import glob
import time

def _detect_csv_format(df) -> tuple:
    """
    根据列名自动识别 Fluent 导出格式，返回 (coord_cols, velocity_cols)。

    支持格式：
      - 标准格式：x,y,z,vx,vy,vz
      - Fluent 默认格式：cellnumber, x-coordinate, y-coordinate, z-coordinate, z-velocity, y-velocity, x-velocity
      - Fluent 无 cellnumber：x-coordinate, y-coordinate, z-coordinate, z-velocity, y-velocity, x-velocity
    """
    # 建立 清洗后列名 -> 原始列名 的映射
    col_map = {str(c).strip().lower(): c for c in df.columns}

    # 标准格式
    if all(c in col_map for c in ["x", "y", "z", "vx", "vy", "vz"]):
        return [col_map["x"], col_map["y"], col_map["z"]], [col_map["vx"], col_map["vy"], col_map["vz"]]

    # Fluent 默认格式（带 cellnumber，速度顺序 z,y,x）
    if "cellnumber" in col_map and "x-coordinate" in col_map and "x-velocity" in col_map:
        return (
            [col_map["x-coordinate"], col_map["y-coordinate"], col_map["z-coordinate"]],
            [col_map["x-velocity"], col_map["y-velocity"], col_map["z-velocity"]]
        )

    # Fluent 无 cellnumber 格式（速度顺序 z,y,x）
    if "x-coordinate" in col_map and "x-velocity" in col_map:
        return (
            [col_map["x-coordinate"], col_map["y-coordinate"], col_map["z-coordinate"]],
            [col_map["x-velocity"], col_map["y-velocity"], col_map["z-velocity"]]
        )

    # 兜底：按列数猜测
    n = len(df.columns)
    if n == 6:
        print("  [WARN] 无法识别列名，按 6 列兜底：前3列为坐标，后3列为速度 (vx,vy,vz)")
        return list(df.columns[0:3]), list(df.columns[3:6])
    if n == 7:
        print("  [WARN] 无法识别列名，按 7 列兜底：cellnumber + 坐标 + 速度 (vx,vy,vz)")
        return list(df.columns[1:4]), list(df.columns[4:7])

    raise ValueError(f"无法识别的 CSV 列：{list(df.columns)}")


def map_velocity_to_grid(csv_path, output_npy):
    """
    将 CSV 速度场映射到目标 Grid
    """
    print(f"\n  读取：{os.path.basename(csv_path)}")
    t0 = time.time()

    # 1. 使用 Pandas 高速读取 CSV (跳过可能的脏头，取对应列)
    try:
        df = pd.read_csv(csv_path)
        coord_cols, velocity_cols = _detect_csv_format(df)
        coords = df[coord_cols].values
        velocities = df[velocity_cols].values
        print(f"  识别列：坐标={coord_cols}, 速度={velocity_cols}")
    except Exception as e:
        print(f"  [FAIL] CSV 读取失败: {e}")
        return False

    print(f"  读取到 {len(coords)} 个数据点 (耗时 {time.time()-t0:.2f}s)")

    # 2. 划定目标区域 (1m 分辨率)
    # 建筑物区域: X:55~145, Z:35~125, 高度Y假设最高80m
    # 向外扩 5m 的边界：
    x_min, x_max = 50.0, 150.0
    z_min, z_max = 30.0, 130.0
    y_min, y_max = 0.0, 100.0   # 高度取 0 到 100m 保证覆盖建筑物

    # 使用 np.arange 确保严格的 1m 步长
    # 生成的维度将刚好是 100 x 100 x 100
    xi = np.arange(x_min, x_max, 1.0)
    yi = np.arange(y_min, y_max, 1.0)
    zi = np.arange(z_min, z_max, 1.0)
    
    # 建立 3D 网格坐标
    XI, YI, ZI = np.meshgrid(xi, yi, zi, indexing='ij')
    grid_shape = XI.shape
    
    # 将网格坐标展平，方便输入 KDTree
    target_points = np.column_stack([XI.ravel(), YI.ravel(), ZI.ravel()])
    print(f"  目标 Grid 大小: {grid_shape[0]}×{grid_shape[1]}×{grid_shape[2]} (分辨率 1m)")

    # 3. 使用 KDTree 进行极速最近邻映射
    print(f"  构建 KDTree 并映射流场 (极速模式)...")
    t1 = time.time()
    
    # 构建树
    tree = KDTree(coords)
    # 寻找每个目标网格点距离最近的 CFD 节点 (k=1)
    distances, indices = tree.query(target_points, k=1)
    
    # 根据索引获取对应的速度矢量
    mapped_velocities = velocities[indices]
    
    # （可选安全机制）如果网格点距离最近的流场数据点超过一定距离（比如建筑内部实体没有流场数据），将其设为 0
    # 由于我们只需要建筑物外的流场， Fluent 里建筑内部通常是被掏空的（没有网格）
    # 如果提取时建筑内部找到了很远的外部点，应当置零表示障碍物
    mapped_velocities[distances > 2.0] = [0.0, 0.0, 0.0]

    # 将一维数据重新塑形回 3D 网格结构: (100, 100, 100, 3)
    wind_3d = mapped_velocities.reshape(grid_shape[0], grid_shape[1], grid_shape[2], 3)
    
    print(f"  映射完成 (耗时 {time.time()-t1:.2f}s)")

    # 4. 保存文件
    np.save(output_npy, wind_3d)
    print(f"  [OK] 已保存：{os.path.basename(output_npy)}")

    # 简单统计分析
    speeds = np.linalg.norm(wind_3d, axis=-1)
    print(f"       有效风速范围：{speeds.min():.2f} ~ {speeds.max():.2f} m/s")

    return True

def main():
    parser = argparse.ArgumentParser(description="批量映射速度场到 Grid")
    parser.add_argument("--csv-dir", type=str, default="3D/fluent_batch/results/", help="CSV 文件夹")
    parser.add_argument("--output-dir", type=str, default="3D/fluent_batch/wind_fields/", help="输出文件夹")
    args = parser.parse_args()

    print("=" * 60)
    print("生成无人机 3D 栅格风场地图 (KDTree)")
    print("=" * 60)

    csv_files = sorted(glob.glob(os.path.join(args.csv_dir, "*.csv")))

    if not csv_files:
        print(f"\n[ERROR] 未找到 CSV 文件在：{args.csv_dir}")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    success_count = 0

    for i, csv_path in enumerate(csv_files):
        filename = os.path.basename(csv_path).replace(".csv", "")
        output_npy = os.path.join(args.output_dir, f"{filename}.npy")

        print(f"\n[{i+1}/{len(csv_files)}] {filename}")
        try:
            if map_velocity_to_grid(csv_path, output_npy):
                success_count += 1
        except Exception as e:
            print(f"  [ERROR] 处理失败: {str(e)}")

    print(f"\n" + "=" * 60)
    print(f"完成！成功 {success_count}/{len(csv_files)} 个文件")
    print("=" * 60)

if __name__ == "__main__":
    main()
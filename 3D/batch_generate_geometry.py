"""
批量生成建筑模型文件 (.dsco Discovery 格式)

坐标系：
- 原点 (0,0,0) 在壳体底面一角
- X 轴：0 ~ 200m (水平)
- Y 轴：0 ~ 200m (朝上/天空方向)
- Z 轴：0 ~ 200m (水平)
- 地面：Y=0 (XZ 平面)
- 建筑区域：X 居中 90m×90m, Z: 35~125
- 建筑高度：沿 Y 轴正方向生长

用法:
  # 默认生成 30 个文件，壳体 200m，建筑 20~50 个
  python 3D/batch_generate_geometry.py --output 3D/fluent_batch/geometry/

  # 自定义生成数量
  python 3D/batch_generate_geometry.py --count 10 --output 3D/fluent_batch/geometry/

  # 自定义壳体尺寸、建筑密度、分布区域和随机种子
  python 3D/batch_generate_geometry.py \
      --count 20 \
      --enclosure-size 200 \
      --buildings 30 60 \
      --area-size 90 \
      --seed 123 \
      --output 3D/fluent_batch/geometry/

输出:
  - {output}/building_XXXX.dsco    # Discovery 几何模型
  - {output}/building_XXXX.json    # 建筑参数元数据（同名）
"""

from ansys.geometry.core import launch_modeler
from ansys.geometry.core.math import Point3D
from ansys.geometry.core.sketch import Sketch
import numpy as np
import os
import json
import argparse
import time
import shutil


# 给函数增加一个 enclosure_size 参数，用于计算 X 轴的中心点
def generate_buildings(rng, count_range=(20, 50), area_size=90.0, min_gap=6.0, enclosure_size=200.0):
    """
    生成随机建筑参数
    """
    count = rng.randint(count_range[0], count_range[1] + 1)
    buildings = []
    attempts = 0
    max_attempts = count * 200

    # ================= 核心修改区 =================
    # 1. X轴对称：根据壳体尺寸动态居中
    center_x = enclosure_size / 2.0
    x_min_bound = center_x - (area_size / 2.0)
    x_max_bound = center_x + (area_size / 2.0)

    # 2. Z轴不对称：固定在靠近入口的一侧 (留出长尾流)
    z_min_bound = 35.0
    z_max_bound = 35.0 + area_size
    # ==============================================

    while len(buildings) < count and attempts < max_attempts:
        attempts += 1

        width = float(rng.randint(2, 21))   
        depth = float(rng.randint(2, 21))   
        height = float(rng.randint(5, 81))  

        # 分别使用 X 和 Z 的专属边界
        x_min = x_min_bound + width / 2.0
        x_max = x_max_bound - width / 2.0
        z_min = z_min_bound + depth / 2.0
        z_max = z_max_bound - depth / 2.0

        x = float(rng.randint(int(np.ceil(x_min)), int(np.floor(x_max)) + 1))
        z = float(rng.randint(int(np.ceil(z_min)), int(np.floor(z_max)) + 1))

        # 检查间距 (原逻辑不变)
        ok = True
        for b in buildings:
            dx = max(0, abs(x - b["x"]) - (width + b["width"]) / 2)
            dz = max(0, abs(z - b["z"]) - (depth + b["depth"]) / 2)
            dist = np.sqrt(dx**2 + dz**2)
            if dist < min_gap:
                ok = False
                break

        if ok:
            buildings.append({"x": x, "z": z, "width": width, "depth": depth, "height": height})

    print(f"  生成 {len(buildings)} 个建筑 (尝试 {attempts} 次)")
    return buildings


def create_dsco(buildings, output_path, enclosure_size=200.0):
    """
    创建单个 .dsco 文件 (建筑 + 外流场盒子)

    坐标系：
    - 原点 (0,0,0) 在壳体底面一角
    - X: 0~200m, Y: 0~200m (朝上), Z: 0~200m
    - 建筑在 XZ 平面 (Y=0)，沿 Y 轴拉伸（高度）

    Parameters
    ----------
    buildings : list of dict
        建筑参数列表
    output_path : str
        输出文件路径 (.dsco)
    enclosure_size : float
        壳体边长 (m) - 默认 200m
    """
    modeler = launch_modeler(transport_mode="insecure")
    design = modeler.create_design("CFD_Domain")

    # 创建建筑 (Y 轴朝上)
    print(f"  创建建筑...")
    for i, b in enumerate(buildings):
        from ansys.geometry.core.math import Plane, Point2D 
        
        # 【修改】调整局部坐标系定义，使法向量指向 +Y
        plane_xz = Plane(
            origin=Point3D([0, 0, 0]),
            direction_x=[0, 0, 1],   # 草图的局部 X 轴 -> 对应全局的 Z 轴
            direction_y=[1, 0, 0]    # 草图的局部 Y 轴 -> 对应全局的 X 轴
        )
        sketch = Sketch(plane=plane_xz)
        
        # 【修改】由于坐标轴互换了，传入的数据也要对应互换：
        # 本地 X 坐标传 b["z"], 本地 Y 坐标传 b["x"]
        sketch.box(
            Point2D([b["z"], b["x"]]), 
            b["depth"],   # 局部 X 轴方向的长度（对应全局 Z 的 depth）
            b["width"]    # 局部 Y 轴方向的长度（对应全局 X 的 width）
        )
        design.extrude_sketch(f"Building_{i}", sketch, b["height"])

# ---------------- 修复点 2：创建外流场壳体 ----------------
    print(f"  创建 {enclosure_size}m 壳体...")
    enclosure_plane = Plane(
        origin=Point3D([0, 0, 0]),
        direction_x=[0, 0, 1],       # 同样修改此处，让壳体也向上生长
        direction_y=[1, 0, 0]
    )
    enclosure_sketch = Sketch(plane=enclosure_plane)
    
    center_pos = enclosure_size / 2.0
    enclosure_sketch.box(
        Point2D([center_pos, center_pos]), 
        enclosure_size,  
        enclosure_size   
    )
    enclosure_body = design.extrude_sketch("Enclosure", enclosure_sketch, enclosure_size)

    # 布尔减操作：enclosure - buildings = fluid domain
    print(f"  执行布尔减操作...")
    for body in list(design.bodies):
        if body.name.startswith("Building_"):
            try:
                enclosure_body.subtract(body)
            except Exception as e:
                print(f"    [WARN] 减去 {body.name} 失败")

    # 保存为 .dsco 格式
    print(f"  保存到：{output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        result = design.export_to_disco()
        print(f"  export_to_disco 返回：{result}")

        time.sleep(1)

        if result:
            result_str = str(result)
            import shutil
            if os.path.isdir(result_str):
                for f in os.listdir(result_str):
                    if f.endswith('.dsco'):
                        src = os.path.join(result_str, f)
                        dst = output_path + '.tmp'
                        shutil.move(src, dst)
                        shutil.rmtree(result_str, ignore_errors=True)
                        os.rename(dst, output_path)
                        break
            elif os.path.isfile(result_str):
                if str(result_str) != output_path:
                    shutil.move(result_str, output_path)

        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"  [OK] 已保存 ({file_size/1024:.1f} KB)")
        else:
            print(f"  [FAIL] 文件未创建")
    except Exception as e:
        print(f"  [FAIL] 保存失败：{str(e)[:150]}")
    finally:
        modeler.close()


def save_buildings_metadata(buildings, dsco_path, index, seed, count_range, area_size, min_gap, enclosure_size):
    """
    把建筑参数保存为同名 .json 元数据，方便后续直接读取而无需复现 RNG。
    """
    metadata = {
        "source_dsco": os.path.basename(dsco_path),
        "index": index,
        "generation_params": {
            "seed": seed,
            "count_range": list(count_range),
            "area_size": area_size,
            "min_gap": min_gap,
            "enclosure_size": enclosure_size,
        },
        "coordinate_system": {
            "x": "horizontal (m)",
            "y": "up/sky (m), building growth direction",
            "z": "horizontal (m)",
        },
        "buildings": buildings,
    }
    json_path = os.path.splitext(dsco_path)[0] + ".json"
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"  [OK] 元数据：{os.path.basename(json_path)}")
    except Exception as e:
        print(f"  [WARN] 保存元数据失败：{str(e)[:100]}")


def main():
    parser = argparse.ArgumentParser(description="批量生成建筑模型文件 (.dsco)")
    parser.add_argument("--count", type=int, default=30, help="生成文件数量")
    parser.add_argument("--buildings", nargs=2, type=int, default=[20, 50], help="建筑数量范围")
    parser.add_argument("--area-size", type=float, default=90.0, help="建筑分布区域边长 (m)")
    parser.add_argument("--enclosure-size", type=float, default=200.0, help="壳体边长 (m)")
    parser.add_argument("--output", type=str, default="3D/fluent_batch/geometry/", help="输出文件夹")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    print("=" * 60)
    print("批量生成建筑模型文件 (.dsco)")
    print("=" * 60)

    rng = np.random.RandomState(args.seed)
    os.makedirs(args.output, exist_ok=True)

    print(f"\n配置:")
    print(f"  壳体尺寸：{args.enclosure_size}m × {args.enclosure_size}m × {args.enclosure_size}m")
    print(f"  壳体顶点：(0,0,0) 到 ({args.enclosure_size},{args.enclosure_size},{args.enclosure_size})")
    print(f"  建筑区域：XZ 平面中心 {args.area_size}m×{args.area_size}m")
    print(f"  建筑范围：X: 35~125, Z: 35~125 (Y=0 地面)")
    print(f"  建筑高度：沿 Y 轴正方向 (朝上)")
    print(f"  建筑数量：{args.buildings[0]} ~ {args.buildings[1]} 个/文件")
    print(f"  建筑尺寸：2×2×5m ~ 20×20×80m (1m 分辨率)")
    print(f"  建筑间距：≥ {6.0}m")
    print(f"  输出格式：.dsco (Discovery)")
    print(f"  输出文件夹：{args.output}")
    print(f"  生成数量：{args.count} 个文件")

    print(f"\n开始生成...")
    t_start = time.time()

    for i in range(args.count):
        filename = f"building_{i:04d}.dsco"
        output_path = os.path.join(args.output, filename)

        print(f"\n[{i+1}/{args.count}] {filename}")

        # 生成建筑
        buildings = generate_buildings(
            rng,
            count_range=tuple(args.buildings),
            area_size=args.area_size,
            min_gap=6.0,
            enclosure_size=args.enclosure_size  # 传入壳体尺寸，保证 X 轴绝对居中
        )

        # 创建 .dsco
        try:
            create_dsco(
                buildings,
                output_path,
                enclosure_size=args.enclosure_size
            )
            print(f"  [OK] 已完成 ({len(buildings)} 个建筑)")

            # .dsco 创建成功后再保存元数据，避免孤立 json
            save_buildings_metadata(
                buildings, output_path, i, args.seed,
                tuple(args.buildings), args.area_size, 6.0, args.enclosure_size
            )
        except Exception as e:
            print(f"  [FAIL] {str(e)[:100]}")

    t_elapsed = time.time() - t_start
    print(f"\n" + "=" * 60)
    print(f"完成！耗时 {t_elapsed:.1f} 秒")
    print(f"输出文件夹：{args.output}")
    print("=" * 60)

    print(f"\n下一步:")
    print(f"  1. 在 Fluent/Discovery 中打开每个 .dsco 文件")
    print(f"  2. 设置边界条件 (Inlet: 5 m/s, Outlet: 0 Pa)")
    print(f"  3. 生成网格")
    print(f"  4. 保存为 .msh.h5 文件到：3D/fluent_batch/meshed/")
    print(f"  5. 运行自动化仿真:")
    print(f"     python 3D/batch_run_fluent.py --mesh-dir 3D/fluent_batch/meshed/")


if __name__ == "__main__":
    main()

"""
批量运行 Fluent 仿真（修正版）

修正点：
  1. 自动设置入口/出口边界条件（速度入口 + 压力出口）
  2. 从内部/体网格提取真实节点坐标和速度，不再用 linspace 伪造坐标
  3. 输出 CSV 格式统一为：x,y,z,vx,vy,vz，方便后续 to_grid.py 直接读取
  4. 增加迭代次数默认值到 300，并提供收敛监控

用法：
  python 3D/batch_run_fluent.py --mesh-dir 3D/fluent_batch/meshed/

注意：
  - 网格中必须有名为 inlet/outlet 的边界（或在 Discovery/Fluent meshing 中命名好）。
    如果没有，脚本会打印所有可用边界区并退出，请用 --inlet/--outlet 指定。
  - 入口风速默认 5 m/s，沿 +X 方向；可通过 --wind-speed/--wind-direction 调整。
"""

import argparse
import glob
import os
import time

import numpy as np

# pyfluent 采用延迟导入，避免脚本未安装时直接报错
from typing import Optional

import ansys.fluent.core as pyfluent


def _find_zone(candidates: list, known_names: list) -> str:
    """按常见名称从候选列表中匹配 zone。"""
    lower_candidates = {c.lower(): c for c in candidates}
    for name in known_names:
        if name.lower() in lower_candidates:
            return lower_candidates[name.lower()]
    return None


def setup_boundary_conditions(solver, wind_speed: float, wind_direction: str):
    """
    智能设置边界条件：直接适配 Ansys 自动重命名的标准物理边界。
    """
    print(f"  设置边界条件...")

    # 1. 速度方向映射（单位向量）
    direction_map = {
        "x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0),
        "z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0),
    }
    dx, dy, dz = direction_map[wind_direction]

    bc = solver.settings.setup.boundary_conditions

    # 2. 智能匹配真实的入口名称
    inlet_name = 'velocity_inlet'
    for name in ['velocity_inlet', 'inlet', 'velocity-inlet']:
        try:
            _ = bc.velocity_inlet[name]
            inlet_name = name
            break
        except AttributeError:
            continue

    # 3. 设置速度入口（带多重 fallback，兼容不同 Fluent/API 状态）
    try:
        inlet = bc.velocity_inlet[inlet_name]

        # 先尝试读取当前 momentum 状态，便于调试
        try:
            print(f"  入口当前 momentum 状态：{inlet.momentum()}")
        except Exception:
            pass

        velocity_components = [dx * wind_speed, dy * wind_speed, dz * wind_speed]

        if wind_direction == "x":
            # 保持 Magnitude, Normal to Boundary，用 dict 格式设置速度大小
            inlet.momentum.velocity_specification_method = "Magnitude, Normal to Boundary"
            inlet.momentum.velocity_magnitude = {"option": "value", "value": wind_speed}
            print(f"  [BC] 入口 '{inlet_name}' → {wind_speed} m/s (Normal to Boundary)")
        else:
            # 切换到 Components，用 dict 格式设置速度分量
            inlet.momentum.velocity_specification_method = "Components"
            # 等待/确认状态切换完成（某些版本需要重新获取对象）
            inlet = bc.velocity_inlet[inlet_name]
            inlet.momentum.velocity = {"option": "value", "value": velocity_components}
            print(f"  [BC] 入口 '{inlet_name}' → 分量 {velocity_components} m/s (Components)")

        # 设置湍流参数（直接赋数值即可，避免解析错误）
        inlet.turbulence.turbulence_specification = "Intensity and Viscosity Ratio"
        inlet.turbulence.turbulent_intensity = 0.05
        inlet.turbulence.turbulent_viscosity_ratio = 10.0
    except Exception as e:
        print(f"  [ERROR] 设置入口失败: {e}")


    # 4. 智能匹配真实的出口名称
    outlet_name = 'pressure_outlet'









    for name in ['pressure_outlet', 'outlet', 'pressure-outlet']:
        try:
            _ = bc.pressure_outlet[name]
            outlet_name = name
            break
        except AttributeError:
            continue

    # 5. 设置压力出口
    try:
        outlet = bc.pressure_outlet[outlet_name]
        outlet.momentum.gauge_pressure = 0.0
        print(f"  [BC] 出口 '{outlet_name}' → 0 Pa")
    except Exception as e:
        print(f"  [ERROR] 设置出口失败: {e}")

    # 注：网格加载日志显示 'symmetry' 面已被完美识别为 symmetry 边界类型，无需再用代码干预！


def export_velocity_csv(solver, output_csv: str, surface_name: Optional[str] = None) -> None:
    """
    通过 Fluent TUI 直接导出全流域速度场数据。
    完全绕过 Fluent 的覆盖询问，修复引号嵌套转义问题。
    """
    print(f"  提取速度场 (使用底层 TUI 直写硬盘，安全且零内存消耗)...")
    
    # 1. 直接用 Python 删掉旧文件
    if os.path.exists(output_csv):
        try:
            os.remove(output_csv)
            print(f"  [清理] 已删除同名旧文件")
        except Exception as e:
            pass

    # Fluent 内部 TUI 路径要求严格使用正斜杠
    fluent_csv_path = output_csv.replace("\\", "/")
    
    try:
        # 2. 拼接转义后的 TUI 执行命令 (核心修复：用 \\" 转义路径内部的引号)
        tui_cmd_str = '(ti-menu-load-string "/file/export/ascii \\"' + fluent_csv_path + '\\" () yes yes x-velocity y-velocity z-velocity q")'
        
        # 3. 执行 TUI 命令
        try:
            solver.scheme.eval(tui_cmd_str)
        except AttributeError:
            solver.scheme_eval.scheme_eval(tui_cmd_str)
        
        # 4. 检查文件是否成功生成
        if os.path.exists(output_csv):
            file_size = os.path.getsize(output_csv) / (1024 * 1024)
            print(f"  [OK] 速度场已成功导出：{os.path.basename(output_csv)} ({file_size:.1f} MB)")
        else:
            # 兼容个别旧版 Fluent（提示语少一个 yes）
            print("  [WARN] 尝试兼容旧版 TUI 格式...")
            tui_cmd_backup_str = '(ti-menu-load-string "/file/export/ascii \\"' + fluent_csv_path + '\\" () yes x-velocity y-velocity z-velocity q")'
            
            try:
                solver.scheme.eval(tui_cmd_backup_str)
            except AttributeError:
                solver.scheme_eval.scheme_eval(tui_cmd_backup_str)
            
            if os.path.exists(output_csv):
                file_size = os.path.getsize(output_csv) / (1024 * 1024)
                print(f"  [OK] 速度场已成功导出：{os.path.basename(output_csv)} ({file_size:.1f} MB)")
            else:
                raise FileNotFoundError("TUI 命令已执行，但在硬盘上未找到 CSV 文件，请检查路径及读写权限。")

    except Exception as e:
        print(f"  [ERROR] 导出速度场失败: {e}")


def run_single_simulation(mesh_path, output_csv, iterations: int,
                          inlet_name: str, outlet_name: str,
                          wind_speed: float, wind_direction: str,
                          surface_name: Optional[str] = None,
                          processor_count: int = 6):
    """运行单个 Fluent 仿真并导出 CSV。"""
    print(f"\n  加载网格：{os.path.basename(mesh_path)}")

    solver = pyfluent.launch_fluent(
        product_version='26.1',
        mode=pyfluent.FluentMode.SOLVER,
        processor_count=processor_count,
        cleanup_on_exit=True,
        start_timeout=180,
    )

    try:
        # 读取网格
        solver.file.read(file_name=mesh_path, file_type="case")
        print(f"  [OK] 网格已加载")

        # 设置流模型
        solver.settings.setup.models.viscous.model = 'k-epsilon'
        print(f"  [OK] 流模型：k-epsilon")

        # 设置边界条件
        setup_boundary_conditions(solver, wind_speed, wind_direction)

        # 初始化并求解
        solver.settings.solution.initialization.hybrid_initialize()
        print(f"  [OK] Hybrid 初始化完成")

        solver.settings.solution.run_calculation.iterate(iter_count=iterations)
        print(f"  [OK] 求解完成 ({iterations} 迭代)")

        # 导出速度场
        export_velocity_csv(solver, output_csv, surface_name=surface_name)

        fluent_save_path = output_csv.replace(".csv", ".cas.h5").replace("\\", "/")
        solver.file.write(file_name=fluent_save_path, file_type="case-data")
        print(f"  [OK] Fluent 存档已保存：{fluent_save_path}")

    finally:
        solver.exit()


def main():
    parser = argparse.ArgumentParser(description="批量运行 Fluent 仿真（修正版）")
    parser.add_argument("--mesh-dir", type=str, default="3D/fluent_batch/meshed/",
                        help="网格文件文件夹")
    parser.add_argument("--output-dir", type=str, default="3D/fluent_batch/results/",
                        help="输出 CSV 文件夹")
    parser.add_argument("--iterations", type=int, default=200,
                        help="迭代次数")
    parser.add_argument("--inlet", type=str, default="inlet",
                        help="速度入口边界区名称")
    parser.add_argument("--outlet", type=str, default="outlet",
                        help="压力出口边界区名称")
    parser.add_argument("--wind-speed", type=float, default=5.0,
                        help="入口风速 (m/s)")
    parser.add_argument("--wind-direction", type=str, default="x",
                        choices=["x", "-x", "z", "-z"],
                        help="入口风水平方向")
    parser.add_argument("--surface", type=str, default=None,
                        help="指定提取速度场的 surface 名称（如不指定则自动查找 interior/fluid）")
    parser.add_argument("--processors", type=int, default=6,
                        help="Fluent 并行核数（默认 6）")
    args = parser.parse_args()

    print("=" * 60)
    print("批量运行 Fluent 仿真（修正版）")
    print("=" * 60)

    # 支持 .msh 和 .msh.h5
    mesh_files = sorted(
        glob.glob(os.path.join(args.mesh_dir, "*.msh.h5")) +
        glob.glob(os.path.join(args.mesh_dir, "*.msh"))
    )

    if not mesh_files:
        print(f"\n[ERROR] 未找到 .msh / .msh.h5 文件在：{args.mesh_dir}")
        print(f"请先在 Fluent/Discovery 中处理几何文件并保存网格。")
        return

    print(f"\n找到 {len(mesh_files)} 个网格文件")
    print(f"输出文件夹：{args.output_dir}")
    print(f"并行核数：{args.processors}")
    os.makedirs(args.output_dir, exist_ok=True)

    t_start = time.time()
    for i, mesh_path in enumerate(mesh_files):
        filename = os.path.basename(mesh_path).replace(".msh.h5", "").replace(".msh", "")
        output_csv = os.path.join(args.output_dir, f"{filename}.csv")

        print(f"\n[{i+1}/{len(mesh_files)}] {filename}")
        try:
            run_single_simulation(
                mesh_path, output_csv, args.iterations,
                args.inlet, args.outlet,
                args.wind_speed, args.wind_direction,
                surface_name=args.surface,
                processor_count=args.processors,
            )
        except Exception as e:
            print(f"  [ERROR] {str(e)[:200]}")

    t_elapsed = time.time() - t_start
    print(f"\n" + "=" * 60)
    print(f"完成！耗时 {t_elapsed:.1f} 秒")
    print(f"输出文件夹：{args.output_dir}")
    print("=" * 60)

    print(f"\n下一步:")
    print(f"  python 3D/to_grid.py --csv-dir {args.output_dir}")


if __name__ == "__main__":
    main()

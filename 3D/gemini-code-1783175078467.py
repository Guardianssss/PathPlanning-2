"""
批量运行 Fluent 建筑外流场仿真 (修复版)
"""

import ansys.fluent.core as pyfluent
import os
import argparse
import time
import glob

def run_single_simulation(mesh_path, output_csv, iterations=100, inlet_velocity=5.0):
    """
    运行单个 Fluent 仿真并导出真实流场数据 (适配新版 PyFluent API)
    """
    print(f"\n  加载网格：{os.path.basename(mesh_path)}")

    # 修复警告 1: version='3d' 变更为 dimension=3
    solver = pyfluent.launch_fluent(
        product_version='26.1', 
        mode=pyfluent.FluentMode.SOLVER,
        dimension=3, 
        processor_count=6,
        cleanup_on_exit=True
    )

    try:
        # 修复警告 2: 使用 settings.file 读取网格
        solver.settings.file.read_mesh(file_name=mesh_path)
        print(f"  [OK] 网格已加载")

        # ---------------- 物理模型设置 ----------------
        # 修复警告 3: setup 变更为 settings.setup
        solver.settings.setup.models.viscous.model = 'k-epsilon'
        solver.settings.setup.models.viscous.k_epsilon_model = 'realizable' 
        print(f"  [OK] 流模型：Realizable k-epsilon")

        # ---------------- 边界条件设置 ----------------
        print(f"  设置边界条件...")
        
        # 1. Inlet 设置为速度入口 (修复警告 4: velocity 变更为 velocity_magnitude)
        solver.settings.setup.boundary_conditions.velocity_inlet['inlet'].momentum.velocity_magnitude = inlet_velocity
        
        # 2. Outlet 设置为压力出口 (致命错误修复: change_type 变更为 set_zone_type)
        solver.settings.setup.boundary_conditions.set_zone_type(zone_list=['outlet'], new_type="pressure-outlet")
        
        # 3. 设置天空(top)和两侧(sides)为对称/滑移面
        # 采用 try-except 避免某些命名选择丢失导致的整体脚本崩溃
        try:
            solver.settings.setup.boundary_conditions.set_zone_type(zone_list=['sides'], new_type="symmetry")
        except Exception:
            pass
            
        try:
            solver.settings.setup.boundary_conditions.set_zone_type(zone_list=['top'], new_type="symmetry")
        except Exception:
            pass
            
        print(f"  [OK] 入口风速设为 {inlet_velocity} m/s")

        # ---------------- 求解 ----------------
        print(f"  初始化并开始计算...")
        # 修复警告 5: solution 变更为 settings.solution
        solver.settings.solution.initialization.hybrid_initialize()
        solver.settings.solution.run_calculation.iterate(iter_count=iterations)
        print(f"  [OK] 求解完成 ({iterations} 迭代)")

# ---------------- 导出全流域真实数据 ----------------
        print(f"  提取全流场三维坐标与速度数据...")
        
        export_path = output_csv.replace("\\", "/")
        
        # 【修复点 1】：在 {export_path} 外侧使用 \\" 进行正确的 Scheme 字符串转义
        tui_cmd = f'file/export/ascii \\"{export_path}\\" () yes x-velocity y-velocity z-velocity q'
        
        # 【修复点 2】：更新为最新的 PyFluent API (solver.scheme.eval)，消除黄色警告
        try:
            solver.scheme.eval(f'(ti-menu-load-string "{tui_cmd}")')
        except AttributeError:
            # 向下兼容，防止你使用的 PyFluent 版本刚好处于中间过渡期
            solver.scheme_eval.scheme_eval(f'(ti-menu-load-string "{tui_cmd}")')

        if os.path.exists(output_csv):
            file_size = os.path.getsize(output_csv)
            print(f"  [OK] 数据成功导出：{os.path.basename(output_csv)} ({file_size/1024/1024:.2f} MB)")
            print(f"  [提示] 导出的 CSV 文件包含: x, y, z 以及 u, v, w (三维风速)")
        else:
            print(f"  [FAIL] 导出失败，未找到输出文件。")

    except Exception as e:
        print(f"  [ERROR] 仿真失败：{str(e)}")
    
    finally:
        solver.exit()


def main():
    parser = argparse.ArgumentParser(description="批量运行 Fluent 仿真")
    parser.add_argument("--mesh-dir", type=str, default="3D/fluent_batch/meshed/", help="网格文件文件夹")
    parser.add_argument("--output-dir", type=str, default="3D/fluent_batch/results/", help="输出文件夹")
    parser.add_argument("--iterations", type=int, default=150, help="迭代次数")
    parser.add_argument("--velocity", type=float, default=5.0, help="Inlet风速 (m/s)")
    args = parser.parse_args()

    print("=" * 60)
    print("批量运行 Fluent 仿真 (修复版)")
    print("=" * 60)

    # 注意：确保这里匹配的是你导出的实际格式！
    mesh_files = sorted(glob.glob(os.path.join(args.mesh_dir, "*.msh.h5")) + 
                        glob.glob(os.path.join(args.mesh_dir, "*.msh")))

    if not mesh_files:
        print(f"\n[ERROR] 未找到 .msh 或 .msh.h5 文件在：{args.mesh_dir}")
        print(f"请务必在 Ansys Meshing 中，将网格【File -> Export -> Mesh】导出为 .msh 格式！")
        return

    print(f"\n找到 {len(mesh_files)} 个网格文件")
    print(f"输出文件夹：{args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)

    t_start = time.time()

    for i, mesh_path in enumerate(mesh_files):
        # 兼容 .msh 和 .msh.h5 后缀的去除
        filename = os.path.basename(mesh_path).split('.msh')[0]
        output_csv = os.path.join(args.output_dir, f"{filename}.csv")

        print(f"\n[{i+1}/{len(mesh_files)}] {filename}")
        run_single_simulation(mesh_path, output_csv, args.iterations, args.velocity)

    t_elapsed = time.time() - t_start
    print(f"\n" + "=" * 60)
    print(f"完成！总耗时 {t_elapsed:.1f} 秒")
    print("=" * 60)

if __name__ == "__main__":
    main()
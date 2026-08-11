"""
风场数据生成脚本 — 生成一次，到处使用。

加载地图 → 生成 3D 风场 → 保存为标准 .npz 数据文件。

生成的数据文件可供可视化和规划程序直接加载，无需重新计算。

Usage:
  python demo_generate_wind.py --map map3DWind1 --mode esdf
  python demo_generate_wind.py --map map3DWind1 --mode all              # 三种都生成
  python demo_generate_wind.py --map map3DCBD1 --mode layered_lbm --speed 8 --direction 180
  python demo_generate_wind.py --list-maps                              # 列出可用地图
  python demo_generate_wind.py --list-generated                         # 列出已生成文件
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# 路径配置
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common.wind.corridor_wind_3d import generate_3d_wind_for_map
from wind_io import save_wind_data, list_wind_data_files, DEFAULT_WIND_DATA_DIR

# ---------------------------------------------------------------------------
# 地图注册
# ---------------------------------------------------------------------------
MAP_FILES = {
    "map3D1": PROJECT_ROOT / "maps" / "3D" / "map3D-1.py",
    "map3DWind1": PROJECT_ROOT / "maps" / "3D" / "map3D-wind-1.py",
    "map3DCBD1": PROJECT_ROOT / "maps" / "3D" / "map3D-cbd-1.py",
    "map3DComplex1": PROJECT_ROOT / "maps" / "3D" / "map3D-complex-1.py",
}

MAP_DESCRIPTIONS = {
    "map3D1": "双核城市，十字走廊 (100³)",
    "map3DWind1": "城市 + 3 层风场 (110×110×90)",
    "map3DCBD1": "CBD 径向城市 + 3 层风场 (100³)",
    "map3DComplex1": "复杂城市 + 风险区 (120×120×100)",
}

WIND_MODES = ["esdf", "potential", "layered_lbm"]
MODE_DESCRIPTIONS = {
    "esdf": "ESDF 走廊引导 (最快 ~0.2s)",
    "potential": "势流 Laplace 求解 (物理真实 ~1s)",
    "layered_lbm": "分层 LBM D2Q9 (最高保真 ~60s)",
}


def load_map(map_name: str, seed: int = 0):
    """动态加载地图模块并调用 build_map()。"""
    path = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location(map_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map(seed=seed)


def print_wind_stats(wind_3d: np.ndarray) -> None:
    """打印风场速度统计。"""
    speed = np.sqrt((wind_3d ** 2).sum(axis=-1))
    free = speed[speed > 0.1]
    if free.size == 0:
        print("    (无可通行区域)")
        return
    print(f"    速度: max={speed.max():.1f}  mean(free)={free.mean():.1f}  "
          f"median(free)={np.median(free):.1f} m/s")


def generate_one_mode(
    map_name: str,
    mode: str,
    args: argparse.Namespace,
) -> Optional[Path]:
    """生成单个模式的风场数据并保存。返回输出文件路径。"""
    output_name = f"{map_name}_{mode}_{args.speed:.1f}_{args.direction:.0f}.npz"
    output_path = Path(args.output_dir) / output_name

    if output_path.exists() and not args.force:
        print(f"  [跳过] {output_name} (已存在，使用 --force 覆盖)")
        file_size = output_path.stat().st_size / (1024 * 1024)
        print(f"         大小: {file_size:.1f} MB")
        return output_path

    print(f"  [生成] {mode}: {MODE_DESCRIPTIONS.get(mode, mode)}")

    # 每种模式需要独立的地图副本
    map_ = load_map(map_name, seed=args.seed)

    t0 = time.perf_counter()
    wind_3d = generate_3d_wind_for_map(
        map_,
        mode=mode,
        wind_speed=args.speed,
        direction_deg=args.direction,
        n_steps=args.lbm_steps,
        z_slices=args.z_slices,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0
    print_wind_stats(wind_3d)

    # 保存
    save_wind_data(
        map_,
        str(output_path),
        generation_time_sec=elapsed,
        n_steps=args.lbm_steps if mode == "layered_lbm" else -1,
        z_slices=args.z_slices if mode in ("potential", "layered_lbm") else -1,
        seed=args.seed,
    )

    file_size = output_path.stat().st_size / (1024 * 1024)
    print(f"    耗时: {elapsed:.1f}s  |  文件大小: {file_size:.1f} MB  |  已保存: {output_name}")
    return output_path


def cmd_list_maps() -> None:
    """列出可用地图。"""
    print("可用 3D 地图:")
    print(f"  {'名称':<16} {'大小':<18} {'描述'}")
    print(f"  {'-'*16} {'-'*18} {'-'*40}")
    for name, path in MAP_FILES.items():
        desc = MAP_DESCRIPTIONS.get(name, "")
        print(f"  {name:<16} {'(见 build_map)'}  {desc}")


def cmd_list_generated(args: argparse.Namespace) -> None:
    """列出已生成的风场数据文件。"""
    output_dir = Path(args.output_dir)
    files = list_wind_data_files(str(output_dir))
    if not files:
        print(f"目录 {output_dir} 中没有风场数据文件")
        print(f"运行 'python demo_generate_wind.py --map <name> --mode <mode>' 来生成")
        return

    print(f"已生成的文件 ({output_dir}):")
    total_size = 0.0
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        total_size += size_mb
        print(f"  {f.name:<50} {size_mb:6.1f} MB")
    print(f"  {'-'*56}")
    print(f"  共 {len(files)} 个文件, 总计 {total_size:.1f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="3D 风场数据生成脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --map map3DWind1 --mode esdf                # 单模式生成
  %(prog)s --map map3DWind1 --mode all                  # 三种都生成
  %(prog)s --map map3DCBD1 --mode layered_lbm --speed 8 --direction 180
  %(prog)s --list-maps                                  # 查看可用地图
  %(prog)s --list-generated                             # 查看已生成文件
  %(prog)s --map map3DWind1 --mode all --force          # 强制覆盖
        """,
    )
    parser.add_argument(
        "--map", dest="map_name", default="map3DWind1",
        choices=sorted(MAP_FILES.keys()),
        help="3D 地图名称",
    )
    parser.add_argument(
        "--mode", default="esdf",
        choices=WIND_MODES + ["all"],
        help="风场生成模式 (all = 三种都生成)",
    )
    parser.add_argument("--speed", type=float, default=5.0, help="风速 (m/s)")
    parser.add_argument("--direction", type=float, default=270.0,
                        help="风向角度: 0=+X, 90=+Y, 180=-X, 270=-Y")
    parser.add_argument("--lbm-steps", type=int, default=12000,
                        help="LBM 迭代步数 (layered_lbm 模式)")
    parser.add_argument("--z-slices", type=int, default=5,
                        help="Z 轴切片数 (potential/layered_lbm)")
    parser.add_argument("--seed", type=int, default=0, help="地图随机种子")
    parser.add_argument("--output-dir", default=str(DEFAULT_WIND_DATA_DIR),
                        help="输出目录 (默认 wind_data/)")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的文件")
    parser.add_argument("--list-maps", action="store_true", help="列出可用地图")
    parser.add_argument("--list-generated", action="store_true", help="列出已生成的文件")
    args = parser.parse_args()

    if args.list_maps:
        cmd_list_maps()
        return

    if args.list_generated:
        cmd_list_generated(args)
        return

    # 确保输出目录存在
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"地图: {args.map_name} ({MAP_DESCRIPTIONS.get(args.map_name, '')})")
    print(f"风速: {args.speed:.1f} m/s  风向: {args.direction:.0f}°")
    print(f"输出: {output_dir.resolve()}")
    print(f"种子: {args.seed}\n")

    modes_to_generate = WIND_MODES if args.mode == "all" else [args.mode]

    t_total_start = time.perf_counter()
    results = []

    for mode in modes_to_generate:
        result = generate_one_mode(args.map_name, mode, args)
        results.append(result)

    t_total = time.perf_counter() - t_total_start

    print(f"\n完成! 共 {len(results)} 个文件, 总耗时: {t_total:.1f}s")
    if t_total > 30:
        print(f"提示: 下次运行 'python demo_3d_wind_visual.py --data <文件>' 即可直接可视化")


if __name__ == "__main__":
    main()

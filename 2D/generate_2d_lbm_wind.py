"""
2D LBM 风场数据生成脚本。

读取地图文件 → 清除边界 → 设置风向壁面 → LBM 模拟 → 存储 .npz。

同一障碍物地图可反复使用不同参数生成多组风场数据。

Usage:
  python generate_2d_lbm_wind.py --map map2D2 --dir right --speed 5.0
  python generate_2d_lbm_wind.py --map map2D2 --dir left --speed 8.0
  python generate_2d_lbm_wind.py --list-maps
  python generate_2d_lbm_wind.py --list-generated
"""

import argparse
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.corridor_wind import generate_lbm_wind
from wind_io import save_wind_data_2d, list_wind_data_files_2d, DEFAULT_WIND_DATA_2D_DIR

# ---------------------------------------------------------------------------
# 地图注册
# ---------------------------------------------------------------------------
MAP_FILES = {
    "map2D1": PROJECT_ROOT / "maps" / "2D" / "map2D-1.py",
    "map2D2": PROJECT_ROOT / "maps" / "2D" / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "maps" / "2D" / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "maps" / "2D" / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "maps" / "2D" / "map2D-5.py",
    "map2D6": PROJECT_ROOT / "maps" / "2D" / "map2D-6.py",
    "map2D7": PROJECT_ROOT / "maps" / "2D" / "map2D-7.py",
}

MAP_DESCRIPTIONS = {
    "map2D1": "水平条状障碍 (100x100)",
    "map2D2": "密集随机矩形障碍 ~78个 (100x100)",
    "map2D3": "随机矩形障碍变体 (100x100)",
    "map2D4": "中心块+对角簇 ~62个 (100x100)",
    "map2D5": "随机矩形障碍变体 (100x100)",
    "map2D6": "新增 2D 地图 (100x100)",
    "map2D7": "新增 2D 地图 (100x100)",
}


def load_map(map_name: str) -> Grid:
    path = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location(map_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map()


def clear_boundary(map_: Grid) -> None:
    """Remove boundary obstacles so LBM wind can enter."""
    W, H = int(map_.shape[0]), int(map_.shape[1])
    for x in range(W):
        for y in range(H):
            if x == 0 or x == W - 1 or y == 0 or y == H - 1:
                if not map_.is_expandable((x, y)):
                    map_.type_map[x, y] = TYPES.FREE


def set_boundary_for_wind(map_: Grid, wind_dir: str) -> None:
    """Set boundary walls: inlet side open, other three sides closed."""
    W, H = int(map_.shape[0]), int(map_.shape[1])
    if wind_dir in ("right", "left"):
        for x in range(W):
            map_.type_map[x, 0] = TYPES.OBSTACLE
            map_.type_map[x, H - 1] = TYPES.OBSTACLE
    else:
        for y in range(H):
            map_.type_map[0, y] = TYPES.OBSTACLE
            map_.type_map[W - 1, y] = TYPES.OBSTACLE


def print_wind_stats(wind_x: np.ndarray, wind_y: np.ndarray) -> None:
    speed = np.sqrt(wind_x**2 + wind_y**2)
    free = speed[speed > 0.1]
    if free.size == 0:
        print("    (无可通行区域)")
        return
    print(f"    速度: max={speed.max():.1f}  mean(free)={free.mean():.1f}  "
          f"median(free)={np.median(free):.1f} m/s")


def cmd_list_maps() -> None:
    print("可用 2D 地图:")
    print(f"  {'名称':<12} {'描述'}")
    print(f"  {'-'*12} {'-'*40}")
    for name, desc in MAP_DESCRIPTIONS.items():
        print(f"  {name:<12} {desc}")


def cmd_list_generated(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    files = list_wind_data_files_2d(str(output_dir))
    if not files:
        print(f"目录 {output_dir} 中没有 2D 风场数据文件")
        print(f"运行 'python generate_2d_lbm_wind.py --map <name>' 来生成")
        return

    print(f"已生成的 2D 风场文件 ({output_dir}):")
    total_size = 0.0
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        total_size += size_mb
        print(f"  {f.name:<45} {size_mb:6.1f} MB")
    print(f"  {'-'*52}")
    print(f"  共 {len(files)} 个文件, 总计 {total_size:.1f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="2D LBM 风场数据生成脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --map map2D2 --dir right --speed 5.0
  %(prog)s --map map2D4 --dir up --speed 8.0
  %(prog)s --list-maps
  %(prog)s --list-generated
        """,
    )
    parser.add_argument(
        "--map", dest="map_name", default="map2D2",
        choices=sorted(MAP_FILES.keys()),
        help="2D 地图名称",
    )
    parser.add_argument("--dir", default="right", choices=["right", "left", "up", "down"],
                        help="风向 (默认 right)")
    parser.add_argument("--speed", type=float, default=5.0,
                        help="初始风速 m/s (默认 5.0)")
    parser.add_argument("--steps", type=int, default=15000,
                        help="LBM 迭代步数 (默认 15000)")
    parser.add_argument("--output-dir", default=str(DEFAULT_WIND_DATA_2D_DIR),
                        help="输出目录 (默认 wind_data_2d/)")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的文件")
    parser.add_argument("--list-maps", action="store_true", help="列出可用地图")
    parser.add_argument("--list-generated", action="store_true", help="列出已生成文件")
    args = parser.parse_args()

    if args.list_maps:
        cmd_list_maps()
        return
    if args.list_generated:
        cmd_list_generated(args)
        return

    # 构造输出文件名
    output_name = f"{args.map_name}_{args.dir}_{args.speed:.1f}.npz"
    output_path = Path(args.output_dir) / output_name

    if output_path.exists() and not args.force:
        file_size = output_path.stat().st_size / (1024 * 1024)
        print(f"[跳过] {output_name} (已存在 {file_size:.1f} MB，使用 --force 覆盖)")
        return

    print(f"地图: {args.map_name} ({MAP_DESCRIPTIONS.get(args.map_name, '')})")
    print(f"风向: {args.dir}  风速: {args.speed:.1f} m/s")
    print(f"LBM 步数: {args.steps}  输出: {output_path}")

    # 加载地图
    map_ = load_map(args.map_name)
    clear_boundary(map_)
    set_boundary_for_wind(map_, args.dir)

    # LBM 模拟
    print(f"\n生成 LBM 风场...")
    t0 = time.perf_counter()
    wind_x, wind_y = generate_lbm_wind(
        map_, wind_speed=args.speed, direction=args.dir,
        n_steps=args.steps, verbose=True,
    )
    t_lbm = time.perf_counter() - t0
    print(f"  LBM 耗时: {t_lbm:.1f}s")

    # 统计
    print("\n风场统计:")
    print_wind_stats(wind_x, wind_y)

    # 保存
    t_total = time.perf_counter() - t0
    save_wind_data_2d(
        map_, str(output_path), wind_x, wind_y,
        metadata={
            "wind_direction": args.dir,
            "wind_direction_deg": {"right": 0, "up": 90, "left": 180, "down": 270}[args.dir],
            "wind_speed": args.speed,
            "n_steps": args.steps,
        },
        generation_time_sec=t_total,
    )

    file_size = output_path.stat().st_size / (1024 * 1024)
    print(f"\n已保存: {output_name} ({file_size:.1f} MB, 总耗时 {t_total:.1f}s)")
    print(f"可视化: python visualize_2d_wind.py --data {output_path}")


if __name__ == "__main__":
    main()

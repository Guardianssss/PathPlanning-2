"""
3D 风场可视化演示程序。

支持两种使用方式:
  A. 加载预生成的数据文件 (推荐):
       python demo_3d_wind_visual.py --data wind_data/map3DWind1_esdf_5.0_270.npz
       python demo_3d_wind_visual.py --data-files f1.npz f2.npz f3.npz  # 三模式对比

  B. 实时生成 (传统方式):
       python demo_3d_wind_visual.py --map map3DWind1 --mode esdf
       python demo_3d_wind_visual.py --map map3DWind1 --mode all --save

风场模式:
  - esdf: ESDF 走廊引导风场（最快 ~0.2s）
  - potential: 势流 Laplace 求解（物理真实 ~1s）
  - layered_lbm: 分层 LBM D2Q9（水平面高保真 ~60s）
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES, Visualizer3D
from python_motion_planning.common.wind.corridor_wind_3d import generate_3d_wind_for_map
from wind_io import load_wind_data, DEFAULT_WIND_DATA_DIR

# ---------------------------------------------------------------------------
# 地图注册
# ---------------------------------------------------------------------------
MAP_FILES = {
    "map3D1": PROJECT_ROOT / "maps" / "3D" / "map3D-1.py",
    "map3DWind1": PROJECT_ROOT / "maps" / "3D" / "map3D-wind-1.py",
    "map3DCBD1": PROJECT_ROOT / "maps" / "3D" / "map3D-cbd-1.py",
    "map3DComplex1": PROJECT_ROOT / "maps" / "3D" / "map3D-complex-1.py",
}

WIND_MODES = ["esdf", "potential", "layered_lbm"]

# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def load_map(map_name: str, seed: int = 0) -> Grid:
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
        print("  (无可通行区域)")
        return
    print(f"  风速: max={speed.max():.1f}  mean(free)={free.mean():.1f}  "
          f"median(free)={np.median(free):.1f} m/s  shape={wind_3d.shape}")


def _build_vis(args) -> Visualizer3D:
    """构建 Visualizer3D 实例。"""
    return Visualizer3D(
        cmap_dict={
            TYPES.FREE: "#ffffff",
            TYPES.OBSTACLE: "#808080",
            TYPES.START: "#ff0000",
            TYPES.GOAL: "#1155cc",
            TYPES.INFLATION: "#d9d9d9",
            TYPES.EXPAND: "#eeeeee",
            TYPES.CUSTOM: "#bbbbbb",
        },
        off_screen=args.save,
    )


def _plot_map_and_wind(vis: Visualizer3D, map_: Grid, args, stride, z_levels) -> None:
    """在 Visualizer3D 上绘制地图和风场箭头。"""
    vis.plot_grid_map(
        map_,
        alpha_3d={
            TYPES.FREE: 0.0, TYPES.OBSTACLE: 1.0,
            TYPES.START: 0.8, TYPES.GOAL: 0.8,
            TYPES.INFLATION: 0.0, TYPES.EXPAND: 0.01, TYPES.CUSTOM: 1.0,
        },
    )
    vis.plot_wind_field(
        map_,
        stride=tuple(stride),
        z_levels=z_levels,
        scale=args.wind_scale,
        min_magnitude=args.wind_min_mag,
        opacity=0.8,
        cmap="plasma",
        map_frame=False,
    )


# ---------------------------------------------------------------------------
# 可视化模式 A: 从数据文件加载
# ---------------------------------------------------------------------------

def visualize_from_data(filepath: str, args: argparse.Namespace) -> None:
    """从预生成的数据文件加载风场并可视化。"""
    print(f"\n加载数据文件: {filepath}")
    t0 = time.perf_counter()
    map_, meta = load_wind_data(filepath)
    load_time = time.perf_counter() - t0

    mode = meta["generation_mode"]
    gen_time = meta["generation_time_sec"]
    speed = meta["wind_speed"]
    direction = meta["direction_deg"]

    print(f"  加载耗时: {load_time:.1f}s (生成耗时: {gen_time:.1f}s)")
    print(f"  模式: {mode}  风速: {speed:.1f} m/s  风向: {direction:.0f}°")
    print(f"  文件大小: {meta['file_size_mb']:.1f} MB")
    print_wind_stats(map_._dense_wind_3d)

    meta_w = map_.wind_metadata
    stride = args.stride if args.stride else meta_w.get("default_stride", (8, 8, 6))
    z_levels = args.z_levels if args.z_levels else meta_w.get("default_z_levels", [10, 25, 50])

    title = (f"3D Wind: {mode} | {Path(filepath).stem} | "
             f"{speed:.0f} m/s @ {direction:.0f}° | gen:{gen_time:.1f}s  load:{load_time:.1f}s")

    vis = _build_vis(args)
    vis.set_title(title)
    _plot_map_and_wind(vis, map_, args, stride, z_levels)

    if args.save:
        fname = Path(filepath).stem + ".png"
        vis.savefig(fname, window_size=(1920, 1080))
        print(f"  保存截图: {fname}")
    else:
        vis.show()
    vis.close()


def visualize_compare_from_data(filepaths: list, args: argparse.Namespace) -> None:
    """从预生成的数据文件加载风场并对比。"""
    import pyvista as pv

    print(f"\n加载数据文件对比:")
    results = {}
    for fp in filepaths:
        t0 = time.perf_counter()
        map_, meta = load_wind_data(fp)
        mode = meta["generation_mode"]
        print(f"  [{mode}] {fp}  ({meta['file_size_mb']:.1f} MB)")
        results[mode] = {"map": map_, "time": meta["generation_time_sec"]}

    pl = pv.Plotter(shape=(1, 3), window_size=(2400, 800), off_screen=args.save)
    mode_titles = {"esdf": "ESDF Corridor Wind", "potential": "Potential Flow",
                   "layered_lbm": "Layered LBM (D2Q9)"}

    for i, mode in enumerate(sorted(results.keys())):
        pl.subplot(0, i)
        r = results[mode]
        m = r["map"]
        s = m.wind_metadata.get("default_stride", (8, 8, 6))
        zl = m.wind_metadata.get("default_z_levels", [10, 25, 50])

        # 障碍物 (降采样)
        type_data = m.type_map.data
        obs_mask = (type_data == TYPES.OBSTACLE) | (type_data == TYPES.INFLATION)
        ds = max(1, max(m.shape) // 60)
        obs_idx = np.argwhere(obs_mask[::ds, ::ds, ::ds]) * ds
        if len(obs_idx) > 0:
            cloud = pv.PolyData(obs_idx.astype(float))
            pl.add_mesh(cloud, color="#808080", point_size=max(2, ds),
                        render_points_as_spheres=True)

        # 风场箭头
        xs = np.arange(0, int(m.shape[0]), s[0])
        ys = np.arange(0, int(m.shape[1]), s[1])
        zs = np.array([int(round(z)) for z in zl])
        xg, yg, zg = np.meshgrid(xs, ys, zs, indexing="ij")
        pts_int = np.stack([xg.ravel(), yg.ravel(), zg.ravel()], axis=1)

        a_pts, a_vecs = [], []
        for pt in pts_int:
            ix, iy, iz = int(pt[0]), int(pt[1]), int(pt[2])
            if m.is_expandable((ix, iy, iz)):
                v = m.wind_at_point((float(ix), float(iy), float(iz)), map_frame=True)
                if float(np.linalg.norm(v)) > args.wind_min_mag:
                    a_pts.append((float(ix), float(iy), float(iz)))
                    a_vecs.append(tuple(v.tolist()))

        if a_pts:
            pts_arr = np.array(a_pts, dtype=float)
            vecs = np.array(a_vecs, dtype=float)
            cloud = pv.PolyData(pts_arr)
            cloud["vectors"] = vecs
            cloud["magnitude"] = np.linalg.norm(vecs, axis=1)
            glyph = cloud.glyph(orient="vectors", scale="magnitude",
                                factor=args.wind_scale, geom=pv.Arrow())
            pl.add_mesh(glyph, scalars="magnitude", cmap="plasma", opacity=0.8,
                        show_scalar_bar=(i == 2),
                        scalar_bar_args={"title": "m/s"} if i == 2 else None)

        pl.add_text(f"{mode_titles.get(mode, mode)}\n{r['time']:.1f}s",
                    position="upper_edge", font_size=10, color="black")
        pl.camera_position = "xy"
        pl.show_grid()

    if args.save:
        fname = f"wind3d_compare_{Path(filepaths[0]).stem.split('_')[0]}.png"
        print(f"\n保存截图: {fname}")
        pl.show(screenshot=fname)
    else:
        pl.show()
    pl.close()


# ---------------------------------------------------------------------------
# 可视化模式 B: 实时生成 (向后兼容)
# ---------------------------------------------------------------------------

def visualize_single_generated(map_: Grid, mode: str, args: argparse.Namespace) -> None:
    """实时生成风场并可视化（传统方式）。"""
    print(f"\n{'='*60}")
    print(f"模式: {mode} (实时生成)")
    print(f"{'='*60}")

    t0 = time.perf_counter()
    wind_3d = generate_3d_wind_for_map(
        map_, mode=mode, wind_speed=args.speed, direction_deg=args.direction,
        n_steps=args.lbm_steps, z_slices=args.z_slices, verbose=True,
    )
    elapsed = time.perf_counter() - t0
    print(f"  生成耗时: {elapsed:.1f}s")
    print_wind_stats(wind_3d)

    meta = map_.wind_metadata
    stride = args.stride if args.stride else meta.get("default_stride", (8, 8, 6))
    z_levels = args.z_levels if args.z_levels else meta.get("default_z_levels", [10, 25, 50])

    title = (f"3D Wind: {mode} | {args.map_name} | "
             f"{args.speed} m/s @ {args.direction}° | {elapsed:.1f}s")

    vis = _build_vis(args)
    vis.set_title(title)
    _plot_map_and_wind(vis, map_, args, stride, z_levels)

    if args.save:
        fname = f"wind3d_{args.map_name}_{mode}.png"
        vis.savefig(fname, window_size=(1920, 1080))
        print(f"  保存截图: {fname}")
    else:
        vis.show()
    vis.close()


def visualize_all_generated(map_: Grid, args: argparse.Namespace) -> None:
    """实时生成三种风场模式并对比。"""
    import pyvista as pv

    print(f"\n{'='*60}")
    print(f"对比模式: ESDF | Potential Flow | Layered LBM (实时生成)")
    print(f"{'='*60}")

    results = {}
    for mode in WIND_MODES:
        map_copy = load_map(args.map_name, seed=args.seed)
        t0 = time.perf_counter()
        wind_3d = generate_3d_wind_for_map(
            map_copy, mode=mode, wind_speed=args.speed, direction_deg=args.direction,
            n_steps=args.lbm_steps, z_slices=args.z_slices, verbose=True,
        )
        elapsed = time.perf_counter() - t0
        print_wind_stats(wind_3d)
        results[mode] = {"map": map_copy, "time": elapsed}

    stride = args.stride if args.stride else (8, 8, 6)
    z_levels = args.z_levels if args.z_levels else [10, 25, 50]

    pl = pv.Plotter(shape=(1, 3), window_size=(2400, 800), off_screen=args.save)
    mode_titles = {"esdf": "ESDF Corridor Wind", "potential": "Potential Flow",
                   "layered_lbm": "Layered LBM (D2Q9)"}

    for i, mode in enumerate(WIND_MODES):
        pl.subplot(0, i)
        r = results[mode]
        m = r["map"]

        type_data = m.type_map.data
        obs_mask = (type_data == TYPES.OBSTACLE) | (type_data == TYPES.INFLATION)
        ds = max(1, max(m.shape) // 60)
        obs_idx = np.argwhere(obs_mask[::ds, ::ds, ::ds]) * ds
        if len(obs_idx) > 0:
            cloud = pv.PolyData(obs_idx.astype(float))
            pl.add_mesh(cloud, color="#808080", point_size=max(2, ds),
                        render_points_as_spheres=True)

        xs = np.arange(0, int(m.shape[0]), stride[0])
        ys = np.arange(0, int(m.shape[1]), stride[1])
        zs = np.array([int(round(z)) for z in z_levels])
        xg, yg, zg = np.meshgrid(xs, ys, zs, indexing="ij")
        pts_int = np.stack([xg.ravel(), yg.ravel(), zg.ravel()], axis=1)

        a_pts, a_vecs = [], []
        for pt in pts_int:
            ix, iy, iz = int(pt[0]), int(pt[1]), int(pt[2])
            if m.is_expandable((ix, iy, iz)):
                v = m.wind_at_point((float(ix), float(iy), float(iz)), map_frame=True)
                if float(np.linalg.norm(v)) > args.wind_min_mag:
                    a_pts.append((float(ix), float(iy), float(iz)))
                    a_vecs.append(tuple(v.tolist()))

        if a_pts:
            pts_arr = np.array(a_pts, dtype=float)
            vecs = np.array(a_vecs, dtype=float)
            cloud = pv.PolyData(pts_arr)
            cloud["vectors"] = vecs
            cloud["magnitude"] = np.linalg.norm(vecs, axis=1)
            glyph = cloud.glyph(orient="vectors", scale="magnitude",
                                factor=args.wind_scale, geom=pv.Arrow())
            pl.add_mesh(glyph, scalars="magnitude", cmap="plasma", opacity=0.8,
                        show_scalar_bar=(i == 2),
                        scalar_bar_args={"title": "m/s"} if i == 2 else None)

        pl.add_text(f"{mode_titles[mode]}\n{r['time']:.1f}s",
                    position="upper_edge", font_size=10, color="black")
        pl.camera_position = "xy"
        pl.show_grid()

    if args.save:
        fname = f"wind3d_{args.map_name}_compare.png"
        print(f"\n保存截图: {fname}")
        pl.show(screenshot=fname)
    else:
        pl.show()
    pl.close()


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="3D 风场可视化 - 支持预生成数据文件和实时生成两种模式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 从预生成数据文件加载 (推荐)
  %(prog)s --data wind_data/map3DWind1_esdf_5.0_270.npz
  %(prog)s --data-files f1.npz f2.npz f3.npz         # 三模式对比

  # 实时生成 (传统方式)
  %(prog)s --map map3DWind1 --mode esdf
  %(prog)s --map map3DWind1 --mode all --save         # 三模式对比+截图
  %(prog)s --map map3D1 --mode potential --speed 8 --direction 180
        """,
    )
    # ---- 数据文件参数 ----
    parser.add_argument("--data", type=str, default=None,
                        help="直接加载 .npz 数据文件 (跳过生成)")
    parser.add_argument("--data-files", nargs=3, type=str, default=None,
                        metavar=("ESDF", "POTENTIAL", "LBM"),
                        help="三模式对比: 指定三个 .npz 文件路径")

    # ---- 实时生成参数 ----
    parser.add_argument("--map", dest="map_name", default="map3DWind1",
                        choices=sorted(MAP_FILES.keys()), help="3D 地图名称")
    parser.add_argument("--mode", default="esdf",
                        choices=WIND_MODES + ["all"], help="风场模式 (all=三种对比)")
    parser.add_argument("--speed", type=float, default=5.0, help="风速 m/s")
    parser.add_argument("--direction", type=float, default=270.0,
                        help="风向角度: 0=+X, 90=+Y, 180=-X, 270=-Y")
    parser.add_argument("--lbm-steps", type=int, default=12000,
                        help="LBM 迭代步数 (layered_lbm)")
    parser.add_argument("--z-slices", type=int, default=5,
                        help="Z 切片数 (potential/layered_lbm)")
    parser.add_argument("--seed", type=int, default=0, help="地图随机种子")

    # ---- 可视化通用参数 ----
    parser.add_argument("--stride", nargs=3, type=int, default=None,
                        metavar=("SX", "SY", "SZ"), help="箭头采样步长")
    parser.add_argument("--z-levels", nargs="*", type=float, default=None,
                        help="显示箭头的 Z 层级")
    parser.add_argument("--wind-scale", type=float, default=3.0, help="箭头缩放因子")
    parser.add_argument("--wind-min-mag", type=float, default=0.15,
                        help="最小风速阈值")
    parser.add_argument("--save", action="store_true", help="保存截图而不显示窗口")
    parser.add_argument("--compare", action="store_true",
                        help="等价于 --mode all")
    args = parser.parse_args()

    # ---- 路由 ----

    # 方式 A: 从数据文件加载
    if args.data_files:
        for fp in args.data_files:
            if not Path(fp).exists():
                print(f"错误: 文件不存在: {fp}")
                return
        visualize_compare_from_data(args.data_files, args)
        return

    if args.data:
        if not Path(args.data).exists():
            print(f"错误: 文件不存在: {args.data}")
            return
        visualize_from_data(args.data, args)
        return

    # 方式 B: 实时生成
    if args.compare:
        args.mode = "all"

    print(f"地图: {args.map_name}")
    print(f"风速: {args.speed} m/s  风向: {args.direction}°")

    if args.mode == "all":
        map_ = load_map(args.map_name, seed=args.seed)
        visualize_all_generated(map_, args)
    else:
        map_ = load_map(args.map_name, seed=args.seed)
        visualize_single_generated(map_, args.mode, args)


if __name__ == "__main__":
    main()

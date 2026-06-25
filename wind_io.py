"""
@file: wind_io.py
@brief: 风场数据文件 (.npz) 的保存与加载工具模块。

将风场生成与可视化/规划分离：生成一次，存入标准化 .npz 文件，
可视化和规划程序只需读取数据文件即可。

数据结构 (version "1.0"):
  - type_map: (W, H, D) int8          地图类型数组
  - bounds: (3, 2) float64            世界坐标边界
  - resolution: float64                网格分辨率
  - inflation_radius: float64          膨胀半径
  - wind_3d: (W, H, D, 3) float64     逐格风速向量 (m/s)
  - generation_mode: str               生成模式 (esdf/potential/layered_lbm)
  - direction_deg: float64             风向角度
  - wind_speed: float64                设定风速 (m/s)
  - seed: int64                        地图随机种子
  - n_steps: int64                     LBM 迭代步数 (-1 表示不适用)
  - z_slices: int64                    Z 切片数 (-1 表示不适用)
  - generation_time_sec: float64       生成耗时 (秒)
  - shape_x / shape_y / shape_z: int64 冗余尺寸信息
  - version: str                       "1.0"

Usage:
    from wind_io import load_wind_data, save_wind_data, list_wind_data_files

    # 保存
    save_wind_data(map_, "wind_data/map3DWind1_esdf_5.0_270.npz", ...)

    # 加载
    map_, meta = load_wind_data("wind_data/map3DWind1_esdf_5.0_270.npz")

    # 列出已有文件
    for f in list_wind_data_files():
        print(f.name)
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# 项目根目录 & source 路径
PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
WIND_DATA_VERSION = "1.0"
DEFAULT_WIND_DATA_DIR = PROJECT_ROOT / "wind_data"

# load_wind_data 重建 Grid 时需要的字段
_REQUIRED_KEYS = [
    "type_map", "bounds", "resolution", "inflation_radius", "wind_3d",
    "version",
]

# 元数据字段 (存在 metadata dict 中，不影响 Grid 重建)
_META_KEYS = [
    "generation_mode", "direction_deg", "wind_speed", "seed",
    "n_steps", "z_slices", "generation_time_sec",
    "shape_x", "shape_y", "shape_z",
]

# ---------------------------------------------------------------------------
# 公共 API
# ---------------------------------------------------------------------------

def load_wind_data(filepath: str) -> Tuple[Grid, Dict[str, Any]]:
    """
    从 .npz 文件加载风场数据并重建带风场的 Grid 对象。

    Args:
        filepath: .npz 文件路径（相对或绝对）

    Returns:
        (map_, metadata):
          - map_: Grid 对象，已调用 set_dense_wind_3d() 和 inflate_obstacles()
          - metadata: dict，包含所有元数据字段

    Raises:
        FileNotFoundError: 文件不存在
        KeyError: 文件缺少必需字段
        ValueError: version 不兼容
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"风场数据文件不存在: {path}")

    data = np.load(path, allow_pickle=False)

    # 版本检查
    version = str(data.get("version", ""))
    if not version:
        raise ValueError(f"文件缺少 version 字段，可能不是有效的风场数据文件: {path}")

    # 提取 type_map（np.load 返回的是数组，直接作为 Grid 构造参数）
    type_map = data["type_map"]  # int8 ndarray
    bounds = data["bounds"]      # (3, 2) float64
    resolution = float(data["resolution"])
    inflation_radius = float(data["inflation_radius"])

    # 重建 Grid
    map_ = Grid(
        bounds=bounds.tolist(),
        resolution=resolution,
        type_map=type_map,
        inflation_radius=inflation_radius,
    )

    # 加载并设置风场
    wind_3d = np.asarray(data["wind_3d"], dtype=float)
    map_.set_dense_wind_3d(wind_3d)

    # 重建 wind_metadata
    W, H, D = int(type_map.shape[0]), int(type_map.shape[1]), int(type_map.shape[2])
    map_.wind_metadata = _build_wind_metadata(data, W, H, D)

    # 构建用户友好的元数据字典
    metadata = _extract_metadata(data, path, W, H, D)

    return map_, metadata


def save_wind_data(
    map_: Grid,
    filepath: str,
    generation_time_sec: float = -1.0,
    n_steps: int = -1,
    z_slices: int = -1,
    seed: int = -1,
) -> None:
    """
    将 Grid 的风场数据保存为 .npz 文件。

    自动从 map_.wind_metadata 读取 generation_mode / direction_deg / wind_speed。

    Args:
        map_: Grid 对象 (必须已调用 set_dense_wind_3d())
        filepath: 目标 .npz 文件路径
        generation_time_sec: 生成耗时 (秒), -1 表示未知
        n_steps: LBM 迭代步数, -1 表示不适用
        z_slices: Z 切片数, -1 表示不适用
        seed: 地图随机种子, -1 表示未知

    Raises:
        ValueError: map_ 没有 _dense_wind_3d 数据
    """
    if map_._dense_wind_3d is None:
        raise ValueError("Grid 对象没有密集 3D 风场数据 (需先调用 set_dense_wind_3d)")

    wind_3d = map_._dense_wind_3d
    W, H, D = wind_3d.shape[0], wind_3d.shape[1], wind_3d.shape[2]
    meta = map_.wind_metadata

    # 确保目录存在
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {
        "version": np.array(WIND_DATA_VERSION, dtype=str),
        "type_map": map_.type_map.data,
        "bounds": np.asarray(map_.bounds, dtype=float),
        "resolution": np.float64(map_.resolution),
        "inflation_radius": np.float64(map_.inflation_radius),
        "wind_3d": np.asarray(wind_3d, dtype=float),
        "generation_mode": np.array(meta.get("generation_mode", "unknown"), dtype=str),
        "direction_deg": np.float64(meta.get("direction_deg", -1.0)),
        "wind_speed": np.float64(meta.get("wind_speed", -1.0)),
        "seed": np.int64(seed),
        "n_steps": np.int64(n_steps),
        "z_slices": np.int64(z_slices),
        "generation_time_sec": np.float64(generation_time_sec),
        "shape_x": np.int64(W),
        "shape_y": np.int64(H),
        "shape_z": np.int64(D),
    }

    np.savez_compressed(path, **save_dict)


def list_wind_data_files(directory: Optional[str] = None) -> List[Path]:
    """
    列出目录中所有风场数据文件。

    Args:
        directory: 搜索目录，默认为 wind_data/

    Returns:
        sorted list of Path objects for *.npz files
    """
    dir_path = Path(directory) if directory else DEFAULT_WIND_DATA_DIR
    if not dir_path.exists():
        return []
    return sorted(dir_path.glob("*.npz"))


def get_wind_data_info(filepath: str) -> Dict[str, Any]:
    """
    获取 .npz 文件的元信息，不加载全部风场数据 (memory-efficient)。

    仅加载元数据字段，不将 type_map 或 wind_3d 读入内存。

    Args:
        filepath: .npz 文件路径

    Returns:
        dict: {
            "filepath": str,
            "mode": str,
            "shape": tuple (W, H, D),
            "direction_deg": float,
            "wind_speed": float,
            "generation_time_sec": float,
            "version": str,
            "file_size_mb": float,
        }
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"风场数据文件不存在: {path}")

    file_size_mb = path.stat().st_size / (1024 * 1024)

    # 只加载小字段，不加载 type_map 和 wind_3d
    with np.load(path, allow_pickle=False) as data:
        version = str(data.get("version", "unknown"))
        mode = str(data.get("generation_mode", "unknown"))
        direction_deg = float(data.get("direction_deg", -1.0))
        wind_speed = float(data.get("wind_speed", -1.0))
        gen_time = float(data.get("generation_time_sec", -1.0))
        W = int(data.get("shape_x", -1))
        H = int(data.get("shape_y", -1))
        D = int(data.get("shape_z", -1))

    return {
        "filepath": str(path),
        "mode": mode,
        "shape": (W, H, D),
        "direction_deg": direction_deg,
        "wind_speed": wind_speed,
        "generation_time_sec": gen_time,
        "version": version,
        "file_size_mb": round(file_size_mb, 2),
    }


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------

def _build_wind_metadata(data: Any, W: int, H: int, D: int) -> Dict[str, Any]:
    """从 NPZ 数据重建 wind_metadata 字典。"""
    meta: Dict[str, Any] = {}
    try:
        meta["generation_mode"] = str(data.get("generation_mode", "unknown"))
    except Exception:
        meta["generation_mode"] = "unknown"
    try:
        meta["direction_deg"] = float(data.get("direction_deg", -1.0))
    except Exception:
        meta["direction_deg"] = -1.0
    try:
        meta["wind_speed"] = float(data.get("wind_speed", -1.0))
    except Exception:
        meta["wind_speed"] = -1.0
    meta["speed_unit"] = "m/s"

    # 重新计算 visualization 推荐参数 (与 generate_3d_wind_for_map 相同逻辑)
    meta["default_stride"] = (
        max(1, W // 12),
        max(1, H // 12),
        max(1, D // 10),
    )
    z_mid = D // 2
    meta["default_z_levels"] = [
        max(2, D // 8),
        z_mid,
        min(D - 2, D * 3 // 4),
    ]
    return meta


def _extract_metadata(data: Any, path: Path, W: int, H: int, D: int) -> Dict[str, Any]:
    """提取用户友好的元数据字典。"""
    return {
        "filepath": str(path),
        "generation_mode": str(data.get("generation_mode", "unknown")),
        "direction_deg": float(data.get("direction_deg", -1.0)),
        "wind_speed": float(data.get("wind_speed", -1.0)),
        "seed": int(data.get("seed", -1)),
        "n_steps": int(data.get("n_steps", -1)),
        "z_slices": int(data.get("z_slices", -1)),
        "generation_time_sec": float(data.get("generation_time_sec", -1.0)),
        "shape": (W, H, D),
        "version": str(data.get("version", "unknown")),
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
    }

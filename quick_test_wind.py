"""快速测试风场可视化"""
import sys
from pathlib import Path
import random
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D
import matplotlib.pyplot as plt

# 设置随机种子
random.seed(42)
np.random.seed(42)

# 加载地图
import importlib.util
spec = importlib.util.spec_from_file_location("map2D2", PROJECT_ROOT / "map2D-2.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
map_ = mod.build_map()

# 设置起终点
start, goal = (5, 5), (95, 95)
map_.type_map[start] = TYPES.START
map_.type_map[goal] = TYPES.GOAL

# 配置风场
map_.wind2d_enabled = True
map_.wind2d_base = np.asarray((1.2, 0.25), dtype=float)
map_.wind2d_layers = []

# 规划
planner = WindAwareRRTStar2D(
    map_=map_, start=start, goal=goal,
    max_sample_step=2000, max_dist=5.0,
)

print("Planning...")
path, info = planner.plan()
print(f"Success: {info['success']}")
print(f"Path points: {len(path)}")
print(f"Optimized path: {len(info.get('optimized_path', []))}")

# 可视化
fig, ax = plt.subplots(figsize=(10, 10))

# 地图
type_map = map_.type_map.data
img = np.ones((*type_map.shape, 3), dtype=float)
img[type_map == TYPES.OBSTACLE] = [0, 0, 0]
img[type_map == TYPES.START] = [1, 0, 0]
img[type_map == TYPES.GOAL] = [0, 0, 1]
ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower",
          extent=[*map_.bounds[0], *map_.bounds[1]], zorder=1)

# 路径
final_path = info.get('optimized_path', path)
if final_path:
    pw = np.asarray([map_.map_to_world(p) for p in final_path], dtype=float)
    print(f"Plotting {len(pw)} points")
    print(f"Coords: {pw[:3]}")  # 前3个点
    ax.plot(pw[:, 0], pw[:, 1], "-o", color="green", linewidth=3, markersize=8, label="Path")

ax.set_title("Quick Test")
ax.legend()
ax.grid(True, alpha=0.3)
plt.savefig("quick_test.png", dpi=150, bbox_inches="tight")
print("✓ Saved to quick_test.png")
plt.show()

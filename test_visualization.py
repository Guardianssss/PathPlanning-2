"""测试可视化问题"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

import numpy as np
import matplotlib.pyplot as plt
from python_motion_planning.common import Grid, TYPES

# 创建简单地图
map_ = Grid(bounds=[[0, 100], [0, 100]], resolution=1.0)
map_.type_map[5, 5] = TYPES.START
map_.type_map[95, 95] = TYPES.GOAL

# 创建测试路径
test_path = [(5, 5), (20, 20), (40, 40), (60, 60), (80, 80), (95, 95)]

# 转换为世界坐标
path_world = np.asarray([map_.map_to_world(p) for p in test_path], dtype=float)

print(f"Path points: {len(test_path)}")
print(f"Path world coords shape: {path_world.shape}")
print(f"Path world coords:\n{path_world}")

# 绘制
fig, ax = plt.subplots(figsize=(8, 8))

# 绘制地图
type_map = map_.type_map.data
img = np.ones((*type_map.shape, 3), dtype=float)
img[type_map == TYPES.START] = [1, 0, 0]  # 红色
img[type_map == TYPES.GOAL] = [0, 0, 1]   # 蓝色

ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower",
          extent=[*map_.bounds[0], *map_.bounds[1]], zorder=1)

# 绘制路径
print(f"\nPlotting path...")
ax.plot(path_world[:, 0], path_world[:, 1], "-", color="green", linewidth=3, zorder=9, label="Path")
ax.scatter(path_world[:, 0], path_world[:, 1], c="black", s=50, zorder=10)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Test Visualization")
ax.legend()
ax.grid(True, alpha=0.3)

plt.savefig("test_viz.png", dpi=150, bbox_inches="tight")
print(f"✓ Saved to test_viz.png")
plt.show()

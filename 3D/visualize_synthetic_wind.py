"""
可视化合成 CFD 风场效果

对比：
1. 基础风速（高度切变）
2. Venturi 加速效应
3. 尾流减速区
4. 上升气流
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import Axes3D

sys.path.insert(0, 'python_motion_planning-2.0/src')
sys.path.insert(0, '3D')

from astar_wind_teacher_3d import build_map_3d
from fluent_cfd_wind import generate_synthetic_cfd_wind, extract_buildings_from_grid

# 构建地图
rng = np.random.RandomState(42)
map_ = build_map_3d(rng, size=40)
W, H, D = int(map_.shape[0]), int(map_.shape[1]), int(map_.shape[2])
print(f"地图: {W}x{H}x{D}")

# 生成合成风场
wind_3d = generate_synthetic_cfd_wind(map_, wind_speed=5.0, wind_direction="x")
print(f"风场: shape={wind_3d.shape}")

# 提取建筑
buildings = extract_buildings_from_grid(map_)
print(f"建筑: {len(buildings)} 个")
for i, b in enumerate(buildings[:5]):
    print(f"  建筑{i}: ({b['x0']:.0f},{b['y0']:.0f}) {b['width']:.0f}x{b['depth']:.0f} h={b['height']:.0f}")

# ═══════════════════════════════════════════════════════════
# 可视化 1: XY 平面切片（不同高度）
# ═══════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('合成 CFD 风场可视化 (风速 5 m/s, 方向 +X)', fontsize=14, fontweight='bold')

# 选择三个高度
heights = [5, 15, 30]  # 低空、中空、高空
titles = ['低空 (z=5m)', '中空 (z=15m)', '高空 (z=30m)']

for idx, (z, title) in enumerate(zip(heights, titles)):
    ax = axes[idx // 2][idx % 2]

    # 提取该高度的风速场
    speed = np.zeros((W, H))
    for x in range(W):
        for y in range(H):
            speed[x, y] = np.linalg.norm(wind_3d[x, y, z])

    # 绘制风速热力图（转置以便正确显示）
    im = ax.imshow(speed.T, cmap='YlOrRd', origin='lower',
                   extent=[0, W, 0, H], vmin=0, vmax=8)
    ax.set_title(f'{title}\n最大风速: {speed.max():.2f} m/s', fontsize=11)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')

    # 绘制建筑轮廓
    for b in buildings:
        if z < b['height']:  # 只显示该高度以下的建筑
            rect = Rectangle((b['x0'], b['y0']), b['width'], b['depth'],
                            linewidth=1.5, edgecolor='black', facecolor='gray', alpha=0.7)
            ax.add_patch(rect)

    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('风速 (m/s)')

# 第四个子图：风速统计
ax = axes[1][1]
all_speeds = []
for z in range(D):
    layer_speeds = []
    for x in range(W):
        for y in range(H):
            if map_.type_map.data[x, y, z] == 0:  # 只统计自由空间
                layer_speeds.append(np.linalg.norm(wind_3d[x, y, z]))
    all_speeds.append(np.mean(layer_speeds) if layer_speeds else 0)

ax.plot(range(D), all_speeds, 'b-', linewidth=2, label='平均风速')
ax.fill_between(range(D), all_speeds, alpha=0.3, color='blue')
ax.set_xlabel('高度 Z (m)')
ax.set_ylabel('平均风速 (m/s)')
ax.set_title('风速随高度变化\n（考虑建筑遮挡效应）', fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, D)
ax.set_ylim(0, 8)
ax.legend()

plt.tight_layout()
plt.savefig('3D/wind_field_overview.png', dpi=150, bbox_inches='tight')
print(f"已保存: 3D/wind_field_overview.png")
plt.show()

# ═══════════════════════════════════════════════════════════
# 可视化 2: Venturi 效应和尾流区域
# ═══════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('建筑周围风场效应分析', fontsize=13, fontweight='bold')

# 选择一个建筑进行分析
if len(buildings) > 0:
    b = buildings[0]
    bx_center = b['x0'] + b['width'] / 2
    by_center = b['y0'] + b['depth'] / 2
    bh = b['height']

    print(f"\n分析建筑: ({b['x0']:.0f},{b['y0']:.0f}) {b['width']:.0f}x{b['depth']:.0f} h={bh:.0f}")

    # 图1: 建筑间通道（Venturi 效应）
    ax = axes[0]
    y_slice = int(by_center)
    x_range = range(max(0, int(bx_center - 15)), min(W, int(bx_center + 15)))

    speeds = []
    distances = []
    for x in x_range:
        speed = np.linalg.norm(wind_3d[x, y_slice, int(bh/2)])
        dist = x - bx_center
        speeds.append(speed)
        distances.append(dist)

    ax.plot(distances, speeds, 'r-o', markersize=4, linewidth=2)
    ax.axhline(y=5.0, color='gray', linestyle='--', label='基础风速 5 m/s')
    ax.axvline(x=-b['width']/2, color='black', linestyle=':', alpha=0.5)
    ax.axvline(x=b['width']/2, color='black', linestyle=':', alpha=0.5)
    ax.set_xlabel(f'X 距离 (m, 建筑中心)')
    ax.set_ylabel('风速 (m/s)')
    ax.set_title('建筑间通道\nVenturi 加速效应', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 图2: 建筑后方尾流
    ax = axes[1]
    x_downstream = int(bx_center + b['width']/2 + 2)  # 建筑后方 2m
    y_range = range(max(0, int(by_center - 10)), min(H, int(by_center + 10)))

    speeds = []
    distances = []
    for y in y_range:
        speed = np.linalg.norm(wind_3d[x_downstream, y, int(bh/2)])
        dist = y - by_center
        speeds.append(speed)
        distances.append(dist)

    ax.plot(distances, speeds, 'b-o', markersize=4, linewidth=2)
    ax.axhline(y=5.0, color='gray', linestyle='--', label='基础风速 5 m/s')
    ax.set_xlabel(f'Y 距离 (m, 建筑中心)')
    ax.set_ylabel('风速 (m/s)')
    ax.set_title('建筑后方尾流\n减速区域', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 图3: 建筑顶部上升气流
    ax = axes[2]
    x_top = int(bx_center)
    y_top = int(by_center)
    z_range = range(max(0, int(bh - 2)), min(D, int(bh + 10)))

    vertical_speeds = []
    heights = []
    for z in z_range:
        vz = wind_3d[x_top, y_top, z, 2]  # Z 方向分量
        vertical_speeds.append(vz)
        heights.append(z)

    ax.plot(heights, vertical_speeds, 'g-o', markersize=4, linewidth=2)
    ax.axhline(y=0, color='gray', linestyle='--', label='无垂直风')
    ax.axvline(x=bh, color='black', linestyle=':', alpha=0.5, label=f'建筑高度 {bh:.0f}m')
    ax.set_xlabel('高度 Z (m)')
    ax.set_ylabel('垂直风速 (m/s)')
    ax.set_title('建筑顶部\n上升气流', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig('3D/wind_effects_detail.png', dpi=150, bbox_inches='tight')
print(f"已保存: 3D/wind_effects_detail.png")
plt.show()

# ═══════════════════════════════════════════════════════════
# 可视化 3: 3D 风场矢量图
# ═══════════════════════════════════════════════════════════

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
ax.set_title('3D 风场矢量图\n（每 5m 采样一次）', fontsize=13, fontweight='bold')

# 采样密度
step = 5

# 收集风场数据
X, Y, Z = [], [], []
U, V, W = [], [], []
S = []  # 风速大小

for x in range(0, W, step):
    for y in range(0, H, step):
        for z in range(0, D, step):
            if map_.type_map.data[x, y, z] == 0:  # 自由空间
                X.append(x)
                Y.append(y)
                Z.append(z)
                u, v, w = wind_3d[x, y, z]
                U.append(u)
                V.append(v)
                W.append(w)
                S.append(np.sqrt(u**2 + v**2 + w**2))

# 归一化颜色
S_norm = np.array(S) / max(S)

# 绘制矢量
ax.quiver(X, Y, Z, U, V, W,
          length=1.0, normalize=False,
          arrow_length_ratio=0.3,
          color=plt.cm.YlOrRd(S_norm),
          alpha=0.7)

# 绘制建筑
for b in buildings:
    # 创建建筑立方体
    x0, y0 = b['x0'], b['y0']
    w, d, h = b['width'], b['depth'], b['height']

    # 底部和顶部
    xx, yy = np.meshgrid([x0, x0+w], [y0, y0+d])
    ax.plot_surface(xx, yy, np.full_like(xx, 0), alpha=0.2, color='gray')
    ax.plot_surface(xx, yy, np.full_like(xx, h), alpha=0.2, color='gray')

    # 侧面
    for xi in [x0, x0+w]:
        ax.plot([xi, xi], [y0, y0], [0, h], 'k-', alpha=0.3)
        ax.plot([xi, xi], [y0+d, y0+d], [0, h], 'k-', alpha=0.3)
    for yi in [y0, y0+d]:
        ax.plot([x0, x0], [yi, yi], [0, h], 'k-', alpha=0.3)
        ax.plot([x0+w, x0+w], [yi, yi], [0, h], 'k-', alpha=0.3)

ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_zlim(0, D)

# 添加颜色条说明
sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd, norm=plt.Normalize(vmin=0, vmax=max(S)))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.1)
cbar.set_label('风速 (m/s)')

plt.tight_layout()
plt.savefig('3D/wind_field_3d.png', dpi=150, bbox_inches='tight')
print(f"已保存: 3D/wind_field_3d.png")
plt.show()

print("\n=== 合成 CFD 风场特点 ===")
print("✓ 高度切变：低空风速减弱，高空接近基础风速")
print("✓ Venturi 加速：建筑间通道风速增加 30%")
print("✓ 尾流减速：建筑后方 20m 内风速降低 50%")
print("✓ 上升气流：建筑顶部 5m 内产生垂直风分量")
print("\n与 LBM 的区别：")
print("- 合成 CFD：基于经验公式，计算快速（<1s），适合路径规划")
print("- LBM：基于流体力学方程，计算耗时（分钟级），物理更真实")

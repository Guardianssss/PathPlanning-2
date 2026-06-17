"""
@file: plot_wind_obstacle_effect.py
@brief: 障碍物对风场影响的可视化（PPT 配图）

展示三种核心效应：
  1. Venturi 效应 — 狭窄通道内风速被加速
  2. 风影区（Wind Shadow）— 障碍物背风侧低速区
  3. 绕流偏转 — 气流绕过障碍物时方向改变

Usage:
  python plot_wind_obstacle_effect.py
  python plot_wind_obstacle_effect.py --no-show
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES


# ---------------------------------------------------------------------------
# 地图与风场构建
# ---------------------------------------------------------------------------

def build_demo_map() -> Grid:
    """构建演示地图：三个障碍物排列形成狭窄通道。"""
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    map_.fill_boundary_with_obstacles()

    # 左侧大障碍物
    map_.type_map[15:35, 20:55] = TYPES.OBSTACLE
    # 右侧大障碍物（与左侧形成狭窄通道）
    map_.type_map[55:75, 20:55] = TYPES.OBSTACLE
    # 下方小障碍物（产生风影区）
    map_.type_map[38:52, 70:85] = TYPES.OBSTACLE

    return map_


def build_wind_field(map_: Grid) -> tuple:
    """构建具有明显物理效应的风场。

    基础风 + Venturi 加速 + 障碍物绕流 + 风影区。
    """
    W, H = int(map_.shape[0]), int(map_.shape[1])
    wx = np.zeros((W, H), dtype=np.float64)
    wy = np.zeros((W, H), dtype=np.float64)

    # 障碍物掩码
    obs = (map_.type_map.data == TYPES.OBSTACLE)

    # 基础风：从左到右
    base_speed = 3.0
    wx[:, :] = base_speed

    # --- Venturi 效应：通道内加速 ---
    # 通道区域: x ∈ [35, 55], y ∈ [20, 55]
    for x in range(W):
        for y in range(H):
            if obs[x, y]:
                continue
            # 到左右障碍物的距离
            dist_left = max(0, x - 35)  # 进入通道后的深度
            dist_right = max(0, 55 - x)
            if 35 <= x <= 55 and 20 <= y <= 55:
                # 通道内：越靠近中心风速越大
                channel_center_y = 37.5
                dist_to_wall = min(y - 20, 55 - y)
                if dist_to_wall > 0:
                    venturi_boost = 2.5 * np.exp(-((y - channel_center_y) ** 2) / (2 * 12**2))
                    wx[x, y] += venturi_boost

    # --- 绕流效应：障碍物边缘气流偏转 ---
    for x in range(W):
        for y in range(H):
            if obs[x, y]:
                continue
            # 左障碍物 (15:35, 20:55) 的绕流
            for ox1, ox2, oy1, oy2 in [(15, 35, 20, 55), (55, 75, 20, 55), (38, 52, 70, 85)]:
                # 障碍物中心
                ocx = (ox1 + ox2) / 2
                ocy = (oy1 + oy2) / 2
                # 到障碍物中心的距离
                dx = x - ocx
                dy = y - ocy
                dist = np.sqrt(dx**2 + dy**2)
                if dist < 1e-6:
                    continue
                # 障碍物"等效半径"
                eff_r = max(ox2 - ox1, oy2 - oy1) * 0.7
                if dist < eff_r * 3.0:
                    # 绕流：垂直于障碍物中心→采样点方向的风分量
                    # 越靠近障碍物，偏转越强
                    proximity = np.exp(-((dist - eff_r) ** 2) / (2 * (eff_r * 0.8)**2))
                    # 偏转方向：绕过障碍物（垂直于径向）
                    deflect_x = -dy / dist  # tangential component
                    deflect_y = dx / dist
                    strength = 1.8 * proximity * max(0, 1 - dist / (eff_r * 3))
                    wx[x, y] += strength * deflect_x
                    wy[x, y] += strength * deflect_y

    # --- 风影区：障碍物背风侧低速 ---
    for x in range(W):
        for y in range(H):
            if obs[x, y]:
                continue
            for ox1, ox2, oy1, oy2 in [(15, 35, 20, 55), (55, 75, 20, 55), (38, 52, 70, 85)]:
                # 障碍物右侧（背风侧）
                shadow_start = ox2
                shadow_end = min(W - 1, ox2 + 25)
                if shadow_start <= x <= shadow_end and oy1 - 5 <= y <= oy2 + 5:
                    # 距离障碍物背面的距离
                    dist_behind = x - shadow_start
                    # 风影衰减：近距离大幅衰减，远距离逐渐恢复
                    shadow_factor = 1.0 - 0.65 * np.exp(-dist_behind / 10.0)
                    # 横向衰减（离障碍物中心线越远，风影越弱）
                    lateral_dist = abs(y - (oy1 + oy2) / 2)
                    lateral_span = (oy2 - oy1) / 2 + 8
                    lateral_factor = 1.0 - 0.5 * max(0, 1 - lateral_dist / lateral_span)
                    wx[x, y] *= shadow_factor * lateral_factor
                    wy[x, y] *= shadow_factor * lateral_factor

    # 障碍物内部风速置零
    wx[obs] = 0.0
    wy[obs] = 0.0

    return wx, wy


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------

def plot_wind_obstacle_effect(map_: Grid, wx: np.ndarray, wy: np.ndarray,
                               output_path: str = "wind_obstacle_effect.png"):
    """生成高质量风场-障碍物交互可视化图。"""

    W, H = int(map_.shape[0]), int(map_.shape[1])
    obs = (map_.type_map.data == TYPES.OBSTACLE)

    # 计算风速幅值
    speed = np.sqrt(wx**2 + wy**2)
    speed[obs] = np.nan  # 障碍物内部不显示

    # --- 图形设置 ---
    fig, ax = plt.subplots(1, 1, figsize=(10, 9), constrained_layout=True)

    # 风速热力图背景
    cmap = LinearSegmentedColormap.from_list(
        "wind", ["#f0f0f0", "#a6bddb", "#3690c0", "#045a8d", "#023858"], N=256
    )
    im = ax.imshow(
        speed.T, origin="lower", cmap=cmap, alpha=0.75,
        extent=[0, W, 0, H], vmin=0, vmax=np.nanpercentile(speed, 98),
        interpolation="bilinear",
    )

    # 障碍物覆盖（深灰色 + 黑边框）
    obs_display = np.zeros((W, H, 4), dtype=float)
    obs_display[obs] = [0.2, 0.2, 0.2, 1.0]
    ax.imshow(np.transpose(obs_display, (1, 0, 2)), origin="lower",
              extent=[0, W, 0, H], interpolation="nearest")

    # 风向箭头（降采样，避开障碍物）
    stride = 4
    xs = np.arange(stride // 2, W, stride)
    ys = np.arange(stride // 2, H, stride)
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    U = np.zeros_like(X, dtype=float)
    V = np.zeros_like(Y, dtype=float)
    S = np.zeros_like(X, dtype=float)

    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            xi, yj = int(X[i, j]), int(Y[i, j])
            if 0 <= xi < W and 0 <= yj < H and not obs[xi, yj]:
                U[i, j] = wx[xi, yj]
                V[i, j] = wy[xi, yj]
                S[i, j] = speed[xi, yj]

    # 归一化箭头长度，用颜色表示速度
    mag = np.sqrt(U**2 + V**2)
    mag_safe = np.where(mag > 0.1, mag, 1.0)
    U_norm = U / mag_safe
    V_norm = V / mag_safe

    # 只画有风的区域
    mask = mag > 0.3
    ax.quiver(
        X[mask], Y[mask], U_norm[mask], V_norm[mask],
        S[mask], cmap=cmap, scale=28, width=0.004,
        headwidth=3.5, headlength=4.5, alpha=0.9,
        edgecolors="none",
    )

    # --- 标注三种效应 ---
    annotation_style = dict(
        fontsize=13, fontweight="bold", color="#c0392b",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#c0392b",
                  alpha=0.92, linewidth=1.5),
        zorder=100,
    )

    # 1. Venturi 效应
    ax.annotate(
        "① Venturi 效应\n通道内风速加速",
        xy=(45, 37), xytext=(45, 10),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.8),
        **annotation_style,
    )

    # 2. 绕流偏转
    ax.annotate(
        "② 绕流偏转\n气流方向改变",
        xy=(35, 60), xytext=(20, 68),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.8),
        **annotation_style,
    )

    # 3. 风影区
    ax.annotate(
        "③ 风影区\n障碍物背风侧低速",
        xy=(78, 37), xytext=(88, 15),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.8),
        **annotation_style,
    )

    # --- 障碍物标签 ---
    label_style = dict(
        fontsize=11, fontweight="bold", color="white",
        ha="center", va="center", zorder=101,
    )
    ax.text(25, 37, "障碍物 A", **label_style)
    ax.text(65, 37, "障碍物 B", **label_style)
    ax.text(45, 77, "障碍物 C", **label_style)

    # --- 入口风向标注 ---
    ax.annotate(
        "", xy=(8, 50), xytext=(2, 50),
        arrowprops=dict(arrowstyle="-|>", color="#e74c3c", lw=3.5, mutation_scale=20),
    )
    ax.text(5, 55, "来流方向", fontsize=12, fontweight="bold", color="#e74c3c",
            ha="center", va="bottom")

    # --- 色标 ---
    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("Wind Speed (m/s)", fontsize=12, fontweight="bold")
    cbar.ax.tick_params(labelsize=10)

    # --- 坐标轴 ---
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_xlabel("X (m)", fontsize=12)
    ax.set_ylabel("Y (m)", fontsize=12)
    ax.set_title("Obstacle-Wind Interaction: Venturi / Deflection / Shadow",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=10)

    # 保存
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved to {output_path}")
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--output", default=str(PROJECT_ROOT / "wind_obstacle_effect.png"))
    args = p.parse_args()

    map_ = build_demo_map()
    wx, wy = build_wind_field(map_)

    # 统计
    obs = (map_.type_map.data == TYPES.OBSTACLE)
    speed = np.sqrt(wx**2 + wy**2)
    speed[obs] = 0
    print(f"Wind speed range: {speed[~obs].min():.2f} ~ {speed[~obs].max():.2f} m/s")
    print(f"Mean speed: {speed[~obs].mean():.2f} m/s")

    fig = plot_wind_obstacle_effect(map_, wx, wy, args.output)

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()

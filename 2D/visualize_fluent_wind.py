"""Fluent FFF 数据可视化 — 参考项目风格"""

import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

# ---------- 读取数据 ----------
data = np.genfromtxt(
    r"D:\UAV\PathPlanning-2\1_files\dp0\FFF\MECH\FFF",
    delimiter=",", skip_header=1
)
x_raw = data[:, 1]
y_raw = data[:, 2]
speed = data[:, 4]
angle = data[:, 5]

u = speed * np.cos(angle)
v = speed * np.sin(angle)

# ---------- 插值到规则网格 ----------
xi = np.linspace(x_raw.min(), x_raw.max(), 200)
yi = np.linspace(y_raw.min(), y_raw.max(), 200)
XI, YI = np.meshgrid(xi, yi)

U = griddata((x_raw, y_raw), u, (XI, YI), method='linear')
V = griddata((x_raw, y_raw), v, (XI, YI), method='linear')
S = griddata((x_raw, y_raw), speed, (XI, YI), method='linear')

# ---------- 可视化 ----------
fig, axes = plt.subplots(1, 2, figsize=(16, 7.5), constrained_layout=True)

for ax_i, ax in enumerate(axes):
    if ax_i == 0:
        # 矢量图：归一化箭头 + 颜色表示风速
        step = 8
        qx, qy, qu, qv, qs = [], [], [], [], []
        for i in range(0, XI.shape[0], step):
            for j in range(0, XI.shape[1], step):
                s = S[i, j]
                if np.isnan(s) or s < 0.1:
                    continue
                qx.append(XI[i, j])
                qy.append(YI[i, j])
                qu.append(U[i, j] / s)
                qv.append(V[i, j] / s)
                qs.append(s)
        q = ax.quiver(
            np.array(qx), np.array(qy),
            np.array(qu), np.array(qv),
            np.array(qs),
            cmap="YlOrRd", angles="xy", scale_units="xy",
            scale=0.7, width=0.002, alpha=0.85, zorder=2, pivot="mid",
        )
        plt.colorbar(q, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")
        ax.set_title("Fluent Wind Vector Field (10m)", fontsize=11, fontweight="bold")
    else:
        # 热力图
        hm = ax.imshow(
            S, cmap="YlOrRd", origin="lower", alpha=0.85,
            extent=[xi.min(), xi.max(), yi.min(), yi.max()],
            zorder=2, vmin=0,
        )
        plt.colorbar(hm, ax=ax, fraction=0.03, pad=0.02, label="Wind speed (m/s)")
        ax.set_title("Wind Speed Heatmap (10m)", fontsize=11, fontweight="bold")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal")

output = "fluent_wind_10m.png"
fig.savefig(output, dpi=300, bbox_inches="tight")
print(f"Saved: {output}")
plt.show()

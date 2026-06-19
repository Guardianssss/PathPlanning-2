"""
@file: demo_wind_gradient.py
@brief: Obstacle-aware wind field on map2D-2.
        Arrows all same size, color = wind speed only.

Usage:
  python demo_wind_gradient.py
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, sobel

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import TYPES

# ---------------------------------------------------------------------------
# Load map2D-2
# ---------------------------------------------------------------------------

def load_map():
    spec = importlib.util.spec_from_file_location("map2D2", PROJECT_ROOT / "map2D-2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map()


# ---------------------------------------------------------------------------
# Obstacle-aware wind field
# ---------------------------------------------------------------------------

def compute_corridor_wind(map_, base_wind=(3.0, 1.5), open_threshold=12.0):
    W, H = int(map_.shape[0]), int(map_.shape[1])
    wind_x = np.full((W, H), base_wind[0], dtype=float)
    wind_y = np.full((W, H), base_wind[1], dtype=float)

    # Compute ESDF from obstacle mask (map2D-2 doesn't have ESDF precomputed)
    obs_mask = np.zeros((W, H), dtype=bool)
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                obs_mask[x, y] = True
    esdf = distance_transform_edt(~obs_mask).astype(float)

    esdf_gx = sobel(esdf, axis=0)
    esdf_gy = sobel(esdf, axis=1)
    esdf_grad_mag = np.sqrt(esdf_gx ** 2 + esdf_gy ** 2) + 1e-6
    gx_norm = esdf_gx / esdf_grad_mag
    gy_norm = esdf_gy / esdf_grad_mag
    corridor_dx = -gy_norm
    corridor_dy = gx_norm

    base_dir = np.array(base_wind) / (np.linalg.norm(base_wind) + 1e-6)

    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                wind_x[x, y] = 0.0
                wind_y[x, y] = 0.0
                continue
            d = esdf[x, y]
            if d < open_threshold:
                alpha = max(0.0, 1.0 - d / open_threshold)
                speed_boost = 1.0 + 2.0 * alpha
                cdx, cdy = corridor_dx[x, y], corridor_dy[x, y]
                cdir = np.array([cdx, cdy])
                cdir /= (np.linalg.norm(cdir) + 1e-6)
                if np.dot(cdir, base_dir) < 0:
                    cdir = -cdir
                blended = alpha * cdir + (1.0 - alpha) * base_dir
                blended /= (np.linalg.norm(blended) + 1e-6)
                wind_x[x, y] = blended[0] * np.linalg.norm(base_wind) * speed_boost
                wind_y[x, y] = blended[1] * np.linalg.norm(base_wind) * speed_boost

    wind_x = gaussian_filter(wind_x, sigma=0.8)
    wind_y = gaussian_filter(wind_y, sigma=0.8)

    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                wind_x[x, y] = 0.0
                wind_y[x, y] = 0.0

    return wind_x, wind_y


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def main():
    map_ = load_map()
    wind_x, wind_y = compute_corridor_wind(map_)

    fig, ax = plt.subplots(figsize=(10, 10), constrained_layout=True)

    # Render obstacles in dark grey, free space in white
    obs_mask = np.zeros((100, 100), dtype=float)
    for x in range(100):
        for y in range(100):
            obs_mask[y, x] = 0.0 if map_.is_expandable((x, y)) else 1.0
    ax.imshow(obs_mask, cmap=mcolors.ListedColormap(["#fafafa", "#2d2d2d"]),
              origin="lower", interpolation="nearest",
              extent=[0, 100, 0, 100], zorder=1)
    ax.set_aspect("equal")

    # Wind quiver — all arrows same size, color = speed
    stride = 5
    W, H = wind_x.shape
    qx, qy, qu, qv, qs = [], [], [], [], []
    for y_idx in range(stride // 2, H, stride):
        for x_idx in range(stride // 2, W, stride):
            if not map_.is_expandable((x_idx, y_idx)):
                continue
            wx, wy = wind_x[x_idx, y_idx], wind_y[x_idx, y_idx]
            s = np.sqrt(wx ** 2 + wy ** 2)
            if s > 0.2:
                qx.append(float(x_idx))
                qy.append(float(y_idx))
                # Normalize to unit length for uniform arrow size
                qu.append(wx / s)
                qv.append(wy / s)
                qs.append(s)

    print(f"Quiver points: {len(qx)}, speed range: {min(qs):.2f} - {max(qs):.2f}" if qs else "No quiver points!")
    if qx:
        ax.quiver(np.array(qx), np.array(qy),
                  np.array(qu), np.array(qv), np.array(qs),
                  cmap="YlOrRd", angles="xy", scale_units="xy",
                  scale=0.36, width=0.003, alpha=0.82, zorder=3,
                  pivot="middle")

    # Color bar for wind speed
    sm = plt.cm.ScalarMappable(
        norm=mcolors.Normalize(vmin=min(qs) if qs else 0, vmax=max(qs) if qs else 10),
        cmap=plt.get_cmap("YlOrRd"))
    cbar = plt.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Wind speed (m/s)", fontsize=11)

    ax.set_xlabel("X (world frame)")
    ax.set_ylabel("Y (world frame)")
    ax.set_title("Obstacle-Aware Wind Field on map2D-2\n"
                 "(arrow direction = wind direction, color = wind speed, "
                 "uniform arrow size)",
                 fontsize=12, fontweight="bold")

    fname = "wind_gradient_demo.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

"""
@file: plot_variable_step_size.py
@brief: Visualize variable step size strategy driven by ESDF distance.

Left  — map + RRT-like sample branches (short near obstacles, long in open)
Right — step-size heatmap (color = step length)
"""

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES

# ---------- parameters ----------
STEP_MIN = 1.0      # min step near obstacles
STEP_MAX = 5.0      # max step in open area
ESDF_LOW = 3.0      # ESDF below this → STEP_MIN
ESDF_HIGH = 15.0    # ESDF above this → STEP_MAX
RNG_SEED = 42
# --------------------------------


def make_map() -> Grid:
    rng = np.random.RandomState(RNG_SEED)
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    # sparse random obstacles
    for _ in range(rng.randint(10, 16)):
        w = rng.randint(2, 6); h = rng.randint(2, 6)
        x0 = rng.randint(2, 98 - w); y0 = rng.randint(2, 98 - h)
        map_.type_map[x0:x0 + w, y0:y0 + h] = TYPES.OBSTACLE
    # corridor walls with gaps
    for y, x0, x1, gap_cx in [(25, 10, 85, 35), (45, 15, 90, 55),
                                (65, 10, 85, 45), (80, 20, 88, 70)]:
        for dx in range(x0, x1):
            for dy in range(-1, 2):
                px, py = dx, y + dy
                if 1 <= px < 99 and 1 <= py < 99:
                    if not (gap_cx - 2 <= px <= gap_cx + 2):
                        map_.type_map[px, py] = TYPES.OBSTACLE
    return map_


def esdf_from_map(map_: Grid) -> np.ndarray:
    W, H = int(map_.shape[0]), int(map_.shape[1])
    obs = np.zeros((W, H), dtype=bool)
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                obs[x, y] = True
    return distance_transform_edt(~obs).astype(float)


def step_size_from_esdf(esdf: np.ndarray) -> np.ndarray:
    """Linear mapping: ESDF → step size, clamped to [STEP_MIN, STEP_MAX]."""
    t = (esdf - ESDF_LOW) / max(1.0, ESDF_HIGH - ESDF_LOW)
    t = np.clip(t, 0.0, 1.0)
    return STEP_MIN + (STEP_MAX - STEP_MIN) * t


def grow_rrt_tree(map_: Grid, esdf: np.ndarray, step_map: np.ndarray,
                  n_nodes: int = 600) -> list:
    """Grow an RRT tree with variable step size.  Returns list of
    (px, py, cx, cy, step) edges — parent→child."""
    from scipy.spatial import cKDTree

    rng = np.random.RandomState(RNG_SEED + 1)
    W, H = int(map_.shape[0]), int(map_.shape[1])

    # root at left edge, biased growth toward right
    root = (5.0, 50.0)
    nodes = [root]
    edges = []

    for _ in range(n_nodes):
        # biased sampling: 70% toward right half for left→right growth
        if rng.random() < 0.70:
            rand_pt = (rng.uniform(30, 98), rng.uniform(2, 98))
        else:
            rand_pt = (rng.uniform(1, W - 1), rng.uniform(1, H - 1))

        # nearest node
        tree = cKDTree(np.array(nodes))
        _, idx = tree.query(rand_pt)
        nx, ny = nodes[idx]

        # step size at parent position
        gx, gy = int(np.clip(nx, 0, W - 1)), int(np.clip(ny, 0, H - 1))
        step = step_map[gx, gy]

        # extend toward random point
        dx, dy = rand_pt[0] - nx, rand_pt[1] - ny
        dist = np.sqrt(dx * dx + dy * dy)
        if dist < 1e-6:
            continue
        scale = min(step, dist) / dist
        cx, cy = nx + dx * scale, ny + dy * scale
        cx = np.clip(cx, 1, W - 2)
        cy = np.clip(cy, 1, H - 2)

        # collision check
        icx, icy = int(np.clip(cx, 0, W - 1)), int(np.clip(cy, 0, H - 1))
        if not map_.is_expandable((icx, icy)):
            continue
        mx, my = int((nx + cx) / 2), int((ny + cy) / 2)
        if 0 <= mx < W and 0 <= my < H and not map_.is_expandable((mx, my)):
            continue

        nodes.append((cx, cy))
        edges.append((nx, ny, cx, cy, step))

    return edges


def main():
    map_ = make_map()
    esdf = esdf_from_map(map_)
    step_map = step_size_from_esdf(esdf)
    edges = grow_rrt_tree(map_, esdf, step_map)

    W, H = int(map_.shape[0]), int(map_.shape[1])

    # obstacle mask for background
    obs_img = np.zeros((W, H))
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                obs_img[x, y] = 1.0

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True)

    # ---- Panel 1: Map + RRT tree ----
    ax = axes[0]
    ax.imshow(obs_img.T, cmap=mcolors.ListedColormap(["#fafafa", "#2d2d2d"]),
              origin="lower", interpolation="nearest",
              extent=[0, W, 0, H], zorder=1)
    ax.set_aspect("equal")

    # draw tree edges + nodes
    edge_color = "#4a90d9"
    start = (5.0, 50.0)
    node_xs, node_ys = [start[0]], [start[1]]
    for px, py, cx, cy, step in edges:
        lw = 0.5 + 1.2 * (step - STEP_MIN) / (STEP_MAX - STEP_MIN)
        ax.plot([px, cx], [py, cy], color=edge_color, linewidth=lw,
                alpha=0.7, solid_capstyle="round", zorder=3)
        node_xs.append(cx)
        node_ys.append(cy)
    # draw all nodes
    ax.scatter(node_xs, node_ys, s=4, c="#222222", zorder=4, alpha=0.5)
    # mark start
    ax.plot(start[0], start[1], "s", color="#d62728", markersize=7, zorder=5,
            label="start")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.8)
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_title("Variable Step Size RRT Tree",
                 fontsize=11, fontweight="bold")

    # ---- Panel 2: Step-size heatmap ----
    ax = axes[1]
    step_masked = np.ma.array(step_map.T,
                              mask=~np.array([[map_.is_expandable((x, y))
                                               for y in range(H)]
                                              for x in range(W)]).T)
    bg = np.ones((H, W, 3))
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                bg[y, x] = [0.18, 0.18, 0.18]
    ax.imshow(bg, origin="lower", extent=[0, W, 0, H], zorder=1)
    hm = ax.imshow(step_masked, cmap="YlOrRd", origin="lower", alpha=0.85,
                   extent=[0, W, 0, H], zorder=2,
                   vmin=STEP_MIN, vmax=STEP_MAX)
    plt.colorbar(hm, ax=ax, fraction=0.03, pad=0.02,
                 label="Step size")
    ax.set_aspect("equal")
    ax.set_title("Step Size Heatmap\n(yellow=small near obstacles, red=large in open)",
                 fontsize=11, fontweight="bold")

    fname = "variable_step_size.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

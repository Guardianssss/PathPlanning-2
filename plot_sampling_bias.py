"""
@file: plot_sampling_bias.py
@brief: PPT figure — Original RRT* vs CNN-guided RRT* tree growth.

Design:
  - Diagonal dividing line y=x.
  - Upper half (y > x): HEADWIND, lower half (y < x): TAILWIND.
  - Start (10,10) and Goal (90,90) on the diagonal.
  - One obstacle on the diagonal between them.
  - Left:  Original RRT* (geometric cost, no wind, no bias).
  - Right: CNN-guided RRT* + heatmap overlay, post_optimize OFF.

Usage:
  python plot_sampling_bias.py
"""

import random
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES
# (wind built directly in configure_wind for diagonal split)

START = (16, 5)
GOAL = (95, 95)
MAX_STEP = 2500
MODEL_PATH = r"D:\UAV\PathPlanning-2\models\patch_cnn_v6.pt"


def build_map() -> Grid:
    import importlib.util
    spec = importlib.util.spec_from_file_location("map2D2src", PROJECT_ROOT / "map2D-2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map()


def configure_wind(map_: Grid) -> None:
    """Left third (x<33): upward wind. Right two-thirds: downward wind.
    Corridor channelling near obstacles on top."""
    from python_motion_planning.common.wind.corridor_wind import generate_multi_source_wind
    wx, wy = generate_multi_source_wind(map_, sources=[
        {"zone": ((0.0, 33.0), (0.0, 100.0)),   "vector": (0.0, 5.0)},
        {"zone": ((33.0, 100.0), (0.0, 100.0)),  "vector": (0.0, -5.0)},
    ], blend_width=4.0, corridor_strength=0.6)
    map_.set_dense_wind_2d(wx, wy)


from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D
from python_motion_planning.path_planner.sample_search.nn_sampling_patch import (
    PatchFeatureExtractor, PatchCNN,
)


# ---------------------------------------------------------------------------
# Quiver
# ---------------------------------------------------------------------------

def quiver_data(map_):
    xs = np.arange(3, 100, 5, dtype=float)
    ys = np.arange(3, 100, 5, dtype=float)
    qx, qy, qu, qv, qs = [], [], [], [], []
    for x in xs:
        for y in ys:
            pm = map_.world_to_map((x, y), discrete=True)
            if not map_.within_bounds(pm) or map_.type_map[pm] != TYPES.FREE:
                continue
            w = map_.wind_at_point((x, y), map_frame=False)
            s = float(np.linalg.norm(w))
            if s > 0.5:
                qx.append(x); qy.append(y)
                qu.append(w[0] / s); qv.append(w[1] / s); qs.append(s)
    return np.array(qx), np.array(qy), np.array(qu), np.array(qv), np.array(qs)


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------

def compute_heatmap(map_, start, goal):
    import torch
    try:
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"]
        in_ch = state["features.0.weight"].shape[1]
        model = PatchCNN(in_channels=in_ch)
        model.load_state_dict(state)
        model.eval()
        extractor = PatchFeatureExtractor(wind_scale=1.5)
        extractor.build_full_features(map_, start, goal)
        use_cnn = True
    except Exception:
        use_cnn = False

    W, H, stride = int(map_.shape[0]), int(map_.shape[1]), 2
    wi, hi = (W + stride - 1) // stride, (H + stride - 1) // stride
    scores = np.full((wi, hi), np.nan, dtype=float)

    sg = np.asarray(goal[:2], dtype=float) - np.asarray(start[:2], dtype=float)
    sg_unit = sg / max(1e-6, float(np.linalg.norm(sg)))

    for ix in range(wi):
        for iy in range(hi):
            cx = min(ix * stride + stride // 2, W - 1)
            cy = min(iy * stride + stride // 2, H - 1)
            # If center falls on obstacle, search nearby free cell
            if not map_.is_expandable((cx, cy)):
                cx2, cy2 = int(cx), int(cy)
                found = False
                for r in range(1, 6):
                    for dx in range(-r, r + 1):
                        for dy in range(-r, r + 1):
                            nx, ny = cx2 + dx, cy2 + dy
                            if 0 <= nx < W and 0 <= ny < H and map_.is_expandable((nx, ny)):
                                cx, cy = float(nx), float(ny)
                                found = True; break
                        if found: break
                    if found: break
                if not found:
                    continue
            if use_cnn:
                patch = extractor.extract_patch(float(cx), float(cy))
                with torch.no_grad():
                    scores[ix, iy] = model(torch.from_numpy(patch[None, ...])).item()
            else:
                w = map_.wind_at_point((cx, cy), map_frame=True)
                w_norm = float(np.linalg.norm(w))
                if w_norm > 0.05:
                    fav = float(np.dot(w, sg_unit)) / (w_norm + 0.01)
                    scores[ix, iy] = (fav + 1.0) / 2.0
                else:
                    scores[ix, iy] = 0.5

    return scores, stride


def lookup_score(scores, stride, wx, wy):
    """Look up CNN score at world coordinates (wx, wy)."""
    ix = int(wx) // stride
    iy = int(wy) // stride
    if 0 <= ix < scores.shape[0] and 0 <= iy < scores.shape[1]:
        v = scores[ix, iy]
        return v if not np.isnan(v) else 0.0
    return 0.0


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

CMAP_DICT = {
    TYPES.FREE: "#fafafa", TYPES.OBSTACLE: "#2d2d2d",
    TYPES.START: "#e63946", TYPES.GOAL: "#1d3557",
    TYPES.INFLATION: "#e0e0e0", TYPES.EXPAND: "#f0f0f0",
    TYPES.CUSTOM: "#cccccc",
}


def plot_panel(ax, map_, path, tree, title, heatmap=None, heatmap_stride=None, show_wind=False):
    cm = mcolors.ListedColormap([CMAP_DICT[k] for k in CMAP_DICT])
    no = mcolors.BoundaryNorm(list(range(len(CMAP_DICT) + 1)), len(CMAP_DICT))
    ax.imshow(np.transpose(map_.type_map.data), cmap=cm, norm=no,
              origin="lower", interpolation="nearest",
              extent=[*map_.bounds[0], *map_.bounds[1]], zorder=1)
    ax.set_aspect("equal")

    # Vertical wind boundary
    ax.axvline(x=33, color="#555555", linewidth=0.8, linestyle="--", alpha=0.4, zorder=2)

    # heatmap overlay
    has_hm = heatmap is not None and heatmap_stride is not None and np.any(~np.isnan(heatmap))
    if has_hm:
        hm = ax.imshow(heatmap.T, cmap="plasma", origin="lower", alpha=0.30,
                       extent=[0, 100, 0, 100], zorder=2, vmin=0, vmax=1,
                       interpolation="nearest")
        plt.colorbar(hm, ax=ax, fraction=0.04, pad=0.02, label="CNN score")

    # wind quiver (right panel only)
    if show_wind:
        qx, qy, qu, qv, qs = quiver_data(map_)
        ax.quiver(qx, qy, qu, qv, qs, cmap="YlOrRd", angles="xy", scale_units="xy",
                  scale=0.36, width=0.003, alpha=0.82, zorder=3, pivot="middle")

    # tree edges — color by CNN score if heatmap available
    if has_hm:
        for node in tree.values():
            if node.parent is not None:
                pw = map_.map_to_world(node.parent)
                cw = map_.map_to_world(node.current)
                s1 = lookup_score(heatmap, heatmap_stride, pw[0], pw[1])
                s2 = lookup_score(heatmap, heatmap_stride, cw[0], cw[1])
                avg_s = max(s1, s2)
                color = plt.get_cmap("plasma")(avg_s)
                lw = 0.15 + 1.5 * avg_s
                ax.plot([pw[0], cw[0]], [pw[1], cw[1]],
                        color=color, linewidth=lw, alpha=0.70, zorder=4)
        for node in tree.values():
            cw = map_.map_to_world(node.current)
            s = lookup_score(heatmap, heatmap_stride, cw[0], cw[1])
            color = plt.get_cmap("plasma")(s)
            size = 1.5 + 8 * s
            ax.scatter(cw[0], cw[1], c=[color], s=size, zorder=5, alpha=0.75, edgecolors="none")
    else:
        for node in tree.values():
            if node.parent is not None:
                pw = map_.map_to_world(node.parent)
                cw = map_.map_to_world(node.current)
                ax.plot([pw[0], cw[0]], [pw[1], cw[1]],
                        color="#4575b4", linewidth=0.30, alpha=0.45, zorder=4)
        for node in tree.values():
            cw = map_.map_to_world(node.current)
            ax.scatter(cw[0], cw[1], c="#4575b4", s=2.0, zorder=5, alpha=0.50)

    # best path
    if path:
        pw = np.asarray([map_.map_to_world(p) for p in path])
        ax.plot(pw[:, 0], pw[:, 1], "-", color="#d73027", linewidth=3.2, zorder=7)

    ax.scatter(*map_.map_to_world(START), c="#e63946", s=180, marker="s",
               zorder=9, edgecolors="white", linewidths=1.5)
    ax.scatter(*map_.map_to_world(GOAL), c="#1d3557", s=180, marker="s",
               zorder=9, edgecolors="white", linewidths=1.5)
    ax.annotate("S", map_.map_to_world(START) + np.array([3, 3]),
                fontsize=14, fontweight="bold", zorder=10,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9))
    ax.annotate("G", map_.map_to_world(GOAL) + np.array([-7, -1]),
                fontsize=14, fontweight="bold", zorder=10,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(title, fontsize=11.5, fontweight="bold")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    seed = 42
    random.seed(seed)
    np.random.seed(seed)

    # ===== Left: Original RRT* (no wind) =====
    map_orig = build_map()
    map_orig.type_map[START] = TYPES.START
    map_orig.type_map[GOAL] = TYPES.GOAL

    planner_orig = WindAwareRRTStar2D(
        map_orig, START, GOAL,
        max_sample_step=MAX_STEP, max_dist=5.0,
        post_optimize=False,
        use_wind_aware_sample=False,
        use_adaptive_wind_sampling=False,
    )

    # ===== Middle: Teacher RRT* (favorability bias) =====
    map_teacher = build_map()
    map_teacher.type_map[START] = TYPES.START
    map_teacher.type_map[GOAL] = TYPES.GOAL
    configure_wind(map_teacher)

    planner_teacher = WindAwareRRTStar2D(
        map_teacher, START, GOAL,
        max_sample_step=MAX_STEP, max_dist=5.0,
        post_optimize=False,
        use_wind_aware_sample=True,
        use_adaptive_wind_sampling=True,
    )

    # ===== Right: CNN-guided RRT* =====
    map_cnn = build_map()
    map_cnn.type_map[START] = TYPES.START
    map_cnn.type_map[GOAL] = TYPES.GOAL
    configure_wind(map_cnn)

    planner_cnn = WindAwareRRTStar2D(
        map_cnn, START, GOAL,
        max_sample_step=MAX_STEP, max_dist=5.0,
        post_optimize=False,
        use_wind_aware_sample=False,
        use_adaptive_wind_sampling=True,
        use_nn_patch_sample=True,
        nn_patch_sample_rate=0.35,
        nn_patch_model_path=MODEL_PATH,
    )

    # ===== Run =====
    path_orig, info_orig = planner_orig.plan()
    tree_orig = dict(info_orig).get("expand", {})
    d_orig = dict(info_orig)

    path_teacher, info_teacher = planner_teacher.plan()
    tree_teacher = dict(info_teacher).get("expand", {})
    d_teacher = dict(info_teacher)

    path_cnn, info_cnn = planner_cnn.plan()
    tree_cnn = dict(info_cnn).get("expand", {})
    d_cnn = dict(info_cnn)

    # ===== Heatmap =====
    print("Computing CNN heatmap ...")
    hm, hm_stride = compute_heatmap(map_cnn, START, GOAL)

    print(f"\nOriginal RRT*:      cost={d_orig.get('cost',0):.1f}  len={d_orig.get('length',0):.1f}  wind={d_orig.get('wind_cost',0):.1f}")
    print(f"Teacher (Favor.):   cost={d_teacher.get('cost',0):.1f}  len={d_teacher.get('length',0):.1f}  wind={d_teacher.get('wind_cost',0):.1f}")
    print(f"CNN-guided:         cost={d_cnn.get('cost',0):.1f}  len={d_cnn.get('length',0):.1f}  wind={d_cnn.get('wind_cost',0):.1f}")

    # ===== Plot =====
    fig, axes = plt.subplots(1, 3, figsize=(25, 8), constrained_layout=True)

    plot_panel(axes[0], map_orig, path_orig, tree_orig,
               f"Original RRT*  |  cost={d_orig.get('cost',0):.0f}  len={d_orig.get('length',0):.0f}",
               show_wind=False)

    plot_panel(axes[1], map_teacher, path_teacher, tree_teacher,
               f"Teacher (Favor.)  |  cost={d_teacher.get('cost',0):.0f}  len={d_teacher.get('length',0):.0f}  wind={d_teacher.get('wind_cost',0):.0f}",
               show_wind=True)

    plot_panel(axes[2], map_cnn, path_cnn, tree_cnn,
               f"CNN-guided RRT*  |  cost={d_cnn.get('cost',0):.0f}  len={d_cnn.get('length',0):.0f}  wind={d_cnn.get('wind_cost',0):.0f}",
               heatmap=hm, heatmap_stride=hm_stride, show_wind=True)

    fig.suptitle("Sampling: Original RRT*  vs  Teacher (Favorability)  vs  CNN-guided RRT*\n"
                 "(map2D-2, left up / right down; corridor channelling; no post-proc)",
                 fontsize=13, fontweight="bold")

    fname = "sampling_bias_comparison.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

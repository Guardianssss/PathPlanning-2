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

START = (10, 10)
GOAL = (90, 90)
MAX_STEP = 2500
MODEL_PATH = r"D:\UAV\PathPlanning-2\models\patch_cnn_v5.pt"


def build_map() -> Grid:
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    map_.fill_boundary_with_obstacles()
    map_.type_map[44:56, 44:56] = TYPES.OBSTACLE
    return map_


def configure_wind(map_: Grid) -> None:
    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray((0.0, 0.0), dtype=float)
    map_.wind2d_layers = [{
        "kind": "split",
        "tailwind_vector": (4.5, 4.5),     # lower half: with S->G
        "headwind_vector": (-4.5, -4.5),   # upper half: against S->G
    }]
    map_.wind2d_metadata = {"default_stride": 10, "speed_unit": "m/s"}


def wind_at_point(map_, point, map_frame=True):
    if not getattr(map_, "wind2d_enabled", False):
        return np.zeros(2)
    pm = tuple(float(v) for v in (point if map_frame else map_.world_to_map(point, discrete=False)))
    w = np.asarray(getattr(map_, "wind2d_base", np.zeros(2)), dtype=float).copy()
    for layer in getattr(map_, "wind2d_layers", []):
        if layer.get("kind") == "split":
            if pm[1] < pm[0]:    # lower half: tailwind
                w += np.asarray(layer["tailwind_vector"], dtype=float)
            elif pm[1] > pm[0]:  # upper half: headwind
                w += np.asarray(layer["headwind_vector"], dtype=float)
    return w


# ---- Monkey-patch ----
import python_motion_planning.path_planner.sample_search.rrt_star_2d_wind as wind_mod

_orig_wind_at = wind_mod._wind_at_point_2d
_orig_has_wind = wind_mod._has_wind_2d


def _patched_wind_at(map_, point, map_frame=True):
    layers = getattr(map_, "wind2d_layers", None)
    if layers and any(l.get("kind") == "split" for l in layers):
        return wind_at_point(map_, point, map_frame)
    return _orig_wind_at(map_, point, map_frame)


def _patched_has_wind(map_):
    layers = getattr(map_, "wind2d_layers", None)
    if layers and any(l.get("kind") == "split" for l in layers):
        return True
    return _orig_has_wind(map_)


wind_mod._wind_at_point_2d = _patched_wind_at
wind_mod._has_wind_2d = _patched_has_wind

# Also patch nn_sampling_patch's own copy (used by PatchFeatureExtractor / heatmap)
import python_motion_planning.path_planner.sample_search.nn_sampling_patch as patch_mod
patch_mod._wind_at_point_2d = _patched_wind_at

from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D
from python_motion_planning.path_planner.sample_search.nn_sampling_patch import (
    PatchFeatureExtractor, PatchCNN,
)


# ---------------------------------------------------------------------------
# Quiver
# ---------------------------------------------------------------------------

def quiver_data(map_):
    xs = np.arange(5, 100, 10, dtype=float)
    ys = np.arange(5, 100, 10, dtype=float)
    qx, qy, qu, qv, qs = [], [], [], [], []
    for x in xs:
        for y in ys:
            pm = map_.world_to_map((x, y), discrete=True)
            if not map_.within_bounds(pm) or map_.type_map[pm] != TYPES.FREE:
                continue
            w = wind_at_point(map_, (x, y), map_frame=False)
            s = float(np.linalg.norm(w))
            if s > 0.3:
                qx.append(x); qy.append(y)
                qu.append(w[0]); qv.append(w[1]); qs.append(s)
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
            if not map_.is_expandable((cx, cy)):
                continue
            if use_cnn:
                patch = extractor.extract_patch(float(cx), float(cy))
                with torch.no_grad():
                    scores[ix, iy] = model(torch.from_numpy(patch[None, ...])).item()
            else:
                w = wind_at_point(map_, (cx, cy), map_frame=True)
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

    # y=x dividing line
    ax.plot([0, 100], [0, 100], "--", color="#555555", linewidth=1.2, alpha=0.5, zorder=2)

    # heatmap overlay
    has_hm = heatmap is not None and heatmap_stride is not None and np.any(~np.isnan(heatmap))
    if has_hm:
        hm = ax.imshow(heatmap.T, cmap="plasma", origin="lower", alpha=0.30,
                       extent=[0, 100, 0, 100], zorder=2, vmin=0, vmax=1)
        plt.colorbar(hm, ax=ax, fraction=0.04, pad=0.02, label="CNN score")

    # wind quiver (right panel only)
    if show_wind:
        qx, qy, qu, qv, qs = quiver_data(map_)
        ax.quiver(qx, qy, qu, qv, qs, cmap="coolwarm", angles="xy", scale_units="xy",
                  scale=0.55, width=0.005, alpha=0.65, zorder=3)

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

    path_cnn, info_cnn = planner_cnn.plan()
    tree_cnn = dict(info_cnn).get("expand", {})
    d_cnn = dict(info_cnn)

    # ===== Heatmap =====
    print("Computing CNN heatmap ...")
    hm, hm_stride = compute_heatmap(map_cnn, START, GOAL)

    print(f"\nOriginal RRT*:  cost={d_orig.get('cost',0):.1f}  len={d_orig.get('length',0):.1f}  wind={d_orig.get('wind_cost',0):.1f}")
    print(f"CNN-guided:     cost={d_cnn.get('cost',0):.1f}  len={d_cnn.get('length',0):.1f}  wind={d_cnn.get('wind_cost',0):.1f}")

    # ===== Plot =====
    fig, axes = plt.subplots(1, 2, figsize=(17, 8), constrained_layout=True)

    plot_panel(axes[0], map_orig, path_orig, tree_orig,
               f"Original RRT*  |  cost={d_orig.get('cost',0):.0f}  len={d_orig.get('length',0):.0f}",
               show_wind=False)

    plot_panel(axes[1], map_cnn, path_cnn, tree_cnn,
               f"CNN-guided RRT*  |  cost={d_cnn.get('cost',0):.0f}  len={d_cnn.get('length',0):.0f}  wind={d_cnn.get('wind_cost',0):.0f}",
               heatmap=hm, heatmap_stride=hm_stride, show_wind=True)

    fig.suptitle("Sampling: Original RRT*  vs  CNN-guided RRT*\n"
                 "(y=x divides: upper=headwind, lower=tailwind; heatmap = CNN score; post-processing OFF)",
                 fontsize=13, fontweight="bold")

    fname = "sampling_bias_comparison.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

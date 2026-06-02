"""
@file: demo-2D-wind-nn-compare.py
@brief: Side-by-side — Favorability (linear) vs PatchCNN v7 (6ch, wind_gradient).

Left:  Wind-aware RRT* with linear favorability bias.
Right: Wind-aware RRT* with PatchCNN v7 — 6ch input (wind_gradient channel),
       continuous labels, hard negatives, progress channel.
       Background heatmap = PatchCNN score per cell (plasma colormap).

Usage:
  python demo-2D-wind-nn-compare.py
  python demo-2D-wind-nn-compare.py --map map2D2 --seed 42 --save --no-show
  python demo-2D-wind-nn-compare.py --nn-patch-model models/patch_cnn_v7.pt
"""

import argparse
import importlib.util
import random
import sys
import time
from pathlib import Path
from typing import Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import (
    WindAwareRRTStar2D,
)
from python_motion_planning.path_planner.sample_search.nn_sampling_patch import (
    PatchFeatureExtractor,
    PatchCNN,
)

Point2D = Tuple[int, int]

MAP_FILES = {
    "map2D2": PROJECT_ROOT / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "map2D-5.py",
}

DEFAULT_MODEL = str(PROJECT_ROOT / "models" / "patch_cnn_v7.pt")

# ---------------------------------------------------------------------------
# Wind helpers
# ---------------------------------------------------------------------------

def configure_wind_field(map_: Grid) -> None:
    bounds = map_.bounds
    x0, x1 = float(bounds[0, 0]), float(bounds[0, 1])
    y0, y1 = float(bounds[1, 0]), float(bounds[1, 1])
    cx, cy = x0 + 0.52 * (x1 - x0), y0 + 0.48 * (y1 - y0)
    w, h = x1 - x0, y1 - y0
    # Build dense wind arrays
    W, H = int(map_.shape[0]), int(map_.shape[1])
    base_wx, base_wy = 1.2, 0.25
    wx = np.full((W, H), base_wx, dtype=np.float32)
    wy = np.full((W, H), base_wy, dtype=np.float32)
    layers = [
        {"bounds": ((x0 + 0.20 * w, x0 + 0.82 * w), (y0 + 0.18 * h, y0 + 0.82 * h)),
         "vector": (0.55, 0.15)},
        {"bounds": ((cx - 0.16 * w, cx + 0.16 * w), (cy - 0.15 * h, cy + 0.15 * h)),
         "vector": (-1.85, 0.70)},
        {"bounds": ((x0 + 0.10 * w, x0 + 0.92 * w), (cy - 0.08 * h, cy + 0.08 * h)),
         "vector": (0.85, 0.0)},
    ]
    for ix in range(W):
        for iy in range(H):
            for layer in layers:
                bx, by = layer["bounds"]
                if bx[0] <= ix <= bx[1] and by[0] <= iy <= by[1]:
                    vx, vy = layer["vector"]
                    wx[ix, iy] += vx
                    wy[ix, iy] += vy
    map_.set_dense_wind_2d(wx, wy)
    # Also set duck-typed layers for quiver visualization
    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray((base_wx, base_wy), dtype=float)
    map_.wind2d_layers = [
        {"bounds": l["bounds"], "vector": l["vector"], "label": ""}
        for l in layers
    ]
    map_.wind2d_metadata = {"default_stride": 10, "speed_unit": "m/s"}


def _wind_at(map_, point, map_frame=True):
    if not getattr(map_, "wind2d_enabled", False):
        return np.zeros(2)
    pm = tuple(float(v) for v in (point if map_frame else map_.world_to_map(point, discrete=False)))
    w = np.asarray(getattr(map_, "wind2d_base", np.zeros(2)), dtype=float).copy()
    for layer in getattr(map_, "wind2d_layers", []):
        b = layer["bounds"]
        if b[0][0] <= pm[0] <= b[0][1] and b[1][0] <= pm[1] <= b[1][1]:
            w += np.asarray(layer["vector"], dtype=float)
    return w


def quiver_data(map_, stride=10):
    xs = np.arange(map_.bounds[0, 0] + stride * 0.5, map_.bounds[0, 1], stride, dtype=float)
    ys = np.arange(map_.bounds[1, 0] + stride * 0.5, map_.bounds[1, 1], stride, dtype=float)
    qx, qy, qu, qv, qs = [], [], [], [], []
    for x in xs:
        for y in ys:
            w = _wind_at(map_, (x, y), map_frame=False)
            s = float(np.linalg.norm(w))
            if s > 0.2:
                qx.append(x); qy.append(y)
                qu.append(w[0]); qv.append(w[1]); qs.append(s)
    return np.array(qx), np.array(qy), np.array(qu), np.array(qv), np.array(qs)


# ---------------------------------------------------------------------------
# PatchCNN heatmap
# ---------------------------------------------------------------------------

def compute_patch_cnn_heatmap(map_, start, goal, model_path, stride=4):
    import torch
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    in_ch = ckpt.get("model_config", {}).get("in_channels", 5)
    model = PatchCNN(in_channels=in_ch)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    extractor = PatchFeatureExtractor(use_sampling_history=False, use_wind_gradient=True)
    extractor.build_full_features(map_, start, goal)

    W, H = int(map_.shape[0]), int(map_.shape[1])
    wi, hi = W // stride, H // stride
    scores = np.full((wi, hi), np.nan, dtype=float)
    for ix in range(wi):
        for iy in range(hi):
            cx = ix * stride + stride // 2
            cy = iy * stride + stride // 2
            if not map_.is_expandable((cx, cy)):
                continue
            patch = extractor.extract_patch(float(cx), float(cy))
            with torch.no_grad():
                scores[ix, iy] = model(torch.from_numpy(patch[None, ...])).item()
    return scores


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

CMAP = {
    TYPES.FREE: "#fafafa", TYPES.OBSTACLE: "#2d2d2d",
    TYPES.START: "#e63946", TYPES.GOAL: "#1d3557",
    TYPES.INFLATION: "#e0e0e0", TYPES.EXPAND: "#f0f0f0",
    TYPES.CUSTOM: "#cccccc",
}


def plot_panel(ax, map_, path, tree, title, heatmap=None):
    cm = mcolors.ListedColormap([CMAP[k] for k in CMAP])
    no = mcolors.BoundaryNorm(list(range(len(CMAP) + 1)), len(CMAP))
    ax.imshow(np.transpose(map_.type_map.data), cmap=cm, norm=no,
              origin="lower", interpolation="nearest",
              extent=[*map_.bounds[0], *map_.bounds[1]], zorder=1)
    ax.set_aspect("equal")

    if heatmap is not None and np.any(~np.isnan(heatmap)):
        hm = ax.imshow(heatmap.T, cmap="plasma", origin="lower", alpha=0.35,
                       extent=[0, 100, 0, 100], zorder=2, vmin=0, vmax=1)
        plt.colorbar(hm, ax=ax, fraction=0.04, pad=0.02, label="PatchCNN score")

    qx, qy, qu, qv, qs = quiver_data(map_)
    ax.quiver(qx, qy, qu, qv, qs, cmap="coolwarm", angles="xy", scale_units="xy",
              scale=0.6, width=0.005, alpha=0.65, zorder=3)

    for node in tree.values():
        if node.parent is not None:
            pw = map_.map_to_world(node.parent)
            cw = map_.map_to_world(node.current)
            ax.plot([pw[0], cw[0]], [pw[1], cw[1]],
                    color="#4575b4", linewidth=0.30, alpha=0.45, zorder=4)
    for node in tree.values():
        cw = map_.map_to_world(node.current)
        ax.scatter(cw[0], cw[1], c="#4575b4", s=2.0, zorder=5, alpha=0.50)

    if path:
        pw = np.asarray([map_.map_to_world(p) for p in path])
        ax.plot(pw[:, 0], pw[:, 1], "-", color="#d73027", linewidth=3.2, zorder=7)

    start = tuple(path[0]) if path else (5, 5)
    goal = tuple(path[-1]) if path else (95, 95)
    sw = map_.map_to_world(start); gw = map_.map_to_world(goal)
    ax.scatter(*sw, c="#e63946", s=180, marker="s", zorder=9, edgecolors="white", linewidths=1.5)
    ax.scatter(*gw, c="#1d3557", s=180, marker="s", zorder=9, edgecolors="white", linewidths=1.5)
    ax.annotate("S", sw + np.array([3, 3]), fontsize=13, fontweight="bold", zorder=10,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9))
    ax.annotate("G", gw + np.array([-7, -1]), fontsize=13, fontweight="bold", zorder=10,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9))

    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(title, fontsize=11.5, fontweight="bold")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Favorability vs PatchCNN side-by-side.")
    p.add_argument("--map", default="map2D2", choices=sorted(MAP_FILES.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start", nargs=2, type=int, default=(5, 5))
    p.add_argument("--goal", nargs=2, type=int, default=(95, 95))
    p.add_argument("--max-step", type=int, default=3500)
    p.add_argument("--nn-patch-model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--save", action="store_true")
    return p.parse_args()


def load_map(map_name):
    spec = importlib.util.spec_from_file_location(f"nn_compare_{map_name}", MAP_FILES[map_name])
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load map: {map_name}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map()


def main():
    args = parse_args()
    start = tuple(args.start)
    goal = tuple(args.goal)

    # ===== Left: Favorability =====
    random.seed(args.seed); np.random.seed(args.seed)
    map_L = load_map(args.map)
    map_L.type_map[start] = TYPES.START; map_L.type_map[goal] = TYPES.GOAL
    configure_wind_field(map_L)

    p_fav = WindAwareRRTStar2D(
        map_L, start, goal,
        max_sample_step=args.max_step, max_dist=5.0,
        post_optimize=False,
        use_wind_aware_sample=True,
        use_adaptive_wind_sampling=True,
    )
    t0 = time.perf_counter()
    path_fav, info_fav = p_fav.plan()
    t_fav = time.perf_counter() - t0
    tree_fav = dict(info_fav).get("expand", {})
    d_fav = dict(info_fav)

    # ===== Right: PatchCNN =====
    random.seed(args.seed); np.random.seed(args.seed)
    map_R = load_map(args.map)
    map_R.type_map[start] = TYPES.START; map_R.type_map[goal] = TYPES.GOAL
    configure_wind_field(map_R)

    p_nn = WindAwareRRTStar2D(
        map_R, start, goal,
        max_sample_step=args.max_step, max_dist=5.0,
        post_optimize=False,
        use_wind_aware_sample=False,
        use_adaptive_wind_sampling=True,
        use_nn_patch_sample=True,
        nn_patch_sample_rate=0.35,
        nn_patch_model_path=args.nn_patch_model,
    )
    t0 = time.perf_counter()
    path_nn, info_nn = p_nn.plan()
    t_nn = time.perf_counter() - t0
    tree_nn = dict(info_nn).get("expand", {})
    d_nn = dict(info_nn)

    # ===== Heatmap =====
    print("Computing PatchCNN heatmap ...")
    hm = compute_patch_cnn_heatmap(map_R, start, goal, args.nn_patch_model)

    # ===== Print =====
    print(f"\nFavorability:     cost={d_fav.get('cost',0):.1f}  len={d_fav.get('length',0):.1f}  "
          f"wind={d_fav.get('wind_cost',0):.1f}  time={t_fav:.1f}s  tree={len(tree_fav)} edges")
    print(f"PatchCNN v7:      cost={d_nn.get('cost',0):.1f}  len={d_nn.get('length',0):.1f}  "
          f"wind={d_nn.get('wind_cost',0):.1f}  time={t_nn:.1f}s  tree={len(tree_nn)} edges")

    # ===== Plot =====
    fig, axes = plt.subplots(1, 2, figsize=(17, 8), constrained_layout=True)

    plot_panel(axes[0], map_L, path_fav, tree_fav,
               f"Scheme A: Favorability (linear)  |  cost={d_fav.get('cost',0):.0f}  "
               f"len={d_fav.get('length',0):.0f}  wind={d_fav.get('wind_cost',0):.0f}")

    plot_panel(axes[1], map_R, path_nn, tree_nn,
               f"Scheme B: PatchCNN v7 (wind_gradient)  |  cost={d_nn.get('cost',0):.0f}  "
               f"len={d_nn.get('length',0):.0f}  wind={d_nn.get('wind_cost',0):.0f}",
               heatmap=hm)

    fig.suptitle("Sampling: Favorability  vs  PatchCNN v7  (same map, same seed)",
                 fontsize=13, fontweight="bold")

    if args.save:
        fname = "nn_sampling_compare.png"
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        print(f"Saved: {fname}")

    if not args.no_show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()

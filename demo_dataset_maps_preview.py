"""
@file: demo_dataset_maps_preview.py
@brief: Generate 10 varied training-style maps with corridor-aware wind.

Usage:
  python demo_dataset_maps_preview.py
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
from python_motion_planning.common.wind.corridor_wind import generate_corridor_wind

# ---------------------------------------------------------------------------
# Map builders (same as dataset script)
# ---------------------------------------------------------------------------

TEMPLATE_NAMES = ["map2D-2", "map2D-3", "map2D-4", "map2D-5"]


def make_random_map(seed: int, extra_obs: int = 0) -> Grid:
    rng = np.random.RandomState(seed)
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    map_.fill_boundary_with_obstacles()
    n = rng.randint(8, 24) + extra_obs
    for _ in range(n):
        w = rng.randint(4, 16)
        h = rng.randint(4, 16)
        x0 = rng.randint(2, 98 - w)
        y0 = rng.randint(2, 98 - h)
        map_.type_map[x0 : x0 + w, y0 : y0 + h] = TYPES.OBSTACLE
    return map_


def make_template_map(name: str) -> Grid:
    import importlib.util
    map_path = PROJECT_ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"preview_{name}", map_path)
    if spec is None or spec.loader is None:
        return make_random_map(0)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_map()


# ---------------------------------------------------------------------------
# Wind configs — 10 different styles
# ---------------------------------------------------------------------------

WIND_CONFIGS = [
    {"label": "rightward (5,0)",     "base": (5.0, 0.0),  "open": 12.0, "venturi": 2.0},
    {"label": "leftward (-4,0)",     "base": (-4.0, 0.0), "open": 12.0, "venturi": 2.0},
    {"label": "upward (0,5)",        "base": (0.0, 5.0),  "open": 12.0, "venturi": 2.0},
    {"label": "NE (3,3)",            "base": (3.0, 3.0),  "open": 10.0, "venturi": 2.5},
    {"label": "NW (-3,3)",           "base": (-3.0, 3.0), "open": 10.0, "venturi": 2.5},
    {"label": "strong right (7,0)",  "base": (7.0, 0.0),  "open": 15.0, "venturi": 3.0},
    {"label": "gentle NE (1.5,1)",   "base": (1.5, 1.0),  "open": 8.0,  "venturi": 1.5},
    {"label": "strong SE (4,-3)",    "base": (4.0, -3.0), "open": 14.0, "venturi": 2.0},
    {"label": "narrow corridors",    "base": (2.0, 2.0),  "open": 6.0,  "venturi": 3.5},
    {"label": "wide open",           "base": (3.0, 0.5),  "open": 18.0, "venturi": 1.0},
]

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def main():
    np.random.seed(123)
    random.seed(123)

    rows, cols = 2, 5
    fig, axes = plt.subplots(rows, cols, figsize=(22, 9.5), constrained_layout=True)

    for idx, (ax, cfg) in enumerate(zip(axes.flat, WIND_CONFIGS)):
        seed = 1000 + idx

        # Build map
        if idx < 3:
            tpl = TEMPLATE_NAMES[idx]
            map_ = make_template_map(tpl)
            map_label = tpl
        else:
            extra = 15 if idx in (3, 4, 5, 8) else 0  # maps 4,5,6,9
            map_ = make_random_map(seed, extra_obs=extra)
            map_label = f"random-{idx}"

        # Generate corridor wind
        wx, wy = generate_corridor_wind(
            map_,
            base_wind=cfg["base"],
            open_threshold=cfg["open"],
            venturi_factor=cfg["venturi"],
        )
        map_.set_dense_wind_2d(wx, wy)

        # Obstacle mask
        obs = np.zeros((100, 100), dtype=float)
        for x in range(100):
            for y in range(100):
                obs[y, x] = 0.0 if map_.is_expandable((x, y)) else 1.0

        ax.imshow(obs, cmap=mcolors.ListedColormap(["#fafafa", "#2d2d2d"]),
                  origin="lower", interpolation="nearest",
                  extent=[0, 100, 0, 100], zorder=1)
        ax.set_aspect("equal")

        # Wind quiver
        stride = 5
        qx, qy, qu, qv, qs = [], [], [], [], []
        for y in range(stride // 2, 100, stride):
            for x in range(stride // 2, 100, stride):
                if not map_.is_expandable((x, y)):
                    continue
                w = map_.wind_at_point((x, y), map_frame=True)
                s = float(np.linalg.norm(w))
                if s > 0.3:
                    qx.append(float(x))
                    qy.append(float(y))
                    qu.append(w[0] / s)
                    qv.append(w[1] / s)
                    qs.append(s)

        if qx:
            ax.quiver(np.array(qx), np.array(qy),
                      np.array(qu), np.array(qv), np.array(qs),
                      cmap="YlOrRd", angles="xy", scale_units="xy",
                      scale=0.40, width=0.003, alpha=0.80, zorder=3,
                      pivot="middle")

        # Obstacle count for info
        n_obs = int(np.sum(obs))
        ax.set_title(
            f"#{idx+1}  {cfg['label']}  ({map_label})\n"
            f"open={cfg['open']}  venturi={cfg['venturi']}  "
            f"obs={n_obs} cells",
            fontsize=8.5, fontweight="bold",
        )
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)

    fig.suptitle("10 Training-Style Maps with Corridor-Aware Wind Fields",
                 fontsize=13, fontweight="bold")
    fname = "dataset_maps_preview.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

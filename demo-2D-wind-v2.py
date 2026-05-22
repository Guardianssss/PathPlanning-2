"""
@file: demo-2D-wind-v2.py
@brief: Three-way comparison of RRT* variants under 2D wind disturbance.

  - Baseline RRT* (geometry-only cost)
  - Original WindAwareRRTStar2D (uniform-step wind cost, no biased sampling)
  - New WindAwareRRTStar2D (innovations #1, #3, #6)

Usage:
  python demo-2D-wind-v2.py --map map2D2
  python demo-2D-wind-v2.py --map map2D2 --seed 42 --no-show
"""

import argparse
import importlib.util
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, cast

import faiss
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"

if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.common import Grid, Node, TYPES
from python_motion_planning.path_planner import RRTStar
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D


# ---------------------------------------------------------------------------
# Original WindAwareRRTStar2D (preserved from demo-2D-wind-compare.py for comparison)
# ---------------------------------------------------------------------------

class _OriginalWindAwareRRTStar2D(RRTStar):
    """Original wind-aware 2D RRT* with uniform-step wind sampling only."""

    def __init__(
        self,
        *args,
        length_weight: float = 1.0,
        headwind_weight: float = 1.35,
        crosswind_weight: float = 0.85,
        tailwind_credit_weight: float = 0.30,
        cruise_speed: float = 7.0,
        min_ground_speed: float = 1.8,
        tailwind_speed_bonus: float = 0.45,
        headwind_speed_penalty: float = 0.75,
        wind_sample_step: float = 1.0,
        optimize_after_first_success_factor: float = 3.0,
        min_optimize_steps: int = 1200,
        **kwargs,
    ) -> None:
        default_stop = kwargs.pop("stop_func", None)
        super().__init__(*args, stop_func=(default_stop or self._continue_after_first_success), **kwargs)
        self.length_weight = length_weight
        self.headwind_weight = headwind_weight
        self.crosswind_weight = crosswind_weight
        self.tailwind_credit_weight = tailwind_credit_weight
        self.cruise_speed = cruise_speed
        self.min_ground_speed = min_ground_speed
        self.tailwind_speed_bonus = tailwind_speed_bonus
        self.headwind_speed_penalty = headwind_speed_penalty
        self.wind_sample_step = wind_sample_step
        self.optimize_after_first_success_factor = optimize_after_first_success_factor
        self.min_optimize_steps = min_optimize_steps

    def __str__(self) -> str:
        return "Original Wind RRT*"

    def plan(self):
        if self.map_.dim != 2:
            raise ValueError("Requires 2D Grid map.")
        self.best_results = (self.failed_info[0], dict(self.failed_info[1]))
        self._tree = {}
        self._child = self._child.__class__() if self._child else None
        if self._child is None:
            from python_motion_planning.common.utils.child_tree import ChildTree
            self._child = ChildTree()
        start_node = Node(self.start, None, 0, 0)
        self._tree[self.start] = start_node
        if self.use_faiss:
            fi = faiss.IndexFlatL2(self.dim)
            fn: List[Node] = []
            self._faiss_add_node(start_node, fi, fn)
        else:
            fi = None; fn = None
        i = 0; fsi: Optional[int] = None
        while True:
            if self.stop_func(i, fsi, self.max_sample_step):
                break
            i += 1
            nr = self._generate_random_node()
            if nr.current in self._tree:
                continue
            nn = self._get_nearest_node(self._tree, nr, fi, fn)
            nnew = self._steer(nn, nr)
            if nnew is None:
                continue
            if self.map_.in_collision(self.map_.point_float_to_int(nn.current), self.map_.point_float_to_int(nnew.current)):
                continue
            near = self._get_near_nodes(nnew, fi, fn)
            mp = nn; mc = nn.g + self.get_cost(nn.current, nnew.current)
            for nd in near:
                if self.map_.in_collision(self.map_.point_float_to_int(nd.current), self.map_.point_float_to_int(nnew.current)):
                    continue
                c = self._node_path_cost(nd, nnew.current)
                if c < mc: mp = nd; mc = c
            if self.propagate_cost_to_children:
                self._child.remove(nnew.parent, nnew.current); self._child.add(mp.current, nnew.current)
            nnew.parent = mp.current; nnew.g = mc; self._tree[nnew.current] = nnew
            if self.use_faiss: self._faiss_add_node(nnew, fi, fn)
            for nd in near:
                if nd.current == mp.current: continue
                if self.map_.in_collision(self.map_.point_float_to_int(nd.current), self.map_.point_float_to_int(nnew.current)):
                    continue
                nc = self._node_path_cost(nnew, nd.current)
                if nc < nd.g:
                    if self.propagate_cost_to_children:
                        self._child.remove(nd.parent, nd.current); self._child.add(nnew.current, nd.current)
                    nd.parent = nnew.current; nd.g = nc; self._tree[nd.current] = nd
                    if self.propagate_cost_to_children: self._propagate_costs(nd)
            dg = self.map_.get_distance(nnew.current, self.goal)
            if dg <= self.max_dist:
                if not self.map_.in_collision(self.map_.point_float_to_int(nnew.current), self.map_.point_float_to_int(self.goal)):
                    gc = self._node_path_cost(nnew, self.goal)
                    if self.goal not in self._tree or gc < self._tree[self.goal].g:
                        if nnew.current == self.goal: self._tree[self.goal] = nnew
                        else: self._tree[self.goal] = Node(self.goal, nnew.current, gc, 0)
                        path, info = self._extract_info(self._tree)
                        if fsi is None: fsi = i
                        info["success"] = True; info["start"] = self.start; info["goal"] = self.goal
                        info["first_success_step"] = fsi; info["best_step"] = i; info["total_step"] = i
                        info["expand"] = self._tree; self.best_results = path, info
        best_info = dict(self.best_results[1]); best_info["total_step"] = i; best_info["expand"] = self._tree
        return self.best_results[0], best_info

    def _continue_after_first_success(self, cs, fss, mss):
        if fss is None: return cs >= mss
        return cs >= min(mss, max(int(fss * self.optimize_after_first_success_factor), fss + self.min_optimize_steps))

    def _node_path_cost(self, parent, cp):
        pp = parent.parent if parent.parent is not None else None
        return parent.g + self._edge_cost(parent.current, cp, pp)

    def _edge_cost(self, fp, tp, pp=None):
        return self._edge_metrics(fp, tp, pp)["cost"]

    def _edge_metrics(self, fp, tp, pp=None):
        s = np.asarray(fp, dtype=float); e = np.asarray(tp, dtype=float)
        d = e - s; L = float(np.linalg.norm(d))
        if L <= 1e-9: return self._zero_metrics()
        ud = d / L
        aw = _wind_average_uniform(self.map_, fp, tp, self.wind_sample_step)
        al = float(np.dot(aw, ud))
        hw = max(0.0, -al); tw = max(0.0, al)
        cw = float(np.linalg.norm(aw - al * ud))
        lc = self.length_weight * L
        hc = self.headwind_weight * hw * L
        cc = self.crosswind_weight * cw * L
        tcr = self.tailwind_credit_weight * tw * L
        wc = hc + cc - tcr; elc = lc + wc
        return {"length": L, "cost": float(elc), "headwind_cost": float(hc), "crosswind_cost": float(cc),
                "tailwind_credit": float(tcr), "wind_cost": float(wc), "turn_cost": 0.0, "flight_time": 0.0,
                "length_cost": float(lc), "energy_like_cost": float(elc)}

    def _propagate_costs(self, node):
        cs = self._child[node.current]
        if cs is None: return
        for c in cs:
            nc = self._tree.get(c)
            if nc is None: continue
            og = nc.g; nc.g = self._node_path_cost(node, nc.current)
            if not math.isclose(nc.g, og): self._propagate_costs(nc)

    def _extract_info(self, cl):
        nd = cl.get(self.goal)
        if nd is None: return [], dict(self.failed_info[1])
        path = [nd.current]; totals = self._zero_metrics()
        while nd.current != self.start:
            p = cl.get(nd.parent)
            if p is None: break
            m = self._edge_metrics(p.current, nd.current, p.parent)
            self._accumulate_metrics(totals, m); nd = p; path.append(nd.current)
        path.reverse()
        return path, {"success": True, "start": self.start, "goal": self.goal, "length": totals["length"],
                       "cost": totals["cost"], "raw_path": path, "headwind_cost": totals["headwind_cost"],
                       "crosswind_cost": totals["crosswind_cost"], "tailwind_credit": totals["tailwind_credit"],
                       "wind_cost": totals["wind_cost"], "turn_cost": totals["turn_cost"],
                       "flight_time": totals["flight_time"], "length_cost": totals["length_cost"],
                       "energy_like_cost": totals["energy_like_cost"]}

    def _zero_metrics(self):
        return {"length": 0.0, "cost": 0.0, "headwind_cost": 0.0, "crosswind_cost": 0.0,
                "tailwind_credit": 0.0, "wind_cost": 0.0, "turn_cost": 0.0, "flight_time": 0.0,
                "length_cost": 0.0, "energy_like_cost": 0.0}

    def _accumulate_metrics(self, t, m):
        for k in t: t[k] += float(m.get(k, 0.0))


# ---------------------------------------------------------------------------
# 2D wind field helpers (same model as map2D-2-wind.py / demo-2D-wind-compare.py)
# ---------------------------------------------------------------------------

def _has_wind(map_: Grid) -> bool:
    return bool(getattr(map_, "wind2d_enabled", False))


def _wind_at_point(map_: Grid, point: Tuple[float, ...], map_frame: bool = True) -> np.ndarray:
    if not _has_wind(map_):
        return np.zeros(2, dtype=float)
    pm = tuple(float(v) for v in (point if map_frame else map_.world_to_map(point, discrete=False)))
    wind = np.asarray(getattr(map_, "wind2d_base", np.zeros(2, dtype=float)), dtype=float).copy()
    for layer in getattr(map_, "wind2d_layers", []):
        b = layer["bounds"]
        if b[0][0] <= pm[0] <= b[0][1] and b[1][0] <= pm[1] <= b[1][1]:
            wind += np.asarray(layer["vector"], dtype=float)
    return wind


def _wind_average_uniform(map_: Grid, p1, p2, step: float) -> np.ndarray:
    """Uniform-step wind averaging (used by the original planner only)."""
    s = np.asarray(p1, dtype=float); e = np.asarray(p2, dtype=float)
    L = float(np.linalg.norm(e - s))
    if L <= 1e-9: return _wind_at_point(map_, tuple(s.tolist()), True)
    n = max(2, int(math.ceil(L / max(step, 1e-6))))
    winds = []
    for i in range(n + 1):
        pt = s + (e - s) * (i / n)
        winds.append(_wind_at_point(map_, tuple(pt.tolist()), True))
    return np.mean(np.asarray(winds, dtype=float), axis=0)


def _configure_wind_field(map_: Grid) -> None:
    bounds = map_.bounds
    x0, x1 = float(bounds[0, 0]), float(bounds[0, 1])
    y0, y1 = float(bounds[1, 0]), float(bounds[1, 1])
    cx = x0 + 0.52 * (x1 - x0); cy = y0 + 0.48 * (y1 - y0)
    w, h = x1 - x0, y1 - y0
    map_.wind2d_enabled = True
    map_.wind2d_base = np.asarray((1.2, 0.25), dtype=float)
    map_.wind2d_layers = [
        {"bounds": ((x0 + 0.20 * w, x0 + 0.82 * w), (y0 + 0.18 * h, y0 + 0.82 * h)), "vector": (0.55, 0.15), "label": "Prevailing urban flow"},
        {"bounds": ((cx - 0.16 * w, cx + 0.16 * w), (cy - 0.15 * h, cy + 0.15 * h)), "vector": (-1.85, 0.70), "label": "Central disturbed zone"},
        {"bounds": ((x0 + 0.10 * w, x0 + 0.92 * w), (cy - 0.08 * h, cy + 0.08 * h)), "vector": (0.85, 0.0), "label": "Main corridor assist"},
    ]
    map_.wind2d_metadata = {"default_stride": 10, "speed_unit": "m/s"}


def _sample_wind_field(map_: Grid, stride: int = 10, min_speed: float = 0.1):
    if not _has_wind(map_): return np.empty((0, 2)), np.empty((0, 2)), np.empty((0,))
    xs = np.arange(map_.bounds[0, 0] + stride * 0.5, map_.bounds[0, 1], stride, dtype=float)
    ys = np.arange(map_.bounds[1, 0] + stride * 0.5, map_.bounds[1, 1], stride, dtype=float)
    pts, vecs, spds = [], [], []
    for x in xs:
        for y in ys:
            pm = map_.world_to_map((x, y), discrete=True)
            if not map_.within_bounds(pm) or map_.type_map[pm] != TYPES.FREE:
                continue
            v = _wind_at_point(map_, (x, y), map_frame=False)
            sp = float(np.linalg.norm(v))
            if sp < min_speed: continue
            pts.append((x, y)); vecs.append(v); spds.append(sp)
    return np.asarray(pts), np.asarray(vecs), np.asarray(spds)


# ---------------------------------------------------------------------------
# Shared infrastructure
# ---------------------------------------------------------------------------

MAP_FILES = {
    "map2D1": PROJECT_ROOT / "map2D-1.py",
    "map2D2": PROJECT_ROOT / "map2D-2.py",
    "map2D3": PROJECT_ROOT / "map2D-3.py",
    "map2D4": PROJECT_ROOT / "map2D-4.py",
    "map2D5": PROJECT_ROOT / "map2D-5.py",
}

DEFAULT_CMAP_DICT = {
    TYPES.FREE: "#ffffff", TYPES.OBSTACLE: "#000000",
    TYPES.START: "#ff0000", TYPES.GOAL: "#1155cc",
    TYPES.INFLATION: "#f6b26b", TYPES.EXPAND: "#eeeeee", TYPES.CUSTOM: "#bbbbbb",
}

Point2D = Tuple[int, int]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2D Wind RRT* three-way comparison (v2).")
    p.add_argument("--map", dest="map_name", default="map2D2", choices=sorted(MAP_FILES.keys()))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", nargs=2, type=int, metavar=("X", "Y"), default=(5, 5))
    p.add_argument("--goal", nargs=2, type=int, metavar=("X", "Y"), default=(95, 95))
    p.add_argument("--inflate-radius", type=int, default=0)
    p.add_argument("--max-sample-step", type=int, default=5000)
    p.add_argument("--max-dist", type=float, default=5.0)
    p.add_argument("--goal-sample-rate", type=float, default=0.05)
    p.add_argument("--rewire-radius", type=float, default=10.0)
    p.add_argument("--wind-base-step", type=float, default=2.0)
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


def load_map_module(map_name: str):
    map_path = MAP_FILES[map_name]
    spec = importlib.util.spec_from_file_location(f"demo_map_{map_name}_v2", map_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load map module from {map_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build_map"):
        raise AttributeError(f"{map_path} must define build_map()")
    return mod


def prepare_map(map_name: str, start: Point2D, goal: Point2D, inflate_radius: int, with_wind: bool) -> Grid:
    mod = load_map_module(map_name)
    map_ = mod.build_map()
    if inflate_radius > 0:
        map_.inflate_obstacles(radius=inflate_radius)
    map_.type_map[start] = TYPES.START
    map_.type_map[goal] = TYPES.GOAL
    if with_wind:
        _configure_wind_field(map_)
    return map_


def make_planner(
    variant: str, map_: Grid, start: Point2D, goal: Point2D, args: argparse.Namespace
):
    common = dict(
        map_=map_, start=start, goal=goal,
        max_sample_step=args.max_sample_step, max_dist=args.max_dist,
        goal_sample_rate=args.goal_sample_rate, rewire_radius=args.rewire_radius,
    )
    if variant == "baseline":
        return RRTStar(**common)
    elif variant == "original":
        return _OriginalWindAwareRRTStar2D(**common)
    elif variant == "new":
        return WindAwareRRTStar2D(
            **common, wind_base_step=args.wind_base_step,
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")


def run_planner(label: str, planner, seed: int):
    seed_everything(seed)
    t0 = time.perf_counter()
    path, info = planner.plan()
    elapsed = time.perf_counter() - t0
    print_summary(label, elapsed, path, info)
    return path, info, elapsed


def print_summary(label: str, elapsed: float, path, info: dict) -> None:
    print(f"\n--- {label} ---")
    print(f"  Success: {bool(info.get('success', bool(path)))}")
    print(f"  Time: {elapsed:.3f} s")
    print(f"  Length: {float(info.get('length', 0.0)):.3f}")
    print(f"  Cost: {float(info.get('cost', 0.0)):.3f}")
    print(f"  Path points: {len(path)}")
    wc = info.get("wind_cost", None)
    if wc is not None:
        print(f"  Wind cost: {float(wc):.3f}  (headwind={float(info.get('headwind_cost', 0.0)):.3f}  crosswind={float(info.get('crosswind_cost', 0.0)):.3f}  tailwind={float(info.get('tailwind_credit', 0.0)):.3f})")
    print(f"  Turn cost: {float(info.get('turn_cost', 0.0)):.3f}")
    print(f"  Energy-like: {float(info.get('energy_like_cost', 0.0)):.3f}")
    if info.get("post_optimized"):
        print(f"  Post-optimized: True")
    if "wind_samples_saved" in info:
        print(f"  Wind samples saved (est.): {info['wind_samples_saved']}")


def print_comparison_table(results: dict) -> None:
    """Print a compact comparison table of the three variants."""
    print("\n" + "=" * 68)
    print(f"{'Metric':<28} {'Baseline':>12} {'Original':>12} {'New v2':>12}")
    print("-" * 68)
    metrics = [
        ("length", "Path length"),
        ("cost", "Total cost"),
        ("wind_cost", "Wind cost"),
        ("headwind_cost", "  - Headwind"),
        ("crosswind_cost", "  - Crosswind"),
        ("tailwind_credit", "  - Tailwind credit"),
        ("turn_cost", "Turn cost"),
        ("energy_like_cost", "Energy-like cost"),
    ]
    for key, label in metrics:
        vals = []
        for v in ("baseline", "original", "new"):
            info = results.get(v, {}).get("info", {})
            vals.append(float(info.get(key, 0.0)) if key in info else None)
        if any(v is not None for v in vals):
            row = "  " + ",  ".join(f"{v:>8.3f}" if v is not None else f"{'N/A':>8}" for v in vals)
            print(f"{label:<28} {row}")
    times = [results[v]["time"] for v in ("baseline", "original", "new")]
    print(f"{'Planning time (s)':<28} {times[0]:>12.3f}  {times[1]:>12.3f}  {times[2]:>12.3f}")
    pts = [len(results[v]["path"]) for v in ("baseline", "original", "new")]
    print(f"{'Path points':<28} {pts[0]:>12}  {pts[1]:>12}  {pts[2]:>12}")
    print("=" * 68)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_grid(ax, map_: Grid) -> None:
    cmap = mcolors.ListedColormap([DEFAULT_CMAP_DICT[k] for k in DEFAULT_CMAP_DICT])
    norm = mcolors.BoundaryNorm([i for i in range(len(DEFAULT_CMAP_DICT) + 1)], len(DEFAULT_CMAP_DICT))
    ax.imshow(np.transpose(map_.type_map.data), cmap=cmap, norm=norm,
              origin="lower", interpolation="nearest",
              extent=[*map_.bounds[0], *map_.bounds[1]], zorder=1)
    ax.set_aspect("equal")


def plot_path(ax, map_: Grid, path, color: str, label: str, zorder: int = 6) -> None:
    if not path: return
    pw = np.asarray([map_.map_to_world(p) for p in path], dtype=float)
    ax.plot(pw[:, 0], pw[:, 1], "-", color=color, linewidth=2.2, zorder=zorder, label=label)
    ax.scatter(pw[:, 0], pw[:, 1], c=color, s=10, zorder=zorder + 1)


def plot_tree(ax, map_: Grid, expand, edge_color: str) -> None:
    for node in expand.values():
        c = map_.map_to_world(node.current)
        ax.scatter(c[0], c[1], c="#8c564b", s=3, zorder=3, alpha=0.6)
        if node.parent is not None:
            p = map_.map_to_world(node.parent)
            ax.plot([p[0], c[0]], [p[1], c[1]], color=edge_color, linewidth=0.4, alpha=0.35, zorder=2)


def plot_wind(ax, map_: Grid):
    pts, vecs, spds = _sample_wind_field(map_, stride=10)
    if len(pts) == 0: return None
    return ax.quiver(pts[:, 0], pts[:, 1], vecs[:, 0], vecs[:, 1], spds,
                     cmap="viridis", angles="xy", scale_units="xy", scale=0.9,
                     width=0.0035, alpha=0.82, zorder=5)


def plot_three_way(
    maps: dict, paths: dict, infos: dict, output_name: str, variant_names: dict,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(21, 7), constrained_layout=True)

    edge_colors = {"baseline": "#e3a6b8", "original": "#9ecae1", "new": "#a1d99b"}
    path_colors = {"baseline": "#1b9e77", "original": "#d95f02", "new": "#7570b3"}

    for ax, variant in zip(axes, ("baseline", "original", "new")):
        plot_grid(ax, maps[variant])
        quiv = plot_wind(ax, maps[variant])
        info = infos.get(variant, {})
        expand = info.get("expand", {})
        if expand:
            plot_tree(ax, maps[variant], expand, edge_colors[variant])
        raw = info.get("raw_path")
        opt = info.get("optimized_path")
        display_path = opt if opt and opt != raw else raw
        if display_path:
            plot_path(ax, maps[variant], display_path, path_colors[variant], variant_names[variant])
        ax.set_title(variant_names[variant])
        ax.set_xlabel("X"); ax.set_ylabel("Y")
        handles, labels = ax.get_legend_handles_labels()
        if handles: ax.legend(loc="upper right")

    if quiv is not None:
        cbar = fig.colorbar(quiv, ax=axes, location="right", fraction=0.046, pad=0.04)
        cbar.set_label("Wind speed (m/s)", rotation=270, labelpad=15)

    fig.suptitle("2D Wind-Aware RRT* — Three-way Comparison", fontsize=14)
    fig.savefig(output_name, dpi=300, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    start = tuple(args.start)
    goal = tuple(args.goal)

    variant_names = {
        "baseline": "Baseline RRT* (no wind)",
        "original": "Original Wind RRT* (uniform step)",
        "new": "New Wind RRT* v2 (adaptive + bias + post-opt)",
    }

    maps: dict = {}
    planners: dict = {}
    paths: dict = {}
    infos: dict = {}
    times: dict = {}

    for variant in ("baseline", "original", "new"):
        with_wind = (variant != "baseline")
        maps[variant] = prepare_map(args.map_name, start, goal, args.inflate_radius, with_wind)
        planners[variant] = make_planner(variant, maps[variant], start, goal, args)
        path, info, elapsed = run_planner(variant_names[variant], planners[variant], args.seed)
        paths[variant] = path
        infos[variant] = info
        times[variant] = elapsed

    results = {v: {"path": paths[v], "info": infos[v], "time": times[v]} for v in ("baseline", "original", "new")}
    print_comparison_table(results)

    output_name = f"{args.map_name}_rrt_star_wind_v2_compare.png"
    fig = plot_three_way(maps, paths, infos, output_name, variant_names)

    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

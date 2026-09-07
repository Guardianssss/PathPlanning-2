#!/usr/bin/env python3
"""Generate the seven manuscript figures from frozen or validated data only."""

from __future__ import annotations

import json
import ast
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd

from result_cohorts import (
    fixed_budget_common_success_runs,
    reused_energy_astar_fixed_budget_common_scenarios,
    validate_final_result_metadata,
)


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "3D" / "benchmark_results"
RERUN = RESULTS / "paper_final_2026"
OUT = ROOT / "paper" / "figures" / "generated"
COLORS = {
    "gray": "#6B7280", "blue": "#2F6B9A", "teal": "#2A9D8F",
    "orange": "#E69F00", "purple": "#7B3294", "red": "#C44E52",
    "light": "#EEF3F7", "dark": "#243447",
}


def setup() -> None:
    plt.rcParams["font.family"] = "Arial"
    mpl.rcParams.update({
        "font.family": "Arial", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 9.0, "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.bbox": "tight",
    })


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.svg")
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=600)
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def panel(ax, label: str) -> None:
    ax.text(-0.08, 1.05, label, transform=ax.transAxes, weight="bold", size=10)


def box(ax, xy, width, height, text, color, size=7.5) -> None:
    patch = FancyBboxPatch(
        xy, width, height, boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=color, edgecolor=COLORS["dark"], linewidth=0.8,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text,
            ha="center", va="center", size=size)


def arrow(ax, start, end) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11,
                                linewidth=1.0, color=COLORS["dark"]))


def figure_concept_role_separation() -> dict:
    """Broad-audience concept: learning suggests, the planner decides."""
    fig, ax = plt.subplots(figsize=(7.2, 2.45))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    chinese_font = "Microsoft YaHei"

    ax.text(
        0.50, 0.94, "网络提供搜索先验，规划器保留最终裁决",
        ha="center", va="center", size=10.5, weight="bold",
        color=COLORS["dark"], fontfamily=chinese_font,
    )
    ax.text(
        0.50, 0.875, "从建议到可执行路径的三层职责分离",
        ha="center", va="center", size=7.0, color="#667583",
        fontfamily=chinese_font,
    )

    def role_box(x, width, face, accent, eyebrow, title, detail):
        y, height = 0.37, 0.39
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            facecolor=face, edgecolor="#AAB6C2", linewidth=0.8,
        ))
        ax.add_patch(FancyBboxPatch(
            (x + 0.016, y + height - 0.080), 0.070, 0.047,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            facecolor=accent, edgecolor="none",
        ))
        ax.text(
            x + 0.051, y + height - 0.056, eyebrow,
            ha="center", va="center", size=5.7, color="white", weight="bold",
            fontfamily=chinese_font,
        )
        ax.text(
            x + width / 2, y + 0.225, title,
            ha="center", va="center", size=8.3, weight="bold", color=accent,
            fontfamily=chinese_font,
        )
        ax.text(
            x + width / 2, y + 0.105, detail,
            ha="center", va="center", size=6.5, color="#43515E",
            linespacing=1.35, fontfamily=chinese_font,
        )

    # Planning state is intentionally compact: it provides context, not a fourth role.
    ax.add_patch(FancyBboxPatch(
        (0.018, 0.405), 0.145, 0.32,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor="#F5F7F9", edgecolor="#AAB6C2", linewidth=0.8,
    ))
    ax.text(
        0.0905, 0.640, "规划状态", ha="center", va="center",
        size=7.5, weight="bold", color=COLORS["dark"], fontfamily=chinese_font,
    )
    ax.text(
        0.0905, 0.525, "局部风场 · 障碍\n目标 · 当前搜索树",
        ha="center", va="center", size=6.2, color="#52616E",
        linespacing=1.35, fontfamily=chinese_font,
    )

    role_box(
        0.205, 0.205, "#F2EAF6", COLORS["purple"], "建议",
        "学习建议", "CNN 排序候选位置\n不直接生成路径",
    )
    role_box(
        0.452, 0.225, "#E8F1F7", COLORS["blue"], "验证",
        "物理/几何验证", "有限步长扩展 · 碰撞检测\n环境约束过滤",
    )
    role_box(
        0.719, 0.205, "#E7F3EE", COLORS["teal"], "裁决",
        "搜索优化", "能耗父节点 · 邻域重布线\n更新可行路径",
    )

    arrow(ax, (0.165, 0.565), (0.198, 0.565))
    arrow(ax, (0.412, 0.565), (0.445, 0.565))
    arrow(ax, (0.679, 0.565), (0.712, 0.565))

    ax.add_patch(FancyBboxPatch(
        (0.936, 0.445), 0.055, 0.24,
        boxstyle="round,pad=0.010,rounding_size=0.020",
        facecolor="#FFF4DE", edgecolor=COLORS["orange"], linewidth=0.9,
    ))
    ax.text(
        0.9635, 0.565, "安全\n节能\n路径", ha="center", va="center",
        size=6.2, weight="bold", color="#805B00", linespacing=1.15,
        fontfamily=chinese_font,
    )
    arrow(ax, (0.926, 0.565), (0.932, 0.565))

    # Independent exploration bypasses learned ranking and enters validation directly.
    ax.add_patch(FancyArrowPatch(
        (0.090, 0.395), (0.555, 0.355),
        connectionstyle="arc3,rad=0.18", arrowstyle="-|>", mutation_scale=10,
        linewidth=1.0, linestyle=(0, (4, 3)), color=COLORS["gray"],
    ))
    ax.text(
        0.305, 0.145, "独立全局探索：不经过学习排序的替代支路",
        ha="center", va="center", size=6.3, color=COLORS["gray"],
        fontfamily=chinese_font,
    )
    ax.text(
        0.50, 0.045, "学习负责优先级；约束负责可执行性；RRT* 负责累计代价与路径更新",
        ha="center", va="center", size=6.7, color="#3F4C58",
        fontfamily=chinese_font,
    )

    save(fig, "figure_concept_role_separation_zh")
    return {
        "figure": "concept",
        "status": "complete",
        "source": "method responsibility specification",
        "layout": "single-panel suggest-verify-decide concept schematic",
    }


def figure1() -> dict:
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")

    # Two quiet bands and a serpentine path avoid the long diagonal connector
    # and dense edge-to-edge boxes in the original version.
    ax.add_patch(FancyBboxPatch(
        (0.015, 0.54), 0.97, 0.41,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor="#F8FAFC", edgecolor="#D5DEE7", linewidth=0.8,
    ))
    ax.add_patch(FancyBboxPatch(
        (0.015, 0.05), 0.97, 0.41,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor="#FBFAFD", edgecolor="#DDD7E5", linewidth=0.8,
    ))
    ax.text(0.038, 0.905, "OFFLINE", color=COLORS["blue"], weight="bold", size=8)
    ax.text(0.038, 0.855, "Teacher data and model training", weight="bold", size=9)
    ax.text(0.038, 0.415, "ONLINE", color=COLORS["purple"], weight="bold", size=8)
    ax.text(0.038, 0.365, "CNN-guided RRT* planning", weight="bold", size=9)

    def stage(x, y, width, title, detail, color, number):
        height = 0.19
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=color, edgecolor="#AAB6C2", linewidth=0.75,
        ))
        ax.text(
            x + 0.018, y + height - 0.035, str(number), ha="center", va="center",
            color="white", weight="bold", size=6.5,
            bbox={"boxstyle": "circle,pad=0.24", "facecolor": COLORS["dark"],
                  "edgecolor": "none"},
        )
        ax.text(x + 0.038, y + height - 0.038, title,
                ha="left", va="center", weight="bold", size=7.2)
        ax.text(x + width / 2, y + 0.060, detail,
                ha="center", va="center", color="#4B5563", size=6.4,
                linespacing=1.15)

    top_x = [0.035, 0.230, 0.425, 0.620, 0.815]
    top = [
        ("Environment", "Geometry + inflow", COLORS["light"]),
        ("CFD field", "Steady wind\nregistered to grid", "#E4EFF7"),
        ("Teacher", "Energy A*\n26-neighbour graph", "#E5F2ED"),
        ("Patch dataset", "12 channels\ngeometry-isolated", "#FFF2D9"),
        ("Model", "Train 3D\nPatchCNN", "#F0E7F5"),
    ]
    for index, (x, content) in enumerate(zip(top_x, top), start=1):
        stage(x, 0.615, 0.15, *content, index)
    for left, right in zip(top_x[:-1], top_x[1:]):
        arrow(ax, (left + 0.155, 0.710), (right - 0.006, 0.710))

    bottom_x = [0.760, 0.520, 0.280, 0.040]
    bottom = [
        ("Mixed proposals", "CNN · goal · frontier\nglobal exploration", "#F0E7F5"),
        ("Feasibility", "Steering +\ncollision checking", COLORS["light"]),
        ("Optimization", "Energy parent +\nRRT* rewiring", "#E5F2ED"),
        ("Output", "Best feasible path\nat fixed budget", "#E4EFF7"),
    ]
    for index, (x, content) in enumerate(zip(bottom_x, bottom), start=6):
        stage(x, 0.105, 0.19, *content, index)
    for right, left in zip(bottom_x[:-1], bottom_x[1:]):
        arrow(ax, (right - 0.006, 0.200), (left + 0.196, 0.200))

    # The checkpoint enters directly above the only learned online component.
    arrow(ax, (0.890, 0.605), (0.855, 0.315))
    ax.text(0.905, 0.500, "checkpoint", ha="right", va="center",
            color=COLORS["purple"], size=6.5)
    ax.text(0.50, 0.485, "Learning changes proposal order; RRT* retains feasibility and energy optimization",
            ha="center", va="center", color="#596675", size=6.4)
    save(fig, "figure_1_pipeline")
    return {
        "figure": 1,
        "status": "complete",
        "source": "method specification",
        "layout": "two-band serpentine workflow with direct checkpoint handoff",
    }


def figure2() -> dict:
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 3.35),
        gridspec_kw={"width_ratios": [1.0, 1.30, 2.15]},
    )
    fig.patch.set_facecolor("white")

    def iso_block(ax, x, y, width, height, depth, color):
        """Small isometric building/cuboid with three distinct faces."""
        dx, dy = depth, depth * 0.56
        ax.add_patch(Polygon(
            [(x, y), (x + width, y), (x + width, y + height), (x, y + height)],
            closed=True, facecolor=color, edgecolor="#5D6B78", linewidth=0.55,
        ))
        ax.add_patch(Polygon(
            [(x + width, y), (x + width + dx, y + dy),
             (x + width + dx, y + height + dy), (x + width, y + height)],
            closed=True, facecolor="#8798A8", edgecolor="#5D6B78", linewidth=0.55,
        ))
        ax.add_patch(Polygon(
            [(x, y + height), (x + width, y + height),
             (x + width + dx, y + height + dy), (x + dx, y + height + dy)],
            closed=True, facecolor="#DCE4EA", edgecolor="#5D6B78", linewidth=0.55,
        ))

    # (a) A city-like CFD scene makes spatial registration and local extraction tangible.
    ax = axes[0]; panel(ax, "a")
    ax.set(xlim=(0, 10), ylim=(0, 9)); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Urban CFD + occupancy", pad=5)
    ax.add_patch(Polygon(
        [(0.5, 1.1), (7.9, 1.1), (9.5, 2.0), (2.1, 2.0)], closed=True,
        facecolor="#F2F5F7", edgecolor="#CAD3DB", linewidth=0.7,
    ))
    for args in [(1.0, 1.5, 1.4, 2.8, .45, "#AEBBC6"),
                 (3.6, 1.45, 1.25, 5.0, .45, "#9EAFBC"),
                 (6.2, 1.55, 1.45, 3.5, .45, "#A8B6C2")]:
        iso_block(ax, *args)
    # Curved arrows suggest CFD streamlines without pretending to show measured values.
    streams = [
        ((.2, 2.7), (9.1, 3.0), .13, COLORS["blue"]),
        ((.1, 4.0), (9.0, 4.8), -.16, COLORS["teal"]),
        ((.3, 5.4), (9.2, 6.2), .11, COLORS["blue"]),
        ((.6, 6.8), (8.7, 7.4), -.10, COLORS["teal"]),
    ]
    for start, end, bend, color in streams:
        ax.add_patch(FancyArrowPatch(
            start, end, connectionstyle=f"arc3,rad={bend}", arrowstyle="-|>",
            mutation_scale=8, linewidth=1.25, color=color, alpha=.92,
        ))
    ax.scatter([2.1], [2.45], s=24, color=COLORS["orange"], edgecolor="white", zorder=8)
    ax.text(2.1, 2.15, "candidate $q$", ha="center", va="top", size=6.4,
            color="#5A4300")
    ax.add_patch(Rectangle(
        (1.28, 1.72), 1.65, 1.65, fill=False, edgecolor=COLORS["orange"],
        linewidth=1.25, linestyle=(0, (3, 2)), zorder=7,
    ))
    ax.annotate(
        "crop local cube", xy=(2.92, 3.25), xytext=(5.1, 7.9), size=6.4,
        color="#6A4B00", ha="center",
        arrowprops={"arrowstyle": "-|>", "color": COLORS["orange"], "lw": .9},
    )

    # (b) Show one candidate-centred voxel cube and group all twelve channels by meaning.
    ax = axes[1]; panel(ax, "b")
    ax.set(xlim=(0, 10), ylim=(0, 10)); ax.axis("off")
    ax.set_title(r"Candidate-centred $12\times9^3$ patch", pad=5)
    # Layered slices make the local tensor look volumetric.
    for offset, alpha_value in [(1.0, .20), (.68, .32), (.34, .45), (0.0, .65)]:
        ax.add_patch(Polygon(
            [(2.05 + offset, 6.0 + .48 * offset),
             (5.55 + offset, 6.0 + .48 * offset),
             (7.1 + offset, 6.9 + .48 * offset),
             (3.6 + offset, 6.9 + .48 * offset)],
            closed=True, facecolor=COLORS["blue"], alpha=alpha_value,
            edgecolor="white", linewidth=.65,
        ))
    ax.add_patch(Circle((4.95, 6.62), .16, facecolor=COLORS["orange"],
                        edgecolor="white", linewidth=.7, zorder=7))
    ax.add_patch(FancyArrowPatch(
        (4.95, 6.62), (7.6, 8.2), arrowstyle="-|>", mutation_scale=9,
        color=COLORS["purple"], linewidth=1.2,
    ))
    ax.text(7.72, 8.3, "goal direction", size=6.3, color=COLORS["purple"], va="center")
    ax.text(4.95, 5.72, r"$9\times9\times9$ voxels", ha="center", size=6.5,
            color="#40505F")

    groups = [
        ("GEOMETRY  ·  4", "traversable  ·  clearance\n$z$-relative  ·  vertical clearance", "#E6F0F7", COLORS["blue"]),
        ("WIND  ·  4", "$W_x$  ·  $W_y$  ·  $W_z$\nwind–goal alignment", "#E4F3EF", COLORS["teal"]),
        ("GOAL  ·  4", r"$\Delta x_g$  ·  $\Delta y_g$  ·  $\Delta z_g$" "\ngoal distance", "#F1E9F5", COLORS["purple"]),
    ]
    for index, (heading, detail, face, accent) in enumerate(groups):
        y = 4.0 - index * 1.28
        ax.add_patch(FancyBboxPatch(
            (.55, y), 8.9, .96, boxstyle="round,pad=.025,rounding_size=.12",
            facecolor=face, edgecolor="#CDD5DC", linewidth=.6,
        ))
        ax.add_patch(Rectangle((.55, y), .13, .96, facecolor=accent, edgecolor="none"))
        ax.text(.91, y + .69, heading, ha="left", va="center", size=6.5,
                weight="bold", color=accent)
        ax.text(4.95, y + .35, detail, ha="center", va="center", size=6.15,
                color="#44515D", linespacing=1.15)

    # (c) A compact tensor flow preserves the exact implemented architecture.
    ax = axes[2]; panel(ax, "c")
    ax.set(xlim=(0, 17.0), ylim=(0, 10)); ax.axis("off")
    ax.set_title("Center–context 3D PatchCNN", pad=5)

    def feature_stack(x, y, width, height, color, label, sublabel, depth=.38):
        for layer in range(3, -1, -1):
            shift = layer * depth
            ax.add_patch(Rectangle(
                (x + shift, y + shift * .48), width, height,
                facecolor=color, edgecolor="white", linewidth=.45,
                alpha=.30 + .16 * (3 - layer),
            ))
        ax.add_patch(Rectangle((x, y), width, height, fill=False,
                               edgecolor="#5D6B78", linewidth=.7))
        ax.text(x + width / 2, y - .34, label, ha="center", va="top",
                size=6.3, weight="bold")
        ax.text(x + width / 2, y - .93, sublabel, ha="center", va="top",
                size=5.8, color="#596675", linespacing=1.1)

    feature_stack(.35, 4.9, 1.35, 2.45, "#BCD5E6", "Input", r"$12\times9^3$")
    arrow(ax, (2.25, 6.1), (2.85, 6.1))
    feature_stack(2.95, 5.05, 1.28, 2.15, "#8FC2D7", "Conv1", r"$24\times9^3$")
    arrow(ax, (4.78, 6.1), (5.32, 6.1))
    feature_stack(5.42, 5.35, 1.12, 1.52, "#75B7AD", "Pool", r"$24\times4^3$")
    arrow(ax, (7.02, 6.1), (7.54, 6.1))
    feature_stack(7.65, 5.25, 1.15, 1.75, "#7BAF9F", "Conv2–4", r"$32\times4^3$")
    ax.text(5.55, 3.15, "each Conv3D: $3^3$ kernel  +  GroupNorm  +  ReLU",
            ha="center", va="center", size=6.0, color="#52616E")

    # Two evidence-preserving summaries of the same final feature tensor.
    ax.add_patch(FancyArrowPatch(
        (9.18, 6.1), (10.1, 7.15), connectionstyle="arc3,rad=-.12",
        arrowstyle="-|>", mutation_scale=8, linewidth=.8, color=COLORS["dark"],
    ))
    ax.add_patch(FancyArrowPatch(
        (9.18, 6.1), (10.1, 5.05), connectionstyle="arc3,rad=.12",
        arrowstyle="-|>", mutation_scale=8, linewidth=.8, color=COLORS["dark"],
    ))
    box(ax, (10.15, 6.6), 2.35, 1.05, "center voxel\n32-D", "#FFF0D2", 6.2)
    box(ax, (10.15, 4.5), 2.35, 1.05, "global mean\n32-D", "#EDE5F2", 6.2)
    ax.add_patch(FancyArrowPatch(
        (12.55, 7.12), (13.12, 6.25), connectionstyle="arc3,rad=.10",
        arrowstyle="-|>", mutation_scale=8, linewidth=.8, color=COLORS["dark"],
    ))
    ax.add_patch(FancyArrowPatch(
        (12.55, 5.03), (13.12, 5.75), connectionstyle="arc3,rad=-.10",
        arrowstyle="-|>", mutation_scale=8, linewidth=.8, color=COLORS["dark"],
    ))
    ax.add_patch(Circle((13.52, 6.0), .48, facecolor="#E8EDF1",
                        edgecolor=COLORS["dark"], linewidth=.8))
    ax.text(13.52, 6.02, r"$\oplus$", ha="center", va="center", size=11,
            weight="bold")
    ax.text(13.52, 5.30, "32 + 32 = 64", ha="center", va="top", size=5.8,
            color="#52616E")
    arrow(ax, (14.02, 6.0), (14.48, 6.0))
    box(ax, (14.52, 5.28), 1.82, 1.42, "MLP\n64 → 32 → 1", "#FFF0D2", 6.1)
    ax.text(15.43, 4.92, "candidate logit", ha="center", va="top", size=5.9,
            color=COLORS["orange"])
    ax.text(16.55, 8.75, "86,161 trainable parameters", ha="right", va="center",
            size=6.5, weight="bold", color=COLORS["purple"])

    fig.subplots_adjust(left=.035, right=.995, top=.87, bottom=.06, wspace=.16)
    save(fig, "figure_2_features_network")
    return {
        "figure": 2,
        "status": "complete",
        "source": "nn_sampling_patch_3d.py feature/model contract",
        "layout": "urban CFD scene to grouped local tensor to center-context CNN",
    }


def figure2_feature_extraction() -> dict:
    """Standalone 3D city-to-local-feature extraction schematic."""
    fig = plt.figure(figsize=(7.2, 3.65))
    ax3 = fig.add_axes([.01, .04, .61, .91], projection="3d")
    ax2 = fig.add_axes([.64, .08, .35, .84])

    # Hero panel: a genuinely three-dimensional urban scene.
    ax3.set_xlim(0, 100); ax3.set_ylim(0, 90); ax3.set_zlim(0, 58)
    ax3.set_box_aspect((1.15, 1.0, .68)); ax3.view_init(elev=25, azim=-57)
    ax3.set_axis_off()
    ax3.set_title("Candidate-centred extraction in a 3D city", pad=2,
                  weight="bold", size=8.5)

    buildings = [
        (7, 8, 15, 15, 22), (31, 5, 17, 18, 42), (61, 6, 19, 17, 28),
        (8, 37, 18, 17, 34), (36, 36, 19, 20, 18), (70, 38, 16, 17, 46),
        (14, 67, 16, 14, 19), (43, 66, 18, 15, 31), (73, 68, 18, 14, 25),
    ]
    for x, y, dx, dy, dz in buildings:
        ax3.bar3d(x, y, 0, dx, dy, dz, shade=True, color="#AAB8C4",
                  edgecolor="#62717E", linewidth=.32, alpha=.96)

    # Short, local wind arrows sampled around the buildings; no long streamlines.
    wind_points = [
        (5, 25, 12), (24, 28, 31), (51, 27, 18), (84, 25, 37),
        (5, 55, 42), (28, 57, 24), (58, 55, 47), (91, 55, 30),
        (9, 82, 28), (34, 84, 43), (62, 83, 36), (90, 82, 46),
        (18, 43, 52), (48, 45, 34), (76, 62, 53),
    ]
    for index, (x, y, z) in enumerate(wind_points):
        u = 8.0 + 1.0 * np.sin(index * .8)
        v = 2.0 * np.cos(index * .7)
        w = .8 * np.sin(index * .5)
        ax3.quiver(x, y, z, u, v, w, color=COLORS["teal"] if index % 3 else COLORS["blue"],
                   linewidth=1.0, arrow_length_ratio=.32, normalize=False)

    # Candidate and a translucent, fully volumetric extraction cube.
    q = np.asarray([63.0, 61.0, 27.0])
    half = 9.5
    ax3.scatter([q[0]], [q[1]], [q[2]], s=30, color=COLORS["orange"],
                edgecolor="white", linewidth=.7, depthshade=False, zorder=10)
    cube_min, cube_max = q-half, q+half
    vertices = [
        (cube_min[0], cube_min[1], cube_min[2]), (cube_max[0], cube_min[1], cube_min[2]),
        (cube_max[0], cube_max[1], cube_min[2]), (cube_min[0], cube_max[1], cube_min[2]),
        (cube_min[0], cube_min[1], cube_max[2]), (cube_max[0], cube_min[1], cube_max[2]),
        (cube_max[0], cube_max[1], cube_max[2]), (cube_min[0], cube_max[1], cube_max[2]),
    ]
    cube_edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
                  (0,4),(1,5),(2,6),(3,7)]
    cube_faces = [
        [vertices[i] for i in (0,1,2,3)], [vertices[i] for i in (4,5,6,7)],
        [vertices[i] for i in (0,1,5,4)], [vertices[i] for i in (1,2,6,5)],
        [vertices[i] for i in (2,3,7,6)], [vertices[i] for i in (3,0,4,7)],
    ]
    ax3.add_collection3d(Poly3DCollection(
        cube_faces, facecolors=COLORS["orange"], edgecolors="none", alpha=.075,
    ))
    for left, right in cube_edges:
        xs, ys, zs = zip(vertices[left], vertices[right])
        ax3.plot(xs, ys, zs, color=COLORS["orange"], linewidth=1.35,
                 linestyle="--" if left in (2,3,6,7) else "-")
    # Internal planes make the crop read as a voxel volume rather than a flat box.
    for z_plane in (q[2]-4.5, q[2]+4.5):
        ax3.plot([cube_min[0], cube_max[0], cube_max[0], cube_min[0], cube_min[0]],
                 [cube_min[1], cube_min[1], cube_max[1], cube_max[1], cube_min[1]],
                 [z_plane]*5, color=COLORS["orange"], linewidth=.45, alpha=.50)
    ax3.text(q[0]-3, q[1]+3, cube_max[2]+4.0, r"$9\times9\times9$ local volume",
             color="#6A4B00", size=6.4, weight="bold")
    ax3.text(q[0]+2, q[1]-2, q[2]-2, "$q$", color="#6A4B00", size=6.5)

    # Directional context is distinct from the short local wind arrows.
    goal = np.asarray([89.0, 80.0, 50.0])
    direction = goal-q
    ax3.quiver(q[0], q[1], q[2], direction[0], direction[1], direction[2],
               color=COLORS["purple"], linewidth=1.25, arrow_length_ratio=.10,
               normalize=False)
    ax3.text(goal[0]-2, goal[1], goal[2]+2, "goal direction",
             color=COLORS["purple"], size=6.2)
    ax3.text2D(.04, .055, "short arrows: local registered CFD vectors",
               transform=ax3.transAxes, size=5.9, color="#52717A")

    # Extraction handoff.
    fig.add_artist(FancyArrowPatch((.595, .50), (.645, .50), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=13,
                                   linewidth=1.1, color=COLORS["dark"]))

    ax2.set(xlim=(0, 1), ylim=(0, 1)); ax2.axis("off")
    ax2.set_title("Extracted feature tensor", pad=3, weight="bold", size=8.5)
    # Twelve layers are visibly stacked and grouped by color.
    layer_colors = [COLORS["blue"]]*4 + [COLORS["teal"]]*4 + [COLORS["purple"]]*4
    for index, color in reversed(list(enumerate(layer_colors))):
        offset = index * .012
        ax2.add_patch(Polygon([
            (.18+offset, .69+offset*.32), (.55+offset, .69+offset*.32),
            (.72+offset, .77+offset*.32), (.35+offset, .77+offset*.32),
        ], closed=True, facecolor=color, edgecolor="white", linewidth=.5,
           alpha=.32 + .035*(11-index)))
    ax2.scatter([.48], [.755], s=22, color=COLORS["orange"], edgecolor="white", zorder=8)
    ax2.text(.49, .62, r"$12\times9\times9\times9$", ha="center", weight="bold",
             size=7.0, color=COLORS["dark"])

    groups = [
        ("GEOMETRY · 4", "traversable · clearance\n$z$-relative · vertical clearance", "#E6F0F7", COLORS["blue"]),
        ("WIND · 4", "$W_x$ · $W_y$ · $W_z$\nwind–goal alignment", "#E4F3EF", COLORS["teal"]),
        ("GOAL · 4", r"$\Delta x_g$ · $\Delta y_g$ · $\Delta z_g$" "\ngoal distance", "#F1E9F5", COLORS["purple"]),
    ]
    for index, (title, detail, face, accent) in enumerate(groups):
        y = .43-index*.17
        ax2.add_patch(FancyBboxPatch((.04, y), .92, .135,
                                     boxstyle="round,pad=.01,rounding_size=.025",
                                     facecolor=face, edgecolor="#CAD3DB", linewidth=.6))
        ax2.add_patch(Rectangle((.04, y), .018, .135, facecolor=accent, edgecolor="none"))
        ax2.text(.08, y+.095, title, color=accent, weight="bold", size=6.4)
        ax2.text(.55, y+.047, detail, ha="center", va="center", size=5.8,
                 color="#46535E", linespacing=1.10)
    ax2.text(.50, .015, "cached volume → crop once per candidate",
             ha="center", size=5.8, color="#66737E")
    save(fig, "figure_2a_feature_extraction")
    return {"figure": "2a", "status": "complete", "source": "12-channel feature contract"}


def figure2_frontier_sampling() -> dict:
    """Standalone leaf-weighted frontier and multiscale ellipsoid sampling schematic."""
    fig, ax = plt.subplots(figsize=(7.2, 3.15))
    ax.set(xlim=(0, 100), ylim=(0, 44)); ax.axis("off")
    ax.text(2.0, 41.0, "Detect tree leaves", weight="bold", size=8.2)
    ax.text(34.5, 41.0, "Weight by goal progress", weight="bold", size=8.2)
    ax.text(65.0, 41.0, "Generate multiscale candidates", weight="bold", size=8.2)

    nodes = {"s": (6, 8), "a": (12, 14), "b": (19, 19), "c": (27, 25),
             "d": (17, 10), "e": (27, 8), "f": (24, 15), "g": (30, 14),
             "h": (15, 25), "i": (22, 31)}
    edges = [("s","a"),("a","b"),("b","c"),("a","d"),("d","e"),
             ("b","f"),("f","g"),("a","h"),("h","i")]
    for u, v in edges:
        ax.plot([nodes[u][0], nodes[v][0]], [nodes[u][1], nodes[v][1]],
                color="#8A98A5", linewidth=1.15, zorder=1)
    leaves = {"c", "e", "g", "i"}
    for name, (x, y) in nodes.items():
        is_leaf = name in leaves
        ax.add_patch(Circle((x, y), .95, facecolor=COLORS["orange"] if is_leaf else "white",
                            edgecolor=COLORS["orange"] if is_leaf else COLORS["dark"],
                            linewidth=1.0, zorder=3))
    ax.text(6, 5.4, "start", ha="center", size=6.2)
    ax.text(20.5, 35.2, "leaf/frontier nodes", color=COLORS["orange"], ha="center", size=6.4)

    arrow(ax, (31.8, 22), (35.0, 22))
    goal = (60, 31)
    ax.scatter([goal[0]], [goal[1]], marker="*", s=100, color=COLORS["purple"],
               edgecolor="white", linewidth=.5, zorder=5)
    ax.text(goal[0], goal[1]+3.0, "goal", ha="center", size=6.4, color=COLORS["purple"])
    ranked = [(39, 11, .20), (43, 18, .42), (48, 25, .72), (51, 31, 1.0)]
    for idx, (x, y, weight) in enumerate(ranked, start=1):
        color = mpl.colors.to_rgba(COLORS["orange"], .30 + .70*weight)
        ax.add_patch(Circle((x, y), 1.2, facecolor=color, edgecolor=COLORS["orange"], linewidth=.8))
        ax.plot([x, goal[0]], [y, goal[1]], color="#CDD4DA", linewidth=.65, linestyle="--")
        ax.text(x-2.0, y, rf"$w_{idx}$", ha="right", va="center", size=6.1)
    ax.add_patch(Circle((51, 31), 2.0, fill=False, edgecolor=COLORS["teal"], linewidth=1.3))
    ax.text(48.0, 6.0, r"$w_i\propto\exp[-(d_i-d_{\min})/s]+0.05$",
            ha="center", size=6.4, color="#45535F")
    ax.text(48.0, 2.8, "every leaf retains non-zero probability", ha="center",
            size=5.8, color="#6B7782")

    arrow(ax, (62.0, 22), (65.0, 22))
    anchor = (72, 22)
    ax.scatter([anchor[0]], [anchor[1]], s=30, color=COLORS["orange"], edgecolor="white", zorder=7)
    for width, height, color, label in [(8, 5, COLORS["teal"], "0.75× local"),
                                        (15, 9, COLORS["blue"], "1.5× medium"),
                                        (23, 14, COLORS["purple"], "3.0× long")]:
        ellipse = mpl.patches.Ellipse(anchor, width, height, angle=18, fill=False,
                                      edgecolor=color, linewidth=1.15, alpha=.9)
        ax.add_patch(ellipse)
        ax.text(anchor[0]+width*.43, anchor[1]+height*.30, label, size=5.8, color=color)
    ax.add_patch(FancyArrowPatch(anchor, (91, 31), arrowstyle="-|>", mutation_scale=9,
                                 color=COLORS["purple"], linewidth=1.1))
    ax.text(91.5, 31.5, "toward goal", size=6.2, color=COLORS["purple"])
    ax.scatter([69, 73, 76, 79, 83, 87, 93, 96], [20, 24, 18, 26, 22, 30, 12, 35],
               s=13, color=COLORS["blue"], alpha=.85)
    ax.text(81.5, 5.2, "30 candidates = 14 local + 8 medium + 4 long + 4 global",
            ha="center", size=6.3, weight="bold", color=COLORS["dark"])
    ax.text(81.5, 2.1, "CNN ranks candidates; six separated points enter the queue",
            ha="center", size=5.8, color="#66727D")
    save(fig, "figure_2b_frontier_sampling")
    return {"figure": "2b", "status": "complete", "source": "frontier sampling implementation"}


def figure2_model_architecture() -> dict:
    """Standalone, spacious PatchCNN3D architecture diagram."""
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set(xlim=(0, 100), ylim=(0, 38)); ax.axis("off")

    def stack(x, y, w, h, color, title, shape):
        for layer in range(4, -1, -1):
            shift = layer * .65
            ax.add_patch(Rectangle((x+shift, y+shift*.42), w, h, facecolor=color,
                                   edgecolor="white", linewidth=.45,
                                   alpha=.25 + .14*(4-layer)))
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#536270", linewidth=.8))
        ax.text(x+w/2, y-2.0, title, ha="center", va="top", weight="bold", size=6.7)
        ax.text(x+w/2, y-4.9, shape, ha="center", va="top", size=6.2, color="#5B6975")

    ax.text(1.2, 35.0, "3D PatchCNN", weight="bold", size=9)
    ax.text(99, 35.0, "86,161 trainable parameters", ha="right", weight="bold",
            size=7.0, color=COLORS["purple"])
    stack(2, 13, 7, 14, "#BCD5E6", "Input", r"$12\times9^3$")
    arrow(ax, (12.2, 20), (15.0, 20))
    stack(15.5, 14, 7, 12, "#8FC2D7", "Conv1", r"$24\times9^3$")
    arrow(ax, (25.7, 20), (28.5, 20))
    stack(29, 16, 6, 8, "#79B8AC", "MaxPool", r"$24\times4^3$")
    arrow(ax, (38.1, 20), (40.8, 20))
    stack(41.3, 15, 6.5, 10, "#73A998", "Conv2–4", r"$32\times4^3$")
    ax.text(30.0, 4.0, r"each Conv3D: $3^3$ kernel + GroupNorm + ReLU",
            ha="center", size=6.2, color="#52616E")

    ax.add_patch(FancyArrowPatch((50.9, 20), (56.5, 25.5), connectionstyle="arc3,rad=-.12",
                                 arrowstyle="-|>", mutation_scale=8, linewidth=.9,
                                 color=COLORS["dark"]))
    ax.add_patch(FancyArrowPatch((50.9, 20), (56.5, 14.5), connectionstyle="arc3,rad=.12",
                                 arrowstyle="-|>", mutation_scale=8, linewidth=.9,
                                 color=COLORS["dark"]))
    box(ax, (57, 23), 12.5, 5.3, "center voxel\n32-D", "#FFF0D2", 6.5)
    box(ax, (57, 11.7), 12.5, 5.3, "global mean\n32-D", "#EDE5F2", 6.5)
    ax.add_patch(FancyArrowPatch((69.7, 25.6), (74.0, 20.8), connectionstyle="arc3,rad=.08",
                                 arrowstyle="-|>", mutation_scale=8, linewidth=.9,
                                 color=COLORS["dark"]))
    ax.add_patch(FancyArrowPatch((69.7, 14.3), (74.0, 19.2), connectionstyle="arc3,rad=-.08",
                                 arrowstyle="-|>", mutation_scale=8, linewidth=.9,
                                 color=COLORS["dark"]))
    ax.add_patch(Circle((76, 20), 2.2, facecolor="#E8EDF1", edgecolor=COLORS["dark"], linewidth=.9))
    ax.text(76, 20, r"$\oplus$", ha="center", va="center", size=12)
    ax.text(76, 16.5, "64-D", ha="center", size=6.2, color="#5B6975")
    arrow(ax, (78.4, 20), (82.0, 20))
    box(ax, (82.5, 15.6), 11.0, 8.8, "MLP\n64 → 32 → 1", "#FFF0D2", 6.8)
    arrow(ax, (93.8, 20), (97.0, 20))
    ax.scatter([98.2], [20], s=46, color=COLORS["orange"], edgecolor="white")
    ax.text(98.2, 15.8, "candidate\nlogit", ha="center", va="top", size=6.0,
            color=COLORS["orange"], linespacing=1.05)
    save(fig, "figure_2c_model_architecture")
    return {"figure": "2c", "status": "complete", "source": "PatchCNN3D implementation"}


def figure2_parent_rewiring() -> dict:
    """Standalone energy-based parent selection and rewiring schematic."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": .12})
    for ax in axes:
        ax.set(xlim=(0, 10), ylim=(0, 8)); ax.set_aspect("equal"); ax.axis("off")

    ax = axes[0]; panel(ax, "a"); ax.set_title("Select the minimum-energy parent", pad=7)
    qnew = np.array([7.4, 4.0])
    parents = [(1.2, 2.0), (1.4, 5.9), (4.0, 6.8), (4.2, 3.5)]
    base_edges = [((.7,.8), parents[0]), ((.7,.8), parents[1]),
                  (parents[1], parents[2]), (parents[0], parents[3])]
    for u, v in base_edges:
        ax.plot([u[0], v[0]], [u[1], v[1]], color="#AAB5BE", linewidth=1.0)
    for index, point in enumerate(parents, start=1):
        ax.add_patch(Circle(point, .18, facecolor="white", edgecolor=COLORS["dark"], linewidth=.9))
        collision = index == 3
        ax.plot([point[0], qnew[0]], [point[1], qnew[1]],
                color=COLORS["red"] if collision else (COLORS["teal"] if index == 4 else "#9AA6B1"),
                linewidth=1.5 if index == 4 else .9,
                linestyle="--" if collision else "-")
        ax.text(point[0]-.15, point[1]+.38, rf"$q_{index}$", size=6.2)
    ax.add_patch(Rectangle((5.1, 5.0), 1.0, 1.3, facecolor="#B1BBC4", edgecolor="#65727D"))
    ax.text(5.6, 5.65, "obstacle", rotation=90, ha="center", va="center", size=5.4, color="white")
    ax.scatter([qnew[0]], [qnew[1]], s=34, color=COLORS["orange"], edgecolor="white", zorder=6)
    ax.text(qnew[0], qnew[1]-.55, "$q_{new}$", ha="center", size=6.4)
    ax.text(5.0, .65, r"$q_{parent}=\arg\min_{q_i}\,[g(q_i)+E(q_i,q_{new})]$",
            ha="center", size=6.5)
    ax.text(5.0, .15, "collision-free edges only", ha="center", size=5.6, color="#68747F")
    ax.text(4.5, 3.0, "selected", color=COLORS["teal"], size=6.0, weight="bold")

    ax = axes[1]; panel(ax, "b"); ax.set_title("Rewire neighbors and propagate cost", pad=7)
    root = (1.0, 1.0); old_parent = (2.2, 5.8); qnew = (4.7, 3.5); neighbor = (7.0, 5.5)
    child1, child2 = (8.5, 6.8), (8.4, 3.5)
    for u, v in [(root, old_parent), (root, qnew), (neighbor, child1), (neighbor, child2)]:
        ax.plot([u[0], v[0]], [u[1], v[1]], color="#9AA6B1", linewidth=1.0)
    ax.plot([old_parent[0], neighbor[0]], [old_parent[1], neighbor[1]],
            color=COLORS["red"], linestyle="--", linewidth=1.25)
    ax.add_patch(FancyArrowPatch(qnew, neighbor, arrowstyle="-|>", mutation_scale=9,
                                 color=COLORS["teal"], linewidth=1.7))
    for point in [root, old_parent, neighbor, child1, child2]:
        ax.add_patch(Circle(point, .18, facecolor="white", edgecolor=COLORS["dark"], linewidth=.85))
    ax.scatter([qnew[0]], [qnew[1]], s=34, color=COLORS["orange"], edgecolor="white", zorder=6)
    ax.text(qnew[0], qnew[1]-.55, "$q_{new}$", ha="center", size=6.3)
    ax.text(neighbor[0], neighbor[1]+.4, "$q_j$", ha="center", size=6.3)
    ax.text(4.7, 6.35, "remove old edge", color=COLORS["red"], ha="center", size=5.9)
    ax.text(6.0, 4.2, "lower-energy edge", color=COLORS["teal"], ha="center", size=5.9,
            rotation=25)
    ax.text(8.75, 5.1, "update all\ndescendants", color=COLORS["purple"], size=5.8,
            linespacing=1.05)
    ax.add_patch(FancyArrowPatch((8.5, 5.15), (8.5, 6.35), arrowstyle="<->",
                                 mutation_scale=7, color=COLORS["purple"], linewidth=.9))
    ax.text(5.0, .65, r"rewire if $g(q_{new})+E(q_{new},q_j)<g(q_j)$",
            ha="center", size=6.4)
    ax.text(5.0, .15, "then recursively propagate the new energy cost", ha="center",
            size=5.6, color="#68747F")
    save(fig, "figure_2d_parent_selection_rewiring")
    return {"figure": "2d", "status": "complete", "source": "RRT* parent/rewiring implementation"}


def figure3() -> dict:
    stage2 = RESULTS / "stage2_new_comparisons"
    paper_final = RESULTS / "paper_final_2026"
    validate_final_result_metadata(stage2 / "stage2_combined_main_metadata.json")
    validate_final_result_metadata(paper_final / "fixed_budget__b1000_metadata.json")
    main = pd.read_csv(
        stage2 / "stage2_combined_main_summary.csv"
    ).set_index("planner")
    fixed = pd.read_csv(
        paper_final / "fixed_budget__b1000_summary.csv"
    ).set_index("planner")
    energy_astar = fixed.loc["energy_astar"].copy()
    wind_cone = fixed.loc["wind_cone_rrt_star"].copy()
    for target, source in (
        ("energy_mean", "first_solution_energy_mean"),
        ("energy_sd", "first_solution_energy_sd"),
        ("length_mean", "first_solution_length_mean"),
        ("length_sd", "first_solution_length_sd"),
        ("search_time_mean", "first_solution_time_mean"),
        ("search_time_sd", "first_solution_time_sd"),
    ):
        if pd.isna(wind_cone.get(source)):
            raise ValueError(f"Missing Wind-Cone first-solution field: {source}")
        wind_cone[target] = wind_cone[source]
    main = pd.concat([
        main,
        pd.DataFrame([energy_astar], index=["energy_astar"]),
        pd.DataFrame([wind_cone], index=["wind_cone_rrt_star"]),
    ])
    main.index.name = "planner"
    order = [
        "distance_astar", "energy_astar", "rrt", "rrt_connect", "rrt_star",
        "heuristic_bidirectional_rrt_star", "rrt_sharp", "vfrrt",
        "wind_cone_rrt_star", "nrrt_star_3d", "rrtformer_3d",
        "cnn_rrt_star",
    ]
    data = main.loc[order].reset_index()
    labels = {
        "distance_astar": "Distance A*", "energy_astar": "Energy A*",
        "rrt": "RRT",
        "rrt_connect": "RRT-Connect", "rrt_star": "RRT*",
        "heuristic_bidirectional_rrt_star": "Heuristic Bi-RRT*",
        "rrt_sharp": "RRT#", "vfrrt": "Energy-Goal VFRRT",
        "wind_cone_rrt_star": "Wind-Cone-RRT*",
        "nrrt_star_3d": "NRRT*-3D",
        "rrtformer_3d": "RRT*former-3D",
        "cnn_rrt_star": "CNN-RRT*",
    }
    families = {
        "distance_astar": "Graph search", "energy_astar": "Graph search",
        "rrt": "Geometric sampling", "rrt_connect": "Geometric sampling",
        "rrt_star": "Geometric sampling",
        "heuristic_bidirectional_rrt_star": "Geometric sampling",
        "rrt_sharp": "Geometric sampling",
        "vfrrt": "Energy / wind guided",
        "wind_cone_rrt_star": "Energy / wind guided",
        "nrrt_star_3d": "Learning guided",
        "rrtformer_3d": "Learning guided",
        "cnn_rrt_star": "Proposed",
    }
    style = {
        "Graph search": (COLORS["dark"], "s", 45),
        "Geometric sampling": (COLORS["gray"], "o", 38),
        "Energy / wind guided": (COLORS["teal"], "D", 42),
        "Learning guided": (COLORS["purple"], "^", 48),
        "Proposed": (COLORS["orange"], "*", 95),
    }
    offsets = {
        "distance_astar": (6, 8), "energy_astar": (-52, 9),
        "rrt": (6, 5),
        "rrt_connect": (6, -12), "rrt_star": (6, 7),
        "heuristic_bidirectional_rrt_star": (6, -12),
        "rrt_sharp": (-34, 8), "vfrrt": (6, 13),
        "wind_cone_rrt_star": (10, 14),
        "nrrt_star_3d": (-55, 8),
        "rrtformer_3d": (8, -20),
        "cnn_rrt_star": (7, -14),
    }
    search_values = data["search_time_mean"].to_numpy(float)
    if not np.all(np.isfinite(search_values)):
        raise ValueError("search_time_mean must be finite for log scaling")
    if np.any(search_values <= 0):
        raise ValueError("search_time_mean must be finite and positive for log scaling")
    fig, ax = plt.subplots(figsize=(7.2, 3.45))
    for family, (color, marker, size) in style.items():
        rows = data.loc[data["planner"].map(families).eq(family)]
        ax.scatter(
            rows["search_time_mean"], rows["energy_mean"], s=size,
            color=color, marker=marker, edgecolor="white", linewidth=.65,
            zorder=4, label=family,
        )
    for _, row in data.iterrows():
        dx, dy = offsets[row["planner"]]
        ax.annotate(
            labels[row["planner"]],
            (row["search_time_mean"], row["energy_mean"]),
            xytext=(dx, dy), textcoords="offset points", fontsize=6.6,
            color=COLORS["dark"],
            weight="bold" if row["planner"] == "cnn_rrt_star" else "normal",
        )
    ax.set_xscale("log")
    ax.set_ylim(175, 855)
    ax.set_xlabel("First-solution search time (s, log scale)")
    ax.set_ylabel("Modelled energy (J)")
    ax.set_title("Energy–time trade-off at first solution")
    ax.grid(color="#D5DCE3", linewidth=.55, alpha=.65)
    ax.set_axisbelow(True)
    ax.text(
        .015, .97, "lower is better", transform=ax.transAxes,
        va="top", color="#68747F", fontsize=6.4,
    )
    ax.legend(
        loc="upper right", ncol=2, columnspacing=.8, handletextpad=.35,
        fontsize=6.2,
    )
    fig.tight_layout()
    data["family"] = data["planner"].map(families)
    source_columns = [
        "planner", "family", "success_rate", "energy_mean", "energy_sd",
        "search_time_mean", "search_time_sd",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    data[source_columns].to_csv(
        OUT / "figure_3_main_benchmark_source_data.csv", index=False
    )
    save(fig, "figure_3_main_benchmark")
    return {
        "figure": 3,
        "status": "complete",
        "source": "first-solution planner comparison data",
    }


def placeholder_figure(number: int, stem: str, panels: list[str], requirement: str) -> dict:
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 2.7), squeeze=False)
    for i,(ax,title) in enumerate(zip(axes[0],panels)):
        panel(ax, chr(97+i)); ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(True); spine.set_color("#AAB4BE")
        ax.text(.5,.56,"PENDING RERUN",transform=ax.transAxes,ha="center",va="center",
                weight="bold",color=COLORS["red"],size=10)
        ax.text(.5,.38,"No values are displayed",transform=ax.transAxes,ha="center",va="center",size=7)
    fig.tight_layout(w_pad=1.0); save(fig,stem)
    return {"figure": number, "status": "pending", "required_input": requirement}


def _map_bootstrap_ci(frame: pd.DataFrame, column: str, seed: int = 42) -> tuple[float, float]:
    """Return a 95% CI after averaging scenarios within each independent map."""
    values = frame.groupby("map")[column].mean().dropna().to_numpy(float)
    rng = np.random.RandomState(seed)
    means = values[rng.randint(0, len(values), size=(10_000, len(values)))].mean(axis=1)
    return tuple(np.quantile(means, (0.025, 0.975)))


def _errorbar(ax, x, mean, interval, **kwargs) -> None:
    lower, upper = interval
    ax.errorbar(x, mean, yerr=[[mean - lower], [upper - mean]], **kwargs)


def figure4() -> dict:
    """Plot three non-cherry-picked representative path comparisons."""
    validate_final_result_metadata(
        RERUN / "representative_paths__path_archive_metadata.json"
    )
    runs = pd.read_csv(RERUN / "representative_paths__path_archive_runs.csv")
    successful = runs[runs["success"].astype(str).str.lower().eq("true")].copy()
    scenario_energy = successful.pivot_table(
        index="scenario", columns="planner", values="energy", aggfunc="mean"
    ).dropna(subset=["energy_frontier_rrt_star", "cnn_rrt_star"])
    scenario_energy["gain"] = (
        scenario_energy["energy_frontier_rrt_star"]
        - scenario_energy["cnn_rrt_star"]
    ) / scenario_energy["energy_frontier_rrt_star"]
    ordered = scenario_energy.sort_values("gain")
    selected = [
        ordered.index[int(round(q * (len(ordered) - 1)))] for q in (0.15, 0.50, 0.85)
    ]
    planners = ["energy_astar", "energy_frontier_rrt_star", "wind_cone_rrt_star", "cnn_rrt_star"]
    labels = {
        "energy_astar": "Energy A*", "energy_frontier_rrt_star": "Frontier",
        "wind_cone_rrt_star": "Wind-Cone", "cnn_rrt_star": "CNN-RRT*",
    }
    colors = {
        "energy_astar": COLORS["dark"], "energy_frontier_rrt_star": COLORS["gray"],
        "wind_cone_rrt_star": COLORS["teal"], "cnn_rrt_star": COLORS["orange"],
    }
    fig = plt.figure(figsize=(10.5, 3.35))
    for index, scenario in enumerate(selected):
        ax = fig.add_subplot(1, 3, index + 1, projection="3d")
        rows = successful[successful["scenario"].eq(scenario)]
        map_name = rows.iloc[0]["map"]
        density = map_name.split("_")[1]
        geometry_path = ROOT / "3D" / "fluent_batch" / f"geometry_{density}" / f"{map_name}.json"
        buildings = json.loads(geometry_path.read_text(encoding="utf-8"))["buildings"]
        for building in buildings:
            x = float(building["x"]) - 155.0
            y = float(building["z"]) - 155.0
            dx, dy, dz = map(float, (building["width"], building["depth"], building["height"]))
            ax.bar3d(x - dx / 2, y - dy / 2, 0, dx, dy, dz,
                     color="#CBD5E1", edgecolor="#94A3B8", linewidth=.2, alpha=.28, shade=True)
        wind_name = rows.iloc[0]["wind"]
        wind_model = np.load(ROOT / "3D" / "fluent_batch" / "wind_fields" / f"{wind_name}.npy")
        wind_grid = wind_model.transpose(0, 2, 1, 3).copy()
        wind_grid[..., [0, 1, 2]] = wind_grid[..., [0, 2, 1]]
        wind_grid = np.where(np.isfinite(wind_grid), wind_grid, 0.0)
        z_plane = int(round(np.mean([ast.literal_eval(rows.iloc[0]["start"])[2],
                                     ast.literal_eval(rows.iloc[0]["goal"])[2]])))
        sample = np.arange(8, 96, 18)
        xx, yy = np.meshgrid(sample, sample, indexing="ij")
        vectors = wind_grid[xx, yy, z_plane]
        ax.quiver(xx, yy, np.full_like(xx, z_plane),
                  vectors[..., 0], vectors[..., 1], vectors[..., 2],
                  length=3.2, normalize=True, color=COLORS["blue"],
                  alpha=.28, linewidth=.35, arrow_length_ratio=.22)
        for planner in planners:
            candidates = rows[rows["planner"].eq(planner)].copy()
            if candidates.empty:
                continue
            median = candidates["energy"].median()
            row = candidates.iloc[(candidates["energy"] - median).abs().argsort().iloc[0]]
            path = np.asarray(json.loads(row["path_json"]), dtype=float)
            ax.plot(path[:, 0], path[:, 1], path[:, 2], color=colors[planner],
                    linewidth=2.0 if planner == "cnn_rrt_star" else 1.05,
                    label=f"{labels[planner]} {row['energy']:.0f} J")
        start = np.asarray(ast.literal_eval(rows.iloc[0]["start"]), float)
        goal = np.asarray(ast.literal_eval(rows.iloc[0]["goal"]), float)
        ax.scatter(*start, color=COLORS["blue"], s=24, marker="o")
        ax.scatter(*goal, color=COLORS["red"], s=35, marker="*")
        gain = 100 * scenario_energy.loc[scenario, "gain"]
        ax.set_title(["Lower gain", "Median gain", "Higher gain"][index] + f"  ({gain:.1f}%)")
        ax.set(xlim=(0, 100), ylim=(0, 100), zlim=(0, 100), xlabel="x", ylabel="y", zlabel="z")
        ax.view_init(elev=25, azim=-58)
        ax.tick_params(pad=0, labelsize=5.5)
        ax.text2D(-0.02, 1.02, chr(97 + index), transform=ax.transAxes,
                  weight="bold", size=10)
        if index == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(-.02, .98), fontsize=5.4, frameon=False)
    fig.tight_layout(w_pad=.2)
    save(fig, "figure_4_representative_paths_zh")
    return {"figure": 4, "status": "complete", "source": "validated path_archive runs with path_json"}


def _additional_path_panel(
    ax,
    rows: pd.DataFrame,
    title: str,
    planners: list[str],
    show_legend: bool = False,
) -> None:
    """Draw one data-backed 3D path panel in the established manuscript style."""
    labels = {
        "energy_astar": "Energy A*",
        "energy_frontier_rrt_star": "Frontier",
        "wind_cone_rrt_star": "Wind-Cone",
        "cnn_rrt_star": "CNN-RRT*",
    }
    colors = {
        "energy_astar": COLORS["dark"],
        "energy_frontier_rrt_star": COLORS["gray"],
        "wind_cone_rrt_star": COLORS["teal"],
        "cnn_rrt_star": COLORS["orange"],
    }
    map_name = str(rows.iloc[0]["map"])
    density = map_name.split("_")[1]
    geometry_path = (
        ROOT / "3D" / "fluent_batch" / f"geometry_{density}" / f"{map_name}.json"
    )
    buildings = json.loads(geometry_path.read_text(encoding="utf-8"))["buildings"]
    for building in buildings:
        x = float(building["x"]) - 155.0
        y = float(building["z"]) - 155.0
        dx, dy, dz = map(
            float, (building["width"], building["depth"], building["height"])
        )
        ax.bar3d(
            x - dx / 2, y - dy / 2, 0, dx, dy, dz,
            color="#CBD5E1", edgecolor="#94A3B8", linewidth=.2,
            alpha=.28, shade=True,
        )
    wind_name = str(rows.iloc[0]["wind"])
    wind_model = np.load(
        ROOT / "3D" / "fluent_batch" / "wind_fields" / f"{wind_name}.npy"
    )
    wind_grid = wind_model.transpose(0, 2, 1, 3).copy()
    wind_grid[..., [0, 1, 2]] = wind_grid[..., [0, 2, 1]]
    wind_grid = np.where(np.isfinite(wind_grid), wind_grid, 0.0)
    start = np.asarray(ast.literal_eval(str(rows.iloc[0]["start"])), dtype=float)
    goal = np.asarray(ast.literal_eval(str(rows.iloc[0]["goal"])), dtype=float)
    z_plane = int(np.clip(round(np.mean([start[2], goal[2]])), 0, 99))
    sample = np.arange(8, 96, 18)
    xx, yy = np.meshgrid(sample, sample, indexing="ij")
    vectors = wind_grid[xx, yy, z_plane]
    ax.quiver(
        xx, yy, np.full_like(xx, z_plane),
        vectors[..., 0], vectors[..., 1], vectors[..., 2],
        length=3.2, normalize=True, color=COLORS["blue"], alpha=.28,
        linewidth=.35, arrow_length_ratio=.22,
    )
    for planner in planners:
        candidates = rows.loc[rows["planner"].eq(planner)].copy()
        if candidates.empty:
            raise ValueError(f"Missing {planner} path for {map_name}")
        median = candidates["energy"].median()
        row = candidates.iloc[(candidates["energy"] - median).abs().argsort().iloc[0]]
        path = np.asarray(json.loads(row["path_json"]), dtype=float)
        ax.plot(
            path[:, 0], path[:, 1], path[:, 2], color=colors[planner],
            linewidth=2.0 if planner == "cnn_rrt_star" else 1.05,
            label=f"{labels[planner]} {row['energy']:.0f} J",
        )
    ax.scatter(*start, color=COLORS["blue"], s=24, marker="o")
    ax.scatter(*goal, color=COLORS["red"], s=35, marker="*")
    ax.set_title(title, pad=4)
    ax.set(
        xlim=(0, 100), ylim=(0, 100), zlim=(0, 100),
        xlabel="x", ylabel="y", zlabel="z",
    )
    ax.view_init(elev=25, azim=-58)
    ax.tick_params(pad=0, labelsize=5.5)
    if show_legend:
        ax.legend(
            loc="upper left", bbox_to_anchor=(-.02, .98),
            fontsize=5.4, frameon=False,
        )


def figure4_density_fixed_endpoints() -> dict:
    """Compare held-out density classes using identical endpoints and wind speed."""
    validate_final_result_metadata(RERUN / "fixed_endpoint_path_cases_metadata.json")
    runs = pd.read_csv(RERUN / "fixed_endpoint_path_cases_runs.csv")
    if len(runs) != 9 or not runs["success"].astype(str).str.lower().eq("true").all():
        raise ValueError("Fixed-endpoint path archive is incomplete")
    planners = [
        "energy_frontier_rrt_star", "wind_cone_rrt_star", "cnn_rrt_star"
    ]
    fig = plt.figure(figsize=(10.5, 3.35))
    for index, density in enumerate(("sparse", "normal", "dense")):
        rows = runs.loc[runs["density"].eq(density)]
        energy = rows.set_index("planner")["energy"]
        gain = 100 * (
            energy["energy_frontier_rrt_star"] - energy["cnn_rrt_star"]
        ) / energy["energy_frontier_rrt_star"]
        ax = fig.add_subplot(1, 3, index + 1, projection="3d")
        _additional_path_panel(
            ax, rows, f"{density.capitalize()}  (gain {gain:.1f}%)",
            planners, show_legend=index == 0,
        )
        ax.text2D(
            -.02, 1.02, chr(97 + index), transform=ax.transAxes,
            weight="bold", size=10,
        )
    fig.tight_layout(w_pad=.2)
    save(fig, "figure_4b_density_fixed_endpoints_zh")
    return {
        "figure": "4b", "status": "complete",
        "source": "three fixed-endpoint held-out map reruns; one seed; 1,000 iterations",
    }


def figure4_dense_endpoint_types() -> dict:
    """Show large dense-map path differences for level, climb and descent endpoints."""
    validate_final_result_metadata(
        RERUN / "representative_paths__path_archive_metadata.json"
    )
    runs = pd.read_csv(RERUN / "representative_paths__path_archive_runs.csv")
    successful = runs.loc[runs["success"].astype(str).str.lower().eq("true")].copy()
    selections = (
        (
            "building_dense_0044__building_dense_0044__u8_pair_000",
            "Level endpoints",
        ),
        (
            "building_dense_0026__building_dense_0026__u5_pair_000",
            "Climb endpoints",
        ),
        (
            "building_dense_0044__building_dense_0044__u8_pair_002",
            "Descent endpoints",
        ),
    )
    planners = [
        "energy_astar", "energy_frontier_rrt_star",
        "wind_cone_rrt_star", "cnn_rrt_star",
    ]
    fig = plt.figure(figsize=(10.5, 3.35))
    for index, (scenario, endpoint_type) in enumerate(selections):
        rows = successful.loc[successful["scenario"].eq(scenario)]
        energy = rows.pivot_table(
            index="scenario", columns="planner", values="energy", aggfunc="mean"
        ).iloc[0]
        gain = 100 * (
            energy["energy_frontier_rrt_star"] - energy["cnn_rrt_star"]
        ) / energy["energy_frontier_rrt_star"]
        start = ast.literal_eval(str(rows.iloc[0]["start"]))
        goal = ast.literal_eval(str(rows.iloc[0]["goal"]))
        delta_z = goal[2] - start[2]
        ax = fig.add_subplot(1, 3, index + 1, projection="3d")
        _additional_path_panel(
            ax, rows, f"{endpoint_type}  ($\\Delta z$={delta_z:+d} m; {gain:.1f}%)",
            planners, show_legend=index == 0,
        )
        ax.text2D(
            -.02, 1.02, chr(97 + index), transform=ax.transAxes,
            weight="bold", size=10,
        )
    fig.tight_layout(w_pad=.2)
    save(fig, "figure_4c_dense_endpoint_types_zh")
    return {
        "figure": "4c", "status": "complete",
        "source": "validated path archive; maximum Frontier-to-CNN gap within each endpoint-height class",
    }


def figure5() -> dict:
    budgets = (300, 600, 1000)
    planners = [
        "informed_rrt_star", "rrt_sharp", "vfrrt",
        "wind_cone_rrt_star", "cnn_rrt_star",
    ]
    labels = ["Informed RRT*", "RRT#", "Energy-Goal VFRRT", "Wind-Cone", "CNN-RRT*"]
    colors = [COLORS["gray"], COLORS["blue"], COLORS["dark"], COLORS["teal"], COLORS["orange"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85))
    panel(axes[0], "a")
    cohorts, counts = fixed_budget_common_success_runs(RERUN)
    for planner, label, color in zip(planners, labels, colors):
        means, lows, highs = [], [], []
        for budget in budgets:
            frame = cohorts[(budget, planner)]
            column = "energy"
            mean = frame[column].mean()
            low, high = _map_bootstrap_ci(frame, column, seed=42 + budget)
            means.append(mean); lows.append(low); highs.append(high)
        axes[0].errorbar(budgets, means,
            yerr=[np.asarray(means) - lows, np.asarray(highs) - means],
            marker="o", linewidth=1.3, capsize=2.5, color=color,
            label=f"{label} ($n$={counts[planner]})")
    axes[0].set(xlabel="Iteration budget", ylabel="Modelled energy (J)",
                title="Common-success convergence")
    axes[0].set_xticks(budgets)
    axes[0].grid(alpha=.2)

    handles, legend_labels = axes[0].get_legend_handles_labels()

    panel(axes[1], "b")
    summary = reused_energy_astar_fixed_budget_common_scenarios(
        RERUN
    )
    order = ["energy_astar", *planners]
    names = ["Energy\nA*", "Informed\nRRT*", "RRT#", "Energy-Goal\nVFRRT", "Wind-\nCone", "CNN-\nRRT*"]
    values = summary.loc[order, "energy_mean"].to_numpy(float)
    axes[1].bar(np.arange(len(order)), values,
                color=[COLORS["dark"], *colors])
    axes[1].set_xticks(np.arange(len(order)), names)
    axes[1].set(
        ylabel="Modelled energy (J)",
        title="1,000 iterations and discrete Energy A* reference",
    )
    axes[1].grid(axis="y", alpha=.2)
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(.5, -.015),
               ncol=5, fontsize=5.5, frameon=False, handlelength=2.0,
               columnspacing=.9)
    fig.tight_layout(w_pad=1.0, rect=(0, .12, 1, 1))
    save(fig, "figure_5_convergence_optimality_zh")
    return {
        "figure": 5,
        "status": "complete",
        "source": "current fixed-iteration reruns plus deterministic discrete Energy A* reference",
    }


def main() -> int:
    setup()
    manifest=[
        figure_concept_role_separation(), figure1(), figure2(), figure2_feature_extraction(),
        figure2_frontier_sampling(), figure2_model_architecture(),
        figure2_parent_rewiring(), figure3(),
    ]
    manifest.append(figure4())
    manifest.append(figure4_density_fixed_endpoints())
    manifest.append(figure4_dense_endpoint_types())
    manifest.append(figure5())
    (OUT/"figure_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"Saved {len(manifest)} figure bundles to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

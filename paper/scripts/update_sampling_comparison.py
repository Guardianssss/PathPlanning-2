"""Rebuild the nine-planner first-solution comparison from recorded runs.

Run from any directory: python paper/scripts/update_sampling_comparison.py
No planner is executed. Scenario means use successful repeats, as in the main
table. Percentage reductions are averaged within building geometries before
bootstrap and signed-rank inference. Each geometry contains nine scenarios.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "3D/benchmark_results"
MAIN = RESULTS / "stage2_new_comparisons/stage2_combined_main_runs.csv"
WIND = RESULTS / "paper_final_2026/fixed_budget__b1000_runs.csv"
OUT = RESULTS / "paper_final_2026/sampling_comparison"
TEX = ROOT / "paper/generated/sampling-comparison-table.tex"
KEYS = ["map", "wind", "scenario", "run", "seed"]
SCENES = ["map", "wind", "scenario"]
PLANNERS = {
    "rrt": "RRT", "rrt_connect": "RRT-Connect", "rrt_star": "RRT*",
    "heuristic_bidirectional_rrt_star": "启发式双向 RRT*",
    "rrt_sharp": r"RRT\#", "vfrrt": "Energy-Goal VFRRT",
    "wind_cone_rrt_star": "Wind-Cone-RRT*",
    "nrrt_star_3d": "NRRT*-3D", "rrtformer_3d": "RRT*former-3D",
}
METRICS = ("energy", "length")
BOOTSTRAPS = 10_000
SEED = 20260912


def successful(frame):
    return frame[frame.success.astype(str).str.lower().eq("true")]


def validate_pair(reference, current):
    if len(reference) != 810 or len(current) != 810:
        raise ValueError("Expected 810 attempts per planner")
    merged = reference.merge(current, on=KEYS, suffixes=("_ref", "_base"),
                             how="outer", indicator=True, validate="one_to_one")
    if not merged._merge.eq("both").all():
        raise ValueError("Run identities do not match")
    for column in ("start", "goal"):
        for a, b in zip(merged[column + "_ref"], merged[column + "_base"]):
            if not np.allclose(ast.literal_eval(a), ast.literal_eval(b), rtol=0, atol=1e-9):
                raise ValueError("Endpoint mismatch")
    for frame in (reference, current):
        values = successful(frame)[list(METRICS)].to_numpy(float)
        if not np.isfinite(values).all() or not (values > 0).all():
            raise ValueError("Invalid successful-run metrics")


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        np.asarray(values)[order] * np.arange(len(values), 0, -1)))
    return adjusted


def p_tex(p):
    mantissa, exponent = f"{p:.2e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}" if p < .001 else f"{p:.4f}"


def main():
    recorded = pd.read_csv(MAIN)
    reference = recorded[recorded.planner.eq("cnn_rrt_star")].copy()
    wind = pd.read_csv(WIND)
    wind = wind[wind.planner.eq("wind_cone_rrt_star")].copy()
    wind[list(METRICS)] = wind[["first_solution_energy", "first_solution_length"]].to_numpy()
    if not successful(wind).first_success_step.le(1000).all():
        raise ValueError("Invalid Wind-Cone first-solution snapshot")
    ref_means = successful(reference).groupby(SCENES)[list(METRICS)].mean()
    results, scenario_records, map_records = [], [], []
    # Identical resampled map indices across all comparisons and endpoints.
    indices = np.random.default_rng(SEED).integers(0, 30, size=(BOOTSTRAPS, 30))
    for planner, label in PLANNERS.items():
        current = wind if planner == "wind_cone_rrt_star" else recorded[recorded.planner.eq(planner)].copy()
        validate_pair(reference, current)
        means = successful(current).groupby(SCENES)[list(METRICS)].mean()
        paired = means.join(ref_means, lsuffix="_base", rsuffix="_cnn", how="inner")
        if len(paired) != 270 or not paired.groupby(level="map").size().eq(9).all():
            raise ValueError("Expected 30 maps with nine complete paired scenarios each")
        for metric in METRICS:
            reduction = 100 * (paired[metric + "_base"] - paired[metric + "_cnn"]) / paired[metric + "_base"]
            by_map = reduction.groupby(level="map").mean().sort_index()
            if len(by_map) != 30:
                raise ValueError("Incomplete geometry clusters")
            values = by_map.to_numpy()
            low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
            # Round only for rank comparison, avoiding spurious floating-point ties.
            ranks_input = np.round(values, 12)
            w, p = (0., 1.) if np.all(ranks_input == 0) else wilcoxon(
                ranks_input, alternative="two-sided", zero_method="wilcox", method="auto")
            results.append(dict(planner=planner, algorithm=label, metric=metric,
                                n_maps=30, n_scenarios=270,
                                successful_runs=len(successful(current)),
                                reduction_percent=float(values.mean()),
                                ci95_low_percent=float(low), ci95_high_percent=float(high),
                                wilcoxon_statistic=float(w), p_raw=float(p)))
            for identity, value in reduction.items():
                scenario_records.append(dict(zip(SCENES, identity), planner=planner,
                                             metric=metric, reduction_percent=float(value),
                                             comparator_mean=float(paired.loc[identity, metric + "_base"]),
                                             cnn_mean=float(paired.loc[identity, metric + "_cnn"])))
            for geometry, value in by_map.items():
                map_records.append(dict(map=geometry, planner=planner, metric=metric,
                                        reduction_percent=float(value)))
    result = pd.DataFrame(results)
    for metric in METRICS:
        mask = result.metric.eq(metric)
        result.loc[mask, "p_holm"] = holm(result.loc[mask, "p_raw"].to_numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(scenario_records).to_csv(OUT / "scenario_pairs.csv", index=False)
    pd.DataFrame(map_records).to_csv(OUT / "map_reductions.csv", index=False)
    metadata = dict(reference="cnn_rrt_star", comparisons=list(PLANNERS),
                    source_sha256={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                                   for f in (MAIN, WIND)},
                    estimator="mean of within-scenario percentage reductions; equally weighted maps",
                    successful_repeat_policy="average successful repeats separately within each scenario",
                    wind_source="first_solution_energy and first_solution_length snapshots",
                    bootstrap=dict(samples=BOOTSTRAPS, seed=SEED, unit="building geometry", method="percentile"),
                    wilcoxon="two-sided signed-rank on 30 map-mean percentage reductions; rounded to 12 decimals",
                    holm="nine comparisons separately for energy and length",
                    versions=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__))
    (OUT / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["% Generated by paper/scripts/update_sampling_comparison.py",
             r"\begin{table}[H]", r"\centering",
             r"\caption{CNN-RRT* 相对9种采样对比方法的性能改善及配对统计结果。降低率按场景配对计算，正值表示 CNN-RRT* 更优；方括号为地图级 Bootstrap 95\% 置信区间。每项比较包含270个场景、30个建筑几何；$p_{\mathrm H}$ 为对地图平均降低率进行双侧 Wilcoxon 检验后、在每项指标的9次比较内进行 Holm 校正的结果。\label{tab:paired_tests_cn}}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lcccc}", r"\toprule",
             r"\textbf{对比方法} & \shortstack{模型能耗降低率\\$R_E$（\%，95\% CI）} & $p_{\mathrm{H},E}$ & \shortstack{路径长度缩短率\\$R_L$（\%，95\% CI）} & $p_{\mathrm{H},L}$ \\",
             r"\midrule"]
    for planner, label in PLANNERS.items():
        cells = [label]
        for metric in METRICS:
            row = result[(result.planner == planner) & (result.metric == metric)].iloc[0]
            cells.extend([f"{row.reduction_percent:.2f} [{row.ci95_low_percent:.2f}, {row.ci95_high_percent:.2f}]",
                          "$" + p_tex(row.p_holm) + "$"])
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    TEX.write_text("\n".join(lines), encoding="utf-8")
    print(result[["algorithm", "metric", "reduction_percent", "ci95_low_percent", "ci95_high_percent", "p_holm"]].to_string(index=False))


if __name__ == "__main__":
    main()

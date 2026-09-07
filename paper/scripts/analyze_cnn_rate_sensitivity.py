#!/usr/bin/env python3
"""Analyze and plot the first-solution CNN sampling-rate experiment.

The independent unit is the held-out building map. Energy and search-quality
metrics use only run identities that succeeded at all four CNN rates, avoiding
composition changes caused by different success rates. Parallel wall-clock
times are summarized descriptively but intentionally excluded from inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "3D"))
from final_cnn_rrt_star_config import (  # noqa: E402
    ALGORITHM_ID,
    RATE_SENSITIVITY,
    assert_final_metadata,
)

DEFAULT_INPUT = ROOT / "3D" / "benchmark_results" / "paper_final_2026"
DEFAULT_OUTPUT = DEFAULT_INPUT / "cnn_rate_analysis"
DEFAULT_FIGURE = ROOT / "paper" / "figures" / "generated" / "figure_cnn_rate_sensitivity_zh"
RATES = RATE_SENSITIVITY
LABELS = tuple(f"r{int(rate * 100):03d}" for rate in RATES)
REFERENCE = "r080"
EXPECTED_MAPS = 30
EXPECTED_WIND_SPEEDS = (2, 5, 8)
EXPECTED_PAIRS_PER_CASE = 3
EXPECTED_RUNS = 3
EXPECTED_ATTEMPTS_PER_RATE = (
    EXPECTED_MAPS * len(EXPECTED_WIND_SPEEDS)
    * EXPECTED_PAIRS_PER_CASE * EXPECTED_RUNS
)
KEYS = ("map", "wind", "scenario", "start", "goal", "run", "seed")
COMMON_METRICS = (
    "energy", "length", "expanded_nodes", "first_success_step",
    "cnn_inference_calls",
)
DESCRIPTIVE_ALL_ATTEMPT_METRICS = ("search_time",)


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[int(index)])
        adjusted[int(index)] = min(1.0, running)
    return adjusted.tolist()


def bootstrap_mean_ci(values: np.ndarray, samples: int, rng: np.random.RandomState):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    indices = rng.randint(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(float(value) for value in np.quantile(means, (0.025, 0.975)))


def paired_test(current: np.ndarray, reference: np.ndarray) -> tuple[float, float, float]:
    difference = np.asarray(current) - np.asarray(reference)
    nonzero = difference[np.abs(difference) > 1e-12]
    if not len(nonzero):
        return 0.0, 1.0, 0.0
    statistic, p_value = wilcoxon(current, reference, method="auto")
    ranks = rankdata(np.abs(nonzero))
    effect = (
        ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()
    ) / ranks.sum()
    return float(statistic), float(p_value), float(effect)


def load_runs(input_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    expected_keys = None
    for label, rate in zip(LABELS, RATES, strict=True):
        path = input_dir / f"cnn_rate__{label}_runs.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        metadata_path = input_dir / f"cnn_rate__{label}_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        contract = assert_final_metadata(metadata, allow_rate_override=True)
        arguments = metadata.get("arguments", {})
        if metadata["arguments"]["stop_policy"] != "first":
            raise ValueError(f"{metadata_path} is not a first-solution run")
        actual_wind_speeds = tuple(int(value) for value in (arguments.get("wind_speeds") or ()))
        expected_protocol = {
            "num_maps": EXPECTED_MAPS,
            "pairs_per_map": EXPECTED_PAIRS_PER_CASE,
            "runs": EXPECTED_RUNS,
        }
        mismatches = {
            name: (arguments.get(name), expected)
            for name, expected in expected_protocol.items()
            if int(arguments.get(name, -1)) != expected
        }
        if bool(arguments.get("one_wind_per_map")):
            mismatches["one_wind_per_map"] = (True, False)
        if actual_wind_speeds != EXPECTED_WIND_SPEEDS:
            mismatches["wind_speeds"] = (actual_wind_speeds, EXPECTED_WIND_SPEEDS)
        if mismatches:
            raise ValueError(f"{metadata_path} protocol mismatch: {mismatches}")
        sampling = contract["sampling"]
        expected_global = 0.95 - rate
        if (
            abs(float(sampling["cnn_rate"]) - rate) > 1e-12
            or abs(float(sampling["global_rate"]) - expected_global) > 1e-12
            or float(sampling["direct_frontier_rate"]) != 0.0
        ):
            raise ValueError(f"{metadata_path} does not match the {rate:.2f} rate design")
        frame = pd.read_csv(path)
        frame = frame.loc[frame["planner"].eq("cnn_rrt_star")].copy()
        if len(frame) != EXPECTED_ATTEMPTS_PER_RATE:
            raise ValueError(
                f"{path} has {len(frame)} CNN runs; "
                f"expected {EXPECTED_ATTEMPTS_PER_RATE}"
            )
        frame["configuration"] = label
        frame["cnn_rate"] = rate
        frame["success"] = frame["success"].astype(str).str.lower().eq("true")
        keys = frame.loc[:, KEYS].sort_values(list(KEYS)).reset_index(drop=True)
        if expected_keys is None:
            expected_keys = keys
        elif not keys.equals(expected_keys):
            raise ValueError(f"Scenario/run identities are not paired in {path}")
        frames[label] = frame
    return frames


def analyze(
    frames: dict[str, pd.DataFrame], bootstrap_samples: int, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    identity_sets = []
    for label in LABELS:
        successful = frames[label].loc[frames[label]["success"]]
        identity_sets.append(set(map(tuple, successful.loc[:, KEYS].to_numpy())))
    common_ids = set.intersection(*identity_sets)
    if not common_ids:
        raise ValueError("No run identity succeeded at all four CNN rates")

    rng = np.random.RandomState(seed)
    map_values: dict[str, dict[str, pd.Series]] = {label: {} for label in LABELS}
    source_rows = []
    summary_rows = []
    for label, rate in zip(LABELS, RATES, strict=True):
        frame = frames[label]
        success_by_map = frame.groupby("map")["success"].mean().sort_index()
        map_values[label]["success_rate"] = success_by_map
        common_mask = frame.loc[:, KEYS].apply(tuple, axis=1).isin(common_ids)
        common = frame.loc[common_mask].copy()
        row = {
            "configuration": label,
            "cnn_rate": rate,
            "global_rate": 0.95 - rate,
            "attempts": len(frame),
            "successes": int(frame["success"].sum()),
            "success_rate": float(frame["success"].mean()),
            "common_success_runs": len(common),
            "n_maps": int(frame["map"].nunique()),
        }
        success_ci = bootstrap_mean_ci(success_by_map.to_numpy(), bootstrap_samples, rng)
        row["success_rate_map_ci95_low"], row["success_rate_map_ci95_high"] = success_ci
        for map_name, value in success_by_map.items():
            source_rows.append({
                "configuration": label, "cnn_rate": rate, "map": map_name,
                "cohort": "all_attempts", "metric": "success_rate", "value": value,
            })
        for metric in DESCRIPTIVE_ALL_ATTEMPT_METRICS:
            series = frame.groupby("map")[metric].mean().sort_index()
            ci = bootstrap_mean_ci(series.to_numpy(), bootstrap_samples, rng)
            row[f"{metric}_mean"] = float(frame[metric].mean())
            row[f"{metric}_map_ci95_low"] = ci[0]
            row[f"{metric}_map_ci95_high"] = ci[1]
            for map_name, value in series.items():
                source_rows.append({
                    "configuration": label, "cnn_rate": rate, "map": map_name,
                    "cohort": "all_attempts_descriptive_only", "metric": metric,
                    "value": value,
                })
        for metric in COMMON_METRICS:
            series = common.groupby("map")[metric].mean().sort_index()
            map_values[label][metric] = series
            ci = bootstrap_mean_ci(series.to_numpy(), bootstrap_samples, rng)
            row[f"{metric}_mean"] = float(common[metric].mean())
            row[f"{metric}_map_ci95_low"] = ci[0]
            row[f"{metric}_map_ci95_high"] = ci[1]
            for map_name, value in series.items():
                source_rows.append({
                    "configuration": label, "cnn_rate": rate, "map": map_name,
                    "cohort": "four_rate_common_success", "metric": metric,
                    "value": value,
                })
        summary_rows.append(row)

    metrics = ("success_rate", *COMMON_METRICS)
    omnibus_rows = []
    paired_rows = []
    for metric in metrics:
        common_maps = sorted(set.intersection(*(
            set(series.index[np.isfinite(series.to_numpy(float))])
            for label in LABELS
            for series in (map_values[label][metric],)
        )))
        arrays = {
            label: map_values[label][metric].loc[common_maps].to_numpy(float)
            for label in LABELS
        }
        stacked = np.vstack([arrays[label] for label in LABELS])
        if np.allclose(stacked, stacked[0]):
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = friedmanchisquare(*(arrays[label] for label in LABELS))
        omnibus_rows.append({
            "metric": metric, "test": "Friedman", "n_maps": len(common_maps),
            "statistic": float(statistic), "p_value": float(p_value),
            "cohort": "all_attempts" if metric == "success_rate" else "four_rate_common_success",
        })
        family = []
        reference = arrays[REFERENCE]
        for label in LABELS:
            if label == REFERENCE:
                continue
            current = arrays[label]
            difference = current - reference
            relative_change = np.divide(
                difference,
                reference,
                out=np.full_like(difference, np.nan),
                where=np.abs(reference) > 1e-12,
            ) * 100.0
            statistic_w, p_raw, effect = paired_test(current, reference)
            ci = bootstrap_mean_ci(difference, bootstrap_samples, rng)
            relative_ci = bootstrap_mean_ci(
                relative_change[np.isfinite(relative_change)], bootstrap_samples, rng
            )
            family.append({
                "metric": metric, "configuration": label, "reference": REFERENCE,
                "n_maps": len(common_maps), "configuration_mean": float(current.mean()),
                "reference_mean": float(reference.mean()),
                "mean_paired_difference": float(difference.mean()),
                "difference_ci95_low": ci[0], "difference_ci95_high": ci[1],
                "mean_paired_relative_change_percent": float(
                    np.nanmean(relative_change)
                ),
                "relative_change_ci95_low_percent": relative_ci[0],
                "relative_change_ci95_high_percent": relative_ci[1],
                "matched_rank_biserial": effect,
                "wilcoxon_statistic": statistic_w, "p_raw": p_raw,
            })
        for item, adjusted in zip(
            family, holm_adjust([item["p_raw"] for item in family]), strict=True
        ):
            item["p_holm"] = adjusted
        paired_rows.extend(family)

    metadata = {
        "rates": list(RATES),
        "reference_rate": 0.80,
        "cnn_algorithm_id": ALGORITHM_ID,
        "stop_policy": "first solution",
        "failure_step_cap": 600,
        "independent_unit": "held-out building map",
        "attempts_per_rate": EXPECTED_ATTEMPTS_PER_RATE,
        "design": (
            "30 held-out geometries x 3 wind speeds x 3 endpoint scenarios "
            "x 3 stochastic repeats"
        ),
        "common_success_runs": len(common_ids),
        "success_cohort": "all attempts",
        "path_metric_cohort": "same run identities successful at all four rates",
        "omnibus_test": "Friedman on map means",
        "planned_contrasts": "each non-reference rate versus 0.80",
        "pairwise_test": "two-sided Wilcoxon signed-rank on map means",
        "multiple_comparisons": "Holm within each metric across three contrasts",
        "confidence_interval": f"map bootstrap, {bootstrap_samples} samples",
        "wall_clock_inference": "excluded because maps were run in parallel",
        "search_time_summary": (
            f"descriptive map means over all {EXPECTED_ATTEMPTS_PER_RATE} "
            "attempts per rate"
        ),
        "missing_data": "failed runs excluded only from the predeclared four-rate common-success path cohort",
    }
    return (
        pd.DataFrame(summary_rows), pd.DataFrame(omnibus_rows),
        pd.DataFrame(paired_rows), pd.DataFrame(source_rows), metadata,
    )


def plot(summary: pd.DataFrame, source: pd.DataFrame, figure_stem: Path) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    panels = (
        ("search_time", "Planning time", 1.0, "s"),
        ("energy", "Modelled energy", 1.0, "J"),
        ("first_success_step", "First-solution iteration", 1.0, "iterations"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))
    color, accent = "#2F6B9A", "#E69F00"
    rng = np.random.RandomState(42)
    for index, (ax, (metric, title, scale, unit)) in enumerate(zip(axes, panels, strict=True)):
        subset = source.loc[source["metric"].eq(metric)]
        means, low, high = [], [], []
        for rate in RATES:
            values = subset.loc[subset["cnn_rate"].eq(rate), "value"].to_numpy(float) * scale
            means.append(float(values.mean()))
            boot = bootstrap_mean_ci(values, 10_000, rng)
            low.append(boot[0]); high.append(boot[1])
            # Deterministic horizontal offsets reveal map-level points without
            # changing measured values or sampling observations.
            jitter = np.linspace(-0.006, 0.006, num=len(values))
            ax.scatter(np.full(len(values), rate) + jitter, values, s=7, color=color,
                       alpha=.18, edgecolors="none", rasterized=True)
        errors = np.vstack([np.asarray(means) - low, high - np.asarray(means)])
        ax.errorbar(RATES, means, yerr=errors, color=color, marker="o", markersize=4,
                    linewidth=1.3, capsize=2.2, zorder=4)
        ref_index = RATES.index(0.80)
        ax.scatter([0.80], [means[ref_index]], color=accent, s=25, zorder=5,
                   edgecolor="white", linewidth=.5)
        ax.axvline(.80, color=accent, linewidth=.8, alpha=.25)
        ax.set_title(title)
        ax.set_xlabel("CNN sampling probability")
        ax.set_ylabel(unit)
        ax.set_xticks(RATES, [f"{rate:.2f}" for rate in RATES])
        ax.grid(axis="y", color="#D5DCE3", linewidth=.5, alpha=.65)
        ax.text(-.13, 1.05, chr(97 + index), transform=ax.transAxes,
                weight="bold", size=9)
    axes[1].text(.80, axes[1].get_ylim()[1], "reference", color=accent,
                 ha="center", va="bottom", size=6)
    fig.tight_layout(w_pad=1.2)
    figure_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(figure_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(figure_stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(
        figure_stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figure-prefix", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frames = load_runs(args.input_dir)
    summary, omnibus, paired, source, metadata = analyze(
        frames, args.bootstrap_samples, args.seed
    )
    outputs = {
        "_summary.csv": summary,
        "_omnibus.csv": omnibus,
        "_paired.csv": paired,
        "_source_data.csv": source,
    }
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix, frame in outputs.items():
        path = args.output_prefix.with_name(args.output_prefix.name + suffix)
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"Saved: {path}")
    metadata_path = args.output_prefix.with_name(args.output_prefix.name + "_metadata.json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {metadata_path}")
    plot(summary, source, args.figure_prefix)
    print(f"Saved figure bundle: {args.figure_prefix}.[svg|pdf|png|tiff]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

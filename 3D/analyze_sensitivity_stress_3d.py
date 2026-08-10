#!/usr/bin/env python3
"""Map-level paired analysis for a Section 4.8 experiment family."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon


KEYS = ("map", "wind", "scenario", "start", "goal")
METRICS = (
    "success_rate",
    "energy",
    "length",
    "search_time",
    "expanded_nodes",
    "first_success_step",
    "min_clearance",
    "cnn_inference_calls",
    "cnn_inference_time",
    "stagnation_event_count",
)


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[int(index)])
        adjusted[int(index)] = min(1.0, running)
    return adjusted.tolist()


def bootstrap_ci(values: np.ndarray, samples: int, rng: np.random.RandomState):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    indices = rng.randint(0, len(values), size=(samples, len(values)))
    return tuple(float(value) for value in np.quantile(values[indices].mean(1), (0.025, 0.975)))


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved: {path}")


def planner_for(config: dict, requested: str) -> str:
    if requested in config["planners"]:
        return requested
    if requested == "cnn_rrt_star" and config["planners"] == ["cnn_rrt_star_no_stagnation"]:
        return "cnn_rrt_star_no_stagnation"
    raise ValueError(f"Planner {requested!r} is absent from {config['label']}")


def map_values(frame: pd.DataFrame, planner: str, metric: str) -> pd.Series:
    if metric == "success_rate":
        attempts = frame.groupby("map")[f"{planner}_attempts"].sum()
        successes = frame.groupby("map")[f"{planner}_successes"].sum()
        return (successes / attempts).sort_index()
    column = f"{planner}_{metric}"
    if column not in frame:
        return pd.Series(dtype=float)
    return frame.groupby("map")[column].mean().sort_index()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default="3D/benchmark_results/stress_4_8/experiment_manifest.json",
    )
    parser.add_argument("--family", required=True)
    parser.add_argument("--planner", default="cnn_rrt_star")
    parser.add_argument("--reference-label")
    parser.add_argument("--allow-unpaired", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-prefix")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    configs = [
        config for config in manifest["configurations"]
        if config["family"] == args.family
    ]
    if len(configs) < 2:
        raise ValueError(f"Family {args.family!r} needs at least two configurations")
    reference_label = args.reference_label or next(
        (config["label"] for config in configs if config["is_reference"]), None
    )
    if reference_label is None and not args.allow_unpaired:
        raise ValueError("No reference configuration; pass --reference-label")

    frames: dict[str, pd.DataFrame] = {}
    planners: dict[str, str] = {}
    for config in configs:
        path = Path(config["output"])
        if not path.is_file():
            raise FileNotFoundError(path)
        frames[config["label"]] = pd.read_csv(path)
        planners[config["label"]] = planner_for(config, args.planner)

    labels = [config["label"] for config in configs]
    paired = True
    reference_keys = frames[labels[0]].loc[:, KEYS].reset_index(drop=True)
    for label in labels[1:]:
        if not reference_keys.equals(frames[label].loc[:, KEYS].reset_index(drop=True)):
            paired = False
            break
    if not paired and not args.allow_unpaired:
        raise ValueError(
            "Scenario keys differ across configurations; use --allow-unpaired for descriptive summaries."
        )

    summary_rows: list[dict] = []
    values: dict[str, dict[str, pd.Series]] = {}
    for label in labels:
        frame, planner = frames[label], planners[label]
        row = {
            "family": args.family,
            "configuration": label,
            "planner": planner,
            "n_maps": int(frame["map"].nunique()),
            "n_scenarios": len(frame),
            "attempts": int(frame[f"{planner}_attempts"].sum()),
            "successes": int(frame[f"{planner}_successes"].sum()),
        }
        row["success_rate"] = row["successes"] / max(1, row["attempts"])
        values[label] = {}
        for metric in METRICS:
            series = map_values(frame, planner, metric)
            values[label][metric] = series
            if metric != "success_rate" and len(series):
                scenario_values = frame[f"{planner}_{metric}"].dropna().astype(float)
                row[f"{metric}_mean"] = float(scenario_values.mean())
                row[f"{metric}_sd"] = float(scenario_values.std(ddof=1))
        summary_rows.append(row)

    output_prefix = Path(args.output_prefix or (
        manifest_path.parent / f"analysis_{args.family}_{args.planner}"
    ))
    write_csv(output_prefix.with_name(output_prefix.name + "_summary.csv"), pd.DataFrame(summary_rows))
    if not paired:
        print("Unpaired family: inferential tables intentionally omitted.")
        return 0

    rng = np.random.RandomState(args.seed)
    omnibus_rows: list[dict] = []
    pair_rows: list[dict] = []
    for metric in METRICS:
        common_maps = set.intersection(*(
            set(values[label][metric].dropna().index) for label in labels
        ))
        common_maps = sorted(common_maps)
        if not common_maps:
            continue
        arrays = {
            label: values[label][metric].loc[common_maps].to_numpy(float)
            for label in labels
        }
        if len(labels) >= 3:
            statistic, p_value = friedmanchisquare(*(arrays[label] for label in labels))
            omnibus_rows.append({
                "metric": metric,
                "test": "Friedman",
                "n_maps": len(common_maps),
                "statistic": float(statistic),
                "p_value": float(p_value),
            })
        if reference_label not in arrays:
            continue
        family_rows: list[dict] = []
        reference = arrays[reference_label]
        for label in labels:
            if label == reference_label:
                continue
            current = arrays[label]
            difference = current - reference
            nonzero = difference[np.abs(difference) > 1e-12]
            if len(nonzero):
                statistic, p_value = wilcoxon(current, reference, method="auto")
                ranks = rankdata(np.abs(nonzero))
                effect = float(
                    (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum())
                    / ranks.sum()
                )
            else:
                statistic, p_value, effect = 0.0, 1.0, 0.0
            relative = np.divide(
                difference,
                reference,
                out=np.full_like(difference, np.nan),
                where=np.abs(reference) > 1e-12,
            )
            diff_ci = bootstrap_ci(difference, args.bootstrap_samples, rng)
            relative_ci = bootstrap_ci(relative, args.bootstrap_samples, rng)
            family_rows.append({
                "metric": metric,
                "configuration": label,
                "reference": reference_label,
                "n_maps": len(common_maps),
                "configuration_mean": float(current.mean()),
                "reference_mean": float(reference.mean()),
                "mean_paired_difference": float(difference.mean()),
                "difference_ci95_low": diff_ci[0],
                "difference_ci95_high": diff_ci[1],
                "mean_paired_relative_change": float(np.nanmean(relative)),
                "relative_change_ci95_low": relative_ci[0],
                "relative_change_ci95_high": relative_ci[1],
                "matched_rank_biserial": effect,
                "wilcoxon_statistic": float(statistic),
                "p_raw": float(p_value),
            })
        adjusted = holm_adjust([row["p_raw"] for row in family_rows])
        for row, p_holm in zip(family_rows, adjusted, strict=True):
            row["p_holm"] = p_holm
        pair_rows.extend(family_rows)

    write_csv(
        output_prefix.with_name(output_prefix.name + "_omnibus.csv"),
        pd.DataFrame(omnibus_rows),
    )
    write_csv(
        output_prefix.with_name(output_prefix.name + "_paired.csv"),
        pd.DataFrame(pair_rows),
    )
    analysis_metadata = {
        "family": args.family,
        "planner": args.planner,
        "reference_label": reference_label,
        "independent_unit": "map mean",
        "paired_scenarios": True,
        "omnibus": "Friedman across configurations",
        "planned_contrasts": "each non-reference configuration versus reference",
        "multiple_comparisons": "Holm within metric and experiment family",
        "bootstrap": {
            "unit": "map",
            "samples": args.bootstrap_samples,
            "seed": args.seed,
        },
    }
    metadata_path = output_prefix.with_name(output_prefix.name + "_metadata.json")
    metadata_path.write_text(
        json.dumps(analysis_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

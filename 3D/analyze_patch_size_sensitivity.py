#!/usr/bin/env python3
"""Compare first-solution physical-context sensitivity at map level.

Every condition uses the same frozen V5A-0 checkpoint and 9x9x9 tensor input;
only the centred physical voxel span represented by that tensor changes.
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import friedmanchisquare, rankdata, wilcoxon


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "3D"))
from final_cnn_rrt_star_config import assert_final_metadata  # noqa: E402


WINDOWS = ("p3", "p6", "p9", "p12", "p15")
KEY_COLUMNS = ("map", "wind", "scenario", "start", "goal")
METRICS = (
    "energy",
    "length",
    "search_time",
    "expanded_nodes",
    "cnn_inference_time",
    "feature_extraction_time",
    "first_success_step",
)


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[int(index)])
        adjusted[int(index)] = min(1.0, running)
    return adjusted.tolist()


def bootstrap_mean_ci(
    values: np.ndarray, rng: np.random.RandomState, samples: int
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    draws = rng.randint(0, len(values), size=(samples, len(values)))
    means = values[draws].mean(axis=1)
    lower, upper = np.quantile(means, (0.025, 0.975))
    return float(lower), float(upper)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_inputs(
    input_dir: Path, windows: tuple[str, ...], stem_template: str
) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    frames: dict[str, pd.DataFrame] = {}
    metadata: dict[str, dict] = {}
    for window in windows:
        stem = stem_template.format(window=window)
        csv_path = input_dir / f"{stem}.csv"
        metadata_path = input_dir / f"{stem}_metadata.json"
        if not csv_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"Missing benchmark output for {window}")
        frames[window] = pd.read_csv(csv_path)
        metadata[window] = json.loads(metadata_path.read_text(encoding="utf-8"))
        contract = assert_final_metadata(
            metadata[window], allow_context_window_override=True,
        )
        expected_context = int(window.removeprefix("p"))
        if contract["context_window_size"] != expected_context:
            raise ValueError(
                f"{metadata_path} uses context window "
                f"{contract['context_window_size']}, expected {expected_context}"
            )
        if metadata[window]["arguments"]["stop_policy"] != "first":
            raise ValueError(f"{metadata_path} is not a first-solution run")

    reference_keys = frames[windows[0]].loc[:, KEY_COLUMNS].reset_index(drop=True)
    for window in windows[1:]:
        candidate_keys = frames[window].loc[:, KEY_COLUMNS].reset_index(drop=True)
        if not reference_keys.equals(candidate_keys):
            raise ValueError(f"{window} scenarios do not match p9 scenarios")

    common_arguments = (
        "map_list",
        "num_maps",
        "pairs_per_map",
        "runs",
        "sample_steps",
        "stop_policy",
        "seed",
    )
    reference_args = metadata[windows[0]]["arguments"]
    for window in windows[1:]:
        args = metadata[window]["arguments"]
        for name in common_arguments:
            if args[name] != reference_args[name]:
                raise ValueError(f"{window} differs from p9 for argument {name}")
    return frames, metadata


def checkpoint_metrics(model_path: Path) -> dict[str, float | int]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model_config = checkpoint["model_config"]
    return {
        "model_input_size": int(model_config["patch_size"]),
        "best_epoch": int(checkpoint["best_epoch"]),
        "validation_pr_auc": float(checkpoint["best_val_pr_auc"]),
        "validation_roc_auc": float(checkpoint["best_val_roc_auc"]),
        "validation_ece": float(checkpoint["best_val_ece"]),
    }


def build_summary(
    frames: dict[str, pd.DataFrame], metadata: dict[str, dict], windows: tuple[str, ...]
) -> list[dict]:
    rows = []
    for window in windows:
        frame = frames[window]
        arguments = metadata[window]["arguments"]
        model_path = Path(
            arguments.get("cnn_prefilter_model", arguments.get("model", ""))
        )
        checkpoint = checkpoint_metrics(model_path)
        attempts = int(frame["cnn_rrt_star_attempts"].sum())
        successes = int(frame["cnn_rrt_star_successes"].sum())
        row = {
            "window": window.upper(),
            "context_window_size": int(window.removeprefix("p")),
            "model": str(model_path),
            **checkpoint,
            "n_maps": int(frame["map"].nunique()),
            "n_scenarios": int(len(frame)),
            "attempts": attempts,
            "successes": successes,
            "success_rate": successes / attempts,
        }
        for metric in METRICS:
            values = frame[f"cnn_rrt_star_{metric}"].astype(float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1))
        rows.append(row)
    return rows


def build_tests(
    frames: dict[str, pd.DataFrame], windows: tuple[str, ...],
    pairwise: tuple[tuple[str, str], ...],
    bootstrap_samples: int, seed: int
) -> tuple[list[dict], list[dict]]:
    rng = np.random.RandomState(seed)
    omnibus_rows: list[dict] = []
    paired_rows: list[dict] = []
    map_values: dict[str, dict[str, pd.Series]] = {}

    for metric in METRICS:
        column = f"cnn_rrt_star_{metric}"
        omnibus_mask = np.logical_and.reduce(
            [frames[window][column].notna().to_numpy() for window in windows]
        )
        map_values[metric] = {
            window: (
                frames[window].loc[omnibus_mask, ["map", column]]
                .groupby("map")[column]
                .mean()
                .sort_index()
            )
            for window in windows
        }
        statistic, p_value = friedmanchisquare(
            *(map_values[metric][window].to_numpy() for window in windows)
        )
        omnibus_rows.append(
            {
                "metric": metric,
                "test": "Friedman",
                "n_maps": len(map_values[metric][windows[0]]),
                "n_scenarios": int(omnibus_mask.sum()),
                "statistic": float(statistic),
                "p_value": float(p_value),
            }
        )

        family: list[dict] = []
        for model, reference in pairwise:
            pair_mask = (
                frames[model][column].notna().to_numpy()
                & frames[reference][column].notna().to_numpy()
            )
            pair_maps = frames[model].loc[pair_mask, "map"]
            model_scenarios = frames[model].loc[pair_mask, column].to_numpy(float)
            reference_scenarios = frames[reference].loc[
                pair_mask, column
            ].to_numpy(float)
            model_maps = (
                pd.DataFrame({"map": pair_maps, "value": model_scenarios})
                .groupby("map")["value"]
                .mean()
                .sort_index()
                .to_numpy()
            )
            reference_maps = (
                pd.DataFrame({"map": pair_maps, "value": reference_scenarios})
                .groupby("map")["value"]
                .mean()
                .sort_index()
                .to_numpy()
            )
            differences = model_maps - reference_maps
            nonzero = differences[np.abs(differences) > 1e-12]
            if nonzero.size:
                ranks = rankdata(np.abs(nonzero))
                rank_biserial = float(
                    (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum())
                    / ranks.sum()
                )
                statistic, p_value = wilcoxon(
                    model_maps, reference_maps, method="auto"
                )
            else:
                rank_biserial, statistic, p_value = 0.0, 0.0, 1.0

            relative = np.divide(
                model_scenarios - reference_scenarios,
                reference_scenarios,
                out=np.full_like(model_scenarios, np.nan),
                where=np.abs(reference_scenarios) > 1e-12,
            )
            relative_by_map = (
                pd.DataFrame(
                    {"map": pair_maps, "relative": relative}
                )
                .groupby("map")["relative"]
                .mean()
                .sort_index()
                .to_numpy()
            )
            difference_ci = bootstrap_mean_ci(
                differences, rng, bootstrap_samples
            )
            relative_ci = bootstrap_mean_ci(
                relative_by_map[np.isfinite(relative_by_map)],
                rng,
                bootstrap_samples,
            )
            family.append(
                {
                    "metric": metric,
                    "model": model.upper(),
                    "reference": reference.upper(),
                    "n_maps": len(model_maps),
                    "n_scenarios": int(pair_mask.sum()),
                    "model_mean": float(model_scenarios.mean()),
                    "reference_mean": float(reference_scenarios.mean()),
                    "mean_paired_difference": float(differences.mean()),
                    "difference_ci95_low": difference_ci[0],
                    "difference_ci95_high": difference_ci[1],
                    "mean_paired_relative_change": float(np.nanmean(relative)),
                    "relative_change_ci95_low": relative_ci[0],
                    "relative_change_ci95_high": relative_ci[1],
                    "matched_rank_biserial": rank_biserial,
                    "wilcoxon_statistic": float(statistic),
                    "p_raw": float(p_value),
                }
            )

        adjusted = holm_adjust([row["p_raw"] for row in family])
        for row, p_holm in zip(family, adjusted, strict=True):
            row["p_holm"] = p_holm
        paired_rows.extend(family)
    return omnibus_rows, paired_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path("3D/benchmark_results/paper_final_2026")
    )
    parser.add_argument(
        "--windows", nargs="+", default=list(WINDOWS),
        help="Benchmark suffixes, for example: p3 p6 p9",
    )
    parser.add_argument(
        "--input-stem-template",
        default="patch_size__{window}",
        help=(
            "Input filename stem template. The literal '{window}' is replaced "
            "by each value from --windows (default: patch_size__{window})."
        ),
    )
    parser.add_argument(
        "--reference-window",
        help=(
            "Restrict planned pairwise contrasts to every other window versus "
            "this reference; otherwise all pairwise contrasts are reported."
        ),
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("3D/benchmark_results/patch_size_sensitivity"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    windows = tuple(args.windows)
    if len(windows) < 3 or len(set(windows)) != len(windows):
        raise ValueError("--windows requires at least three unique window labels")
    if args.reference_window and args.reference_window not in windows:
        raise ValueError("--reference-window must also be included in --windows")
    pairwise = (
        tuple(
            (window, args.reference_window)
            for window in windows
            if window != args.reference_window
        )
        if args.reference_window
        else tuple(
            (windows[right], windows[left])
            for left, right in combinations(range(len(windows)), 2)
        )
    )
    if "{window}" not in args.input_stem_template:
        raise ValueError("--input-stem-template must contain '{window}'")
    frames, metadata = load_inputs(args.input_dir, windows, args.input_stem_template)
    summary = build_summary(frames, metadata, windows)
    omnibus, paired = build_tests(
        frames, windows, pairwise, args.bootstrap_samples, args.seed
    )

    write_csv(args.output_prefix.with_name(args.output_prefix.name + "_summary.csv"), summary)
    write_csv(args.output_prefix.with_name(args.output_prefix.name + "_omnibus.csv"), omnibus)
    write_csv(args.output_prefix.with_name(args.output_prefix.name + "_paired.csv"), paired)
    metadata_output = {
        "windows": list(windows),
        "pairs": [list(pair) for pair in pairwise],
        "reference_window": args.reference_window,
        "analysis_unit": "map mean (paired)",
        "scenario_aggregation": "mean over successful repeated runs",
        "multiple_comparisons": (
            f"Holm within each metric across {len(pairwise)} pairwise window comparisons"
        ),
        "bootstrap": {
            "unit": "map",
            "samples": args.bootstrap_samples,
            "seed": args.seed,
        },
    }
    metadata_path = args.output_prefix.with_name(
        args.output_prefix.name + "_metadata.json"
    )
    metadata_path.write_text(
        json.dumps(metadata_output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Patch-size sensitivity summary")
    for row in summary:
        print(
            f"  {row['window']} context: success={row['success_rate']:.1%}, "
            f"energy={row['energy_mean']:.3f}, length={row['length_mean']:.3f}, "
            f"search={row['search_time_mean']:.3f}s, "
            f"CNN inference={row['cnn_inference_time_mean']:.3f}s"
        )
    print("Saved:")
    for suffix in ("summary.csv", "omnibus.csv", "paired.csv", "metadata.json"):
        print(f"  {args.output_prefix}_{suffix}")


if __name__ == "__main__":
    main()

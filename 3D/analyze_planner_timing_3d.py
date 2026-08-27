#!/usr/bin/env python3
"""Summarize detailed CNN-RRT* timing records without mixing nested timers.

Main phases are mutually exclusive and can be added. Hotspot timers are nested
inside those phases and must only be used to identify the expensive primitive.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


MAIN_PHASES = (
    "sampling_time", "main_nearest_search_time", "steer_time",
    "initial_collision_time", "near_search_time", "parent_selection_time",
    "tree_insertion_time", "rewiring_time", "goal_connection_time",
)
HOTSPOTS = (
    "full_feature_build_time", "candidate_generation_time",
    "candidate_nearest_search_time", "candidate_projection_time",
    "candidate_near_search_time", "feature_extraction_time",
    "prefilter_inference_time", "ranker_inference_time",
    "candidate_selection_time", "collision_check_time",
    "energy_evaluation_time", "cost_propagation_time",
)
COUNTERS = (
    "total_steps", "expanded_nodes", "candidate_refill_count",
    "candidate_projection_count", "cnn_inference_calls",
    "collision_check_count", "energy_evaluation_count", "near_node_count",
    "parent_candidate_count", "rewire_candidate_count",
    "successful_rewire_count", "cost_propagation_count",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="One or more benchmark *_runs.csv files")
    parser.add_argument(
        "--labels", nargs="+",
        help="Optional labels corresponding one-to-one with the input files",
    )
    parser.add_argument(
        "--output", default="3D/benchmark_results/planner_timing_breakdown.csv",
        help="Long-format phase output; counters use a sibling *_counters.csv file",
    )
    return parser.parse_args()


def number(row, key):
    try:
        return float(row.get(key, "nan"))
    except (TypeError, ValueError):
        return float("nan")


def stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"mean": np.nan, "median": np.nan, "std": np.nan, "p95": np.nan}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "p95": float(np.percentile(values, 95)),
    }


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    paths = [Path(item).resolve() for item in args.inputs]
    labels = args.labels or [path.parent.name for path in paths]
    if len(labels) != len(paths):
        raise ValueError("--labels must contain exactly one label per input file")

    phase_rows = []
    counter_rows = []
    console = []
    for label, path in zip(labels, paths, strict=True):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            records = list(csv.DictReader(stream))
        if not records:
            raise ValueError(f"No records in {path}")
        missing = [name for name in MAIN_PHASES + HOTSPOTS if name not in records[0]]
        if missing:
            raise ValueError(
                f"{path} has no detailed timing columns ({', '.join(missing[:4])}...). "
                "Rerun with --cnn-detailed-timing."
            )
        search = np.asarray([number(row, "search_time") for row in records])
        total = np.asarray([number(row, "total_time") for row in records])
        main_matrix = np.asarray([
            [number(row, phase) for phase in MAIN_PHASES] for row in records
        ])
        residual = search - np.nansum(main_matrix, axis=1)
        series = {
            "init_time": np.asarray([number(row, "init_time") for row in records]),
            **{
                phase: np.asarray([number(row, phase) for row in records])
                for phase in MAIN_PHASES
            },
            "unaccounted_search_time": residual,
        }
        for phase, values in series.items():
            summary = stats(values)
            phase_rows.append({
                "label": label, "kind": "main", "component": phase,
                "n": len(records), **summary,
                "pct_search": 100.0 * summary["mean"] / np.nanmean(search),
                "pct_total": 100.0 * summary["mean"] / np.nanmean(total),
                "source": str(path),
            })
        for phase in HOTSPOTS:
            values = [number(row, phase) for row in records]
            summary = stats(values)
            phase_rows.append({
                "label": label, "kind": "nested_hotspot", "component": phase,
                "n": len(records), **summary,
                "pct_search": 100.0 * summary["mean"] / np.nanmean(search),
                "pct_total": 100.0 * summary["mean"] / np.nanmean(total),
                "source": str(path),
            })
        for counter in COUNTERS:
            summary = stats([number(row, counter) for row in records])
            counter_rows.append({
                "label": label, "counter": counter, "n": len(records), **summary,
                "source": str(path),
            })
        ranked = sorted(
            ((name, stats([number(row, name) for row in records])["mean"]) for name in HOTSPOTS),
            key=lambda item: item[1], reverse=True,
        )
        console.append((label, len(records), float(np.nanmean(total)), float(np.nanmean(search)), ranked[:5]))

    output = Path(args.output).resolve()
    counter_output = output.with_name(f"{output.stem}_counters{output.suffix}")
    write_rows(output, phase_rows)
    write_rows(counter_output, counter_rows)
    for label, n, total_mean, search_mean, ranked in console:
        print(f"{label}: n={n}, total={total_mean:.3f}s, search={search_mean:.3f}s")
        for name, value in ranked:
            print(f"  {name}: {value:.3f}s ({100.0 * value / search_mean:.1f}% of search)")
    print(f"Saved: {output}")
    print(f"Saved: {counter_output}")


if __name__ == "__main__":
    main()

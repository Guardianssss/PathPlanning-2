"""Shared cohort construction for manuscript result scripts."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "3D"))
from final_cnn_rrt_star_config import assert_final_metadata  # noqa: E402


FIXED_BUDGETS = (300, 600, 1000)
FIXED_BUDGET_PLANNERS = (
    "informed_rrt_star",
    "rrt_sharp",
    "vfrrt",
    "wind_cone_rrt_star",
    "cnn_rrt_star",
)
RUN_KEY = ("map", "wind", "scenario", "run", "seed")
SCENARIO_KEY = ("map", "wind", "scenario")


def validate_final_result_metadata(
    metadata_path: Path, *, allow_rate_override: bool = False,
) -> dict:
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert_final_metadata(metadata, allow_rate_override=allow_rate_override)
    return metadata


def reused_energy_astar_fixed_budget_summary(
    result_dir: Path, energy_astar_result_dir: Path | None = None,
) -> pd.DataFrame:
    """Return the full-protocol b1000 Energy A* reference and sampling planners.

    The historical function name is retained for callers, but no result is
    reused: Energy A* and all sampling planners must come from the same current
    270-scene experiment bundle.
    """
    del energy_astar_result_dir
    stem = "fixed_budget__b1000"
    summary_path = result_dir / f"{stem}_summary.csv"
    metadata_path = result_dir / f"{stem}_metadata.json"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    metadata = validate_final_result_metadata(metadata_path)
    arguments = metadata.get("arguments", {})
    if arguments.get("one_wind_per_map"):
        raise ValueError("b1000 must use all three wind speeds")
    if tuple(arguments.get("wind_speeds") or ()) != (2, 5, 8):
        raise ValueError("b1000 wind_speeds must be [2, 5, 8]")
    summary = pd.read_csv(summary_path).set_index("planner", drop=False)
    required = {"energy_astar", *FIXED_BUDGET_PLANNERS}
    missing = required - set(summary.index)
    if missing:
        raise ValueError(f"Current b1000 summary is missing planners: {sorted(missing)}")
    if int(summary.loc["energy_astar", "attempts"]) != 270:
        raise ValueError("Energy A* must contain one run for each of 270 scenes")
    for planner in FIXED_BUDGET_PLANNERS:
        if int(summary.loc[planner, "attempts"]) != 810:
            raise ValueError(f"{planner} must contain 810 b1000 runs")
    return summary.loc[["energy_astar", *FIXED_BUDGET_PLANNERS]].copy()


def reused_energy_astar_fixed_budget_common_scenarios(
    result_dir: Path, energy_astar_result_dir: Path | None = None,
) -> pd.DataFrame:
    """Return equal-cohort mean energy for current full-protocol b1000 planners."""
    del energy_astar_result_dir
    reused_energy_astar_fixed_budget_summary(
        result_dir
    )
    runs = pd.read_csv(result_dir / "fixed_budget__b1000_runs.csv")
    planners = ("energy_astar", *FIXED_BUDGET_PLANNERS)
    scenario_means: dict[str, pd.DataFrame] = {}
    common: set[tuple] | None = None
    for planner in planners:
        successful = runs.loc[
            runs["planner"].eq(planner) & _success_mask(runs)
        ].copy()
        grouped = (
            successful.groupby(list(SCENARIO_KEY), as_index=False, sort=False)["energy"]
            .mean()
        )
        keys = set(grouped.loc[:, SCENARIO_KEY].itertuples(index=False, name=None))
        common = keys if common is None else common & keys
        scenario_means[planner] = grouped
    if not common:
        raise ValueError("No scenarios jointly succeeded for Energy A* and b1000 planners")
    rows = []
    for planner in planners:
        frame = scenario_means[planner]
        keys = frame.loc[:, SCENARIO_KEY].apply(tuple, axis=1)
        cohort = frame.loc[keys.isin(common)]
        if len(cohort) != len(common):
            raise ValueError(f"Incomplete optimality common cohort for {planner}")
        rows.append({
            "planner": planner,
            "n_scenarios": len(common),
            "energy_mean": float(cohort["energy"].mean()),
        })
    return pd.DataFrame(rows).set_index("planner", drop=False)


def _success_mask(frame: pd.DataFrame) -> pd.Series:
    return frame["success"].astype(str).str.lower().eq("true")


def fixed_budget_common_success_runs(
    result_dir: Path,
) -> tuple[dict[tuple[int, str], pd.DataFrame], dict[str, int]]:
    """Return per-planner runs that succeeded at every fixed budget.

    Success rates must still be calculated from the complete attempt set.  This
    cohort is only for paired energy trajectories across iteration budgets.
    """
    frames = {}
    for budget in FIXED_BUDGETS:
        metadata = validate_final_result_metadata(
            result_dir / f"fixed_budget__b{budget}_metadata.json"
        )
        arguments = metadata.get("arguments", {})
        if (
            bool(arguments.get("one_wind_per_map"))
            or tuple(arguments.get("wind_speeds") or ()) != (2, 5, 8)
            or int(arguments.get("num_maps", -1)) != 30
            or int(arguments.get("pairs_per_map", -1)) != 3
            or int(arguments.get("runs", -1)) != 3
        ):
            raise ValueError(f"fixed_budget__b{budget} protocol is not 270/810")
        frames[budget] = pd.read_csv(
            result_dir / f"fixed_budget__b{budget}_runs.csv"
        )
    cohorts: dict[tuple[int, str], pd.DataFrame] = {}
    counts: dict[str, int] = {}
    for planner in FIXED_BUDGET_PLANNERS:
        common: set[tuple] | None = None
        for frame in frames.values():
            planner_runs = frame.loc[frame["planner"].eq(planner)]
            if planner_runs.duplicated(list(RUN_KEY)).any():
                raise ValueError(f"Duplicate fixed-budget run keys for {planner}")
            successful = planner_runs.loc[_success_mask(planner_runs)]
            keys = set(successful.loc[:, RUN_KEY].itertuples(index=False, name=None))
            common = keys if common is None else common & keys
        if not common:
            raise ValueError(f"No runs succeeded at every budget for {planner}")
        counts[planner] = len(common)
        for budget, frame in frames.items():
            planner_runs = frame.loc[frame["planner"].eq(planner)].copy()
            keys = planner_runs.loc[:, RUN_KEY].apply(tuple, axis=1)
            cohort = planner_runs.loc[keys.isin(common)].copy()
            if len(cohort) != len(common) or not _success_mask(cohort).all():
                raise ValueError(f"Incomplete common-success cohort for {planner}/{budget}")
            cohorts[(budget, planner)] = cohort
    return cohorts, counts

"""Shared cohort construction for manuscript result scripts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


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


def reused_energy_astar_fixed_budget_summary(result_dir: Path) -> pd.DataFrame:
    """Combine the unchanged deterministic Energy A* reference with new b1000 data.

    Energy A* is reused from the completed optimality run.  The five sampling
    planners come from the current fixed-budget b1000 run, avoiding a duplicate
    1,000-iteration planner benchmark.  Protocol fields are checked before the
    two sources are combined.
    """
    old_stem = "optimality__energy_bound"
    new_stem = "fixed_budget__b1000"
    old_summary_path = result_dir / f"{old_stem}_summary.csv"
    new_summary_path = result_dir / f"{new_stem}_summary.csv"
    old_metadata_path = result_dir / f"{old_stem}_metadata.json"
    new_metadata_path = result_dir / f"{new_stem}_metadata.json"
    for path in (
        old_summary_path, new_summary_path, old_metadata_path, new_metadata_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    old_metadata = json.loads(old_metadata_path.read_text(encoding="utf-8"))
    new_metadata = json.loads(new_metadata_path.read_text(encoding="utf-8"))
    old_args = old_metadata.get("arguments", {})
    new_args = new_metadata.get("arguments", {})
    protocol_fields = (
        "map_list", "one_wind_per_map", "num_maps", "pairs_per_map",
        "sample_steps", "stop_policy", "seed",
    )
    mismatches = {
        field: (old_args.get(field), new_args.get(field))
        for field in protocol_fields
        if old_args.get(field) != new_args.get(field)
    }
    if mismatches:
        raise ValueError(f"Energy A*/b1000 protocol mismatch: {mismatches}")

    old_summary = pd.read_csv(old_summary_path).set_index("planner", drop=False)
    new_summary = pd.read_csv(new_summary_path).set_index("planner", drop=False)
    if "energy_astar" not in old_summary.index:
        raise ValueError("Completed optimality summary has no Energy A* row")
    energy_astar = old_summary.loc[["energy_astar"]].copy()
    if (
        int(energy_astar.iloc[0]["attempts"]) != 90
        or int(energy_astar.iloc[0]["successes"]) != 90
    ):
        raise ValueError("Reusable Energy A* reference is not complete (expected 90/90)")
    missing = set(FIXED_BUDGET_PLANNERS) - set(new_summary.index)
    if missing:
        raise ValueError(f"Current b1000 summary is missing planners: {sorted(missing)}")
    sampling = new_summary.loc[list(FIXED_BUDGET_PLANNERS)].copy()
    return pd.concat([energy_astar, sampling], axis=0)


def reused_energy_astar_fixed_budget_common_scenarios(
    result_dir: Path,
) -> pd.DataFrame:
    """Return equal-cohort mean energy for Energy A* and current b1000 planners."""
    reused_energy_astar_fixed_budget_summary(result_dir)
    old_runs = pd.read_csv(result_dir / "optimality__energy_bound_runs.csv")
    new_runs = pd.read_csv(result_dir / "fixed_budget__b1000_runs.csv")
    planners = ("energy_astar", *FIXED_BUDGET_PLANNERS)
    scenario_means: dict[str, pd.DataFrame] = {}
    common: set[tuple] | None = None
    for planner in planners:
        source = old_runs if planner == "energy_astar" else new_runs
        successful = source.loc[
            source["planner"].eq(planner) & _success_mask(source)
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
    frames = {
        budget: pd.read_csv(result_dir / f"fixed_budget__b{budget}_runs.csv")
        for budget in FIXED_BUDGETS
    }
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

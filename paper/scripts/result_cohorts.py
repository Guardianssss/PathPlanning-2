"""Shared cohort construction for manuscript result scripts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


FIXED_BUDGETS = (300, 600, 1000)
FIXED_BUDGET_PLANNERS = (
    "energy_rrt_star",
    "energy_frontier_rrt_star",
    "wind_cone_rrt_star",
    "cnn_rrt_star",
)
RUN_KEY = ("map", "wind", "scenario", "run", "seed")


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

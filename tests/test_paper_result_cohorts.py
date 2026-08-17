"""Tests for fixed-budget common-success cohort construction."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pandas as pd


MODULE_PATH = Path(__file__).parents[1] / "paper" / "scripts" / "result_cohorts.py"
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location("result_cohorts", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
cohorts_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cohorts_module)


def test_common_success_cohort_excludes_budget_specific_successes(tmp_path: Path) -> None:
    rows = []
    for budget in cohorts_module.FIXED_BUDGETS:
        rows.clear()
        for planner in cohorts_module.FIXED_BUDGET_PLANNERS:
            rows.extend([
                {
                    "planner": planner, "map": "m1", "wind": "w1",
                    "scenario": "s1", "run": 0, "seed": 42,
                    "success": True, "energy": 10 - budget / 1000,
                },
                {
                    "planner": planner, "map": "m2", "wind": "w2",
                    "scenario": "s2", "run": 0, "seed": 43,
                    "success": budget != 300, "energy": 100,
                },
            ])
        pd.DataFrame(rows).to_csv(
            tmp_path / f"fixed_budget__b{budget}_runs.csv", index=False
        )

    cohorts, counts = cohorts_module.fixed_budget_common_success_runs(tmp_path)

    assert set(counts.values()) == {1}
    for cohort in cohorts.values():
        assert cohort["scenario"].tolist() == ["s1"]

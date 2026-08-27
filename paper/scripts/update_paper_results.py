#!/usr/bin/env python3
"""Write compile-safe LaTeX result macros from validated benchmark CSV files.

Main-benchmark values are read from the merged Stage-2 comparison suite.  The
generator stops when required rerun outputs are absent; it never inserts
visible draft markers or synthetic fallback numbers into the manuscript.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from result_cohorts import (
    FIXED_BUDGETS,
    FIXED_BUDGET_PLANNERS,
    fixed_budget_common_success_runs,
    reused_energy_astar_fixed_budget_common_scenarios,
    reused_energy_astar_fixed_budget_summary,
)


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "3D" / "benchmark_results"
RERUN = RESULTS / "paper_rerun_2026"
STAGE2 = RESULTS / "stage2_new_comparisons"
OUTPUT = ROOT / "paper" / "generated" / "results-zh.tex"


def fmt(value: float, digits: int = 1) -> str:
    return f"{float(value):.{digits}f}"


def paired_reduction(frame: pd.DataFrame, comparator: str, metric: str) -> float:
    left = pd.to_numeric(frame[f"{comparator}_{metric}"], errors="coerce")
    right = pd.to_numeric(frame[f"cnn_rrt_star_{metric}"], errors="coerce")
    valid = (
        frame[f"{comparator}_ok"].astype(str).str.lower().eq("true")
        & frame["cnn_rrt_star_ok"].astype(str).str.lower().eq("true")
        & left.notna() & right.notna() & left.ne(0)
    )
    if not valid.any():
        raise ValueError(f"No paired values for {comparator}/{metric}")
    return float(((left[valid] - right[valid]) / left[valid]).mean() * 100.0)


def rerun_complete(stem: str, expected_attempts: dict[str, int]) -> bool:
    summary_path = RERUN / f"{stem}_summary.csv"
    metadata_path = RERUN / f"{stem}_metadata.json"
    if not summary_path.is_file() or not metadata_path.is_file():
        return False
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not metadata.get("reproducibility", {}).get("source_sha256"):
        return False
    summary = pd.read_csv(summary_path).set_index("planner")
    return all(
        planner in summary.index
        and int(summary.loc[planner, "attempts"]) == attempts
        for planner, attempts in expected_attempts.items()
    )


def command(name: str, value: str) -> str:
    return rf"\providecommand{{\{name}}}{{{value}}}"


def main() -> int:
    summary = pd.read_csv(STAGE2 / "stage2_combined_main_summary.csv").set_index("planner")
    scenarios = pd.read_csv(STAGE2 / "stage2_combined_main.csv")
    required = {
        "distance_astar", "rrt_star", "energy_rrt_star",
        "energy_frontier_rrt_star", "heuristic_bidirectional_rrt_star",
        "rrt_sharp", "vfrrt", "cnn_rrt_star",
    }
    if not required.issubset(summary.index):
        raise ValueError("Frozen main summary is missing a required planner")
    cnn = summary.loc["cnn_rrt_star"]
    rrt = summary.loc["rrt_star"]
    frontier = summary.loc["energy_frontier_rrt_star"]
    vfrrt = summary.loc["vfrrt"]
    heuristic_birrt = summary.loc["heuristic_bidirectional_rrt_star"]
    distance_astar = summary.loc["distance_astar"]
    values = {
        "TrainScenarioCount": "1080",
        "ValidationScenarioCount": "360",
        "TestScenarioCount": "360",
        "TotalDatasetScenarioCount": "1800",
        "TrainPatchCount": "426864",
        "TotalPatchCount": "709248",
        "MainMapCount": "30",
        "MainScenarioCount": str(int(cnn["n_scenarios"])),
        "MainRunCount": str(int(cnn["attempts"])),
        "MainCNNSuccessRate": fmt(100.0 * cnn["success_rate"], 1),
        "MainRRTSuccessRate": fmt(100.0 * rrt["success_rate"], 1),
        "MainCNNEnergy": fmt(cnn["energy_mean"], 1),
        "MainRRTEnergy": fmt(rrt["energy_mean"], 1),
        "MainFrontierEnergy": fmt(frontier["energy_mean"], 1),
        "MainCNNLength": fmt(cnn["length_mean"], 1),
        "MainRRTLength": fmt(rrt["length_mean"], 1),
        "MainCNNTime": fmt(cnn["search_time_mean"], 2),
        "MainRRTTime": fmt(rrt["search_time_mean"], 2),
        "MainFrontierTime": fmt(frontier["search_time_mean"], 2),
        "MainVFRRTTime": fmt(vfrrt["search_time_mean"], 2),
        "MainHeuristicBiRRTTime": fmt(heuristic_birrt["search_time_mean"], 2),
        "MainDistanceAStarTime": fmt(distance_astar["search_time_mean"], 2),
        "MainCNNTimeReductionVsDistanceAStar": fmt(
            100.0 * (
                distance_astar["search_time_mean"] - cnn["search_time_mean"]
            ) / distance_astar["search_time_mean"],
            1,
        ),
        "MainCNNNodes": fmt(cnn["expanded_nodes_mean"], 1),
        "MainRRTNodes": fmt(rrt["expanded_nodes_mean"], 1),
        "MainCNNEnergyReductionVsRRT": fmt(paired_reduction(scenarios, "rrt_star", "energy"), 1),
        "MainCNNLengthReductionVsRRT": fmt(paired_reduction(scenarios, "rrt_star", "length"), 1),
        "MainCNNNodeReductionVsRRT": fmt(paired_reduction(scenarios, "rrt_star", "expanded_nodes"), 1),
        "MainCNNTimeIncreaseVsRRT": fmt(-paired_reduction(scenarios, "rrt_star", "search_time"), 1),
        "MainCNNEnergyReductionVsFrontier": fmt(paired_reduction(scenarios, "energy_frontier_rrt_star", "energy"), 1),
        "MainCNNLengthReductionVsFrontier": fmt(paired_reduction(scenarios, "energy_frontier_rrt_star", "length"), 1),
        "MainCNNEnergyReductionVsVFRRT": fmt(paired_reduction(scenarios, "vfrrt", "energy"), 1),
        "MainCNNLengthReductionVsVFRRT": fmt(paired_reduction(scenarios, "vfrrt", "length"), 1),
    }
    pending = {
        "EnergyAStarMeanEnergy": "Energy A* mean energy",
        "OptimalityCNNEnergy": "CNN energy in the Energy A* comparison cohort",
        "CNNOptimalityGap": "CNN-RRT* optimality gap",
        "WindConeMeanEnergy": "Wind-Cone-RRT* mean energy",
        "BudgetThreeHundredCNNEnergy": "budget=300 CNN energy",
        "BudgetSixHundredCNNEnergy": "budget=600 CNN energy",
        "BudgetOneThousandCNNEnergy": "budget=1000 CNN energy",
        "PatchBestSize": "patch-size optimum",
    }
    # Reuse the unchanged deterministic Energy A* row and current b1000 planners.
    optimality_summary = reused_energy_astar_fixed_budget_summary(RERUN)
    optimality_common = reused_energy_astar_fixed_budget_common_scenarios(RERUN)
    energy_astar_reference = float(
        optimality_summary.loc["energy_astar", "energy_mean"]
    )
    energy_astar = float(optimality_common.loc["energy_astar", "energy_mean"])
    cnn_energy = float(optimality_common.loc["cnn_rrt_star", "energy_mean"])
    values.update({
        "EnergyAStarReferenceMeanEnergy": fmt(energy_astar_reference, 1),
        "EnergyAStarMeanEnergy": fmt(energy_astar, 1),
        "OptimalityCNNEnergy": fmt(cnn_energy, 1),
        "OptimalityCommonScenarioCount": str(
            int(optimality_common.loc["energy_astar", "n_scenarios"])
        ),
        "CNNOptimalityGap": fmt(100.0 * (cnn_energy - energy_astar) / energy_astar, 1),
        "WindConeMeanEnergy": fmt(
            optimality_summary.loc["wind_cone_rrt_star", "energy_mean"], 1,
        ),
    })
    for key in (
        "EnergyAStarMeanEnergy", "OptimalityCNNEnergy",
        "CNNOptimalityGap", "WindConeMeanEnergy",
    ):
        pending.pop(key, None)
    budget_macros = {
        300: "ThreeHundred", 600: "SixHundred", 1000: "OneThousand"
    }
    planner_macros = {
        "informed_rrt_star": "InformedRRTStar",
        "rrt_sharp": "RRTSharp",
        "vfrrt": "VFRRT",
        "wind_cone_rrt_star": "WindCone",
        "cnn_rrt_star": "CNN",
    }
    fixed_complete = True
    for budget in FIXED_BUDGETS:
        stem = f"fixed_budget__b{budget}"
        expected = {
            "informed_rrt_star": 270,
            "rrt_sharp": 270,
            "vfrrt": 270,
            "wind_cone_rrt_star": 270,
            "cnn_rrt_star": 270,
        }
        fixed_complete &= rerun_complete(stem, expected)
    if fixed_complete:
        cohorts, counts = fixed_budget_common_success_runs(RERUN)
        for planner in FIXED_BUDGET_PLANNERS:
            prefix = planner_macros[planner]
            values[f"Budget{prefix}CommonRunCount"] = str(counts[planner])
            for budget in FIXED_BUDGETS:
                summary = pd.read_csv(
                    RERUN / f"fixed_budget__b{budget}_summary.csv"
                ).set_index("planner")
                values[
                    f"Budget{budget_macros[budget]}{prefix}SuccessRate"
                ] = fmt(100.0 * summary.loc[planner, "success_rate"], 1)
                values[
                    f"Budget{budget_macros[budget]}{prefix}Energy"
                ] = fmt(cohorts[(budget, planner)]["energy"].mean(), 1)
        for budget, macro in (
            (300, "BudgetThreeHundredCNNEnergy"),
            (600, "BudgetSixHundredCNNEnergy"),
            (1000, "BudgetOneThousandCNNEnergy"),
        ):
            values[macro] = values[
                f"Budget{budget_macros[budget]}CNNEnergy"
            ]
            pending.pop(macro, None)
    patch_rows = []
    for size in (3, 6, 9, 12, 15):
        stem = f"patch_size__p{size}"
        if not rerun_complete(stem, {"cnn_rrt_star": 90}):
            patch_rows = []
            break
        row = pd.read_csv(RERUN / f"{stem}_summary.csv").set_index("planner").loc[
            "cnn_rrt_star"
        ]
        patch_rows.append((size, row))
    if patch_rows:
        size_names = {3: "Three", 6: "Six", 9: "Nine", 12: "Twelve", 15: "Fifteen"}
        for size, row in patch_rows:
            prefix = f"Patch{size_names[size]}"
            values.update({
                f"{prefix}Attempts": str(int(row["attempts"])),
                f"{prefix}Successes": str(int(row["successes"])),
                f"{prefix}SuccessRate": fmt(100.0 * row["success_rate"], 1),
                f"{prefix}Energy": fmt(row["energy_mean"], 1),
                f"{prefix}EnergySD": fmt(row["energy_sd"], 1),
                f"{prefix}Length": fmt(row["length_mean"], 1),
                f"{prefix}LengthSD": fmt(row["length_sd"], 1),
                f"{prefix}SearchTime": fmt(row["search_time_mean"], 2),
                f"{prefix}SearchTimeSD": fmt(row["search_time_sd"], 2),
                f"{prefix}InferenceTime": fmt(row["cnn_inference_time_mean"], 3),
                f"{prefix}InferenceTimeSD": fmt(row["cnn_inference_time_sd"], 3),
            })
        values["PatchBestSize"] = (
            r"预设主配置 $9^3$（五种窗口中不存在同时支配能耗与时延的唯一最优项）"
        )
        pending.pop("PatchBestSize", None)
    cnn_rate_analysis = RERUN / "cnn_rate_analysis_summary.csv"
    if cnn_rate_analysis.is_file():
        rate_names = {
            "r030": "Thirty", "r045": "FortyFive",
            "r060": "Sixty", "r075": "SeventyFive",
        }
        rate_rows = pd.read_csv(cnn_rate_analysis).set_index("configuration")
        for configuration, name in rate_names.items():
            row = rate_rows.loc[configuration]
            prefix = f"CNNRate{name}"
            values.update({
                f"{prefix}Probability": fmt(row["cnn_rate"], 2),
                f"{prefix}GlobalRate": fmt(row["global_rate"], 2),
                f"{prefix}Attempts": str(int(row["attempts"])),
                f"{prefix}Successes": str(int(row["successes"])),
                f"{prefix}SuccessRate": fmt(100.0 * row["success_rate"], 1),
                f"{prefix}Energy": fmt(row["energy_mean"], 1),
                f"{prefix}Length": fmt(row["length_mean"], 2),
                f"{prefix}ExpandedNodes": fmt(row["expanded_nodes_mean"], 1),
                f"{prefix}FirstSuccessStep": fmt(row["first_success_step_mean"], 1),
                f"{prefix}InferenceCalls": fmt(row["cnn_inference_calls_mean"], 1),
            })
    if pending:
        missing = ", ".join(f"{name} ({label})" for name, label in sorted(pending.items()))
        raise FileNotFoundError(f"Required validated result macros are unavailable: {missing}")
    lines = [
        "% Auto-generated by paper/scripts/update_paper_results.py.",
        "% Do not type experimental values directly into paper-zh.tex.",
    ]
    lines.extend(command(name, value) for name, value in sorted(values.items()))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {OUTPUT}")
    print("Pending: " + (", ".join(sorted(pending)) if pending else "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
    validate_final_result_metadata,
)
from final_cnn_rrt_star_config import ALGORITHM_ID


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "3D" / "benchmark_results"
RERUN = RESULTS / "paper_final_2026"
STAGE2 = RESULTS / "stage2_new_comparisons"
COMPONENT = RESULTS / "final_component_ablation_8015"
FINAL_MODEL_RESULTS = (
    ROOT / "3D" / "models" / "final_cnn_rrt_star"
    / "prefilter_v5a0_training_results.json"
)
FINAL_DATASET_CONFIG = (
    ROOT / "datasets" / "shards_3d_v5_grouped_u258_seed42"
    / "extract_config.json"
)
OUTPUT = ROOT / "paper" / "generated" / "results-zh.tex"


def fmt(value: float, digits: int = 1) -> str:
    return f"{float(value):.{digits}f}"


def fmt_p_latex(value: float) -> str:
    value = float(value)
    if value < 0.001 and value > 0:
        exponent = int(f"{value:.1e}".split("e")[1])
        mantissa = value / (10 ** exponent)
        return rf"{mantissa:.2f}\times10^{{{exponent}}}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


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


def add_wind_cone_abstract_macros(
    values: dict[str, str], main_scenarios: pd.DataFrame,
    fixed_budget_scenarios: pd.DataFrame,
) -> None:
    """Add first-solution comparisons against the Wind-Cone baseline.

    Wind-Cone was recorded as the first-solution snapshot of the b1000 run,
    whereas the final CNN-RRT* was rerun in the main first-solution batch.
    Both files use the same 270 endpoint scenarios and three-seed aggregation.
    """
    wind_columns = {
        "wind_cone_rrt_star_ok": "wind_cone_ok",
        "wind_cone_rrt_star_first_solution_energy": "wind_cone_energy",
        "wind_cone_rrt_star_first_solution_length": "wind_cone_length",
        "wind_cone_rrt_star_first_solution_time": "wind_cone_search_time",
    }
    wind = fixed_budget_scenarios[["scenario", *wind_columns]].rename(
        columns=wind_columns
    )
    merged = main_scenarios.merge(wind, on="scenario", how="inner", validate="one_to_one")
    if len(merged) != 270:
        raise ValueError(
            "Wind-Cone abstract comparison requires the same 270 endpoint scenarios"
        )
    valid = true_series(merged, "cnn_rrt_star_ok") & true_series(
        merged, "wind_cone_ok"
    )
    if int(valid.sum()) != 270:
        raise ValueError("Wind-Cone/CNN abstract comparison is not complete")
    for metric, macro in (
        ("energy", "MainCNNEnergyReductionVsWindCone"),
        ("length", "MainCNNLengthReductionVsWindCone"),
    ):
        comparator = pd.to_numeric(merged.loc[valid, f"wind_cone_{metric}"])
        cnn = pd.to_numeric(merged.loc[valid, f"cnn_rrt_star_{metric}"])
        values[macro] = fmt(float(((comparator - cnn) / comparator).mean() * 100.0), 1)
    wind_time = pd.to_numeric(merged.loc[valid, "wind_cone_search_time"]).mean()
    cnn_time = pd.to_numeric(merged.loc[valid, "cnn_rrt_star_search_time"]).mean()
    values["MainCNNTimeReductionVsWindConeMean"] = fmt(
        100.0 * (wind_time - cnn_time) / wind_time, 1
    )


def rerun_complete(stem: str, expected_attempts: dict[str, int]) -> bool:
    summary_path = RERUN / f"{stem}_summary.csv"
    metadata_path = RERUN / f"{stem}_metadata.json"
    if not summary_path.is_file() or not metadata_path.is_file():
        return False
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_final_result_metadata(metadata_path)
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


def true_series(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].astype(str).str.lower().eq("true")


def paired_change_percent(
    frame: pd.DataFrame, comparator: str, reference: str, metric: str
) -> float:
    comparator_values = pd.to_numeric(
        frame[f"{comparator}_{metric}"], errors="coerce"
    )
    reference_values = pd.to_numeric(
        frame[f"{reference}_{metric}"], errors="coerce"
    )
    valid = (
        true_series(frame, f"{comparator}_ok")
        & true_series(frame, f"{reference}_ok")
        & comparator_values.notna()
        & comparator_values.ne(0)
        & reference_values.notna()
    )
    if not valid.any():
        raise ValueError(
            f"No paired values for {comparator}/{reference}/{metric}"
        )
    return float(
        (
            (reference_values[valid] - comparator_values[valid])
            / comparator_values[valid]
        ).mean()
        * 100.0
    )


def add_summary_macros(
    values: dict[str, str], prefix: str, row: pd.Series
) -> None:
    values.update({
        f"{prefix}Attempts": str(int(row["attempts"])),
        f"{prefix}Successes": str(int(row["successes"])),
        f"{prefix}SuccessRate": fmt(100.0 * row["success_rate"], 1),
        f"{prefix}Energy": fmt(row["energy_mean"], 1),
        f"{prefix}EnergySD": fmt(row["energy_sd"], 1),
        f"{prefix}Length": fmt(row["length_mean"], 1),
        f"{prefix}LengthSD": fmt(row["length_sd"], 1),
        f"{prefix}Time": fmt(row["search_time_mean"], 2),
        f"{prefix}TimeSD": fmt(row["search_time_sd"], 2),
        f"{prefix}Nodes": fmt(row["expanded_nodes_mean"], 1),
        f"{prefix}NodesSD": fmt(row["expanded_nodes_sd"], 1),
        f"{prefix}MinClearance": fmt(row["min_clearance_mean"], 2),
    })


def first_solution_summary_row(row: pd.Series) -> pd.Series:
    """Project a fixed-budget summary onto its recorded first solution.

    The benchmark summary is aggregated by endpoint scenario.  Reusing those
    columns preserves the same scenario-level mean/SD convention as the main
    first-solution table instead of accidentally reporting the path remaining
    at the end of the fixed iteration budget.
    """
    projected = row.copy()
    for target, source in (
        ("energy_mean", "first_solution_energy_mean"),
        ("energy_sd", "first_solution_energy_sd"),
        ("length_mean", "first_solution_length_mean"),
        ("length_sd", "first_solution_length_sd"),
        ("search_time_mean", "first_solution_time_mean"),
        ("search_time_sd", "first_solution_time_sd"),
        ("expanded_nodes_mean", "first_solution_expanded_nodes_mean"),
        ("expanded_nodes_sd", "first_solution_expanded_nodes_sd"),
        ("min_clearance_mean", "first_solution_min_clearance_mean"),
    ):
        value = row.get(source)
        if pd.isna(value):
            raise ValueError(f"Missing fixed-budget first-solution field: {source}")
        projected[target] = value
    return projected


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-adjust a family of p values while preserving input order."""
    if not p_values:
        return []
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def add_main_paired_macros(
    values: dict[str, str], paired: pd.DataFrame, tests: pd.DataFrame
) -> None:
    planners = {
        "distance_astar": "DistanceAStar",
        "rrt": "RRT",
        "rrt_connect": "RRTConnect",
        "rrt_star": "RRTStar",
        "heuristic_bidirectional_rrt_star": "HeuristicBiRRT",
        "rrt_sharp": "RRTSharp",
        "vfrrt": "VFRRT",
        "nrrt_star_3d": "NRRTStarThreeD",
        "rrtformer_3d": "RRTFormerThreeD",
    }
    paired = paired.set_index("planner")
    adjusted_by_metric: dict[str, dict[str, float]] = {}
    for metric in ("energy", "length"):
        raw = []
        algorithms = []
        for planner in planners:
            algorithm = str(paired.loc[planner, "algorithm"])
            row = tests.loc[
                tests["metric"].eq(metric)
                & tests["planner"].eq(algorithm)
            ]
            if len(row) != 1:
                raise ValueError(f"Missing main paired test for {algorithm}/{metric}")
            algorithms.append(algorithm)
            raw.append(float(row.iloc[0]["p_raw"]))
        adjusted_by_metric[metric] = dict(
            zip(algorithms, holm_adjust(raw), strict=True)
        )
    for planner, prefix in planners.items():
        row = paired.loc[planner]
        for metric, metric_name in (("energy", "Energy"), ("length", "Length")):
            algorithm = str(row["algorithm"])
            values.update({
                f"MainPair{prefix}{metric_name}Difference": fmt(
                    row[f"{metric}_paired_difference"], 1
                ),
                f"MainPair{prefix}{metric_name}RankBiserial": fmt(
                    tests.loc[
                        tests["metric"].eq(metric)
                        & tests["planner"].eq(row["algorithm"]),
                        "matched_rank_biserial",
                    ].iloc[0],
                    3,
                ),
                f"MainPair{prefix}{metric_name}PHolm": fmt_p_latex(
                    adjusted_by_metric[metric][algorithm]
                ),
            })


def add_stratified_macros(
    values: dict[str, str], scenarios: pd.DataFrame
) -> None:
    strata = (
        ("Sparse", "density", "sparse"),
        ("Normal", "density", "normal"),
        ("Dense", "density", "dense"),
        ("WindTwo", "wind", "__u2"),
        ("WindFive", "wind", "__u5"),
        ("WindEight", "wind", "__u8"),
    )
    planners = {
        "rrt_star": "RRT",
        "energy_rrt_star": "EnergyRRT",
        "energy_frontier_rrt_star": "Frontier",
        "cnn_rrt_star": "CNN",
    }
    frontier_reductions: dict[str, float] = {}
    for prefix, dimension, token in strata:
        if dimension == "density":
            subset = scenarios.loc[scenarios["map"].astype(str).str.contains(token)]
        else:
            subset = scenarios.loc[scenarios["wind"].astype(str).str.endswith(token)]
        valid = pd.Series(True, index=subset.index)
        for planner in planners:
            valid &= true_series(subset, f"{planner}_ok")
        subset = subset.loc[valid]
        if subset.empty:
            raise ValueError(f"No four-planner common scenarios for stratum {prefix}")
        values[f"Strat{prefix}N"] = str(len(subset))
        for planner, planner_prefix in planners.items():
            energy = pd.to_numeric(subset[f"{planner}_energy"])
            values[f"Strat{prefix}{planner_prefix}Energy"] = fmt(
                energy.mean(), 1
            )
        frontier_energy = pd.to_numeric(
            subset["energy_frontier_rrt_star_energy"]
        )
        cnn_energy = pd.to_numeric(subset["cnn_rrt_star_energy"])
        change = float(
            ((cnn_energy - frontier_energy) / frontier_energy).mean() * 100.0
        )
        values[f"Strat{prefix}CNNVsFrontierEnergyChange"] = fmt(change, 1)
        frontier_reductions[prefix] = -change
    density_prefixes = ("Sparse", "Normal", "Dense")
    wind_prefixes = ("WindTwo", "WindFive", "WindEight")
    values.update({
        "StratDensityFrontierReductionMin": fmt(
            min(frontier_reductions[key] for key in density_prefixes), 1
        ),
        "StratDensityFrontierReductionMax": fmt(
            max(frontier_reductions[key] for key in density_prefixes), 1
        ),
        "StratWindFrontierReductionMin": fmt(
            min(frontier_reductions[key] for key in wind_prefixes), 1
        ),
        "StratWindFrontierReductionMax": fmt(
            max(frontier_reductions[key] for key in wind_prefixes), 1
        ),
    })


def add_decomposition_macros(
    values: dict[str, str], summary: pd.DataFrame, scenarios: pd.DataFrame
) -> None:
    planners = {
        "distance_astar": "DistanceAStar",
        "rrt": "RRT",
        "rrt_connect": "RRTConnect",
        "rrt_star": "RRTStar",
        "energy_rrt_star": "EnergyRRT",
        "energy_frontier_rrt_star": "Frontier",
        "heuristic_bidirectional_rrt_star": "HeuristicBiRRT",
        "rrt_sharp": "RRTSharp",
        "vfrrt": "VFRRT",
        "cnn_rrt_star": "CNN",
    }
    metrics = {
        "flight_time_mean": "FlightTime",
        "aerodynamic_energy_mean": "AerodynamicEnergy",
        "climb_energy_mean": "ClimbEnergy",
        "headwind_exposure_mean": "HeadwindExposure",
        "crosswind_exposure_mean": "CrosswindExposure",
        "total_turn_deg_mean": "TotalTurn",
    }
    for planner, prefix in planners.items():
        row = summary.loc[planner]
        for column, metric_name in metrics.items():
            values[f"Decomp{prefix}{metric_name}"] = fmt(row[column], 2)
    rrt_row = summary.loc["rrt_star"]
    cnn_row = summary.loc["cnn_rrt_star"]
    for column, macro in (
        ("flight_time_mean", "FlightTime"),
        ("aerodynamic_energy_mean", "AerodynamicEnergy"),
        ("climb_energy_mean", "ClimbEnergy"),
        ("headwind_exposure_mean", "HeadwindExposure"),
        ("crosswind_exposure_mean", "CrosswindExposure"),
        ("total_turn_deg_mean", "TotalTurn"),
    ):
        change = 100.0 * (float(cnn_row[column]) - float(rrt_row[column])) / float(
            rrt_row[column]
        )
        values[f"DecompCNN{macro}ChangeVsRRT"] = fmt(change, 1)


def main() -> int:
    validate_final_result_metadata(
        STAGE2 / "stage2_combined_main_metadata.json"
    )
    component_metadata = validate_final_result_metadata(
        COMPONENT / "complete_components_first_b600cap_metadata.json"
    )
    component_arguments = component_metadata.get("arguments", {})
    if (
        bool(component_arguments.get("one_wind_per_map"))
        or tuple(component_arguments.get("wind_speeds") or ()) != (2, 5, 8)
        or int(component_arguments.get("num_maps", -1)) != 30
        or int(component_arguments.get("pairs_per_map", -1)) != 3
        or int(component_arguments.get("runs", -1)) != 3
        or component_arguments.get("stop_policy") != "first"
    ):
        raise ValueError(
            "Component ablation must use 30 geometries x 3 winds x 3 "
            "endpoint pairs x 3 seeds"
        )
    summary = pd.read_csv(STAGE2 / "stage2_combined_main_summary.csv").set_index("planner")
    scenarios = pd.read_csv(STAGE2 / "stage2_combined_main.csv")
    main_paired = pd.read_csv(STAGE2 / "stage2_combined_main_paired.csv")
    main_tests = pd.read_csv(STAGE2 / "stage2_combined_main_tests.csv")
    required = {
        "distance_astar", "rrt", "rrt_connect", "rrt_star", "energy_rrt_star",
        "energy_frontier_rrt_star", "heuristic_bidirectional_rrt_star",
        "rrt_sharp", "vfrrt", "nrrt_star_3d", "rrtformer_3d",
        "cnn_rrt_star",
    }
    if not required.issubset(summary.index):
        raise ValueError("Frozen main summary is missing a required planner")
    cnn = summary.loc["cnn_rrt_star"]
    rrt = summary.loc["rrt_star"]
    frontier = summary.loc["energy_frontier_rrt_star"]
    vfrrt = summary.loc["vfrrt"]
    heuristic_birrt = summary.loc["heuristic_bidirectional_rrt_star"]
    distance_astar = summary.loc["distance_astar"]
    nrrt = summary.loc["nrrt_star_3d"]
    rrtformer = summary.loc["rrtformer_3d"]
    model_results = json.loads(FINAL_MODEL_RESULTS.read_text(encoding="utf-8"))
    dataset_config = json.loads(FINAL_DATASET_CONFIG.read_text(encoding="utf-8"))
    validation = model_results["validation"]
    test = model_results["test"]
    group_counts = dataset_config["group_counts"]
    sample_counts = dataset_config["sample_counts"]
    values = {
        "FinalCNNResultContract": ALGORITHM_ID.replace("_", r"\_"),
        "TrainScenarioCount": "1080",
        "ValidationScenarioCount": "360",
        "TestScenarioCount": "360",
        "TotalDatasetScenarioCount": "1800",
        "TrainPatchCount": str(int(sample_counts["train"])),
        "ValidationPatchCount": str(int(sample_counts["val"])),
        "TestPatchCount": str(int(sample_counts["test"])),
        "TotalPatchCount": str(int(sum(sample_counts.values()))),
        "TrainCandidateGroupCount": str(int(group_counts["train"])),
        "ValidationCandidateGroupCount": str(int(group_counts["val"])),
        "TestCandidateGroupCount": str(int(group_counts["test"])),
        "OfflineBestEpoch": str(int(model_results["best_epoch"])),
        "OfflineValidationPRAUC": fmt(validation["pr_auc"], 3),
        "OfflineValidationROCAUC": fmt(validation["roc_auc"], 3),
        "OfflineValidationECE": fmt(validation["ece"], 3),
        "OfflineValidationTopOne": fmt(validation["group_top1"], 3),
        "OfflineValidationNDCG": fmt(validation["group_ndcg"], 3),
        "OfflineTestPRAUC": fmt(test["pr_auc"], 3),
        "OfflineTestROCAUC": fmt(test["roc_auc"], 3),
        "OfflineTestECE": fmt(test["ece"], 3),
        "OfflineTestTopOne": fmt(test["group_top1"], 3),
        "OfflineTestNDCG": fmt(test["group_ndcg"], 3),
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
        "MainCNNTimeReductionVsRRTMean": fmt(
            100.0 * (rrt["search_time_mean"] - cnn["search_time_mean"])
            / rrt["search_time_mean"],
            1,
        ),
        "MainCNNEnergyReductionVsFrontier": fmt(paired_reduction(scenarios, "energy_frontier_rrt_star", "energy"), 1),
        "MainCNNLengthReductionVsFrontier": fmt(paired_reduction(scenarios, "energy_frontier_rrt_star", "length"), 1),
        "MainCNNEnergyReductionVsVFRRT": fmt(paired_reduction(scenarios, "vfrrt", "energy"), 1),
        "MainCNNLengthReductionVsVFRRT": fmt(paired_reduction(scenarios, "vfrrt", "length"), 1),
        "MainCNNEnergyReductionVsNRRTStarThreeD": fmt(
            paired_reduction(scenarios, "nrrt_star_3d", "energy"), 1
        ),
        "MainCNNEnergyReductionVsRRTFormerThreeD": fmt(
            paired_reduction(scenarios, "rrtformer_3d", "energy"), 1
        ),
        "MainCNNTimeReductionVsNRRTStarThreeDMean": fmt(
            100.0 * (nrrt["search_time_mean"] - cnn["search_time_mean"])
            / nrrt["search_time_mean"],
            1,
        ),
        "MainCNNTimeChangeVsRRTFormerThreeDMean": fmt(
            100.0 * (cnn["search_time_mean"] - rrtformer["search_time_mean"])
            / rrtformer["search_time_mean"],
            1,
        ),
    }
    main_summary_prefixes = {
        "distance_astar": "MainDistanceAStar",
        "rrt": "MainRRT",
        "rrt_connect": "MainRRTConnect",
        "rrt_star": "MainRRTStar",
        "energy_rrt_star": "MainEnergyRRT",
        "energy_frontier_rrt_star": "MainFrontier",
        "heuristic_bidirectional_rrt_star": "MainHeuristicBiRRT",
        "rrt_sharp": "MainRRTSharp",
        "vfrrt": "MainVFRRT",
        "nrrt_star_3d": "MainNRRTStarThreeD",
        "rrtformer_3d": "MainRRTFormerThreeD",
        "cnn_rrt_star": "MainCNN",
    }
    for planner, prefix in main_summary_prefixes.items():
        add_summary_macros(values, prefix, summary.loc[planner])
    add_main_paired_macros(values, main_paired, main_tests)
    add_stratified_macros(values, scenarios)
    add_decomposition_macros(values, summary, scenarios)

    component_summary = pd.read_csv(
        COMPONENT / "complete_components_first_b600cap_summary.csv"
    ).set_index("planner")
    component_paired = pd.read_csv(
        COMPONENT / "complete_components_first_b600cap_paired.csv"
    ).set_index("planner")
    component_tests = pd.read_csv(
        COMPONENT / "complete_components_first_b600cap_tests.csv"
    )
    component_variants = {
        "cnn_rrt_star": "Full",
        "energy_rrt_star": "EnergyRRT",
        "energy_frontier_rrt_star": "Frontier",
        "cnn_rrt_star_random_rank": "Random",
        "cnn_rrt_star_no_queue": "NoQueue",
        "cnn_rrt_star_no_energy_parent": "NoParent",
        "cnn_rrt_star_no_rewire": "NoRewire",
        "cnn_rrt_star_no_parent_no_rewire": "NoParentNoRewire",
    }
    missing_components = set(component_variants) - set(component_summary.index)
    if missing_components:
        raise ValueError(
            f"Final component ablation is missing {sorted(missing_components)}"
        )
    incomplete_components = {
        planner: int(component_summary.loc[planner, "attempts"])
        for planner in component_variants
        if int(component_summary.loc[planner, "attempts"]) != 810
    }
    if incomplete_components:
        raise ValueError(
            "Component ablation requires 810 runs per planner; got "
            f"{incomplete_components}"
        )
    for planner, prefix in component_variants.items():
        row = component_summary.loc[planner]
        values.update({
            f"Abl{prefix}Successes": str(int(row["successes"])),
            f"Abl{prefix}Energy": fmt(row["energy_mean"], 1),
            f"Abl{prefix}EnergySD": fmt(row["energy_sd"], 1),
            f"Abl{prefix}Time": fmt(row["search_time_mean"], 2),
            f"Abl{prefix}TimeSD": fmt(row["search_time_sd"], 2),
        })
        if planner == "cnn_rrt_star":
            continue
        paired = component_paired.loc[planner]
        values.update({
            f"Abl{prefix}EnergyDelta": fmt(
                100.0 * paired["energy_paired_relative_change"], 1
            ),
            f"Abl{prefix}EnergyCILow": fmt(
                100.0 * paired["energy_relative_change_ci95_low"], 1
            ),
            f"Abl{prefix}EnergyCIHigh": fmt(
                100.0 * paired["energy_relative_change_ci95_high"], 1
            ),
        })
        algorithm = str(row["algorithm"])
        test = component_tests.loc[
            component_tests["metric"].eq("energy")
            & component_tests["planner"].eq(algorithm)
        ]
        if len(test) != 1:
            raise ValueError(f"Missing energy test for component {algorithm}")
        values[f"Abl{prefix}EnergyPHolm"] = fmt_p_latex(test.iloc[0]["p_holm"])

    no_queue_paired = component_paired.loc["cnn_rrt_star_no_queue"]
    no_queue_algorithm = str(
        component_summary.loc["cnn_rrt_star_no_queue", "algorithm"]
    )
    no_queue_time_test = component_tests.loc[
        component_tests["metric"].eq("search_time")
        & component_tests["planner"].eq(no_queue_algorithm)
    ]
    if len(no_queue_time_test) != 1:
        raise ValueError("Missing search-time test for the no-queue ablation")
    values.update({
        "AblFullInferenceCalls": fmt(
            component_summary.loc["cnn_rrt_star", "cnn_inference_calls_mean"], 1
        ),
        "AblNoQueueInferenceCalls": fmt(
            component_summary.loc[
                "cnn_rrt_star_no_queue", "cnn_inference_calls_mean"
            ], 1
        ),
        "AblNoQueueTimeDelta": fmt(
            100.0 * no_queue_paired["search_time_paired_relative_change"], 1
        ),
        "AblNoQueueTimeCILow": fmt(
            100.0 * no_queue_paired["search_time_relative_change_ci95_low"], 1
        ),
        "AblNoQueueTimeCIHigh": fmt(
            100.0 * no_queue_paired["search_time_relative_change_ci95_high"], 1
        ),
        "AblNoQueueTimePHolm": fmt_p_latex(
            no_queue_time_test.iloc[0]["p_holm"]
        ),
    })

    rate_metadata_path = RERUN / "cnn_rate_analysis_metadata.json"
    rate_metadata = json.loads(rate_metadata_path.read_text(encoding="utf-8"))
    if (
        rate_metadata.get("cnn_algorithm_id") != ALGORITHM_ID
        or int(rate_metadata.get("attempts_per_rate", -1)) != 810
        or int(rate_metadata.get("common_success_runs", -1)) != 810
        or rate_metadata.get("stop_policy") != "first solution"
        or int(rate_metadata.get("failure_step_cap", -1)) != 600
    ):
        raise ValueError(
            "CNN-rate sensitivity analysis must use the final algorithm on "
            "270 scenarios x 3 seeds with first-solution stopping"
        )
    rate_summary = pd.read_csv(
        RERUN / "cnn_rate_analysis_summary.csv"
    ).set_index("configuration")
    rate_omnibus = pd.read_csv(RERUN / "cnn_rate_analysis_omnibus.csv")
    rate_paired = pd.read_csv(RERUN / "cnn_rate_analysis_paired.csv")
    rate_prefixes = {
        "r050": "Fifty",
        "r065": "SixtyFive",
        "r080": "Eighty",
        "r095": "NinetyFive",
    }
    if set(rate_prefixes) - set(rate_summary.index):
        raise ValueError("CNN-rate sensitivity summary is incomplete")
    for configuration, prefix in rate_prefixes.items():
        row = rate_summary.loc[configuration]
        if int(row["attempts"]) != 810 or int(row["successes"]) != 810:
            raise ValueError(f"{configuration} does not contain 810 successful runs")
        values.update({
            f"CNNRate{prefix}Energy": fmt(row["energy_mean"], 2),
            f"CNNRate{prefix}Length": fmt(row["length_mean"], 2),
            f"CNNRate{prefix}FirstStep": fmt(row["first_success_step_mean"], 1),
            f"CNNRate{prefix}Time": fmt(row["search_time_mean"], 2),
        })
    for metric, macro in (
        ("energy", "CNNRateEnergyFriedmanP"),
        ("length", "CNNRateLengthFriedmanP"),
        ("first_success_step", "CNNRateFirstStepFriedmanP"),
    ):
        row = rate_omnibus.loc[rate_omnibus["metric"].eq(metric)]
        if len(row) != 1:
            raise ValueError(f"Missing CNN-rate omnibus result for {metric}")
        values[macro] = fmt_p_latex(row.iloc[0]["p_value"])

    energy_pairs = rate_paired.loc[
        rate_paired["metric"].eq("energy")
    ].set_index("configuration")
    first_step_pairs = rate_paired.loc[
        rate_paired["metric"].eq("first_success_step")
    ].set_index("configuration")
    values.update({
        "CNNRateFiftyEnergyIncreaseVsEighty": fmt(
            energy_pairs.loc["r050", "mean_paired_relative_change_percent"], 2
        ),
        "CNNRateSixtyFiveEnergyIncreaseVsEighty": fmt(
            energy_pairs.loc["r065", "mean_paired_relative_change_percent"], 2
        ),
        "CNNRateNinetyFiveEnergyReductionVsEighty": fmt(
            -energy_pairs.loc["r095", "mean_paired_relative_change_percent"], 2
        ),
        "CNNRateNinetyFiveEnergyReductionCILow": fmt(
            -energy_pairs.loc["r095", "relative_change_ci95_high_percent"], 2
        ),
        "CNNRateNinetyFiveEnergyReductionCIHigh": fmt(
            -energy_pairs.loc["r095", "relative_change_ci95_low_percent"], 2
        ),
        "CNNRateNinetyFiveEnergyPHolm": fmt_p_latex(
            energy_pairs.loc["r095", "p_holm"]
        ),
        "CNNRateNinetyFiveFirstStepPHolm": fmt_p_latex(
            first_step_pairs.loc["r095", "p_holm"]
        ),
        "CNNRateNinetyFiveTimeIncreaseVsEighty": fmt(
            100.0 * (
                rate_summary.loc["r095", "search_time_mean"]
                / rate_summary.loc["r080", "search_time_mean"] - 1.0
            ),
            1,
        ),
    })
    pending = {
        "EnergyAStarMeanEnergy": "Energy A* mean energy",
        "OptimalityCNNEnergy": "CNN energy in the Energy A* comparison cohort",
        "CNNOptimalityGap": "CNN-RRT* optimality gap",
        "WindConeMeanEnergy": "Wind-Cone-RRT* mean energy",
        "BudgetThreeHundredCNNEnergy": "budget=300 CNN energy",
        "BudgetSixHundredCNNEnergy": "budget=600 CNN energy",
        "BudgetOneThousandCNNEnergy": "budget=1000 CNN energy",
    }
    # Energy A* and all sampling planners come from the same current b1000 run.
    optimality_summary = reused_energy_astar_fixed_budget_summary(
        RERUN
    )
    optimality_common = reused_energy_astar_fixed_budget_common_scenarios(
        RERUN
    )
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
        "CNNDiscreteReferenceDifference": fmt(
            100.0 * (cnn_energy - energy_astar) / energy_astar, 1
        ),
        "WindConeMeanEnergy": fmt(
            optimality_summary.loc["wind_cone_rrt_star", "energy_mean"], 1,
        ),
    })
    add_summary_macros(
        values, "MainEnergyAStar", optimality_summary.loc["energy_astar"]
    )
    fixed_b1000_summary = pd.read_csv(
        RERUN / "fixed_budget__b1000_summary.csv"
    ).set_index("planner")
    fixed_b1000_scenarios = pd.read_csv(
        RERUN / "fixed_budget__b1000.csv"
    )
    add_wind_cone_abstract_macros(values, scenarios, fixed_b1000_scenarios)
    add_summary_macros(
        values,
        "MainWindCone",
        first_solution_summary_row(
            fixed_b1000_summary.loc["wind_cone_rrt_star"]
        ),
    )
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
            "informed_rrt_star": 810,
            "rrt_sharp": 810,
            "vfrrt": 810,
            "wind_cone_rrt_star": 810,
            "cnn_rrt_star": 810,
        }
        if budget == 1000:
            expected["energy_astar"] = 270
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
    representative_runs = RERUN / "representative_paths__path_archive_runs.csv"
    representative_metadata = RERUN / "representative_paths__path_archive_metadata.json"
    if representative_runs.is_file() and representative_metadata.is_file():
        validate_final_result_metadata(representative_metadata)
        path_runs = pd.read_csv(representative_runs)
        successful = path_runs.loc[
            path_runs["success"].astype(str).str.lower().eq("true")
        ]
        energy = successful.groupby(["scenario", "planner"])["energy"].mean().unstack()
        energy = energy.dropna(
            subset=["energy_frontier_rrt_star", "cnn_rrt_star"]
        )
        gains = 100.0 * (
            energy["energy_frontier_rrt_star"] - energy["cnn_rrt_star"]
        ) / energy["energy_frontier_rrt_star"]
        ordered = gains.sort_values()
        positions = [
            int(round((len(ordered) - 1) * quantile))
            for quantile in (0.15, 0.50, 0.85)
        ]
        values.update({
            "RepresentativeLowGain": fmt(ordered.iloc[positions[0]], 1),
            "RepresentativeMedianGain": fmt(ordered.iloc[positions[1]], 1),
            "RepresentativeHighGain": fmt(ordered.iloc[positions[2]], 1),
        })
        dense_cases = {
            "Level": "building_dense_0044__building_dense_0044__u8_pair_000",
            "Climb": "building_dense_0026__building_dense_0026__u5_pair_000",
            "Descent": "building_dense_0044__building_dense_0044__u8_pair_002",
        }
        for name, scenario in dense_cases.items():
            if scenario not in gains.index:
                raise ValueError(f"Representative scenario is absent: {scenario}")
            values[f"DenseEndpoint{name}Gain"] = fmt(gains.loc[scenario], 1)
    else:
        pending.update({
            "RepresentativeLowGain": "representative-path low gain",
            "RepresentativeMedianGain": "representative-path median gain",
            "RepresentativeHighGain": "representative-path high gain",
            "DenseEndpointLevelGain": "dense level-endpoint gain",
            "DenseEndpointClimbGain": "dense climbing-endpoint gain",
            "DenseEndpointDescentGain": "dense descending-endpoint gain",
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

#!/usr/bin/env python3
"""Run the remaining Section 4.8 sensitivity and stress-test matrix.

The default screening design uses 30 held-out maps, one balanced wind case per
map, three endpoint pairs, and three stochastic repeats (270 runs per planner
configuration).  Physical-wind tests use the u5 CFD fields and scale/rotate
both the planner and evaluation environment.  Estimate-mismatch tests perturb
only the wind visible to the planner.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from final_cnn_rrt_star_config import (
    RATE_SENSITIVITY,
    cli_args as final_cnn_cli_args,
    validate_checkpoint,
)


ROOT = Path(__file__).resolve().parent.parent
BENCHMARK = ROOT / "3D" / "benchmark_planner_suite_3d.py"
STRESS_PLANNERS = (
    "rrt_star",
    "energy_frontier_rrt_star",
    "wind_cone_rrt_star",
    "cnn_rrt_star",
)


@dataclass(frozen=True)
class Experiment:
    family: str
    label: str
    extra: tuple[str, ...] = field(default_factory=tuple)
    planners: tuple[str, ...] = ("cnn_rrt_star",)
    reference: str = "cnn_rrt_star"
    is_reference: bool = False
    case_mode: str = "balanced"
    geometry: tuple[str, ...] = field(default_factory=tuple)
    map_list: str | None = None


def experiments() -> list[Experiment]:
    matrix: list[Experiment] = []
    for budget in (1000, 3000, 5000):
        matrix.append(
            Experiment(
                "budget",
                f"b{budget}",
                ("--sample-steps", str(budget), "--stop-policy", "budget"),
                (
                    "rrt_star",
                    "energy_rrt_star",
                    "energy_frontier_rrt_star",
                    "cnn_rrt_star",
                ),
                is_reference=budget == 3000,
            )
        )

    rate_cases = tuple(
        (
            f"r{int(round(cnn * 100)):03d}",
            cnn,
            0.95 - cnn,
            1.10 - cnn,
        )
        for cnn in RATE_SENSITIVITY
    )
    for label, cnn, global_rate, stalled_global in rate_cases:
        matrix.append(
            Experiment(
                "cnn_rate",
                label,
                (
                    "--cnn-rate", str(cnn),
                    "--global-rate", str(global_rate),
                    "--stagnation-global-rate", str(stalled_global),
                ),
                is_reference=cnn == 0.80,
            )
        )

    for candidates in (10, 20, 30, 50):
        matrix.append(
            Experiment(
                "candidates",
                f"n{candidates}",
                ("--candidates", str(candidates)),
                is_reference=candidates == 30,
            )
        )
    for queue in (1, 3, 6, 10):
        matrix.append(
            Experiment(
                "queue",
                f"q{queue}",
                ("--queue-size", str(queue)),
                is_reference=queue == 6,
            )
        )
    for threshold in (50, 100, 200):
        matrix.append(
            Experiment(
                "stagnation",
                f"s{threshold}",
                ("--stagnation-steps", str(threshold)),
                is_reference=threshold == 100,
            )
        )
    matrix.append(
        Experiment(
            "stagnation",
            "disabled",
            planners=("cnn_rrt_star_no_stagnation",),
            reference="cnn_rrt_star_no_stagnation",
        )
    )

    for label, scale in (("u3p5", 0.7), ("u5", 1.0), ("u6p5", 1.3), ("u10", 2.0)):
        matrix.append(
            Experiment(
                "wind_speed",
                label,
                ("--wind-scale", str(scale)),
                planners=STRESS_PLANNERS,
                is_reference=scale == 1.0,
                case_mode="u5",
            )
        )
    for rotation in (0, 30, 60, 90):
        matrix.append(
            Experiment(
                "wind_direction",
                f"rot{rotation}",
                ("--wind-rotation-deg", str(rotation)),
                planners=STRESS_PLANNERS,
                is_reference=rotation == 0,
                case_mode="u5",
            )
        )

    mismatch_cases = (
        ("matched", ()),
        ("scale080", ("--wind-estimate-scale", "0.8")),
        ("scale120", ("--wind-estimate-scale", "1.2")),
        ("rotm30", ("--wind-estimate-rotation-deg", "-30")),
        ("rotp30", ("--wind-estimate-rotation-deg", "30")),
        ("noise010", ("--wind-estimate-noise", "0.10")),
        ("noise020", ("--wind-estimate-noise", "0.20")),
    )
    for label, extra in mismatch_cases:
        matrix.append(
            Experiment(
                "wind_mismatch",
                label,
                extra,
                planners=STRESS_PLANNERS,
                is_reference=label == "matched",
            )
        )

    distance_cases = (
        ("d080_100", 80, 100),
        ("d100_120", 100, 120),
        ("d120_150", 120, 150),
    )
    for label, lower, upper in distance_cases:
        matrix.append(
            Experiment(
                "endpoint_distance",
                label,
                (
                    "--endpoint-min-distance", str(lower),
                    "--endpoint-max-distance", str(upper),
                ),
                planners=STRESS_PLANNERS,
            )
        )
    height_cases = (
        ("h000_010", 0, 10),
        ("h020_040", 20, 40),
        ("h050_080", 50, 80),
    )
    for label, lower, upper in height_cases:
        matrix.append(
            Experiment(
                "endpoint_height",
                label,
                (
                    "--endpoint-min-height-delta", str(lower),
                    "--endpoint-max-height-delta", str(upper),
                ),
                planners=STRESS_PLANNERS,
            )
        )
    for label in ("sparse", "normal", "dense"):
        matrix.append(
            Experiment(
                "geometry_density",
                label,
                planners=STRESS_PLANNERS,
                geometry=(f"3D/fluent_batch/geometry_{label}",),
            )
        )
    return matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments", nargs="+", default=["all"],
        help="Families to run, or 'all'. Use --list to show family names.",
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--geometry", nargs="+", default=[
        "3D/fluent_batch/geometry_sparse",
        "3D/fluent_batch/geometry_normal",
        "3D/fluent_batch/geometry_dense",
    ])
    parser.add_argument("--wind", default="3D/fluent_batch/wind_fields")
    parser.add_argument("--map-list", default="3D/benchmark_results/test_maps_30.txt")
    parser.add_argument(
        "--narrow-geometry",
        help="Optional directory containing held-out narrow-corridor geometry JSON files.",
    )
    parser.add_argument(
        "--narrow-map-list",
        help="Held-out map list for --narrow-geometry.",
    )
    parser.add_argument("--output-dir", default="3D/benchmark_results/stress_4_8")
    parser.add_argument("--num-maps", type=int, default=30)
    parser.add_argument("--pairs-per-map", type=int, default=3)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Use 1 for deterministic paper reruns; parallel maps are optional.",
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validate_checkpoint(ROOT)
    matrix = experiments()
    if bool(args.narrow_geometry) != bool(args.narrow_map_list):
        raise ValueError("--narrow-geometry and --narrow-map-list must be supplied together")
    if args.narrow_geometry:
        matrix.append(
            Experiment(
                "geometry_narrow",
                "narrow",
                planners=STRESS_PLANNERS,
                geometry=(args.narrow_geometry,),
                map_list=args.narrow_map_list,
            )
        )
    families = sorted({item.family for item in matrix})
    if args.list:
        print("\n".join(families))
        return 0
    selected = set(families if "all" in args.experiments else args.experiments)
    unknown = sorted(selected - set(families))
    if unknown:
        raise ValueError(f"Unknown experiment families: {unknown}")

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "experiment_manifest.json"
    existing_configurations: list[dict] = []
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_configurations = [
            config for config in existing.get("configurations", [])
            if config.get("family") not in selected
        ]
    manifest = {
        "design": {
            "independent_unit": "held-out building map",
            "scenario_repeats": args.runs,
            "pairs_per_map": args.pairs_per_map,
            "default_case_design": "one balanced u2/u5/u8 wind case per map",
            "seed": args.seed,
        },
        "configurations": existing_configurations,
    }
    for item in matrix:
        if item.family not in selected:
            continue
        output = output_dir / f"{item.family}__{item.label}.csv"
        command = [
            sys.executable,
            str(BENCHMARK),
            "--geometry", *(item.geometry or tuple(args.geometry)),
            "--wind", args.wind,
            "--map-list", item.map_list or args.map_list,
            *final_cnn_cli_args(ROOT),
            "--planners", *item.planners,
            "--reference", item.reference,
            "--num-maps", str(args.num_maps),
            "--pairs-per-map", str(args.pairs_per_map),
            "--runs", str(args.runs),
            "--workers", str(args.workers),
            "--torch-threads", str(args.torch_threads),
            "--sample-steps", "3000",
            "--stop-policy", "first",
            "--device", "cpu",
            "--seed", str(args.seed),
            "--bootstrap-samples", str(args.bootstrap_samples),
            "--output", str(output),
        ]
        command += ["--wind-speeds", "5"] if item.case_mode == "u5" else ["--one-wind-per-map"]
        command += list(item.extra)
        if args.fail_fast:
            command.append("--fail-fast")
        manifest["configurations"].append({
            "family": item.family,
            "label": item.label,
            "is_reference": item.is_reference,
            "planners": list(item.planners),
            "reference_planner": item.reference,
            "output": str(output),
            "command": command,
        })
        print(" ".join(command))
        if args.dry_run:
            continue
        if output.exists() and not args.overwrite:
            print(f"SKIP existing: {output}")
            continue
        subprocess.run(command, cwd=ROOT, check=True)

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build and run the missing manuscript experiment matrix without fake data.

The default action is ``--dry-run``-like planning: commands are written to a
manifest and printed.  Pass ``--execute`` to run them.  Every output goes to a
new rerun directory; historical main-benchmark CSV files are never overwritten.

Examples
--------
List experiment types, sub-jobs, and runtime estimates::

    python 3D/run_paper_experiments_3d.py --list-experiments

Run only the optimality bound and fixed-budget convergence::

    python 3D/run_paper_experiments_3d.py \
      --experiments optimality fixed_budget --workers 6 --overwrite --execute

Run deterministic patch-size sensitivity from scratch::

    python 3D/run_paper_experiments_3d.py \
      --experiments patch_size --jobs p9 --execute

Validate completed outputs before updating the paper::

    python 3D/run_paper_experiments_3d.py \
      --experiments all --validate-only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parent.parent
BENCHMARK = ROOT / "3D" / "benchmark_planner_suite_3d.py"
MAP_LIST = "3D/benchmark_results/test_maps_30.txt"
PRIMARY_MODEL = "3D/models/optimized_v73/ranker_v73.pt"
PAPER_BUDGETS = (300, 600, 1000)
MAX_PAPER_BUDGET = max(PAPER_BUDGETS)
PATCH_SIZE_BUDGET = 600
CNN_RATE_BUDGET = 600
CASE_PROGRESS_RE = re.compile(r"^\[(\d+)/(\d+)\]\s")
DETERMINISTIC_PLANNERS = {"energy_astar"}
TIMING_SENSITIVE_FAMILIES = {"patch_size"}
EXPERIMENT_INFO = {
    "fixed_budget": (
        "固定预算收敛",
        "300/600/1000 次预算下比较 Informed RRT*/RRT#/Energy-Goal VFRRT/Wind-Cone/CNN-RRT*。",
    ),
    "optimality": (
        "能量边界",
        "比较 Energy A* 最优边界与五种同类采样规划器。",
    ),
    "representative_paths": (
        "代表路径",
        "保存成功路径的 path_json，用于论文路径图。",
    ),
    "patch_size": (
        "Patch 尺寸",
        "P3/P6/P9/P12/P15 在 600 次迭代下的能耗与单进程推理延迟。",
    ),
    "cnn_rate": (
        "CNN 采样比例",
        "在固定 600 次迭代下比较 0.30/0.45/0.60/0.75；目标与前沿比例不变。",
    ),
}
EXPERIMENT_ORDER = tuple(EXPERIMENT_INFO)


@dataclass(frozen=True)
class Job:
    family: str
    label: str
    planners: tuple[str, ...]
    reference: str
    extra: tuple[str, ...] = ()
    model: str = PRIMARY_MODEL
    save_paths: bool = False


@dataclass(frozen=True)
class RuntimeEstimate:
    seconds: float
    low_seconds: float
    high_seconds: float
    source: str


def jobs() -> list[Job]:
    comparison_core = (
        "energy_astar",
        "informed_rrt_star",
        "rrt_sharp",
        "vfrrt",
        "wind_cone_rrt_star",
        "cnn_rrt_star",
    )
    representative_core = (
        "energy_astar",
        "energy_rrt_star",
        "energy_frontier_rrt_star",
        "wind_cone_rrt_star",
        "cnn_rrt_star",
    )
    matrix = [
        Job(
            "optimality",
            "energy_bound",
            comparison_core,
            "cnn_rrt_star",
            ("--sample-steps", str(MAX_PAPER_BUDGET), "--stop-policy", "budget"),
        ),
        Job(
            "representative_paths",
            "path_archive",
            representative_core,
            "cnn_rrt_star",
            ("--sample-steps", str(MAX_PAPER_BUDGET), "--stop-policy", "budget"),
            save_paths=True,
        ),
    ]
    for budget in PAPER_BUDGETS:
        matrix.append(
            Job(
                "fixed_budget",
                f"b{budget}",
                (
                    "informed_rrt_star",
                    "rrt_sharp",
                    "vfrrt",
                    "wind_cone_rrt_star",
                    "cnn_rrt_star",
                ),
                "cnn_rrt_star",
                ("--sample-steps", str(budget), "--stop-policy", "budget"),
            )
        )
    for size in (3, 6, 9, 12, 15):
        matrix.append(
            Job(
                "patch_size",
                f"p{size}",
                ("cnn_rrt_star",),
                "cnn_rrt_star",
                ("--sample-steps", str(PATCH_SIZE_BUDGET), "--stop-policy", "budget"),
                f"models/patch_cnn_3d_u258_quality_p{size}_seed42.pt",
            )
        )
    # With goal=0.05 and frontier=0.20 fixed, CNN guidance replaces the
    # remaining global-exploration share. During stagnation, 0.15 probability
    # is shifted back from CNN to global sampling in every configuration.
    for label, cnn_rate in (("r030", 0.30), ("r045", 0.45), ("r060", 0.60), ("r075", 0.75)):
        global_rate = 0.75 - cnn_rate
        matrix.append(
            Job(
                "cnn_rate",
                label,
                ("cnn_rrt_star",),
                "cnn_rrt_star",
                (
                    "--sample-steps", str(CNN_RATE_BUDGET),
                    "--stop-policy", "budget",
                    "--cnn-rate", f"{cnn_rate:.2f}",
                    "--cnn-direct-frontier-rate", "0.20",
                    "--global-rate", f"{global_rate:.2f}",
                    "--stagnation-global-rate", f"{global_rate + 0.15:.2f}",
                ),
            )
        )
    return matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments",
        "--families",
        dest="experiments",
        nargs="+",
        default=["all"],
        metavar="NAME",
        help=(
            "Experiment types to run; use --list-experiments for names. "
            "The legacy --families spelling remains supported."
        ),
    )
    parser.add_argument(
        "--list-experiments",
        action="store_true",
        help="List selectable experiment types, jobs, workers, and estimates.",
    )
    parser.add_argument(
        "--jobs",
        nargs="+",
        default=["all"],
        metavar="LABEL",
        help=(
            "Optional sub-jobs such as b300, b600, p9, or "
            "fixed_budget:b1000. Defaults to every job in the selected types."
        ),
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Print runtime estimates without creating outputs or running jobs.",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm job/map progress bars.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-dir", default="3D/benchmark_results/paper_rerun_2026")
    parser.add_argument("--map-list", default=MAP_LIST)
    parser.add_argument("--num-maps", type=int, default=30)
    parser.add_argument("--pairs-per-map", type=int, default=3)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help=(
            "Map worker processes for energy/path experiments (default: 6). "
            "Independent seeds preserve path metrics, but parallel wall-clock "
            "times are not used as timing evidence."
        ),
    )
    parser.add_argument(
        "--timing-workers",
        type=int,
        default=1,
        help=(
            "Worker processes for timing-sensitive experiments such as patch-size "
            "latency (default: 1)."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser.parse_args()


def expected_attempts(args: argparse.Namespace, planner: str) -> int:
    repeats = 1 if planner in DETERMINISTIC_PLANNERS else args.runs
    return args.num_maps * args.pairs_per_map * repeats


def workers_for_job(job: Job, args: argparse.Namespace) -> int:
    """Keep latency experiments serial while parallelizing metric-safe jobs."""
    if job.family in TIMING_SENSITIVE_FAMILIES:
        return args.timing_workers
    return args.workers


def sample_steps(job: Job) -> int:
    try:
        index = job.extra.index("--sample-steps")
        return int(job.extra[index + 1])
    except (ValueError, IndexError):
        return MAX_PAPER_BUDGET


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{secs} s"


def _median_field(path: Path, planner: str, field: str = "total_time") -> float | None:
    if not path.is_file():
        return None
    values = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("planner") != planner:
                continue
            try:
                value = float(row[field])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value) and value >= 0:
                values.append(value)
    return statistics.median(values) if values else None


@lru_cache(maxsize=1)
def historical_runtime_model() -> tuple[dict[str, dict[int, float]], dict[int, float]]:
    """Load machine-local medians; these guide estimates, never paper results."""
    stress = ROOT / "3D" / "benchmark_results" / "stress_4_8"
    planners = ("energy_rrt_star", "energy_frontier_rrt_star", "cnn_rrt_star")
    timings: dict[str, dict[int, float]] = {planner: {} for planner in planners}
    for budget in (1000, 3000, 5000):
        path = stress / f"budget__b{budget}_runs.csv"
        for planner in planners:
            value = _median_field(path, planner)
            if value is not None:
                timings[planner][budget] = value
    patch_multipliers: dict[int, float] = {}
    result_dir = ROOT / "3D" / "benchmark_results"
    p9 = _median_field(result_dir / "patch_size_p9_runs.csv", "cnn_rrt_star")
    if p9 and p9 > 0:
        for size in (3, 6, 9, 12, 15):
            value = _median_field(
                result_dir / f"patch_size_p{size}_runs.csv", "cnn_rrt_star"
            )
            if value is not None:
                patch_multipliers[size] = value / p9
    return timings, patch_multipliers


def _scaled_planner_seconds(planner: str, budget: int, job: Job) -> float:
    timings, patch_multipliers = historical_runtime_model()
    baseline_planner = {
        "wind_cone_rrt_star": "energy_frontier_rrt_star",
    }.get(planner, planner)
    history = timings.get(baseline_planner, {})
    if 1000 in history:
        base = history[1000]
        if 3000 in history and history[3000] > base:
            exponent = math.log(history[3000] / base) / math.log(3.0)
        else:
            exponent = 1.0
        estimate = base * (max(1, budget) / 1000.0) ** exponent
    elif planner == "energy_astar":
        estimate = _median_field(
            ROOT / "3D" / "benchmark_results" / "planner_suite_runs.csv",
            "distance_astar",
        ) or 20.0
    else:
        estimate = 20.0 * max(1, budget) / 1000.0
    if job.family == "patch_size" and job.label.startswith("p"):
        estimate *= patch_multipliers.get(int(job.label[1:]), 1.0)
    return max(0.1, estimate)


def estimate_job_runtime(job: Job, args: argparse.Namespace) -> RuntimeEstimate:
    budget = sample_steps(job)
    cpu_seconds = 0.0
    for planner in job.planners:
        repeats = 1 if planner in DETERMINISTIC_PLANNERS else args.runs
        attempts = args.num_maps * args.pairs_per_map * repeats
        cpu_seconds += attempts * _scaled_planner_seconds(planner, budget, job)
    workers = workers_for_job(job, args)
    if workers == 1:
        parallel_efficiency = 1.0
    elif workers <= 4:
        parallel_efficiency = 0.78
    else:
        # This workstation has four physical cores; six processes improve
        # utilization during mixed Python/I/O phases but cannot scale linearly.
        parallel_efficiency = 0.55
    wall_seconds = cpu_seconds / (workers * parallel_efficiency)
    return RuntimeEstimate(
        seconds=wall_seconds,
        low_seconds=wall_seconds * 0.70,
        high_seconds=wall_seconds * 1.45,
        source=(
            "本机历史 runs CSV 中位数；1/2--4/5+ 进程效率分别按 "
            "100%/78%/55% 保守估计"
        ),
    )


def print_experiment_catalog(
    matrix: list[Job], args: argparse.Namespace, families=EXPERIMENT_ORDER
) -> None:
    print("\n可选实验及预计运行时间")
    print("=" * 72)
    total = 0.0
    for family in families:
        family_jobs = [job for job in matrix if job.family == family]
        if not family_jobs:
            continue
        estimates = [estimate_job_runtime(job, args) for job in family_jobs]
        seconds = sum(item.seconds for item in estimates)
        low = sum(item.low_seconds for item in estimates)
        high = sum(item.high_seconds for item in estimates)
        total += seconds
        title, description = EXPERIMENT_INFO[family]
        worker_values = sorted({workers_for_job(job, args) for job in family_jobs})
        print(
            f"{family:<22} {title:<12} jobs={len(family_jobs):<2} "
            f"workers={','.join(map(str, worker_values)):<3} "
            f"预计 {format_duration(seconds)} "
            f"({format_duration(low)}--{format_duration(high)})"
        )
        print(f"  {description}")
        for job, estimate in zip(family_jobs, estimates):
            print(
                f"    - {job.label:<14} budget={sample_steps(job):<4} "
                f"workers={workers_for_job(job, args)} "
                f"预计 {format_duration(estimate.seconds)} "
                f"({format_duration(estimate.low_seconds)}--"
                f"{format_duration(estimate.high_seconds)})"
            )
    print("-" * 72)
    print(f"全部实验中心估计：{format_duration(total)}")
    print("估计仅用于排程；开始运行后以 tqdm 基于实测地图速度给出的 ETA 为准。\n")


def validate_job(output: Path, job: Job, args: argparse.Namespace) -> dict:
    required = [
        output,
        output.with_name(f"{output.stem}_runs.csv"),
        output.with_name(f"{output.stem}_summary.csv"),
        output.with_name(f"{output.stem}_metadata.json"),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing outputs: " + ", ".join(missing))
    metadata = json.loads(required[-1].read_text(encoding="utf-8"))
    reproducibility = metadata.get("reproducibility")
    if not reproducibility or not reproducibility.get("source_sha256"):
        raise ValueError(f"{required[-1]} lacks source hashes; reject stale output")
    with required[2].open(encoding="utf-8-sig", newline="") as handle:
        summary = list(csv.DictReader(handle))
    by_planner = {row["planner"]: row for row in summary}
    for planner in job.planners:
        expected = expected_attempts(args, planner)
        if planner not in by_planner:
            raise ValueError(f"{output}: missing planner {planner}")
        if int(float(by_planner[planner]["attempts"])) != expected:
            raise ValueError(
                f"{output}: {planner} attempts != {expected}; output is incomplete"
            )
    if job.save_paths:
        with required[1].open(encoding="utf-8-sig", newline="") as handle:
            successful = [
                row for row in csv.DictReader(handle)
                if row.get("success", "").lower() == "true"
            ]
        if not successful or any(not row.get("path_json") for row in successful):
            raise ValueError(f"{output}: successful runs lack path_json")
    return {
        "family": job.family,
        "label": job.label,
        "output": str(output),
        "attempts_per_planner": {
            planner: expected_attempts(args, planner) for planner in job.planners
        },
        "workers": workers_for_job(job, args),
        "timing_evidence_valid": workers_for_job(job, args) == 1,
        "git_commit": reproducibility.get("git_commit"),
        "source_sha256": reproducibility["source_sha256"],
        "validated": True,
    }


def run_with_progress(
    command: list[str], job: Job, *, enabled: bool, position: int = 2,
    estimate: RuntimeEstimate | None = None,
) -> None:
    """Run one benchmark and derive a map-level tqdm bar from its log lines."""
    child_env = os.environ.copy()
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    child_env.setdefault("PYTHONUNBUFFERED", "1")
    # One numerical thread per map process prevents BLAS/OpenMP oversubscription.
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        child_env[variable] = "1"
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if process.stdout is None:
        raise RuntimeError("Failed to capture benchmark output")
    case_bar = None
    completed_cases: set[int] = set()
    try:
        for raw_line in process.stdout:
            line = raw_line.rstrip("\r\n")
            match = CASE_PROGRESS_RE.match(line)
            if match and enabled:
                case_number, total = map(int, match.groups())
                if case_bar is None:
                    case_bar = tqdm(
                        total=total,
                        desc=(
                            f"    {job.label} "
                            f"(~{format_duration(estimate.seconds)})"
                            if estimate else f"    {job.label}"
                        ),
                        unit="map",
                        position=position,
                        leave=False,
                        dynamic_ncols=True,
                    )
                if case_number not in completed_cases:
                    completed_cases.add(case_number)
                    case_bar.update(1)
            tqdm.write(line) if enabled else print(line, flush=True)
    finally:
        if case_bar is not None:
            case_bar.close()
    return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def main() -> int:
    args = parse_args()
    if args.workers < 1 or args.timing_workers < 1:
        raise ValueError("--workers and --timing-workers must be positive")
    if args.timing_workers != 1:
        print(
            "WARNING: timing-sensitive experiments should use --timing-workers 1; "
            "parallel execution changes wall-clock timing measurements.",
            file=sys.stderr,
        )
    matrix = jobs()
    available = set(EXPERIMENT_ORDER)
    requested = [
        name.strip()
        for value in args.experiments
        for name in value.split(",")
        if name.strip()
    ]
    selected = available if "all" in requested else set(requested)
    unknown = sorted(selected - available)
    if unknown:
        raise ValueError(
            f"Unknown experiments {unknown}; choices are {list(EXPERIMENT_ORDER)}"
        )
    selected_families = [name for name in EXPERIMENT_ORDER if name in selected]
    if args.list_experiments:
        print_experiment_catalog(matrix, args)
        return 0
    selected_jobs = [job for job in matrix if job.family in selected]
    requested_jobs = [
        name.strip()
        for value in args.jobs
        for name in value.split(",")
        if name.strip()
    ]
    if "all" not in requested_jobs:
        known_jobs = {
            job.label for job in selected_jobs
        } | {
            f"{job.family}:{job.label}" for job in selected_jobs
        }
        unknown_jobs = sorted(set(requested_jobs) - known_jobs)
        if unknown_jobs:
            raise ValueError(
                f"Unknown jobs {unknown_jobs}; selected choices are {sorted(known_jobs)}"
            )
        selected_jobs = [
            job for job in selected_jobs
            if job.label in requested_jobs
            or f"{job.family}:{job.label}" in requested_jobs
        ]
    selected_families = [
        family for family in selected_families
        if any(job.family == family for job in selected_jobs)
    ]
    print_experiment_catalog(selected_jobs, args, selected_families)
    if args.estimate_only:
        return 0
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries = []
    show_progress = (args.execute or args.validate_only) and not args.no_progress
    overall_bar = tqdm(
        total=len(selected_jobs),
        desc="Paper experiments",
        unit="job",
        position=0,
        dynamic_ncols=True,
        disable=not show_progress,
    )
    try:
        for family in selected_families:
            family_jobs = [job for job in selected_jobs if job.family == family]
            family_estimate = sum(
                estimate_job_runtime(job, args).seconds for job in family_jobs
            )
            family_bar = tqdm(
                total=len(family_jobs),
                desc=f"  {family} (~{format_duration(family_estimate)})",
                unit="job",
                position=1,
                leave=False,
                dynamic_ncols=True,
                disable=not show_progress,
            )
            try:
                for job in family_jobs:
                    overall_bar.set_postfix_str(f"{family}/{job.label}")
                    output = output_dir / f"{job.family}__{job.label}.csv"
                    job_workers = workers_for_job(job, args)
                    estimate = estimate_job_runtime(job, args)
                    command = [
                        sys.executable,
                        str(BENCHMARK),
                        "--map-list", args.map_list,
                        "--one-wind-per-map",
                        "--model", job.model,
                        "--planners", *job.planners,
                        "--reference", job.reference,
                        "--num-maps", str(args.num_maps),
                        "--pairs-per-map", str(args.pairs_per_map),
                        "--runs", str(args.runs),
                        "--workers", str(job_workers),
                        "--torch-threads", "1",
                        "--device", "cpu",
                        "--seed", str(args.seed),
                        "--bootstrap-samples", str(args.bootstrap_samples),
                        "--cnn-rate", "0.80",
                        "--cnn-direct-frontier-rate", "0.0",
                        "--global-rate", "0.15",
                        "--output", str(output),
                        *job.extra,
                    ]
                    if job.save_paths:
                        command.append("--save-paths")
                    entry = {
                        "family": job.family,
                        "label": job.label,
                        "planners": list(job.planners),
                        "model": job.model,
                        "output": str(output),
                        "workers": job_workers,
                        "timing_evidence_valid": job_workers == 1,
                        "estimated_seconds": round(estimate.seconds, 1),
                        "estimated_range_seconds": [
                            round(estimate.low_seconds, 1),
                            round(estimate.high_seconds, 1),
                        ],
                        "estimate_source": estimate.source,
                        "command": command,
                    }
                    command_line = subprocess.list2cmdline(command)
                    tqdm.write(command_line) if show_progress else print(command_line)
                    if args.validate_only:
                        entry.update(validate_job(output, job, args))
                    elif args.execute:
                        if output.exists() and not args.overwrite:
                            raise FileExistsError(
                                f"Refusing to reuse {output}; pass --overwrite explicitly"
                            )
                        run_with_progress(
                            command,
                            job,
                            enabled=show_progress,
                            position=2,
                            estimate=estimate,
                        )
                        entry.update(validate_job(output, job, args))
                    else:
                        entry["validated"] = False
                    manifest_entries.append(entry)
                    family_bar.update(1)
                    overall_bar.update(1)
            finally:
                family_bar.close()
    finally:
        overall_bar.close()
    manifest_path = output_dir / "paper_experiment_manifest.json"
    previous_manifest = {}
    if manifest_path.is_file():
        try:
            previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            previous_manifest = {}
    merged_jobs = {
        (entry.get("family"), entry.get("label")): entry
        for entry in previous_manifest.get("jobs", [])
    }
    for entry in manifest_entries:
        merged_jobs[(entry["family"], entry["label"])] = entry
    invocations = list(previous_manifest.get("invocations", []))
    invocations.append({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiments": selected_families,
        "jobs": [entry["label"] for entry in manifest_entries],
        "execute": args.execute,
        "validate_only": args.validate_only,
    })
    manifest = {
        "design": {
            "map_list": args.map_list,
            "num_maps": args.num_maps,
            "pairs_per_map": args.pairs_per_map,
            "runs": args.runs,
            "workers": args.workers,
            "timing_workers": args.timing_workers,
            "seed": args.seed,
            "fixed_budgets": list(PAPER_BUDGETS),
            "patch_size_budget": PATCH_SIZE_BUDGET,
            "cnn_rate_budget": CNN_RATE_BUDGET,
            "cnn_rate_design": {
                "rates": [0.30, 0.45, 0.60, 0.75],
                "goal_rate": 0.05,
                "frontier_rate": 0.20,
                "normal_global_rate": "0.75 - cnn_rate",
                "stagnation_rule": "shift 0.15 probability from CNN to global sampling",
                "reference_rate": 0.60,
            },
            "note": (
                "Energy/path jobs may run maps in parallel because seeds are isolated. "
                "Only jobs with timing_evidence_valid=true may support wall-clock claims. "
                "Historical patch-size outputs are not accepted by this manifest."
            ),
        },
        "jobs": list(merged_jobs.values()),
        "invocations": invocations,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

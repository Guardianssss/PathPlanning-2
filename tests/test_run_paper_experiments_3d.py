from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import pytest


MODULE = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "3D" / "run_paper_experiments_3d.py")
)


def _args(**overrides):
    values = {
        "num_maps": 30,
        "pairs_per_map": 3,
        "runs": 3,
        "workers": 6,
        "timing_workers": 1,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_experiment_matrix_has_final_budget_and_context_sensitivity_jobs():
    jobs = MODULE["jobs"]()
    fixed = [job.label for job in jobs if job.family == "fixed_budget"]
    assert fixed == ["b300", "b600", "b1000"]
    fixed_jobs = {job.label: job for job in jobs if job.family == "fixed_budget"}
    expected_sampling = {
        "informed_rrt_star", "rrt_sharp", "vfrrt",
        "wind_cone_rrt_star", "cnn_rrt_star",
    }
    assert set(fixed_jobs["b300"].planners) == expected_sampling
    assert set(fixed_jobs["b600"].planners) == expected_sampling
    assert set(fixed_jobs["b1000"].planners) == {
        "energy_astar", *expected_sampling,
    }
    assert fixed_jobs["b1000"].output_stem == "fixed_budget__b1000"
    context = [job for job in jobs if job.family == "patch_size"]
    assert [job.label for job in context] == ["p3", "p6", "p9", "p12", "p15"]
    assert [job.context_window_size for job in context] == [3, 6, 9, 12, 15]
    for job in context:
        extra = dict(zip(job.extra[::2], job.extra[1::2], strict=True))
        assert extra["--stop-policy"] == "first"
        assert MODULE["sample_steps"](job) == 600
        assert job.model == MODULE["PRIMARY_MODEL"]


def test_cnn_rate_jobs_use_final_architecture_without_direct_frontier_branch():
    jobs = [job for job in MODULE["jobs"]() if job.family == "cnn_rate"]
    assert [job.label for job in jobs] == ["r050", "r065", "r080", "r095"]
    for job, expected_rate in zip(jobs, (0.50, 0.65, 0.80, 0.95), strict=True):
        extra = dict(zip(job.extra[::2], job.extra[1::2], strict=True))
        cnn_rate = float(extra["--cnn-rate"])
        global_rate = float(extra["--global-rate"])
        stalled_global_rate = float(extra["--stagnation-global-rate"])
        assert cnn_rate == expected_rate
        assert float(extra["--cnn-direct-frontier-rate"]) == 0.0
        assert 0.05 + cnn_rate + global_rate == pytest.approx(1.0)
        assert stalled_global_rate == pytest.approx(global_rate + 0.15)
        assert MODULE["sample_steps"](job) == 600
        assert extra["--stop-policy"] == "first"


def test_metric_jobs_use_requested_parallelism():
    jobs = MODULE["jobs"]()
    args = _args()
    workers = {
        (job.family, job.label): MODULE["workers_for_job"](job, args)
        for job in jobs
    }
    assert workers[("fixed_budget", "b300")] == 6
    assert workers[("cnn_rate", "r080")] == 6
    assert workers[("patch_size", "p9")] == 6


def test_runtime_estimates_are_positive_and_scale_with_budget():
    jobs = MODULE["jobs"]()
    fixed = {job.label: job for job in jobs if job.family == "fixed_budget"}
    args = _args()
    estimates = {
        label: MODULE["estimate_job_runtime"](job, args).seconds
        for label, job in fixed.items()
    }
    assert 0 < estimates["b300"] < estimates["b600"] < estimates["b1000"]


def test_deterministic_energy_astar_expected_attempts_use_one_repeat():
    args = _args()
    expected_attempts = MODULE["expected_attempts"]
    assert MODULE["PAPER_WIND_SPEEDS"] == (2, 5, 8)
    assert expected_attempts(args, "energy_astar") == 270
    assert expected_attempts(args, "cnn_rrt_star") == 810

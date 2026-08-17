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


def test_experiment_matrix_has_selectable_budget_and_patch_jobs():
    jobs = MODULE["jobs"]()
    fixed = [job.label for job in jobs if job.family == "fixed_budget"]
    patches = [job for job in jobs if job.family == "patch_size"]
    assert fixed == ["b300", "b600", "b1000"]
    assert [job.label for job in patches] == ["p3", "p6", "p9", "p12", "p15"]
    assert {MODULE["sample_steps"](job) for job in patches} == {600}


def test_cnn_rate_jobs_hold_goal_frontier_and_total_probability_constant():
    jobs = [job for job in MODULE["jobs"]() if job.family == "cnn_rate"]
    assert [job.label for job in jobs] == ["r030", "r045", "r060", "r075"]
    for job, expected_rate in zip(jobs, (0.30, 0.45, 0.60, 0.75), strict=True):
        extra = dict(zip(job.extra[::2], job.extra[1::2], strict=True))
        cnn_rate = float(extra["--cnn-rate"])
        global_rate = float(extra["--global-rate"])
        stalled_global_rate = float(extra["--stagnation-global-rate"])
        assert cnn_rate == expected_rate
        assert 0.05 + 0.20 + cnn_rate + global_rate == pytest.approx(1.0)
        assert stalled_global_rate == pytest.approx(global_rate + 0.15)
        assert MODULE["sample_steps"](job) == 600


def test_timing_sensitive_jobs_stay_serial_by_default():
    jobs = MODULE["jobs"]()
    args = _args()
    workers = {
        (job.family, job.label): MODULE["workers_for_job"](job, args)
        for job in jobs
    }
    assert workers[("fixed_budget", "b300")] == 6
    assert workers[("patch_size", "p9")] == 1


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
    assert expected_attempts(args, "energy_astar") == 90
    assert expected_attempts(args, "cnn_rrt_star") == 270

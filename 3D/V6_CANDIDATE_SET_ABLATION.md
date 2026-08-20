# V6 speed-quality candidate-set ablation

This experiment is independent of the manuscript and the earlier E0-E6 run.
It tests a cumulative, planner-aligned improvement of the current V5-A model.

| Variant | Cumulative change |
|---|---|
| V6-0 | Current V5-A baseline; score all 30 requested candidates |
| V6-1 | V5-A prefilters 30 candidates to 8; only those 8 are steered and rescored |
| V6-2 | V6-1 plus dual-input candidate-group Listwise training |
| V6-3 | V6-2 plus live RRT* tree-state conditioning |
| V6-4 | V6-3 plus a bounded learned residual on an analytic energy score |
| V6-5 | V6-4 plus one two-head attention layer across the eight candidates |

V6-5 attention compares candidates with each other. It does not repeat the
earlier, slower 125-voxel spatial attention experiment.

The primary endpoint is common-success final path energy after a fixed 600-step
budget. Secondary endpoints are success, first-solution step, total time, CNN
time, and the number of candidates sent through live-tree projection.

## Complete run

From the repository root in PowerShell:

```powershell
python 3D/run_v6_candidate_set_ablation_3d.py `
  --dataset-workers 6 `
  --planner-workers 6 `
  --device auto `
  --execute
```

This default is the formal fixed-budget experiment. It is required when the
claim concerns final path energy after continued RRT* rewiring.

## Recommended time-saving two-stage evaluation

First screen all variants by stopping at the first feasible path and using one
run per case:

```powershell
python 3D/run_v6_candidate_set_ablation_3d.py `
  --selection-stop-policy first `
  --test-stop-policy first --test-runs 1 `
  --dataset-workers 6 --planner-workers 6 --device auto --execute
```

After inspecting `first_b600_planner_summary_multiseed.csv`, replace `v65`
below with the best screened V6 variant and run only it against V5-A under the
formal 600-step budget:

```powershell
python 3D/run_v6_candidate_set_ablation_3d.py `
  --stages select test compare `
  --variants v60 v65 `
  --selection-stop-policy budget --selection-steps 300 `
  --test-stop-policy budget --test-steps 600 --test-runs 3 `
  --planner-workers 6 --device auto --execute
```

First-solution and fixed-budget outputs use different directories and filename
prefixes, so the second command cannot silently reuse or overwrite screening
results.

The command creates the V6 online candidate-group dataset, trains V6-2 to V6-4
once with seed 42, selects checkpoints on held-out validation maps, tests all
six variants, and writes paired map-level comparisons.

## Resume

```powershell
python 3D/run_v6_candidate_set_ablation_3d.py `
  --dataset-workers 6 `
  --planner-workers 6 `
  --device auto `
  --resume `
  --execute
```

Completed datasets, models, selections, and planner summaries are skipped.
Individual stages can be selected with `--stages prepare`, `train`, `select`,
`test`, or `compare`.

The comparison stage writes `offline_summary.csv`,
`planner_summary_multiseed.csv`, `planner_paired_multiseed.csv`, and
`planner_omnibus_multiseed.csv` under the selected run directory.

## Short validation run

Use a separate output directory so it cannot be mistaken for formal evidence:

```powershell
python 3D/run_v6_candidate_set_ablation_3d.py `
  --run-dir 3D/benchmark_results/v6_candidate_set_smoke `
  --dataset datasets/shards_3d_v6_candidate_groups_smoke `
  --max-train-scenarios 6 --max-val-scenarios 3 --max-test-scenarios 3 `
  --snapshots-per-scenario 1 --rollout-steps 40 `
  --epochs 2 --early-stop 1 --max-train-batches 2 `
  --selection-maps-per-density 1 --selection-steps 60 `
  --test-num-maps 3 --test-pairs-per-map 1 --test-runs 1 --test-steps 60 `
  --dataset-workers 3 --planner-workers 3 --device auto --execute
```

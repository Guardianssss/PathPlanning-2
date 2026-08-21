# V7 planner-aligned ablation

This experiment tests changes that directly address the V6 result: offline
ranking improved, but queued projected candidates increased planning time and
did not reduce final path energy.

## Variants

| Variant | Change relative to the preceding row |
|---|---|
| V7-0 | Frozen V6 residual ranker; six projected points are queued |
| V7-1 | Queue original targets and re-steer against the live tree (no stale projected endpoints) |
| V7-2 | Retrain on scheduled pre/post-solution data and add median/IQR group-relative state features |
| V7-3 | Add robust listwise, regret-weighted pairwise, feasibility and advantage losses |
| V7-4 | Add pre/post-solution heads and confidence-gated monotone physical residual |

V7-0 and V7-1 share the same frozen checkpoint and both amortize one inference
over six samples, so their difference isolates projected-point staleness without
forcing six times as many network calls. V7-2 through V7-4 are each trained
exactly once. The `immediate` mode remains available as a diagnostic CLI option.

## Fast complete run

```powershell
python 3D/run_v7_planner_aligned_ablation_3d.py `
  --dataset-workers 6 `
  --planner-workers 6 `
  --device auto `
  --test-stop-policy first `
  --test-runs 1 `
  --execute
```

The default test stops at the first solution and is intended for screening.
It cannot support claims about energy after a fixed optimization budget.

## Formal fixed-budget confirmation

After selecting one V7 candidate from the screening results, run V7-0 and that
candidate only. Replace `v74` below if another variant won screening.

```powershell
python 3D/run_v7_planner_aligned_ablation_3d.py `
  --stages test compare `
  --variants v70 v74 `
  --test-stop-policy budget `
  --test-steps 600 `
  --test-runs 3 `
  --planner-workers 6 `
  --device auto `
  --execute
```

Outputs are stored under
`3D/benchmark_results/v7_planner_aligned_ablation`. Completed model training and
planner result files are detected and skipped, so the command can be resumed.

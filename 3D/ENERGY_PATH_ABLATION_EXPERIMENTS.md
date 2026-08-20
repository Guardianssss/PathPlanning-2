# Energy-path E0-E6 ablation

This pipeline tests whether online-consistent energy supervision and planner
state improve final path energy. It does not modify the manuscript.

## Ablation definition

| Variant | Cumulative change |
|---|---|
| E0 | Current V5-A CNN-RRT* baseline |
| E1 | Energy-aware tree-frontier anchor selection |
| E2 | Score the actual `Steer` result instead of the requested sample |
| E3 | Online local-patch energy-Q ranker |
| E4 | E3 plus dynamic RRT* tree state |
| E5 | E4 plus separate pre/post first-solution sampling policies |
| E6 | E5 plus coarse global spatial context |

The online target is

`best_parent_g + teacher_energy_to_go - 0.25 * rewiring_gain`.

Candidate groups are collected from the same 30-point pool used at runtime.
Train/validation/test splitting remains scenario-map based. Checkpoint selection
first constrains success rate, then minimises path energy, first-solution step,
and wall time in that order.

## Complete run

From the repository root in PowerShell:

```powershell
python 3D/run_energy_path_ablation_3d.py `
  --dataset-workers 6 `
  --planner-workers 6 `
  --device auto `
  --execute
```

The default baseline checkpoint is:

`3D/benchmark_results/patchcnn_v5a_refinement/v5a0/seed_42/model.pt`

Override it with `--baseline-model PATH` if required.

## Resume

The driver skips completed datasets, trained models, selected checkpoints, and
planner summaries. To resume an interrupted model epoch, add `--resume`:

```powershell
python 3D/run_energy_path_ablation_3d.py `
  --dataset-workers 6 `
  --planner-workers 6 `
  --device auto `
  --resume `
  --execute
```

Individual stages can be rerun with `--stages prepare`, `train`, `select`,
`test`, or `compare`.

## Expected outputs

The default output directory is
`3D/benchmark_results/energy_path_ablation` and contains:

- `models/`: E3, E4, and E6 offline checkpoints;
- `selected/`: energy-first validation selections for E3-E6;
- `planner/`: 30-map final runs for E0-E6;
- `planner_summary_multiseed.csv`: common-success summary;
- `planner_paired_multiseed.csv`: paired map-level effects and Holm-adjusted p values;
- `planner_omnibus_multiseed.csv`: Friedman omnibus tests;
- `experiment_manifest.json`: parameters and ablation definitions.

Default rough runtime on the current 4 GB GPU/6-process machine is 15-45
minutes for dataset collection, 2-6 hours for the three models, and 18-30 hours
for checkpoint selection plus all seven final planner tests. E2-E6 explicitly
project and evaluate every candidate against the live tree, so their CPU cost is
higher than the previous network-only ablation. Actual time depends strongly on
collision checking, tree size, CPU contention, and storage speed.

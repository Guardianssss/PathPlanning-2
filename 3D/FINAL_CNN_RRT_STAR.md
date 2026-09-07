# Final CNN-RRT* algorithm

The repository has one canonical learned 3D planner:

> **V5A-0 local 3D CNN candidate ranking + tree-crown-anchored multi-scale
> candidate generation + Top-8 screening + Top-6 candidate queue + wind-energy
> parent selection and rewiring.**

The only neural checkpoint required online is
`3D/models/final_cnn_rrt_star/prefilter_v5a0.pt`. The retired V7-3 groupwise
ranker, learned residual and candidate-level explicit-physics reranker have been
removed. Physical consistency is retained where it is effective: edge costs,
parent selection, goal connection and rewiring use the shared directional UAV
wind-energy model.

## Online data flow

1. Select tree-crown anchors and generate 30 requested targets: 14 local, 8
   medium-range, 4 long-range and 4 globally uniform candidates.
2. Extract one 12-channel, 9 x 9 x 9 patch per target and score all candidates
   in one V5A-0 batch.
3. Project only the Top-8 targets from the live tree and reject colliding first
   edges.
4. Preserve the V5A-0 order and enqueue up to six valid, spatially separated
   requested targets. Re-steer each target when it is consumed.
5. Insert the new node using minimum wind-energy parent selection and perform
   wind-energy neighborhood rewiring.

The normal sampling mixture is 5% goal, 80% CNN-ranked tree-crown candidates
and 15% uniform global exploration. There is no independent unscored frontier
branch. After 100 iterations without goal progress, the mixture becomes
5/65/30 to strengthen global fallback.

The frozen settings and model hash are recorded in
`3D/models/final_cnn_rrt_star/baseline_config.json`.

## Standard run

```powershell
python 3D/run_final_cnn_rrt_star_3d.py `
  --num-maps 30 `
  --pairs-per-map 3 `
  --runs 3 `
  --stop-policy first `
  --workers 1 `
  --output 3D/benchmark_results/final_cnn_rrt_star/baseline.csv
```

Use `--workers 1` for single-plan latency evidence and `--workers 6` to reduce
batch wall-clock time. Comparative experiments must keep maps, endpoint pairs,
seeds, stopping policy and budgets paired with this baseline.

## Refresh manuscript CNN results without sensitivity studies

The paper refresh reruns only the changed CNN planner. Unchanged comparison
records are matched by map, wind, endpoint scenario, run and seed before the
summary and paired statistics are rebuilt.

```powershell
python 3D/run_stage2_new_comparisons_3d.py `
  --stages test run merge `
  --workers 6 `
  --execute

python 3D/run_paper_experiments_3d.py `
  --experiments fixed_budget `
  --workers 6 `
  --overwrite `
  --execute

python 3D/merge_final_cnn_paper_experiments_3d.py `
  --families representative_paths

python 3D/run_final_paper_component_ablation_3d.py `
  --stages test run `
  --workers 6 `
  --overwrite `
  --execute

python paper/scripts/run_fixed_endpoint_path_cases.py --workers 3 --execute
python paper/scripts/generate_paper_figures.py
```

This reduced refresh does not run window-size or CNN-rate sensitivity. Main
benchmark refresh reruns only `cnn_rrt_star`, whereas fixed-iteration jobs run
all five stochastic planners on the full matched protocol and add one
deterministic Energy A* run per scene at 1,000 iterations. Because the
component protocol is now 30 geometries x 3 wind speeds x 3 endpoint pairs x 3
seeds, the component job runs the two energy controls and all six retained CNN
configurations together and stops at the first feasible solution; 600
iterations are only the failure cap. The 90-scene control records are not
reused.

`paper/scripts/update_paper_results.py` intentionally remains blocked until the
deferred final CNN-rate sensitivity result is available, because the manuscript
still contains that subsection. This prevents old sensitivity numbers from
being mixed with the final planner.

New manuscript results are written to `3D/benchmark_results/paper_final_2026`.
The legacy `paper_rerun_2026` directory is read only for unchanged comparator
records and the deterministic Energy A* reference. Result and figure scripts
reject metadata that lacks the frozen `final_cnn_rrt_star_v1` contract.

Historical V7-3 numerical conclusions are retained only in
`3D/ABLATION_CONCLUSIONS_ARCHIVE.md`; the obsolete programs, checkpoints and
candidate-group dataset are intentionally absent.

## First-solution sensitivity refresh

The physical-context study freezes the final V5A-0 checkpoint and its
9 x 9 x 9 tensor input. P3/P6/P9/P12/P15 denote centred physical voxel spans
that are trilinearly resampled to 9 x 9 x 9; they do not select legacy models.
Both sensitivity families stop at the first solution, with 600 iterations used
CNN-rate sensitivity uses all 30 held-out geometries, all three wind speeds,
three endpoint pairs per geometry--wind case and three seeds, for 810 attempts
per rate.

```powershell
python 3D/run_paper_experiments_3d.py `
  --experiments patch_size cnn_rate `
  --runs 3 `
  --workers 6 `
  --overwrite `
  --execute
```

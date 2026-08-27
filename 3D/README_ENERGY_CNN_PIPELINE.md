# 3D energy-aware CNN-RRT* pipeline

The maintained baseline is **Optimized CNN-RRT***: V5A-0 ranks a Top-8
shortlist and retains up to six valid, separated candidates in a reuse queue.
The V7-3 learned residual and explicit-physics candidate reranker were removed
from production after paired ablations found no meaningful online benefit.
Historical V0--V7
ablation runners, intermediate checkpoints and duplicated datasets were removed
after their conclusions were frozen in `3D/ABLATION_CONCLUSIONS_ARCHIVE.md`.

## Final components

- `energy_dijkstra_teacher_3d.py`: discrete energy-optimal teacher.
- `generate_dataset_3d.py`: held-out 3D CFD scenario generation.
- `extract_shards.py`: versioned 12-channel P9 patch extraction.
- `train_patch_cnn_3d.py`: V5A-0 prefilter training.
- `generate_online_energy_candidate_dataset_3d.py`: planner-aligned candidate groups.
- `train_online_energy_candidate_ranker_3d.py`: archived V7-3 training and
  calibration of the four retained physics weights.
- `benchmark_planner_suite_3d.py`: paired multi-planner evaluation.
- `run_optimized_v73_3d.py`: maintained final-baseline entry point.
- `rrt_star_cnn_3d.py`: optimized online planner.

The shared edge cost is measured in joules. Wind is sampled along each edge;
the propulsion term is proportional to airspeed cubed and flight time, and
positive altitude change adds gravitational climb energy. Descent does not
assume energy recovery.

## Standard optimized production run

```powershell
python 3D/run_optimized_v73_3d.py `
  --num-maps 30 `
  --pairs-per-map 3 `
  --runs 3 `
  --sample-steps 600 `
  --stop-policy first `
  --workers 1 `
  --output 3D/benchmark_results/optimized_v73/baseline.csv
```

The wrapper fixes the following deployment configuration:

- V5A-0 prefilter scores 30 requested candidates;
- the top eight are projected against the live tree;
- four calibrated physical-state weights rank the projected extensions;
- no V7 Conv3D encoder, fusion layer, feasibility head or learned residual is
  constructed or executed in the production path;
- original targets are queued and re-steered when consumed;
- admissible neighbor rejection and directed collision/energy caches are on;
- collision supercover and dense-wind segment sampling use optimized Grid code.

Use one worker for single-query latency evidence. Six workers reduce batch wall
time but introduce CPU and memory contention.

## Direct unified benchmark

`benchmark_planner_suite_3d.py` now defaults to the lightweight physical scorer,
V5A-0 prefilter, top-eight two-stage ranking, steered scoring and requested-point
execution. The retained `ranker_v73.pt` checkpoint supplies only its four
calibrated physical weights in this mode. A representative comparison is:

```powershell
python 3D/benchmark_planner_suite_3d.py `
  --map-list 3D/benchmark_results/test_maps_30.txt `
  --one-wind-per-map `
  --planners distance_astar rrt_connect rrt_star energy_rrt_star `
             energy_frontier_rrt_star cnn_rrt_star `
  --reference cnn_rrt_star `
  --num-maps 30 --pairs-per-map 3 --runs 3 `
  --sample-steps 600 --stop-policy first --workers 1 `
  --output 3D/benchmark_results/optimized_v73/comparison.csv
```

Outputs include `*_runs.csv`, `*_summary.csv`, `*_paired.csv`, `*_tests.csv`
and `*_metadata.json`. Timing comparisons require identical maps, endpoints,
seeds, stop policy and worker count, with `--cnn-detailed-timing` disabled.

## P0 external-planner screening

`run_p0_planner_screening_3d.py` first runs the Informed RRT* and P0 planner
regression tests, then evaluates RRT*, repaired Informed RRT*, Bidirectional
RRT*, Heuristic Bidirectional RRT*, RRT*-Smart, RRT#, SORRT*, BIT*-ordered
RRT*, VFRRT and TRRT on the same held-out cases. The BIT* entry is explicitly
an ordered-batch adaptation with bounded RRT* steering, not OMPL's full
implicit-graph implementation.

```powershell
python 3D/run_p0_planner_screening_3d.py `
  --stages test screen `
  --num-maps 30 --pairs-per-map 3 --runs 1 `
  --sample-steps 600 --stop-policy first `
  --workers 6 `
  --execute
```

Omit `--execute` to inspect both generated commands without running them.
If `pytest` is unavailable in the active Python environment, the runner
automatically uses `check_p0_planners_3d.py`; installing pytest is optional.

### VFRRT redesign retest

The maintained `vfrrt` now uses a goal-progress-constrained field combining
goal direction, bounded local-wind correction and an ESDF clearance gradient,
plus a 20% global branch. The former wind-only implementation remains available
as `vfrrt_legacy`. Run their paired first-solution comparison with:

```powershell
python 3D/run_vfrrt_redesign_3d.py `
  --stages test screen `
  --num-maps 30 --pairs-per-map 3 --runs 1 `
  --sample-steps 600 --stop-policy first --workers 6 `
  --execute
```

### Stage-2 new-comparator main-table rerun

This runner follows the frozen main-table protocol: 30 held-out geometries,
all u2/u5/u8 wind fields, three endpoint pairs, three random runs,
first-solution stopping and a 3,000-sample cap. It runs only Heuristic
Bidirectional RRT*, RRT#, Energy-Goal VFRRT and the then-current CNN-RRT*
baseline. Frozen table algorithms are not rerun. The merge stage replaces the
old CNN records and recomputes every pairwise statistic against the new CNN.

```powershell
python 3D/run_stage2_new_comparisons_3d.py `
  --stages test run merge `
  --workers 6 `
  --execute
```

## Runtime-equivalence control

To disable the planner-level runtime optimizations while keeping the current
Grid implementation:

```powershell
--no-cnn-admissible-neighbor-prefilter `
--cnn-collision-cache-size 0 `
--cnn-edge-energy-cache-size 0
```

The final paired 90-run control found no path or metric differences and reduced
mean search time from 2.110 s to 1.490 s.

## Retained training inputs

- `datasets/scenarios_3d_all_u258_quality_seed42`
- `datasets/shards_3d_all_u258_quality_seed42`
- `datasets/shards_3d_v7_phase_candidate_groups_seed42`

These retain source scenarios, the P9 prefilter dataset and the planner-aligned
V7 candidate groups. Patch-size replicas and V5/V6 intermediate group datasets
are no longer part of the maintained pipeline.

## Re-training the retained prefilter and physics-weight source

V5A-0 prefilter:

```powershell
python 3D/train_patch_cnn_3d.py `
  --dataset datasets/shards_3d_all_u258_quality_seed42 `
  --architecture v5a0 `
  --output 3D/models/optimized_v73/prefilter_v5a0.pt `
  --epochs 80 --batch-size 64 --loader-workers 0 --device auto
```

Legacy V7-3 ranker (its four physical weights can be reused by production):

```powershell
python 3D/train_online_energy_candidate_ranker_3d.py `
  --dataset datasets/shards_3d_v7_phase_candidate_groups_seed42 `
  --architecture v7_relative --loss-mode v7_composite `
  --output 3D/models/optimized_v73/ranker_v73.pt `
  --epochs 40 --device auto --seed 42
```

Re-training creates a new candidate baseline and must not silently overwrite the
frozen checkpoints without a new paired validation. The production planner does
not execute the learned residual even when this full checkpoint is supplied.

For historical reproduction, select `cnn_rrt_star_legacy_residual`; this is the
only main-wind planner entry that loads and executes the complete V7-3 network.

## Historical V7 score/wind ablation training

This section is retained only to reproduce the pre-simplification V7 evidence;
it is not the current Strict NoWind protocol. `run_v7_score_wind_training_3d.py`
reuses the frozen V7 candidate groups and
trains each model once. `neural_only` retains the V7-3 modules but removes the
explicit physics score. `no_wind` trains both a V5A-0 prefilter and V7-3 ranker;
the latter masks the four wind Patch channels plus the wind-energy-derived
candidate-state entries. Checkpoints record the masks and apply them again at
runtime.

```powershell
python 3D/run_v7_score_wind_training_3d.py `
  --models neural_only no_wind `
  --ranker-epochs 50 --prefilter-epochs 80 `
  --batch-groups 128 --prefilter-batch-size 128 `
  --device auto --execute
```

Use `--resume` to continue from `.last.pt` checkpoints. Omit `--execute` to
inspect all child commands without starting training.

## Complete final component ablation

`run_complete_component_ablation_3d.py` supersedes the older split component
runners. It first regenerates the same grouped multitask P9 dataset used by the
selected V5A-0 line, then trains only a matched Strict NoWind V5A-0 with the
same seed, initialization protocol, composite loss, batch sizes, optimizer and
Top-3 validation-checkpoint selection. No NoWind V7 residual ranker is trained.
During planning, Strict NoWind masks the four wind channels in its matched
V5A-0 prefilter; downstream energy-aware parent selection and rewiring remain
unchanged.

The formal run contains the complete CNN-RRT*, both unlearned planning
baselines, the remaining component controls, and the 2x2 parent-selection/
rewiring controls. One 600-step trajectory exports both first
solution and fixed-budget bundles. The default `--runs 1` preserves the
manuscript protocol of 90 attempts per planner.

```powershell
python 3D/run_complete_component_ablation_3d.py `
  --stages prepare train select test run `
  --workers 6 --device auto --planner-device cpu `
  --execute
```

If training is interrupted, repeat the command with `--resume-training`. The
selected model is stored under `3D/models/final_component_ablation`, and formal
results under `3D/benchmark_results/final_component_ablation_8015`.

## P0 tree-optimization ablation (first solution only)

`run_p0_tree_ablation_first_3d.py` compares the production CNN-RRT* with
three independently controlled variants: no energy-aware parent reselection,
no neighborhood rewiring, and neither mechanism. All four planners retain the
same frozen CNNs and the 5% goal / 80% CNN-tree-crown / 15% global sampling
mixture. A run stops as soon as its first feasible path is found; 600 samples
is only the failure cutoff and no fixed-budget snapshot is produced.

```powershell
python 3D/run_p0_tree_ablation_first_3d.py `
  --stages test run `
  --sample-steps 600 `
  --workers 6 `
  --overwrite `
  --execute
```

Omit `--execute` to print and inspect the child commands without running them.

## Final production tree-mechanism ablation

After removal of the learned residual, use `run_final_tree_ablation_3d.py` for
the maintained explicit-score control and 2x2 factorial experiment. The score
control keeps the V5A-0 Top-8 order and removes only explicit physical
reranking. The other four conditions independently switch energy-aware parent
reselection and energy-aware rewiring on/off while keeping every sampling
setting fixed. Each search runs once to 600 samples and exports both its first
feasible solution and its final fixed-budget solution.

```powershell
python 3D/run_final_tree_ablation_3d.py `
  --stages test run `
  --num-maps 30 --pairs-per-map 3 --runs 3 `
  --sample-steps 600 --workers 6 `
  --execute
```

Formal outputs are written under
`3D/benchmark_results/final_component_ablation_8015`. Add `--overwrite` only when an
existing result bundle should intentionally be replaced.

## Remaining P0 ablations

`run_p0_remaining_ablation_3d.py` first repeats the parent-selection/rewiring
factorial ablation through the complete 600-step budget. It then runs a
first-solution suite comparing the archived full V7-3, the production
lightweight physical scorer, a matched Neural-Only ranker, and strict NoWind
legacy V7-3. The
NoWind condition uses both independently trained wind-masked checkpoints and
also masks the wind-energy-derived candidate-state entries.

```powershell
python 3D/run_p0_remaining_ablation_3d.py `
  --stages test tree_budget score_wind `
  --sample-steps 600 `
  --workers 6 `
  --execute
```

The two formal outputs are `tree_mechanisms_budget_b600.csv` and
`score_wind_first_b600cap.csv` under
`3D/benchmark_results/p0_remaining_ablation`. Add `--overwrite` only when an
existing formal result should intentionally be replaced.

## Paper and sensitivity experiments

The maintained paper rerun entry remains `run_paper_experiments_3d.py`. List
available jobs before execution:

```powershell
python 3D/run_paper_experiments_3d.py --list-experiments
python 3D/run_paper_experiments_3d.py --experiments optimality --workers 6 --execute
python 3D/run_paper_experiments_3d.py --experiments cnn_rate --workers 6 --runs 3 --execute
```

Previously completed formal outputs under `3D/benchmark_results/paper_rerun_2026`
are retained because they support the manuscript. Future method improvements
must add the lightweight-physics production CNN-RRT* as the paired reference
rather than reviving a retired model line.

# 3D wind-energy CNN-RRT* pipeline

This directory maintains one production learned planner:

> **V5A-0 local 3D CNN candidate ranking + tree-crown-anchored multi-scale
> candidate generation + Top-8 screening + Top-6 candidate queue + wind-energy
> parent selection and rewiring.**

The frozen checkpoint is
`3D/models/final_cnn_rrt_star/prefilter_v5a0.pt`; its hash and planner settings
are recorded in `3D/models/final_cnn_rrt_star/baseline_config.json`.

## Core files

- `benchmark_planner_suite_3d.py`: unified held-out-map comparison and component
  ablations.
- `run_final_cnn_rrt_star_3d.py`: single supported production entry point.
- `train_patch_cnn_3d.py`: V5A-0 training implementation.
- `nn_sampling_patch_3d.py`: 12-channel P9 feature extraction and V5A-0 model.
- `rrt_star_cnn_3d.py`: final sampler, Top-8 screening, Top-6 queue and
  wind-energy RRT* integration.
- `run_final_tree_ablation_3d.py`: parent-selection and rewiring ablations.
- `run_complete_component_ablation_3d.py`: maintained full component-ablation
  driver, including optional matched no-wind retraining.

## Final online flow

Each guided refill constructs 30 candidate targets from the current tree crown:
14 local, 8 medium-range, 4 long-range and 4 globally uniform. V5A-0 scores the
30 P9 patches in one batch. The planner projects and collision-checks only the
Top-8, then retains up to six valid, spatially separated requested targets. A
queued target is re-steered when consumed so its extension starts from the live
tree rather than a stale parent.

Sampling uses 5% direct goal, 80% CNN-ranked tree-crown candidates and 15%
uniform global exploration. After 100 iterations without goal progress, 15
percentage points shift from CNN sampling to the global branch. Parent choice,
goal connection and rewiring minimize the shared directional UAV wind-energy
edge cost.

## Run the final planner

```powershell
python 3D/run_final_cnn_rrt_star_3d.py `
  --num-maps 30 `
  --pairs-per-map 3 `
  --runs 1 `
  --sample-steps 600 `
  --stop-policy first `
  --workers 6
```

Direct unified-suite invocation:

```powershell
python 3D/benchmark_planner_suite_3d.py `
  --map-list 3D/benchmark_results/test_maps_30.txt `
  --one-wind-per-map `
  --planners cnn_rrt_star `
  --reference cnn_rrt_star `
  --cnn-prefilter-model 3D/models/final_cnn_rrt_star/prefilter_v5a0.pt `
  --cnn-context-window-size 9 `
  --cnn-two-stage-top-k 8 `
  --cnn-candidate-execution requested `
  --candidates 30 `
  --queue-size 6 `
  --cnn-rate 0.80 `
  --cnn-direct-frontier-rate 0.0 `
  --global-rate 0.15 `
  --sample-steps 600 `
  --stop-policy first `
  --workers 6 `
  --output 3D/benchmark_results/final_cnn_rrt_star/baseline.csv
```

Use `--workers 1` when reporting single-plan latency. Multiple workers reduce
batch wall-clock time but do not define the latency of one plan.

`--cnn-context-window-size` changes the centred physical context span while
retaining the frozen 9 x 9 x 9 V5A-0 tensor input. Its production value is 9;
3/6/12/15 are reserved for controlled sensitivity experiments.

## Maintained ablations

The unified suite retains ablations that directly test components of the final
algorithm: random candidate ranking, no queue reuse, global rather than
tree-crown candidate generation, no stagnation fallback, masked/no-wind local
features, no energy parent selection and no rewiring. Retired experimental
neural rerankers are not selectable.

Historical numerical conclusions are frozen in
`3D/ABLATION_CONCLUSIONS_ARCHIVE.md`. They are evidence records, not runnable
production configurations.

## RRT*former-3D learning baseline (experimental)

The official RRT*former 3D source is located at
`3D/external/RRTformer/3d`.  The local experimental revision fixes the original
3D coordinate normalization, represents all three axes, masks padded tree
tokens, adds explicit goal conditioning, bounds normalized output coordinates,
and caches the static occupancy-volume encoding during online planning.  It is
therefore reported as an adapted RRT*former-3D baseline, not as an unchanged
execution of the authors' release.

Prepare the project Energy-A* paths, train, and evaluate next-point prediction:

```powershell
python 3D/external/RRTformer/3d/project_pipeline_3d.py `
  --stages prepare train evaluate `
  --source datasets/scenarios_3d_all_u258_quality_seed42/scenarios `
  --dataset datasets/rrtformer_3d_energy_teacher_g32_seed42 `
  --checkpoint 3D/models/learning_baselines/rrtformer_3d.pt `
  --grid-size 32 `
  --samples-per-scene 8 `
  --epochs 40 `
  --early-stop 8 `
  --batch-size 8 `
  --loader-workers 0 `
  --device auto
```

Run a held-out first-solution planning screen:

```powershell
python 3D/benchmark_planner_suite_3d.py `
  --map-list 3D/benchmark_results/test_maps_30.txt `
  --one-wind-per-map `
  --planners energy_rrt_star rrtformer_3d `
  --reference rrtformer_3d `
  --rrtformer-model 3D/models/learning_baselines/rrtformer_3d.pt `
  --rrtformer-rate 0.65 `
  --rrtformer-sampling-std 0.06 `
  --num-maps 30 `
  --pairs-per-map 3 `
  --runs 3 `
  --sample-steps 600 `
  --stop-policy first `
  --workers 1 `
  --torch-threads 1 `
  --device cpu `
  --output 3D/benchmark_results/learning_baselines/rrtformer_first.csv
```

Use one worker for latency reporting. Multiple CPU workers each load a separate
model and are appropriate only after checking available RAM.

## NRRT*-3D learning baseline (experimental)

The official MIT-licensed NRRT*/NIRRT* source is vendored at
`3D/external/nirrt_star` from commit
`285dd248b7e9c0c23e4b6362fcd6bdc8166457e7`.  The project adapter preserves the
official PointNet++ path-region segmentation idea while replacing Open3D point
sampling with a NumPy implementation and connecting the predicted region to the
same voxel collision, directional energy cost, parent-selection and rewiring
backend used by the other 3D planners.

For every teacher scenario the preparation stage draws a uniform free-space
point cloud.  Its six input channels are normalized xyz, start mask, goal mask
and remaining-free-space mask.  A point is positive when it lies within the
configured radius of the Energy-A* teacher path.  PointNet++ predicts the
path-region score once per planning query; online NRRT* mixes samples from that
region with direct-goal and uniform-global samples.

Prepare, train and evaluate NRRT*-3D alone:

```powershell
python 3D/external/nirrt_star/project_pipeline_3d.py `
  --stages prepare train evaluate `
  --source datasets/scenarios_3d_all_u258_quality_seed42/scenarios `
  --dataset datasets/nrrt_star_3d_pointcloud_seed42 `
  --checkpoint 3D/models/learning_baselines/nrrt_star_3d.pt `
  --n-points 2048 `
  --path-radius 10 `
  --endpoint-radius 10 `
  --epochs 40 `
  --early-stop 8 `
  --val-every 2 `
  --batch-size 2 `
  --preload-data `
  --loader-workers 0 `
  --device auto
```

NRRT* trains in FP32 by default because the official PointNet++ operations can
overflow in FP16. `--amp` is available only as an explicit hardware-dependent
opt-in. The maintained adapter scripts farthest-point sampling, reuses MSG
distance tensors, replaces full neighbor sorting with exact top-k selection,
preloads the roughly 100 MB training/validation tensors into RAM, and validates
every two epochs. `--resume` continues from `*_last.pt` when available, or
warm-starts an older best-only checkpoint. A 1024-point, few-scene smoke test
verifies the pipeline but must not be used as a reported model.

## Train both learned comparison baselines

The sequential driver runs NRRT*-3D first and RRT*former-3D second, preventing
the two models from competing for GPU memory.  Each model still writes its own
dataset, checkpoint, history and test metrics; the driver additionally writes a
bundle manifest containing the exact child commands and elapsed times.

```powershell
python 3D/run_learning_guided_baseline_training_3d.py `
  --models nrrt rrtformer `
  --stages prepare train evaluate `
  --source datasets/scenarios_3d_all_u258_quality_seed42/scenarios `
  --nrrt-dataset datasets/nrrt_star_3d_pointcloud_seed42 `
  --nrrt-checkpoint 3D/models/learning_baselines/nrrt_star_3d.pt `
  --nrrt-n-points 2048 `
  --nrrt-epochs 40 `
  --nrrt-early-stop 8 `
  --nrrt-val-every 2 `
  --nrrt-batch-size 2 `
  --rrtformer-dataset datasets/rrtformer_3d_energy_teacher_g32_seed42 `
  --rrtformer-checkpoint 3D/models/learning_baselines/rrtformer_3d.pt `
  --rrtformer-grid-size 32 `
  --rrtformer-samples-per-scene 8 `
  --rrtformer-epochs 40 `
  --rrtformer-batch-size 8 `
  --loader-workers 0 `
  --device auto
```

Omit `--overwrite-data` to resume from validated prepared datasets.  Supplying
it deliberately recreates both generated datasets before training.

If an older NRRT* run is interrupted after at least one validation, restart the
combined command with `--nrrt-resume`. The first restart may warm-start from the
best checkpoint because the old runner did not write `*_last.pt`; every epoch
completed by the accelerated runner writes a full optimizer-aware last
checkpoint thereafter.

## Full manuscript experiment protocol

Fixed-iteration convergence, CNN-rate sensitivity and the retained component
ablation use the same held-out scale as the main planning benchmark: 30
geometries x 3 inlet wind speeds x 3 endpoint pairs = 270 scenes. Every
stochastic planner/configuration uses three seeds, giving 810 runs. Energy A*
is deterministic and therefore runs once per scene (270 runs) as the discrete
reference at 1,000 iterations. Fixed-iteration convergence alone runs to
300/600/1,000 iterations. CNN-rate, context-window and component ablations stop
at the first feasible solution, using 600 iterations only as the failure cap.

### Selective learned-baseline main-table rerun

The existing stage-2 main-table entry point can run only NRRT*-3D and
RRT*former-3D, reuse all completed algorithms, and merge the two new columns
into the combined first-solution table. It reads the final CNN main-table batch
as an endpoint source so every map, wind, start and goal is identical. `--resume`
loads compatible wide and `_runs.csv` checkpoints and skips complete map-wind
cases. Atomic CSV writes retry transient Windows sharing violations.

```powershell
python 3D/run_stage2_new_comparisons_3d.py `
  --stages test run merge `
  --planners nrrt_star_3d rrtformer_3d `
  --resume `
  --workers 6 `
  --execute
```

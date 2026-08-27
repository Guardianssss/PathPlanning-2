# Optimized V7-3 CNN-RRT* final baseline

All experiments after 2026-08-21 use **Optimized V7-3 CNN-RRT*** as the
reference implementation. It consists of two frozen models and the optimized
online planner:

- `3D/models/optimized_v73/prefilter_v5a0.pt`: 30-candidate PatchCNN prefilter;
- `3D/models/optimized_v73/ranker_v73.pt`: top-eight V7-3 online-energy ranker;
- `CNNRRTStar3D`: live re-steering, admissible neighbor rejection, directed
  collision/energy caches, vectorized supercover collision checking and cached
  dense-wind segment sampling.

The deployment settings are stored in `baseline_config.json`. Edge energy is
directional, so A-to-B and B-to-A are never treated as the same cached value.
The production sampler uses three mutually exclusive branches: 5% direct goal
sampling, 80% CNN-ranked candidates and 15% uniform global exploration. The
CNN candidate pool remains anchored to tree-frontier leaves; there is no
separate unscored frontier branch. After 100 iterations without goal-progress,
15 percentage points move from CNN ranking to global exploration (5/65/30).

## Standard run

```powershell
python 3D/run_optimized_v73_3d.py `
  --num-maps 30 `
  --pairs-per-map 3 `
  --runs 3 `
  --stop-policy first `
  --workers 1 `
  --output 3D/benchmark_results/optimized_v73/baseline.csv
```

Use `--workers 1` for single-plan latency evidence. Use `--workers 6` only to
reduce batch wall-clock time. Future variants must keep maps, endpoints, seeds,
stop policy and budgets paired with this baseline.

## Retained reproducibility inputs

- `datasets/scenarios_3d_all_u258_quality_seed42`
- `datasets/shards_3d_all_u258_quality_seed42`
- `datasets/shards_3d_v7_phase_candidate_groups_seed42`
- `3D/benchmark_results/test_maps_30.txt`
- CFD geometry and wind-field inputs used by `benchmark_planner_suite_3d.py`

Historical experimental artifacts were removed after their conclusions were
frozen in `3D/ABLATION_CONCLUSIONS_ARCHIVE.md`.

## Current component ablation

The maintained component-ablation runner uses the production 5/80/15 sampler,
600 fixed iterations, 30 held-out maps, three endpoint pairs and three paired
random repeats. It compares the complete planner with random two-stage ranking,
a globally uniform CNN candidate pool, disabled stagnation fallback, disabled
queue reuse and masked local wind-patch channels. Energy-RRT* and
Energy-Frontier-RRT* are retained as non-learned objective/guidance controls.

```powershell
python 3D/run_component_ablation_8015_3d.py `
  --stages test run `
  --workers 6 `
  --overwrite `
  --execute
```

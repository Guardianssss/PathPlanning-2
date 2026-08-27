# Cleanup manifest — 2026-08-21

The project baseline was frozen as **Optimized V7-3 CNN-RRT*** before cleanup.
The final ranker and prefilter were copied to `3D/models/optimized_v73` and
verified against their source SHA-256 hashes.

## Permanently removed result trees

- `3D/benchmark_results/patchcnn_architecture_ablation`
- `3D/benchmark_results/patchcnn_v5_ablation`
- `3D/benchmark_results/patchcnn_v5a_refinement`
- `3D/benchmark_results/energy_path_ablation`
- `3D/benchmark_results/v6_candidate_set_ablation`
- `3D/benchmark_results/v7_planner_aligned_ablation`
- `3D/benchmark_results/runtime_ab`

Formal manuscript results in `paper_rerun_2026`, the test-map manifest, and
unrelated sensitivity/CFD outputs were retained.

## Permanently removed generated datasets

- `datasets/scenarios_all`
- `datasets/scenarios_all_p9`
- `datasets/scenarios_all_p12`
- `datasets/scenarios_all_p15`
- `datasets/shards_3d_all_u258_quality_p3_seed42`
- `datasets/shards_3d_all_u258_quality_p6_seed42`
- `datasets/shards_3d_all_u258_quality_p12_seed42`
- `datasets/shards_3d_all_u258_quality_p15_seed42`
- `datasets/shards_3d_online_energy_seed42`
- `datasets/shards_3d_v5_grouped_u258_seed42`
- `datasets/shards_3d_v6_candidate_groups_seed42`

The deleted result and dataset trees occupied approximately **74.338 GiB**.
Tracked result files remain recoverable from Git history; ignored generated
datasets are not recoverable from Git and must be regenerated if needed.

## Removed experimental code

The V0--V5A5 architecture runners, V5/V5A refinement runners, E-series runner,
V6/V7 ablation runners, their comparison/finalization utilities, obsolete
experiment notes, and the architecture-ablation-only test were removed. The
runtime model registries were reduced to the production pair:

- prefilter architecture: `v5a0`;
- candidate-ranker architecture: `v7_relative` (V7-3).

Generic dataset generation, production training, planner benchmarking, paper
experiments, sensitivity analysis, and fine-grained timing utilities remain.

## Retained reproducibility data

- `datasets/scenarios_3d_all_u258_quality_seed42`
- `datasets/shards_3d_all_u258_quality_seed42`
- `datasets/shards_3d_v7_phase_candidate_groups_seed42`

## Retained conclusions

Numerical outcomes and selection decisions from the removed ablations are in
`3D/ABLATION_CONCLUSIONS_ARCHIVE.md`.

# Cleanup manifest — 2026-08-21

This manifest records the 2026-08-21 cleanup and the final 2026-08-27
retirement of the intermediate V7-3 line. The production baseline is now
**Final CNN-RRT***, and its only neural checkpoint is stored in
`3D/models/final_cnn_rrt_star` with a verified SHA-256 hash.

## Permanently removed result trees

- `3D/benchmark_results/patchcnn_architecture_ablation`
- `3D/benchmark_results/patchcnn_v5_ablation`
- `3D/benchmark_results/patchcnn_v5a_refinement`
- `3D/benchmark_results/energy_path_ablation`
- `3D/benchmark_results/v6_candidate_set_ablation`
- `3D/benchmark_results/v7_planner_aligned_ablation`
- `3D/benchmark_results/runtime_ab`

The existing manuscript files in `paper_rerun_2026` were retained only as
legacy comparator/source records. Their CNN columns were produced before the
final baseline was frozen and are rejected by the current paper result scripts
until the Final CNN-RRT* jobs are rerun and their metadata contains
`final_cnn_rrt_star_v1`.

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
runtime model registry was reduced to one production network:

- candidate-ranking architecture: `v5a0`.

On 2026-08-27 the remaining V7-3 ranker implementation, training and dataset
generators, checkpoints, score/wind ablation models, result folder and
candidate-group dataset were also deleted. The supported entry point became
`3D/run_final_cnn_rrt_star_3d.py`.

Generic dataset generation, production training, planner benchmarking, paper
experiments, sensitivity analysis, and fine-grained timing utilities remain.

## Retained reproducibility data

- `datasets/scenarios_3d_all_u258_quality_seed42`
- `datasets/shards_3d_all_u258_quality_seed42`

## Retained conclusions

Numerical outcomes and selection decisions from the removed ablations are in
`3D/ABLATION_CONCLUSIONS_ARCHIVE.md`.

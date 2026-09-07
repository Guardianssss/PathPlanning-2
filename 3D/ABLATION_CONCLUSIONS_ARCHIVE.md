# Archived ablation conclusions

This file preserves the decisions that led to the final baseline after the
large intermediate checkpoints, result bundles and experiment-specific runners
were removed. Values below are copied from the completed experiment summaries.

## V0--V4 PatchCNN architecture study

- V1 fixed odd-grid center alignment and gave the best overall early trade-off:
  test PR-AUC 0.7037 versus 0.6938 for V0, with similar inference latency.
- V2--V4 improved selected offline calibration/accuracy metrics but increased
  batch latency to 2.31--3.35 times V0.
- Planner evidence did not track offline classification monotonically. V1
  reduced common-success energy by 0.73% versus V0; V3 and V4 increased it.
- Conclusion: center alignment was retained, while deeper ConvNeXt/attention/
  conditioning additions were not accepted solely on offline metrics.

## V5 structural study

- V5-A produced the lowest common-success planner energy (226.62 J) and the
  earliest mean first solution (142.53 iterations) among V1 and V5-A--V5-E.
- More elaborate ranking and auxiliary energy heads improved some offline group
  metrics but did not consistently improve online path energy.
- Conclusion: V5-A became the compact prefilter family; V5-B--V5-E were retired.

## V5-A refinement study

- V5A-1 had the best offline PR-AUC (0.5512), while V5A-5 had the best ECE
  (0.1437); neither translated into lower planner energy.
- The unchanged V5A-0 obtained the lowest common-success planner energy
  (229.43 J). Later refinements ranged from 231.97 to 237.57 J.
- Conclusion: freeze V5A-0 as the fast first-stage prefilter. Do not select the
  deployment model from offline PR-AUC or calibration alone.

## Energy-path E-series study

- Increasing online state, residual and loss complexity greatly increased
  evaluation time without a stable held-out path-energy gain.
- Conclusion: abandon the E-series as a deployment line; retain its lesson that
  planner-aligned online evaluation is the selection criterion.

## V6 candidate-set study

- V6-3 achieved the best offline test regret (10.00 J) and top-1 (0.333), but
  the online planner did not reproduce that advantage.
- V6-4 gave the lowest V6 common-success energy (242.73 J), only marginally
  different from the simpler reference, while two-stage variants took about
  12.5--13.8 s versus 8.57 s for V6-0 in the historical implementation.
- Conclusion: stale projected queues and offline/online mismatch dominated;
  candidate-set complexity alone was not sufficient.

## V7 planner-aligned study

- V7-1 showed that queuing original targets and re-steering against the live
  tree reduced stale-projection cost.
- V7-3 combined relative state with the composite planner-aligned loss. In the
  90-run first-solution screen it achieved 240.10 J, 152.14 iterations and
  10.82 s in the historical, unoptimized planner.
- V7-4 had slightly lower first-solution and fixed-budget mean energy, but its
  gain was small and its model was more complex. V7-3 was therefore selected
  only as an intermediate candidate ranker at that stage of the study.
- At fixed 600 iterations, V7-3 achieved 226.68 J versus 226.90 J for V7-0;
  differences among V7-0/V7-3/V7-4 were small, reinforcing the need to control
  online overhead.
- Later controlled ablations found no dependable path-energy benefit from the
  learned residual or the candidate-level explicit-physics reranker. Those
  modules and their checkpoints were retired; target re-steering and the
  shortlist/queue design were the useful mechanisms carried forward.

## Runtime optimization decision

- Fine-grained profiling identified parent selection and rewiring as the main
  stages, with collision and edge-energy evaluation as the dominant primitives.
- The final implementation shares collision results between parent selection
  and rewiring, caches directed collision/energy queries, applies an admissible
  lower-bound rejection, vectorizes supercover collision checks, and caches
  dense-wind segment samples.
- In a paired 90-run A/B test, mean search time decreased from 2.110 s to
  1.490 s (29.35% lower; 1.416x speedup), with zero differences in path,
  energy, length, expanded nodes, first-success step or total steps.

## Final decision

The retained baseline is **Final CNN-RRT***: V5A-0 local 3D CNN candidate
ranking + tree-crown-anchored multi-scale candidate generation + Top-8
screening + Top-6 candidate queue + wind-energy parent selection and rewiring.
All future improvements must use this exact configuration with paired cases and
seeds. The V7 values above are historical evidence only and no longer identify
a runnable model.

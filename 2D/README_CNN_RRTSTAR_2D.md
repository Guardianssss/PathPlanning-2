# CNN 引导的二维能耗 RRT* 流水线

本目录实现 `list.md` 中定义的固定高度二维流程。旧版二维代码保留在当前工作区的 `2D-old/`；新规划器使用独立的 8 通道特征合约，不兼容旧 2D 或 3D checkpoint。

## 数据约定

- 坐标：`Fluent (X,Y,Z) -> Grid (X,Z,Y)`；Fluent 的 `Y` 是高度。
- 二维风：`(wind_x, wind_y) = (Fluent vx, Fluent vz)`。
- 每个切片保存障碍、有效掩膜、平面风、可选垂直风及几何/工况元数据。
- `geometry_id` 在生成端点与 Patch 前完成 train/val/test 划分，避免城市布局泄漏。

## 完整命令

```powershell
python 2D/extract_fluent_slices_2d.py --input 3D/fluent_batch/wind_fields --metadata-dir 3D/fluent_batch/geometry --altitudes 10 20 30 50 70 --output datasets/fluent_slices_2d
python 2D/generate_dataset_2d_fluent.py --slices datasets/fluent_slices_2d --pairs-per-slice 4 --seed 42 --workers 8 --resume --output datasets/scenarios_2d_fluent
python 2D/extract_shards_2d.py --input datasets/scenarios_2d_fluent --patch-size 9 --negative-ratio 3 --seed 42 --output datasets/shards_2d_fluent_8ch_p9_seed42
python 2D/train_patch_cnn_2d.py --dataset datasets/shards_2d_fluent_8ch_p9_seed42 --epochs 80 --batch-size 64 --loader-workers 0 --output models/patch_cnn_2d_fluent_p9_seed42.pt
python 2D/eval_patch_cnn_2d.py --dataset datasets/shards_2d_fluent_8ch_p9_seed42 --checkpoint models/patch_cnn_2d_fluent_p9_seed42.pt --split test
python 2D/benchmark_planner_suite_2d.py --cases datasets/scenarios_2d_fluent/test --planners distance_astar energy_astar rrt_star energy_rrt_star global_neural_rrt_star cnn_rrt_star_no_queue cnn_rrt_star --cnn-checkpoint models/patch_cnn_2d_fluent_p9_seed42.pt --endpoint-pairs 3 --runs 3 --stop-policy first_solution --workers 4 --output 2D/benchmark_results/fluent_2d_first_solution_v2
python 2D/benchmark_planner_suite_2d.py --cases datasets/scenarios_2d_fluent/test --planners rrt_star informed_rrt_star energy_rrt_star global_neural_rrt_star cnn_rrt_star_no_queue cnn_rrt_star --cnn-checkpoint models/patch_cnn_2d_fluent_p9_seed42.pt --runs 3 --stop-policy fixed_budget --budget 3000 --workers 4 --output 2D/benchmark_results/fluent_2d_convergence
```

训练器按 shard 流式读取，每个压缩文件每个 epoch 只解压一次。可先用 `--scan-only` 检查 shard 数量和正负样本统计；训练过程中用 `--log-every` 控制 batch 级日志间隔。

教师数据脚本使用 `EnergyAStarTeacher2D`。`--workers` 启动多个进程并行处理切片（CPU 密集型 A* 不使用受 GIL 限制的线程）；`--resume` 仅复用随机种子、端点距离和源切片均匹配的完整结果。

`global_neural_rrt_star` 使用 50% PatchCNN 全局候选排序和 50% 全局均匀采样，不包含前沿、候选复用或停滞自适应，是对 Wang 等人 NRRT* 逻辑的 PatchCNN 适配基线，但不是其密集分割网络的逐字复现。`cnn_rrt_star_no_queue` 是只关闭候选队列复用的消融；旧名称 `neural_rrt_star` 保留为兼容别名，不应在论文中标为原版 Neural RRT*。`cnn_rrt_star` 使用 6 元素候选队列。主实验使用 `first_solution`，收敛实验可改为 `fixed_budget` 并通过 `--budget` 设置预算。

## 单独工具

```powershell
python 2D/energy_dijkstra_teacher_2d.py --slice datasets/fluent_slices_2d/case__z20.npz --start 5 5 --goal 90 90 --mode energy
python 2D/visualize_fluent_slice_wind.py --slice datasets/fluent_slices_2d/case__z20.npz --output 2D/slice.png
python 2D/visualize_fluent_slice_wind.py --slice datasets/scenarios_2d_fluent/test/case__z20__pair000.npz --path datasets/scenarios_2d_fluent/test/case__z20__pair000.npz --show
python 2D/visualize_fluent_slice_wind.py --slice datasets/fluent_slices_2d/case__z20.npz --start 5 5 --goal 90 90 --planners rrt_star energy_rrt_star cnn_rrt_star --cnn-checkpoint models/patch_cnn_2d_fluent_p9_seed42.pt --show-tree --stride 2 --output 2D/planner_comparison.png
pytest -q tests/test_cnn_rrt_2d_fluent.py
```

切片可视化默认与 3D 工具一致：每个非障碍且非静风栅格绘制一个等长箭头，箭头方向表示水平风向，颜色表示含垂直分量的总风速。图像过密时可添加 `--stride 2`（或更大整数）降低箭头数量。
`--planners` 可选择 benchmark 中注册的所有算法，包括 A*、RRT*、Informed RRT*、全局学习采样、no-queue 消融和完整 CNN RRT*；各算法使用固定颜色与线型。`--show-tree` 控制是否显示 RRT 系列探索树，`--tree-alpha` 控制树透明度。使用生成的场景 NPZ 作为 `--path` 时，会同时显示其中已有的距离 A* 和能量 A* 教师路径，并自动读取起终点。

首解实验应使用距离/能量 A*、RRT*、Energy RRT*、`global_neural_rrt_star`、`cnn_rrt_star_no_queue` 和完整 CNN RRT*。Informed RRT* 在获得首解后才启用椭圆采样，因此只应加入 `fixed_budget` 收敛实验；若在 `first_solution` 模式选择它，程序会给出警告。

Benchmark 运行期间会持续写入 `runs.partial.csv`，完成后原子替换为 `runs.csv`。若运行被中断，使用完全相同的命令并添加 `--resume` 即可跳过已完成任务。`--checkpoint-every` 控制刷新间隔；多进程 `--chunksize 0` 会自动把同一场景的全部算法/重复运行组成一个 chunk，也可以传入正整数手动覆盖。
需要论文或归档输出时，可添加 `--export-bundle 2D/slice`，同时生成可编辑文本的 SVG、PDF 和 600 dpi TIFF。

切片生成后可先检查同一工况不同高度间的重复障碍分布。默认命令仅预览；确认后添加 `--apply` 才会删除，并同步更新 `manifest.json`：

```powershell
python 2D/deduplicate_fluent_slices_2d.py --input datasets/fluent_slices_2d --report 2D/deduplication_preview.json
python 2D/deduplicate_fluent_slices_2d.py --input datasets/fluent_slices_2d --apply
```

共享实现位于：

- `common/wind/uav_energy_2d.py`：教师、RRT*、重连、目标连接和独立评估共用的能耗模型；
- `sample_search/nn_sampling_patch_2d.py`：`uav_energy_2d_8ch_v1` 特征与严格 checkpoint 加载；
- `sample_search/rrt_star_cnn_2d_fluent.py`：`EnergyRRTStar2D` 与 `CNNRRTStar2DFluent`。

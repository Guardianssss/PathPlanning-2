# 3D 能耗教师 → 12 通道 CNN → CNN-RRT*

核心文件：

- `energy_dijkstra_teacher_3d.py`：离散图全局能耗最优教师（Dijkstra参考实现 + 可采纳下界A*加速实现）。
- `generate_dataset_3d.py`：只生成教师原始路径场景，不运行 A* 或 B 样条。
- `extract_shards.py`：提取 12 通道 patch 与分层困难负样本。
- `train_patch_cnn_3d.py`：中心/上下文双分支分类器，按验证集 PR-AUC 选模型。
- `rrt_star_cnn_3d.py`：加载严格版本化 checkpoint，并用共享能耗模型重布线。

Fluent 风场二维切片由 `visualize_fluent_building_wind.py` 生成。默认显示等长箭头，
也可通过 `--slice-wind-style heatmap` 切换为使用相同风速颜色映射的热力图。
指定 `--slice-output` 时，图片只导出 100×100 栅格绘图区，不包含风速色条、
坐标轴或标题；交互窗口仍保留这些辅助元素。输出支持 `.png`、`.tiff`、
`.svg` 和 `.pdf`，栅格格式以 600 dpi 保存：

```powershell
python 3D/visualize_fluent_building_wind.py --case building_sparse_0011__u8 --slice-z 20 --slice-wind-style heatmap --slice-output slice.png
```

共享边代价单位为 J：沿边以 1 m 间隔平均采样风场，阻力推进能耗采用
`0.5*rho*Cd*A/eta * airspeed^3 * flight_time`，爬升附加能耗采用
`m*g*max(dz,0)/climb_efficiency`。下降不假设能量回收，因而没有负能耗。

完整调用：

```powershell
python 3D/generate_dataset_3d.py --mesh-family sparse normal dense --wind-speeds 2 5 8 --num-maps 0 --accepted-per-case 8 --quality-policy stratified --quality-ratios 0.25 0.30 0.45 --candidate-multiplier 2 --validation-fraction 0.2 --test-fraction 0.2 --workers 2 --output datasets/scenarios_3d_energy
python 3D/extract_shards.py --input datasets/scenarios_3d_energy/scenarios --output datasets/patches_3d_12ch_p12 --patch-size 12 --wind-reference-speed 15 --negatives-per-positive 3 --max-positives-per-scenario 128
python 3D/train_patch_cnn_3d.py --dataset datasets/patches_3d_12ch_p12 --output models/patch_cnn_3d_12ch.pt --epochs 80 --batch-size 64 --quality-ratios 0.25 0.30 0.45 --loader-workers 0
python 3D/benchmark_rrt_vs_cnn.py --model models/patch_cnn_3d_u258_quality_p9_seed42.pt --map-list datasets/scenarios_3d_energy/test_maps.txt --teacher
```

## 多算法论文对比

`benchmark_planner_suite_3d.py` 在相同地图、起终点、随机种子、碰撞检测、
扩展步长和采样预算下统一比较三类算法：

- 几何图搜索：Distance A*、Theta*、Lazy Theta*；
- 经典采样规划：RRT、RRT-Connect、RRT*、Tangent-RRT* 3D；
- 能耗与学习基线：Energy-RRT*、Energy-Frontier-RRT*、Energy A* 教师、CNN-RRT*。

其中 Energy-RRT* 只把 RRT* 的边目标替换为共享能耗模型；
Energy-Frontier-RRT* 进一步加入不依赖神经网络的目标/前沿/全局混合采样。
二者分别用于隔离能耗目标和手工采样引导的贡献。

推荐先运行论文核心算法组：

```powershell
python 3D/benchmark_planner_suite_3d.py `
  --map-list 3D/benchmark_results/test_maps_30.txt `
  --planners distance_astar rrt rrt_connect rrt_star energy_rrt_star energy_frontier_rrt_star cnn_rrt_star `
  --reference cnn_rrt_star --num-maps 30 --pairs-per-map 3 `
  --runs 3 --sample-steps 3000 --stop-policy first `
  -o 3D/benchmark_results/planner_suite.csv
```

多算法脚本的 `--model` 默认为 `auto`，会按修改时间从新到旧扫描
`models/patch_cnn_3d*.pt`，并使用当前规划器的严格加载器验证特征版本、
12 通道顺序和 patch 尺寸。目前仓库中兼容模型为
`models/patch_cnn_3d_u258_quality_p9_seed42.pt`；旧 8 通道 checkpoint 会被跳过。

正式批处理前可先执行接口审计，无需加载 CFD 数据：

```powershell
python 3D/benchmark_planner_suite_3d.py --planners all --audit-only
```

该命令在小型三维风场上实际构造并运行每种算法，而不只是检查导入。
`--list-planners` 可仅查看当前注册算法及其优化目标。

运行全部算法（包含较慢的三维网格搜索）：

```powershell
python 3D/benchmark_planner_suite_3d.py `
  --map-list 3D/benchmark_results/test_maps_30.txt `
  --planners all --reference cnn_rrt_star `
  -o 3D/benchmark_results/planner_suite_all.csv
```

输出包括：`*_runs.csv`（逐次运行）、`*_summary.csv`（算法汇总）、
`*_paired.csv`（与参考算法的成对场景比较）、`*_tests.csv`
（地图级 Wilcoxon 检验与 Holm 校正）和 `*_metadata.json`（完整参数）。
成功率使用全部尝试；路径指标使用成功运行；成对结果对每个算法与参考算法分别取
共同成功场景，避免因某个弱算法失败而丢弃其他算法的有效样本。

## 五项消融实验

“无风场通道”模型复用同一份 12 通道 Shard 和相同网络结构，仅在训练、验证与
推理时把 `wind_x`、`wind_y`、`wind_z`、`wind_goal_alignment` 四个通道置零：

```powershell
python 3D/train_patch_cnn_3d.py `
  --dataset datasets/shards_3d_all_u258_quality_seed42 `
  --output models/patch_cnn_3d_u258_quality_no_wind_p9_seed42.pt `
  --epochs 80 --batch-size 64 --quality-ratios 0.25 0.30 0.45 `
  --loader-workers 0 --no-wind-channels
```

训练完成后，一条命令运行 P9 完整模型和五项单因素消融：

```powershell
python 3D/benchmark_planner_suite_3d.py `
  --map-list 3D/benchmark_results/test_maps_30.txt `
  --one-wind-per-map `
  --planners energy_rrt_star energy_frontier_rrt_star cnn_rrt_star cnn_rrt_star_random_rank cnn_rrt_star_no_frontier cnn_rrt_star_no_queue cnn_rrt_star_no_stagnation cnn_rrt_star_no_wind `
  --model models/patch_cnn_3d_u258_quality_p9_seed42.pt `
  --no-wind-model models/patch_cnn_3d_u258_quality_no_wind_p9_seed42.pt `
  --reference cnn_rrt_star --num-maps 30 --pairs-per-map 3 `
  --runs 1 --workers 4 --torch-threads 1 `
  --sample-steps 3000 --stop-policy first `
  -o 3D/benchmark_results/planner_ablation.csv
```

五个注册名依次对应随机候选排序、无前沿采样、每次推理只使用一个候选（无候选队列）、
固定全局采样率（无停滞自适应）和无风场输入。无前沿变体把 0.20 前沿概率全部
转移到全局采样，并保留停滞时增加 0.15 全局概率的机制。随机排序仍执行 CNN 推理，以避免
把“取消排序”和“取消推理开销”混为同一个变量。逐次运行文件额外记录
`stagnation_event_count` 与 `stagnation_active_steps`，用于核验停滞机制是否触发。
`*_paired.csv` 对每个变体分别与完整模型配对，并给出以地图为聚类单位的
Bootstrap 95% 置信区间；`--bootstrap-samples` 默认使用 10,000 次重采样。
`--one-wind-per-map` 为每个保留几何选择一个风场，并按地图顺序循环使用
2、5、8 m/s，使 30 个地图工况在三种风速间各占 10 个；配合每图 3 个端点和
`--runs 1`，每种算法共运行 90 次。`--workers 4` 按地图启用 4 个独立进程，
从而保持随机种子隔离；`--torch-threads 1` 避免多个进程内部线程过度竞争。

Python 中调用规划器：

```python
from python_motion_planning.path_planner.sample_search.rrt_star_cnn_3d import CNNRRTStar3D

planner = CNNRRTStar3D(
    model_path="models/patch_cnn_3d_u258_quality_p9_seed42.pt",
    map_=map_, start=start, goal=goal,
    max_sample_step=3000,
)
path, info = planner.plan()
```

旧 checkpoint 不包含 12 通道的版本、顺序、patch 尺寸和风速标尺，加载时会直接报错；不能静默兼容。

训练器按压缩Shard流式读取，每次只在内存中保留一个Shard，适用于16 GB内存电脑。
`--quality-ratios`仅对训练集执行逐epoch轮换下采样，验证集保持自然分布；
`--loader-workers 0`内存占用最低。每次验证PR-AUC刷新时立即保存最佳checkpoint。

## PatchCNN3D V0–V4 网络结构消融

五个版本严格复用同一份P9 Shard、场景级 train/val/test 划分、困难负样本、数据增强、
损失函数和随机种子，只逐步改变网络结构：

| 版本 | 唯一新增改动 |
|---|---|
| V0 | 原始PatchCNN3D，`9³ -> MaxPool -> 4³` |
| V1 | 用步长卷积将`9³ -> 5³`，获得唯一中心；参数量与V0相同 |
| V2 | V1普通细化卷积替换为带GRN的3D ConvNeXt-V2残差块 |
| V3 | V2的平均上下文改为单中心查询注意力 |
| V4 | V3改为显式`8通道空间张量 + 4维目标条件`，通过FiLM注入；12通道Shard由无参数适配层即时拆分 |

本仓库已有的正式共享数据集可直接使用，无需重复提取：

```powershell
python 3D/run_patch_cnn_architecture_ablation_3d.py `
  --stages prepare train compare `
  --dataset datasets/shards_3d_all_u258_quality_seed42 `
  --epochs 80 --batch-size 64 --loader-workers 0 --device auto
```

如果数据集不存在，`prepare`阶段会从`--scenarios`指定的教师场景生成一次共享P9数据集。
程序按V0到V4依次训练，避免五个模型同时占用GPU显存；完成的模型自动跳过。中断后使用
同一命令并增加`--resume`，程序会读取每个模型的`model.last.pt`继续训练。

每个`V*`目录保存：

- `model.pt`：验证集PR-AUC最佳的部署checkpoint；
- `model.last.pt`：优化器、学习率调度器和当前epoch的续训状态；
- `model.history.csv`：每轮训练损失、验证指标、学习率和耗时；
- `model.results.json`：数据指纹、参数量、最佳epoch和独立测试集指标。

模型横评输出为`model_comparison.csv/json`，并在`figures/`生成测试指标柱状图和训练曲线。
只重新生成横评时使用：

```powershell
python 3D/run_patch_cnn_architecture_ablation_3d.py --stages compare
```

最终论文结论还应比较模型进入规划器后的表现。下面在同一保留地图、端点、种子和600次
迭代预算下分别测试五个checkpoint，并使用6个地图级进程：

```powershell
python 3D/run_patch_cnn_architecture_ablation_3d.py `
  --stages planner `
  --planner-map-list 3D/benchmark_results/test_maps_30.txt `
  --planner-num-maps 30 --planner-pairs-per-map 3 --planner-runs 3 `
  --planner-sample-steps 600 --planner-workers 6
```

输出`planner_comparison.csv`，包含成功率、能耗、首次解迭代、扩展节点、总时间和CNN推理
时间。模型测试PR-AUC只能说明候选分类能力，最终应以规划成功率、共同成功样本能耗和在线
推理开销共同判断最佳版本。

仅用于检查程序的快速模式如下；其结果带有`debug_run=true`，不能写入论文：

```powershell
python 3D/run_patch_cnn_architecture_ablation_3d.py `
  --stages train compare --epochs 1 `
  --max-train-batches 2 --max-eval-batches 2 `
  --run-dir 3D/benchmark_results/patchcnn_architecture_smoke
```

## 小窗口与 4.8 敏感性/压力测试

12 通道提取器和 PatchCNN 支持 `3、6、9、12、15` 五种立方窗口。小窗口仍使用相同四层
Conv3d、中心体素与全局上下文头，因此不同窗口之间的网络参数量保持不变。
完成 P3、P6 和 P9 规划测试后，可用
`python 3D/analyze_patch_size_sensitivity.py --windows p3 p6 p9 --output-prefix 3D/benchmark_results/patch_size_small`
生成三窗口总体检验和配对检验。

`run_sensitivity_stress_3d.py` 提供论文 4.8 的可复现实验矩阵，包括迭代预算、CNN 采样
比例、候选池、候选队列、停滞阈值、物理风速/风向、风场估计失配以及端点距离/高度差。
默认设计为 30 张保留地图、每图平衡选择一个 u2/u5/u8 风场、3 组端点和 3 个规划种子。

```powershell
python 3D/run_sensitivity_stress_3d.py --list
python 3D/run_sensitivity_stress_3d.py --experiments budget cnn_rate candidates queue stagnation
python 3D/run_sensitivity_stress_3d.py --experiments wind_speed wind_direction wind_mismatch endpoint_distance endpoint_height
python 3D/run_sensitivity_stress_3d.py --experiments geometry_density
```

物理风场变换由 `--wind-scale` 和 `--wind-rotation-deg` 同时施加于规划与最终能耗评价。
`--wind-estimate-scale`、`--wind-estimate-rotation-deg` 和 `--wind-estimate-noise` 只改变规划器
可见风场，成功路径仍在真实风场中重新计算能耗，从而单独检验风场模型失配。

每个配对单因素实验完成后，按地图均值执行 Friedman 总体检验、相对默认配置的配对
Wilcoxon 检验、指标内 Holm 校正和 10,000 次地图聚类 Bootstrap：

```powershell
python 3D/analyze_sensitivity_stress_3d.py --family cnn_rate
python 3D/analyze_sensitivity_stress_3d.py --family candidates
python 3D/analyze_sensitivity_stress_3d.py --family queue
python 3D/analyze_sensitivity_stress_3d.py --family stagnation
python 3D/analyze_sensitivity_stress_3d.py --family wind_speed
python 3D/analyze_sensitivity_stress_3d.py --family wind_direction
python 3D/analyze_sensitivity_stress_3d.py --family wind_mismatch
```

端点距离和高度差分组包含不同场景，不能执行逐场景配对，仅做描述性地图级汇总：

```powershell
python 3D/analyze_sensitivity_stress_3d.py --family endpoint_distance --allow-unpaired
python 3D/analyze_sensitivity_stress_3d.py --family endpoint_height --allow-unpaired
python 3D/analyze_sensitivity_stress_3d.py --family geometry_density --allow-unpaired
```

窄通道压力测试需要独立保留的窄通道 JSON 地图和对应地图列表，运行时通过
`--narrow-geometry` 与 `--narrow-map-list` 指定；程序不会把训练/测试地图人工改造成窄通道，
以免破坏几何隔离和 CFD 风场对应关系。
### Additional guided RRT* comparison baselines

`benchmark_planner_suite_3d.py` also provides `informed_rrt_star`,
`neural_rrt_star`, and `apf_rrt_star`.  They use the same map, endpoint,
collision checker, seed, iteration budget, RRT* steering/rewiring parameters,
and external path metrics as the other sampling planners.  Neural RRT* uses
the checkpoint passed with `--model`; APF guidance can be configured with
`--apf-rate`, `--apf-step`, `--apf-attraction`, `--apf-repulsion`, and
`--apf-radius`.

Example:

```powershell
python 3D/benchmark_planner_suite_3d.py `
  --map-list 3D/benchmark_results/test_maps_30.txt `
  --one-wind-per-map --num-maps 30 --pairs-per-map 3 --runs 3 `
  --planners rrt_star informed_rrt_star neural_rrt_star apf_rrt_star cnn_rrt_star `
  --reference cnn_rrt_star --sample-steps 1000 --stop-policy budget `
  --workers 4 --torch-threads 1 `
  -o 3D/benchmark_results/guided_rrt_comparison.csv
```

With multiple workers, each worker processes a complete map before returning
its detailed logs.  The parent process prints a heartbeat every 30 seconds so
that a long first-map runtime is not mistaken for a hang.  Change the interval
with `--progress-interval 10` if more frequent feedback is desired.

### Wind-Cone-RRT* 与论文补实验

`wind_cone_rrt_star` 是受 OCRRT* 方向锥思想启发的三维风场适配：它把目标方向、局部顺风方向和 ESDF 净空梯度合成解析方向锥，同时复用 Energy-RRT* 的能耗目标、碰撞检测、重布线和停止预算。它不是 OCRRT* 的逐行复现。

```powershell
python 3D/benchmark_planner_suite_3d.py `
  --map-list 3D/benchmark_results/test_maps_30.txt --one-wind-per-map `
  --planners energy_astar energy_rrt_star energy_frontier_rrt_star wind_cone_rrt_star cnn_rrt_star `
  --reference cnn_rrt_star --sample-steps 1000 --stop-policy budget `
  --runs 3 --workers 1 -o 3D/benchmark_results/paper_rerun_2026/optimality__energy_bound.csv
```

论文缺失实验的推荐入口依赖 `tqdm`（`pip install tqdm`），默认只打印命令和写入清单；添加 `--execute` 才实际运行：

```powershell
python 3D/run_paper_experiments_3d.py --families all
python 3D/run_paper_experiments_3d.py --families optimality fixed_budget --execute
python 3D/run_paper_experiments_3d.py --families patch_size --execute
python 3D/run_paper_experiments_3d.py --families all --validate-only
python paper/scripts/update_paper_results.py
python paper/scripts/generate_paper_figures.py
```

建议先查看实验目录和基于本机历史 runs CSV 的预计时间，再按实验类型或子任务分批运行：

```powershell
# 列出四类实验、全部子任务、进程数和预计时间区间
python 3D/run_paper_experiments_3d.py --list-experiments

# 只估算，不创建结果目录
python 3D/run_paper_experiments_3d.py --experiments fixed_budget --estimate-only

# 运行一种实验
python 3D/run_paper_experiments_3d.py --experiments optimality --execute

# 只运行固定预算中的 b300/b600，稍后单独补 b1000
python 3D/run_paper_experiments_3d.py --experiments fixed_budget --jobs b300 b600 --execute
python 3D/run_paper_experiments_3d.py --experiments fixed_budget --jobs b1000 --execute

# 五种 Patch 尺寸的快速筛选（30 张地图 × 3 对端点，每场景 1 次随机重复）
python 3D/run_paper_experiments_3d.py --experiments patch_size --runs 1 --timing-workers 1 --execute

# 单独运行一个 Patch 尺寸
python 3D/run_paper_experiments_3d.py --experiments patch_size --jobs p9 --runs 1 --timing-workers 1 --execute

# CNN 采样比例敏感性：30 张保留地图 × 3 个端点 × 3 次重复，固定 600 次迭代
python 3D/run_paper_experiments_3d.py --experiments cnn_rate --workers 6 --runs 3 --execute

# 四个比例完成后进行地图级配对统计并生成 PDF/SVG/PNG/TIFF 图
python paper/scripts/analyze_cnn_rate_sensitivity.py
```

运行时有三级 `tqdm`：全体子任务、当前实验类型和当前子任务的地图进度。启动前的时间估计来自本机已有固定预算/尺寸实验的逐次中位耗时，并给出保守区间；完成首批地图后，以进度条根据实测速度计算的 ETA 为准。

固定预算矩阵使用 300、600 和 1,000 次迭代，分别覆盖典型首解附近、中期优化和经验趋稳阶段；Energy A* 边界与代表路径实验的随机规划器上限为 1,000 次。Patch 尺寸敏感性用于比较五种窗口的相对能耗--时延折中，统一使用 600 次迭代；快速筛选可加 `--runs 1`，此时每个窗口包含 30 张地图 × 3 对端点 = 90 次规划。执行时通过 `tqdm` 显示总体任务和已完成地图两级进度；如需普通日志可加 `--no-progress`。

默认并行策略为 `--workers 6 --timing-workers 1`：固定预算、Energy A* 边界和代表路径按地图使用 6 个独立进程；涉及 CNN 推理延迟结论的 Patch 尺寸实验保持单进程。每个地图进程内部的 Torch、OpenMP、MKL、OpenBLAS 和 NumExpr 线程均限制为 1，避免进程乘线程造成过度竞争。地图和重复试验使用与调度顺序无关的独立种子，因此并行不改变路径、能耗、长度或成功率的定义；但并行进程会竞争 CPU/内存，故其墙钟时间只作为运行日志，不作为论文时间证据。若机器内存不足，可改为 `--workers 3` 或 `--workers 2`；若要复核所有运行时间，则使用 `--workers 1 --timing-workers 1`。

元数据包含 Git 状态、Python/依赖版本、关键源码 SHA-256、实际进程数和 `timing_evidence_valid` 标志；验证器拒绝缺失规划器、少于预期尝试或缺少源码指纹的输出。`--save-paths` 会把成功路径写入 runs CSV 的 `path_json` 字段，供代表路径图复现。
## V5-A refinement ablation

The accelerated A0--A5 structural ablation, validation-map checkpoint
selection, and held-out planner evaluation are documented in
`3D/PATCHCNN_V5A_REFINEMENT_EXPERIMENTS.md`.  The complete pipeline is:

```powershell
python 3D/run_patch_cnn_v5a_refinement_3d.py `
  --stages prepare train select test compare `
  --device cuda --planner-workers 6 --execute
```

## V6 two-stage candidate-set ablation

The V6 planner keeps V5-A as a 30-candidate batch prefilter, projects only the
top eight candidates against the live tree, and optionally applies tree-state,
physics-residual, and candidate-set ranking. The corresponding benchmark CLI
options are `--cnn-prefilter-model` and `--cnn-two-stage-top-k`; zero disables
the two-stage path and preserves the historical behaviour.

```powershell
python 3D/run_v6_candidate_set_ablation_3d.py `
  --dataset-workers 6 --planner-workers 6 --device auto --execute
```

The full V6-0--V6-5 definition, resume command, and isolated smoke-test command
are documented in `3D/V6_CANDIDATE_SET_ABLATION.md`.

## V7 planner-aligned ablation

V7 addresses the V6 queue-staleness result. The benchmark option
`--cnn-candidate-execution queue|requested|immediate` controls whether projected
points are retained, original targets are re-steered against the live tree, or
only the current top-ranked extension is executed.
The V7 dataset additionally schedules snapshots before and after the first
solution, and the V7 rankers test group-relative state, a composite ranking
loss, dual phase heads, and a confidence-gated monotone physical residual.

Run the complete screening experiment with:

```powershell
python 3D/run_v7_planner_aligned_ablation_3d.py `
  --dataset-workers 6 `
  --planner-workers 6 `
  --device auto `
  --test-stop-policy first `
  --test-runs 1 `
  --execute
```

Definitions, output locations, resume behaviour, and the fixed-budget
confirmation command are documented in `3D/V7_PLANNER_ALIGNED_ABLATION.md`.
Use `--test-stop-policy first --test-runs 1` for inexpensive first-solution
screening, then `--variants v60 BEST_VARIANT --test-stop-policy budget` for the
formal fixed-600 confirmation. Screening and confirmation outputs are isolated
by stop policy and budget.

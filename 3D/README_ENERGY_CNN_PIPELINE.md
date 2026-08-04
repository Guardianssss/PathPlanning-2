# 3D 能耗教师 → 12 通道 CNN → CNN-RRT*

核心文件：

- `energy_dijkstra_teacher_3d.py`：离散图全局能耗最优教师（Dijkstra参考实现 + 可采纳下界A*加速实现）。
- `generate_dataset_3d.py`：只生成教师原始路径场景，不运行 A* 或 B 样条。
- `extract_shards.py`：提取 12 通道 patch 与分层困难负样本。
- `train_patch_cnn_3d.py`：中心/上下文双分支分类器，按验证集 PR-AUC 选模型。
- `rrt_star_cnn_3d.py`：加载严格版本化 checkpoint，并用共享能耗模型重布线。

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

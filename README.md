# UAV path planning

## WING-RRT* 三模块消融实验

入口：`3D/run_wing_module_ablation_3d.py`。基于原
`run_final_paper_component_ablation_3d.py`，保留原程序和旧结果。

默认规模：测试集 30 个几何 × 2/5/8 m/s 三档风速 × 每条件 3 对端点
= 270 个场景；每场景 3 个种子，每配置 810 次，5 个配置共 4,050 次。
首次可行解即停止，600 次迭代是失败上限，不是固定预算收敛实验。
主种子 42；CPU、6 workers、每进程 1 个 Torch 线程；bootstrap 10,000 次。
沿用原地图列表、端点生成器和场景种子规则，以及经过 SHA-256 校验的 V5A-0
模型、30 个候选、Top-8 筛选、Top-6 队列和 5/80/15 采样比例。

| 配置 ID | C：CNN 排序 | F：树冠多尺度候选 | E：能量树优化 |
|---|---|---|---|
| cnn_rrt_star | 开 | 开 | 开 |
| cnn_rrt_star_random_rank | 随机排序同一候选池 | 开 | 开 |
| cnn_rrt_star_global_pool | 开 | 30 个全局均匀候选 | 开 |
| cnn_rrt_star_length_tree | 开 | 开 | 路径长度选父节点及重布线 |
| cnn_rrt_star_no_queue | 开 | 开 | 开；队列容量降为 1，作为效率对照 |

E 关闭时仍保留 RRT* 邻域选父节点、重布线、后代代价传播和目标连接，统一使用
长度及长度下界；不能用旧的 `no_parent_no_rewire` 数据替代。所有输出路径仍由
benchmark 的统一能量模型评价。F 关闭使用 `global_pool`，不是旧的
`no_frontier`（后者只调整独立前沿分支概率）。复用消融沿用旧实现，容量为 1。

在项目根目录运行：

```powershell
# 仅查看命令，不运行实验
python 3D/run_wing_module_ablation_3d.py
# 小型合成地图接口检查，不运行正式数据集
python 3D/run_wing_module_ablation_3d.py --stages test --execute
# 正式实验（含接口检查）
python 3D/run_wing_module_ablation_3d.py --execute
```

结果单独写入 `3D/benchmark_results/wing_module_ablation_cfe/`，包括场景结果、
逐运行数据、summary、paired、tests 和 metadata。元数据记录每个变体的实际开关，
结束时验证配置运行数和场景/种子配对；运行错误使验证失败，正常无解则保留为失败样本。
默认拒绝覆盖已有同名结果；明确需要重跑时加 `--overwrite`。
可用 `--workers` 调整并发；比较时间时各组使用相同环境和并发设置。
其他可配置项用 `--help` 查看；改变地图数/端点数/种子数/预算会偏离正式规模。

主表使用前四组，第五组报告候选复用的搜索时间和 CNN 调用次数。配对比较以完整
方法为参考；不要从汇总均值计算配对能量百分比。新实验不会更新论文表格或混入旧结果。
严格风场特征消融需要匹配的重新训练模型，未纳入此次三个核心模块实验。

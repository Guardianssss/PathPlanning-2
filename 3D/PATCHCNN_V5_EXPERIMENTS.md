# PatchCNN3D V5 完整消融实验

## 一次命令完成两项实验

以下命令依次执行：

1. 每种架构单次模型训练与离线测试；
2. 未见地图上的在线规划器测试与统计比较。

```powershell
python 3D/run_patch_cnn_v5_ablation_3d.py --experiments offline planner --seeds 42 --epochs 80 --batch-groups 8 --loader-workers 0 --device auto --planner-workers 6 --planner-runs 3 --planner-sample-steps 600 --execute
```

程序支持断点续跑。训练中断后使用同一命令并增加 `--resume`：

```powershell
python 3D/run_patch_cnn_v5_ablation_3d.py --experiments offline planner --seeds 42 --epochs 80 --batch-groups 8 --loader-workers 0 --device auto --planner-workers 6 --planner-runs 3 --planner-sample-steps 600 --resume --execute
```

不加 `--execute` 时只打印全部子命令，不生成数据或运行实验。

## 受控消融版本

| 版本 | 唯一新增因素 |
|---|---|
| V1 | 已验证的奇数尺寸、严格中心对齐基线 |
| V5-A | 8 通道环境张量与 4 维目标条件双输入 |
| V5-B | 目标条件空间注意力 |
| V5-C | 同一候选组内的 listwise 排序损失 |
| V5-D | 可扩展性、教师后缀能耗和目标进展辅助头 |
| V5-E | 使用匹配 V5-D 种子进行模型闭环困难候选组挖掘与回灌 |

V5-D 与 V5-E 的网络结构相同，因此两者只比较困难样本回灌的训练效果。
V5-D/V5-E 在线评分显式组合排序分数、可扩展性、归一化能耗和目标进展；各分量同时单独保存，便于检查模型为何选择某个候选。

## 数据与标签边界

新数据集默认保存到 `datasets/shards_3d_v5_grouped_u258_seed42`。一个候选组由一个教师路径锚点、多个局部困难自由空间候选和一个可获得时的阻塞候选组成。它是在线候选集合的静态近似，并在 `extract_config.json` 中明确记录为 `teacher_anchor_local_candidate_set`。

能耗标签由“候选点到教师路径的无碰撞连接能耗 + 对应教师路径后缀能耗”构成，使用与规划器相同的物理能耗模型计算。无法无碰撞连接到教师路径的候选，其 `energy_masks` 为 0，不参与能耗回归；程序不会用欧氏距离等启发式数值冒充能耗标签。

## 评估设计

- 每种架构只训练一次，统一使用随机种子 42，以控制总耗时。离线指标属于单模型描述结果，不能用于评估训练随机性，也不对架构差异进行跨训练种子显著性推断。
- 离线主要指标：候选组 Top-1、NDCG；PR-AUC 为辅助指标。
- 在线主要指标：成功率、首次解迭代、共同成功样本能耗、总时间。
- 在线独立单位：未见测试地图；端点对和 3 次规划重复先在每张地图内聚合。
- 总体比较：Friedman 重复测量检验。
- 计划比较：各 V5 版本相对 V1 的配对 Wilcoxon 检验、地图簇 bootstrap 95% CI，并进行 Holm 校正。

默认每个架构训练一次，每个端点运行 3 次规划，因此每种架构有 `30 地图 × 3 端点 × 3 规划重复 = 270` 次尝试。规划统计仍以 30 张地图作为独立单位，但不覆盖模型训练随机性。

## 主要输出

默认输出目录为 `3D/benchmark_results/patchcnn_v5_ablation`：

- `offline_runs.csv`：每个架构的单次训练与离线结果；
- `offline_summary.csv`：各架构离线指标汇总；单次训练时标准差为空；
- `offline_paired.csv`：相对 V1 的描述性差值；单次训练时不计算跨训练种子显著性；
- `planner_summary_multiseed.csv`：在线总体描述；
- `planner_map_units.csv`：以地图为独立单位的聚合数据；
- `planner_paired_multiseed.csv`：效应量、95% CI、原始和 Holm 校正 p 值；
- `planner_omnibus_multiseed.csv`：Friedman 总体检验；
- `experiment_manifest.json`：参数、Git 状态、运行环境和实验设计。

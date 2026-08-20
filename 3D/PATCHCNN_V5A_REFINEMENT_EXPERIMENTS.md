# V5-A 结构优化消融实验

本实验以已经验证在线规划有效的 V5-A 为基准，逐项增加结构，并且将模型选择与最终测试严格分离。

## 1. 消融模型

| 名称 | 结构变化 | 是否单独训练 |
|---|---|---:|
| V5-A0 | 原始 V5-A，作为加速训练管线中的公平基准 | 是 |
| V5-A1 | A0 + 目标单位方向/目标距离双分支编码 | 是 |
| V5-A2 | A1 + 零初始化局部 3×3×3 残差上下文 | 是 |
| V5-A3 | A2 + 确定性目标方向池化 | 是 |
| V5-A4 | A3 + 零初始化末端残差 FiLM | 是 |
| V5-A5 | 选定的 A4 + 验证集温度校准 + 概率加权无放回排序 | 否，复用 A4 |

## 2. 一次命令完成全部实验

在 `py312` 环境和项目根目录下运行：

```powershell
python 3D/run_patch_cnn_v5a_refinement_3d.py `
  --stages prepare train select test compare `
  --device cuda `
  --planner-workers 6 `
  --execute
```

默认顺序：

1. 检查或制作分组数据集；
2. A0–A4 各训练一次，A5不重复训练；
3. 每个模型按固定离线综合分数保留3个候选轮次；
4. 在验证地图中按 sparse/normal/dense 各取3张，运行短预算在线选择；
5. 选定模型后才评估离线测试集；
6. 在30张未见测试地图上运行正式规划实验；
7. 生成离线汇总、按地图聚类的在线汇总、Friedman检验和配对Wilcoxon检验。

## 3. 加速配置

针对4 GB GTX 1650验证后的默认值：

```text
训练批量：192候选组 = 1536 patches/step
验证批量：128候选组 = 1024 patches/step
DataLoader workers：2
prefetch factor：1
AMP：开启
TF32：开启（硬件不支持时不会产生额外收益）
channels_last_3d：开启
数据增强：GPU批量执行
规划测试：6个地图级CPU进程
```

Windows下不建议直接使用4个加载进程和双预取。当前机器实测该配置可能触发错误1455（系统分页文件不足），这与CUDA显存无关。

如果显存不足，先降低训练批量：

```powershell
python 3D/run_patch_cnn_v5a_refinement_3d.py `
  --batch-groups 128 `
  --eval-batch-groups 64 `
  --device cuda `
  --planner-workers 6 `
  --execute
```

如果系统内存或分页文件仍不足：

```powershell
python 3D/run_patch_cnn_v5a_refinement_3d.py `
  --batch-groups 128 `
  --eval-batch-groups 64 `
  --loader-workers 1 `
  --prefetch-factor 1 `
  --device cuda `
  --planner-workers 6 `
  --execute
```

## 4. 分阶段及断点续跑

训练意外中断后：

```powershell
python 3D/run_patch_cnn_v5a_refinement_3d.py `
  --stages train select test compare `
  --device cuda `
  --planner-workers 6 `
  --resume `
  --execute
```

仅重新运行最终规划测试和比较：

```powershell
python 3D/run_patch_cnn_v5a_refinement_3d.py `
  --stages test compare `
  --device cuda `
  --planner-workers 6 `
  --execute
```

已完整生成的模型、检查点选择和规划结果会自动跳过。若要改变实验参数，应使用新的 `--run-dir`，避免混合不同配置的结果。

## 5. 模型选择规则

离线候选分数固定为：

```text
0.40 × PR-AUC + 0.30 × Group Top-1 + 0.30 × NDCG
```

每个架构保留分数最高的3个轮次。在线验证按以下字典序选择：

1. 成功率最高；
2. 首次成功迭代最低；
3. 成功路径能耗最低；
4. 总规划时间最低。

验证地图与最终测试地图严格分离。最终测试数据不会参与模型或轮次选择。

## 6. 预计耗时

以当前 GTX 1650 4 GB、6个规划进程为参考：

| 阶段 | 预计时间 |
|---|---:|
| A0–A4训练及每轮离线验证 | 约2.5–5小时 |
| 候选检查点短预算在线选择 | 约20–50分钟 |
| 六个最终模型离线测试 | 约10–30分钟 |
| 30张地图正式规划测试 | 约3–4小时 |
| 总计 | 约6–10小时 |

实际训练时每轮会输出 `samples/s` 和 `VRAM GiB`，主程序会根据已经完成的模型动态估计剩余训练时间。

## 7. 输出目录

默认输出：

```text
3D/benchmark_results/patchcnn_v5a_refinement/
```

主要文件：

```text
v5a*/seed_42/model.pt                   最终选定模型
v5a*/seed_42/offline_candidates.json    离线候选轮次
v5a*/seed_42/selected_checkpoint.json   在线选择依据
selection/                              验证地图短预算结果
planner/                                最终未见地图规划结果
offline_summary.csv                     离线测试汇总
planner_summary_multiseed.csv           在线规划汇总
planner_map_units.csv                   地图级独立统计单位
planner_paired_multiseed.csv            相对A0的配对比较
planner_omnibus_multiseed.csv           Friedman总体检验
experiment_manifest.json                完整运行配置与代码状态
```

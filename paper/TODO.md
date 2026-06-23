# 论文完成 TODO List

> 目标：完成 Wind-Aware RRT* 论文投稿 Drones (MDPI) 的全部工作
> 当前状态：框架已搭，实验待补充

---

## 一、教师算法完善

- [x] **教师规划器最终参数定稿**
  - 代价模型：物理能耗模型（drag_factor × 空速³ × 飞行时间）
  - 采样策略：趋顺风 30% + 梯度引导 30% + 随机 40%
  - 关闭后处理（post_optimize=False）
  - 关闭 CNN 采样（use_nn_patch_sample=False）

- [x] **教师路径质量验证**
  - 在 map2D-2、map2D-3、map2D-4 上各跑 20 次
  - 综合代价比 RRT* 低 3~6%，逆风代价降低 70%

---

## 二、LBM 风场 + 数据集生成

- [ ] **批量生成数据集 v10**
  - 脚本：`generate_dataset_v10.py`
  - 50 张地图，每张 4 种风向 × 3 种起终点 = 12 次试验，共 600 次
  - 障碍物密集（25-45个，间距≥6），位于 x=[10,90] y=[10,90]，形状多样
  - 起终点：顺风/逆风/侧风三种配置，距离≥50，中间有障碍物群
  - 风场：LBM 随机方向，风速 3~8 m/s
  - RRT\* 基线跑 3 次取最优
  - **代价阈值 15%**
  - 7 通道 25×25 patch
  - 输出：`datasets/sampling_patch_v10/`

- [ ] **PatchCNN 数据集制作**
  - 从教师路径中提取正样本（路径上的点，label 基于逆风程度）
  - 负样本：随机自由空间点
  - **7 通道** 25×25 patch：traversable / wind_alignment / clearance / corridor_progress / goal_proximity / **wind_speed** / wind_gradient
  - 正负比 1:3，存储为 `datasets/sampling_patch_v10/{train,val}/shard-*.npz`
  - 预计 ~3000~4500 个样本

- [ ] **数据集质量检查**
  - 运行 `demo_dataset_preview.py`，检查各通道 patch 可视化
  - 检查标签分布（直方图）
  - 确认训练集/验证集的地图不重叠

---

## 三、CNN 训练与测试

- [ ] **训练 PatchCNN (7 通道)**
  - 脚本：`scripts/train_patch_cnn.py`
  - 参数：epochs=40, batch=128, lr=1e-3, AdamW, CosineAnnealing
  - 输出：`models/patch_cnn_v10.pt`
  - 参数量：~9,737（7通道）

- [ ] **训练过程监控**
  - 记录 train_loss / val_loss 曲线
  - 记录训练时间
  - 截图保存到 `paper/figures/`

- [ ] **CNN 推理效果测试**
  - 在未见过的地图上运行 CNN 采样 vs 随机采样，对比采样分布
  - 可视化 CNN 评分热力图（哪些区域得分高）
  - 保存到 `paper/figures/`

---

## 四、对比实验（核心）

- [ ] **基线算法**
  - 标准 RRT*（欧几里得距离代价）
  - Informed RRT*

- [ ] **风场下采样类对比**
  - BetaSample RRT*（Deng 2025，Beta 分布偏置）
  - ERRT*（Liu 2025，可变目标偏向 + 动态步长 + APF）
  - OCRRT*（Luo 2026，定向锥采样 + 多目标代价）

- [ ] **实验设置**
  - 地图：map2D-2、map2D-3、map2D-4
  - 风场：LBM 左→右，5 m/s
  - 起点 (5,5)，终点 (95,95)
  - 每组 30 次，报告均值±标准差
  - 指标：风场综合代价、路径长度、逆风代价、顺风收益、节点数、规划时间、成功率

- [ ] **结果整理**
  - 对比表格保存到 `paper/tables/`
  - 路径对比图保存到 `paper/figures/`
  - 统计显著性检验（t-test）

---

## 五、消融实验

- [ ] **模块消融**（在 map2D-2 上，每组 30 次）

| 配置 | CNN | 梯度采样 | 趋顺风 | 自适应步长 | 后处理 |
|---|---|---|---|---|---|
| Full | ✓ | ✓ | ✓ | ✓ | ✓ |
| w/o CNN | ✗ | ✓ | ✓ | ✓ | ✓ |
| w/o 梯度 | ✓ | ✗ | ✓ | ✓ | ✓ |
| w/o 趋顺风 | ✓ | ✓ | ✗ | ✓ | ✓ |
| w/o 自适应步长 | ✓ | ✓ | ✓ | ✗ | ✓ |
| w/o 后处理 | ✓ | ✓ | ✓ | ✓ | ✗ |

- [ ] **结果整理**
  - 消融表格：各配置的综合代价对比
  - 分析各模块贡献度

---

## 六、论文写作

- [x] 论文框架（main.tex）
- [ ] **Abstract** — 补充实验数据后重写
- [ ] **1 Introduction** — 补充文献综述段落（引用已精读文献）
- [ ] **2 Related Work** — 填充 RRT* 变体、风场感知规划、学习采样三节
- [ ] **3 Proposed Method**
  - 3.1 风场感知代价函数 ✅
  - 3.2 CNN 引导采样（补充网络结构图、训练细节）
  - 3.3 自适应步长 ✅
  - 3.4 风场感知后处理 ✅
  - 3.5 整体算法流程（补充伪代码）
- [ ] **4 Experiments**
  - 4.1 实验设置（补充参数表）
  - 4.2 对比实验（补充结果表格和图）
  - 4.3 消融实验（补充结果表格）
  - 4.4 计算时间分析
- [ ] **5 Discussion** — 补充讨论
- [ ] **6 Conclusion** — 补充结论
- [ ] 参考文献整理（引用格式统一）

---

## 七、论文配图

- [ ] 算法整体框架图（`figures/framework.png`）
- [ ] CNN 网络结构图（`figures/network.png`）
- [ ] 风场可视化图（已有 `lbm_wind_field.png`）
- [ ] 路径对比图（6 个算法在同一地图上的路径）
- [ ] 消融实验柱状图
- [ ] CNN 训练 loss 曲线图
- [ ] 数据集 patch 可视化图（已有 `dataset_preview.png`）

---

## 八、投稿准备

- [ ] 英文润色
- [ ] 参考文献格式统一（MDPI ACS 格式）
- [ ] 补充材料准备（代码/数据可用性声明）
- [ ] Cover Letter
- [ ] 最终检查（图表编号、交叉引用、公式编号）

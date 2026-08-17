# 论文完成 TODO List

> 目标：完成 Wind-Aware RRT* 论文投稿 Drones (MDPI) 的全部工作
> 最后更新：2026-06-25

---

## 一、教师算法完善

- [x] **A* 风场能耗最优教师**
  - 继承 AStar，覆盖 `get_cost` 为物理能耗模型
  - 代价公式：drag_factor × 空速³ × t，空速 = sqrt(V_cruise² + crosswind²)
  - 地速 = V_cruise + along_wind（固定油门，风直接改变地速）
  - 启发式：无风最优能耗下界（admissible）
  - 路径简化：去除共线中间点 + DDA 网格遍历碰撞验证
  - Corner-cutting 预防：对角线扩展时检查伴随格

- [x] **教师路径质量验证**
  - A* vs 标准 A*（距离最优）：能耗低 4.6%（N=160），逆风场景低 10.5%
  - A* vs RRT* 基线（best-of-3）：能耗低 7.6%（N=25），胜率 80%

- [x] **CasADi 连续轨迹优化（实验性）**
  - A* 初始化 + IPOPT 连续空间微调
  - 代价模型与 A* 统一（已修正 0.75/0.45 系数问题）
  - 碰撞安全：段级验证 + A* 回退
  - 结论：IPOPT 常遇 NaN 梯度 / 不收敛，回退 A* 保证质量

---

## 三、LBM 风场 + 数据集生成

- [x] **批量生成数据集 v25**
  - 脚本：`generate_dataset_v10.py`
  - 50 张地图，每张 4 风向 × 5 起终点（+对角线）= 最多 1000 次试验
  - 障碍物密集（25-45个，间距≥6），形状多样
  - 起终点：tailwind / headwind / crosswind / diag_tailwind / diag_headwind
  - 风场：LBM 随机方向，风速 3~8 m/s
  - A* 教师规划（全局网格最优）
  - 代价阈值 10%
  - 7 通道 25×25 patch
  - 输出：`datasets/sampling_patch_v25/`（36 train + 12 val shards）

- [x] **PatchCNN 数据集制作**
  - 正样本：A* 教师路径上的点（label=1），简化路径碰撞验证
  - 负样本：随机自由空间点（label=0），正负比 ~1:3
  - 7 通道：traversable / wind_alignment / clearance / corridor_progress / goal_proximity / wind_speed / wind_gradient

- [x] **CNN 模型训练**
  - 脚本：`scripts/train_patch_cnn.py`
  - 参数：epochs=40，输出 `models/patch_cnn_v25.pt`
  - 验证准确率：81.85%
  - 正/负样本区分度：0.396（pos_mean=0.553, neg_mean=0.158）

- [x] **CNN 推理性能优化**
  - 修复 `build_full_features` 中 Channel 1（风场对齐）重复计算瓶颈
  - 添加 sg_key 缓存：CNN-RRT* 耗时 82s → 12.6s（6.5x 加速）

- [x] **CNN 引导 RRT* 效果测试**
  - vs A* 教师：CNN-RRT* 能耗高 15.5%，无法超越全局最优
  - 结论：A* 在 100×100 网格上是精确最优，CNN 价值在于实时规划场景加速 RRT* 收敛

---

## 四、对比实验（核心）

- [x] **基线算法**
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

# 答辩 PPT 制作提示词

**题目：复杂风场环境下基于改进 RRT\* 的无人机路径规划研究**

---

## 第一部分：选题背景及依据（建议 4-5 页）

### 1.1 封面
```
A professional academic presentation cover slide. 
Title: "复杂风场环境下基于改进RRT*的无人机路径规划研究" (Research on UAV Path Planning Based on Improved RRT* in Complex Wind Field Environments).
Subtitle: "硕士学位论文答辩" (Master's Thesis Defense).
Clean white background, university-style layout, blue (#1a3a5c) accent color.
```

### 1.2 研究背景
```
A diagram slide showing three key application scenarios of UAV path planning:
1. 城市物流配送 (Urban logistics delivery) - drone carrying package between city buildings
2. 应急救援 (Emergency rescue) - drone navigating to a disaster site
3. 电力巡检 (Power line inspection) - drone following power lines in complex terrain
Bottom text: "真实飞行环境中存在复杂风场扰动——逆风增加能耗、侧风影响稳定性"
Clean vector style, blue/white color scheme, icons for each scenario.
```

### 1.3 核心挑战
```
A problem statement slide with three challenge boxes arranged horizontally:
Box 1 (red): "风场建模" — wind varies spatially with layer boundaries, fixed-step sampling misses local wind gradients
Box 2 (orange): "采样效率" — uniform random sampling wastes computation in headwind regions that are never selected
Box 3 (yellow): "多目标排序" — N! visiting orders, asymmetric wind cost makes it harder than classic TSP
Each box has a brief consequence statement below: "→ 路径实际飞行代价偏高 / 规划效率下降 / 子最优顺序"
```

### 1.4 研究目标
```
A research objectives slide with a main question at the top in large font:
"在风场扰动环境中，如何规划一条低能耗的飞行路径？"
Three bullet points below:
- 建立风场感知的边缘代价模型（距离 + 逆风 + 侧风 + 顺风 + 转弯 + 爬升）
- 提出 CNN 引导的局部采样质量评估方法，替代随机均匀采样
- 实现基于风场代价的多目标访问顺序优化
Right side: a simple flow diagram showing Input (Map + Wind + Start + Goals) → Algorithm → Output (Optimal Path)
```

---

## 第二部分：相关研究现状（建议 5-7 页）

### 2.1 路径规划算法分类
```
A classification diagram slide with three main branches:
Branch 1: "图搜索类" — A*, Dijkstra, JPS, Theta* — 优点：最优解；缺点：高维灾难
Branch 2: "采样类" — RRT, RRT-Connect, RRT* — 优点：高维适用，概率完备；缺点：渐进最优
Branch 3: "智能优化类" — 蚁群(ACO), 遗传(GA), 粒子群(PSO) — 优点：全局搜索；缺点：收敛慢
Highlight RRT* as the baseline with a blue border and text: "本研究基准：RRT* — 渐进最优 + 重连机制"
Include a small tree-growth diagram next to RRT* showing random nodes and path.
```

### 2.2 风场环境下的路径规划
```
A literature review slide showing three categories of existing work:
Category 1: "全局均匀风场" — 假设全图风速风向恒定，忽略空间变化 [引用若干]
Category 2: "风层建模" — 引入分区风场，但采样和代价计算采用固定步长 [引用若干]
Category 3: "学习式方法" — 利用神经网络预测风场或引导搜索，但多用于2D，缺少与RRT*的深度集成
A highlighted gap box at bottom:
"研究缺口：缺乏同时考虑风场感知采样、自适应风场查询和多目标排序的统一框架"
```

### 2.3 多目标路径规划
```
A TSP variant comparison slide:
Left: "经典对称TSP" — cost(A→B) = cost(B→A), 欧氏距离矩阵
Right: "风场非对称TSP" — cost(A→B) ≠ cost(B→A), 风场代价矩阵
Arrow showing the directional wind effect: headwind increases cost, tailwind decreases it
Bottom text: "小规模(N≤10): Held-Karp DP 精确解; 大规模: 贪心/启发式近似"
Include a small diagram showing A→B with headwind arrows vs B→A with tailwind arrows.
```

### 2.4 本研究的定位
```
A positioning slide with the project's contribution statement in the center:
"在 RRT* 框架上，引入风场感知代价模型和 CNN 引导采样，扩展到多目标非对称 TSP 场景"
Three contribution boxes below:
1. 多维度非对称风场能耗评价模型（逆风-侧风-顺风分解 + UAV 飞行代价）
2. 轻量 CNN 局部采样质量评估方法（25×25 patch, 5 通道, 9449 参数）
3. 风场感知的多目标贪心排序策略（非对称代价 + 最近邻贪心）
```

---

## 第三部分：研究内容及方法（建议 10-12 页）

### 3.1 系统架构总览
```
A system architecture flowchart:
Top box: "输入: 3D栅格地图 + 风场 + 起点 + 多目标点"
Arrow down to:
Three parallel modules:
  Module 1: "风场代价模型层" — 风矢量分解、逆风/侧风/顺风代价、地速影响、爬升/转弯
  Module 2: "改进RRT*规划层" — CNN采样偏置、梯度自适应风场查询、风场后处理
  Module 3: "多目标排序层" — 贪心最近邻、路径缓存、分段拼接
Arrow down to:
Bottom box: "输出: 完整任务航迹 + 各段能耗代价分解"
Clean flowchart with blue rounded rectangles and arrows, academic paper style.
```

### 3.2 多维度非对称风场能耗评价模型
```
A technical slide with the cost model formula prominently displayed:
总代价 = length_cost + headwind_cost + crosswind_cost - tailwind_credit + turn_cost + climb_cost + altitude_cost

分解说明:
- 逆风代价 = 1.0 × headwind × flight_time（惩罚项）
- 顺风收益 = 0.7 × tailwind × flight_time（减项，权重小于逆风）
- 地面速度 = 巡航速度 - 0.75×逆风 + 0.45×顺风（风致地速变化）

Below the formula: a wind decomposition diagram showing a vector being split into headwind (along-path), crosswind (perpendicular), and vertical wind components.
Bottom note: "核心特性：逆风/顺风不对称 — 同一路径正反向代价不同"
```

### 3.3 梯度自适应风场查询（创新三）
```
A comparison diagram slide showing two approaches:
Left: "固定步长采样" — evenly spaced sampling points along a segment, same density throughout
Right: "梯度自适应采样" — sparse points in uniform wind zones (Layer 1, Layer 3), dense points at wind boundaries (Layer 1-2 boundary, Layer 2-3 boundary)

Three wind layers shown with different colors (blue, green, orange) and wind arrows in different directions.
A segment crossing both boundaries.
Red dots along the segment with varying density.

Text annotations:
"递归细分条件: |w_a - w_b| > 0.40 且 depth < 4 且 seg_length > 2.0"
"效果: 平稳层2次查询，边界处最密18次查询，总体节省33%计算量"
```

### 3.4 轻量 CNN 局部采样质量评估（创新四）
```
A model architecture diagram slide:
Left side: 5-channel input labeled "25×25×5 Local Patch"
  Channel labels: (0)traversable (1)wind_alignment (2)clearance (3)corridor (4)progress
Center: Network architecture flow (top to bottom):
  Conv2d(5→16) → ReLU → MaxPool(2) [25→12]
  Conv2d(16→24) → ReLU → MaxPool(2) [12→6]
  Conv2d(24→24) → ReLU → AdaptiveAvgPool(1)
  Flatten → Linear(24→1) → Sigmoid
  Output: scalar score (0,1)
Right side: annotated text:
  "参数: 9,449"
  "推理: <0.1ms/patch"
  "推理方式: 20候选点 batch评分 → softmax → 按概率采样"
Bottom: training info box:
  "教师规划器: 改进风场RRT* | 200张训练图 | 连续标签(逆风加权) | MSE损失"
```

### 3.5 CNN 采样偏置实验
```
A figure of experimental results: the generated sampling_bias_comparison.png.
Left panel: "原始RRT*" — uniform blue tree, red path detours through headwind zone
Right panel: "CNN引导RRT*" — plasma heatmap shows tailwind=high(yellow), headwind=low(purple); tree nodes colored by CNN score, red path detours through tailwind zone
Caption text below:
"对角线y=x分割：上半区逆风(紫色, CNN评分0.00)，下半区顺风(黄色, CNN评分0.24)
CNN引导的采样树明显偏向顺风侧，原始RRT*两侧均匀分布"
Key metrics overlay: "CNN-guided wind benefit: +3.7 | Original wind benefit: 0"
```

### 3.6 多目标贪心排序（创新五）
```
A multi-goal ordering experiment slide:
Two maps side by side showing different visiting orders.
Left map: "原始RRT* : S→G1→G2" with arrows showing the shorter first leg but no wind benefit
Right map: "风场RRT* : S→G2→G1" with arrows showing the longer detour but both legs have tailwind

Data table:
| 指标 | S→G1→G2 (原始) | S→G2→G1 (风场) |
|------|:---:|:---:|
| 总长度 | 79.5 | 109.3 (+37%) |
| 总代价 | 79.8 | 90.4 |
| 风场净收益 | 0 | **-19.0** |
| Leg1风场 | 0 | -15.3 (顺风) |
| Leg2风场 | 0 | -3.7 (顺风) |

Bottom text: "风场感知贪心选择距离长37%但两段全程顺风的路线，风场净收益-19.0"
```

### 3.7 风场感知后处理（创新六）
```
A post-processing pipeline slide:
Pipeline flow: "原始RRT*路径" → [Shortcut(风场代价)] → [Lateral Adjust(球面微调)] → [Shortcut(风场代价)] → "优化后路径"
Each stage has a brief description.
Before/after comparison diagram: a zigzag raw path (grey) vs smoothed optimized path (green) on the same map.
Metrics: "路径长度-3%, 风场代价-100%(完全避风), 规划时间+35%"
```

---

## 第四部分：现有进展（建议 4-5 页）

### 4.1 算法实现总览
```
A comprehensive table listing all implemented planners:
| 文件 | 核心类 | 功能 |
|------|--------|------|
| rrt_star_2d_wind.py | WindAwareRRTStar2D | 2D 风场感知RRT* (三创新) |
| nn_sampling_patch.py | PatchCNN + PatchCNNSampler | 轻量CNN采样引导 |
| rrt_star_2d_wind_multi.py | WindAwareRRTStar2DMulti | 2D 多目标贪心排序 |
| rrt_star_uav3d_wind.py | RRTStarUAV3DWind | 3D 风场感知UAV RRT* |
| rrt_star_uav3d_wind_enhanced.py | RRTStarUAV3DWindEnhanced | 3D 增强版(三创新移植) |
| rrt_star_uav3d_wind_multi.py | RRTStarUAV3DWindMulti | 3D 多目标贪心排序 |

Bottom summary: "总计6个原创/改进规划器 + 12个演示程序 + 4个CNN训练/推理脚本"
```

### 4.2 关键实验结果汇总
```
A summary table of the three key experiments:
| 实验 | 对比内容 | 核心指标 | 结论 |
|------|---------|---------|------|
| CNN采样偏置 (Fig 4-X) | 原始RRT* vs CNN引导 | 顺风0.24 vs 逆风0.00 | CNN完全区分顺逆风区 |
| 多目标排序 (Fig 4-Y) | 几何贪心 vs 风场贪心 | 风场净收益-19.0 vs 0 | 风场改变了最优访问顺序 |
| 自适应风场查询 (Fig 4-Z) | 固定步长 vs 自适应 | 2846 vs 4255查询(-33%) | 边界精准、平稳层高效 |

Clean table with alternating row colors.
```

### 4.3 总结与展望
```
A conclusion and future work slide:
Left column "已完成":
- ✓ 多维度非对称风场能耗评价模型
- ✓ 梯度自适应风场查询（查询量-33%）
- ✓ CNN 局部采样质量评估（AUC 0.757, 9449参数）
- ✓ 多目标贪心排序（风场净收益验证）
- ✓ 3D 风场增强版（三创新完整移植）
- ✓ 12个完整演示程序 + 训练pipeline

Right column "后续工作":
- □ 真实风场数据（气象数据驱动替代人工配置）
- □ 动态风场场景（时变风场 + 在线重规划）
- □ ROS2+PX4 硬件在环仿真验证
- □ 更大规模多目标对比（N>5, 与ACO/Particle Swarm对比）
```

---

## 附录：实验截图生成命令

```bash
# CNN采样偏置对比图
python plot_sampling_bias.py

# 多目标顺序对比实验
python demo-2D-wind-order-compare.py --start 20 50 --goals 40 75 80 50 --save

# 自适应风场查询对比图
python plot_adaptive_sampling.py

# CNN网络结构图（需AI绘图工具，见提示词）
# 3D风场对比实验截图
python demo-3D-wind-multi-compare.py --no-show
```

---

## AI 绘图提示词

### 网络结构框图
```
A technical diagram of a lightweight CNN architecture (PatchCNN) for RRT* sampling guidance. 
Left-to-right flow:
INPUT: "25×25×5 Local Patch" with 5 channel labels listed vertically (traversable, wind_alignment, clearance, corridor, progress)
→ "Conv2d(5→16, 3×3) + ReLU + MaxPool(2)" with label "25→12" 
→ "Conv2d(16→24, 3×3) + ReLU + MaxPool(2)" with label "12→6"
→ "Conv2d(24→24, 3×3) + ReLU + AdaptiveAvgPool(1)" with label "6→1"
→ "Flatten + Linear(24→1) + Sigmoid"
→ OUTPUT: "Scalar Score (0,1)"
Bottom annotation box: "9,449 parameters | <0.1ms per patch (CPU)"
Clean publication style, blue/white color scheme, black outlines, flat vector.
```

### 系统架构图
```
A system architecture flowchart for UAV path planning under wind disturbance.
Top to bottom flow:
Layer 1 (Input): "3D Grid Map + Wind Field + Start Point + Goal Points"
↓
Layer 2 (Cost Model): "Wind-Aware Energy Cost Model" (headwind/crosswind/tailwind decomposition + flight dynamics)
↓
Layer 3 (RRT* Core): "Improved RRT* Planner" with three sub-modules shown horizontally:
   Sub-module 1: "CNN Sampling Guidance"  
   Sub-module 2: "Adaptive Wind Query"
   Sub-module 3: "Wind-Aware Post-Process"
↓
Layer 4 (Multi-Goal): "Nearest-Neighbor Greedy TSP Ordering + Path Concatenation"
↓
Layer 5 (Output): "Complete Mission Trajectory with Energy Cost Breakdown"
Clean architecture diagram, dark blue (#1a3a5c) rounded rectangles, white background, connecting arrows.
```

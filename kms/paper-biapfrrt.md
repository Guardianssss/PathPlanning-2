# A 3D Path Planning Algorithm for UAVs Based on an Improved Artificial Potential Field and Bidirectional RRT*

**中英文对照精读版**

---

**来源期刊**: Drones (MDPI) 2024, 8, 760
**DOI**: https://doi.org/10.3390/drones8120760
**作者**: Yijun Huang, Hao Li, Yi Dai, Gehao Lu, Minglei Duan
**机构**: 云南大学 信息科学与工程学院
**发表**: 2024年12月16日（MDPI 开放获取）

---

## 目录

- [摘要](#abstract)
- [1 引言](#s1)
- [2 相关工作](#s2)
- [3 研究方法](#s3)
  - [3.1 改进人工势场（APF）](#s3-1)
  - [3.2 动态目标偏向](#s3-2)
  - [3.3 动态步长](#s3-3)
  - [3.4 目标切换策略](#s3-4)
  - [3.5 区域采样概率策略](#s3-5)
  - [3.6 Bi-APF-RRT* 整体结构](#s3-6)
- [4 实验结果](#s4)
- [5 结论](#s5)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.1 Abstract

**Original:** This paper proposes an improved sampling-based path planning algorithm, Bi-APF-RRT*, which integrates an Artificial Potential Field (APF) method with a newly introduced repulsive coefficient and incorporates dynamic step size adjustments. To further improve path planning performance, the algorithm introduces strategies such as dynamic goal biasing, target switching, and region-based adaptive sampling probability. Quantitative results demonstrate that Bi-APF-RRT* achieves a 59.6% reduction in average computational time (from 5.97 s to 2.41 s), a 20.6% shorter path length (from 691.56 to 549.21), and a lower average path angle (reduced from 33.28° to 29.53°), while maintaining a 100% success rate compared to 95% for RRT*. Additionally, Bi-APF-RRT* reduces the average number of nodes in the search tree by 45.8% (from 381.17 to 206.5).

**中文:** 本文提出一种改进的基于采样的路径规划算法Bi-APF-RRT*，将人工势场（APF）方法与新引入的斥力系数集成，并融入动态步长调整。为进一步提高路径规划性能，算法引入了动态目标偏向、目标切换和区域自适应采样概率等策略。定量结果表明，Bi-APF-RRT*实现了平均计算时间减少59.6%（从5.97s降至2.41s）、路径长度缩短20.6%（从691.56降至549.21）、平均路径角降低（从33.28°降至29.53°），同时保持100%成功率（RRT*为95%）。此外，搜索树平均节点数减少45.8%（从381.17降至206.5）。

---

<a id="s3"></a>
## 3 研究方法

<a id="s3-1"></a>
### 3.1 改进人工势场（APF）

<a id="S002"></a>
**Source:** p.12-14 §3.1

**Original:** The improved APF algorithm dynamically adjusts the repulsive force coefficient, making path planning more flexible in different environments. When approaching the target, the algorithm reduces the influence of the repulsive force, mitigating oscillation caused by excessive repulsion. Conversely, when far from the target or in regions with dense obstacles, the repulsive force strength is increased to enhance obstacle avoidance. A decayFactor = e^(-0.01·iter) is introduced to gradually reduce the repulsive force coefficient as iterations increase, preventing excessive force interference in later stages and reducing oscillations. The repulsive force also incorporates an additional term Frep2 that guides the robot toward the goal while avoiding obstacles.

**中文:** 改进的APF算法动态调整斥力系数，使路径规划在不同环境中更加灵活。接近目标时减小斥力影响，缓解过度斥力引起的振荡；远离目标或在密集障碍物区域时增强斥力以提高避障能力。引入衰减因子 decayFactor = e^(-0.01·iter)，随迭代次数增加逐步减小斥力系数，防止后期过度力干扰并减少振荡。斥力还融入附加项Frep2，在避障的同时引导机器人朝目标前进。

---

<a id="s3-2"></a>
### 3.2 动态目标偏向

<a id="S003"></a>
**Source:** p.14-15 §3.2

**Original:** A Dynamic Goal Biasing strategy is introduced. The core idea is to introduce two control coefficients α1 and β1, which dynamically adjust the goal sampling rate based on the distance between the current position and the target, as well as the number of iterations. P_goal = P_initial · e^(-α1·d) · e^(-β1·k). When the distance to the target is large, the algorithm favors random exploration; as the robot gets closer to the target, the algorithm biases the samples toward the goal, increasing the probability of connecting to the target.

**中文:** 引入动态目标偏向策略。核心思想是引入两个控制系数α1和β1，根据当前位置与目标的距离及迭代次数动态调整目标采样率。P_goal = P_initial · e^(-α1·d) · e^(-β1·k)。当距目标较远时，算法偏向随机探索；随着接近目标，算法将采样偏向目标，增加连接到目标的概率。

---

<a id="s3-3"></a>
### 3.3 动态步长

<a id="S004"></a>
**Source:** p.15-16 §3.3

**Original:** The traditional fixed step size is replaced with a dynamic step size. StepSize = StepSize_max · e^(-λ·N_obs), where N_obs is the current number of nearby obstacles. When the obstacle density increases, the step size automatically decreases to ensure better precision; when the environment is open, the step size increases to accelerate exploration and improve path planning efficiency.

**中文:** 用动态步长替代传统固定步长。StepSize = StepSize_max · e^(-λ·N_obs)，其中N_obs为当前附近障碍物数量。当障碍物密度增加时，步长自动减小以确保更好的精度；当环境开阔时，步长增大以加速探索并提高路径规划效率。

---

<a id="s3-4"></a>
### 3.4 目标切换策略

<a id="S005"></a>
**Source:** p.16 §3.4

**Original:** A target switching strategy is introduced. The core idea is to randomly switch the target point with a certain probability P_switch during each iteration, by introducing a temporary random target point. By randomly switching the target point, the algorithm avoids repeatedly expanding near a single target point, thus increasing exploration diversity and preventing the algorithm from getting stuck in local optima.

**中文:** 引入目标切换策略。核心思想是在每次迭代中以一定概率P_switch随机切换目标点，引入临时随机目标点。通过随机切换目标点，算法避免在单一目标点附近反复扩展，增加探索多样性，防止陷入局部最优。

---

<a id="s3-5"></a>
### 3.5 区域采样概率策略

<a id="S006"></a>
**Source:** p.16-17 §3.5

**Original:** A region-based adaptive sampling probability strategy inspired by Thompson sampling is introduced. The sampling probability is adjusted based on the Euclidean distance between the current sample and the line connecting the start and end points. P_sample = e^(-d_line² / 2σ²). Samples closer to the start-goal line have higher probability, concentrating sampling near potential path regions and avoiding excessive exploration in irrelevant areas.

**中文:** 引入受Thompson采样启发的区域自适应采样概率策略。采样概率根据当前采样点到起点-目标连线的欧几里得距离调整。P_sample = e^(-d_line² / 2σ²)。靠近起点-目标连线的采样点概率更高，将采样集中在潜在路径区域附近，避免在无关区域过度探索。

---

<a id="s3-6"></a>
### 3.6 Bi-APF-RRT* 整体结构

<a id="S007"></a>
**Source:** p.17 §3.6

**Original:** The improved Bi-APF-RRT* algorithm begins by initializing two trees and setting parameters before entering the main loop. In each iteration, a random temporary target point is introduced with a certain probability using the target switching strategy, and the sampling point is adjusted through dynamic goal biasing. Subsequently, regional probability sampling and the APF are applied to optimize the sampling point. During the expansion phase, a dynamic step size strategy is employed to adjust the step size. After the new node is added, the algorithm performs ChooseParent and Rewire operations to optimize the path. The bidirectional structure allows simultaneous searching from both start and end points.

**中文:** 改进的Bi-APF-RRT*算法首先初始化两棵树并设置参数，然后进入主循环。每次迭代中，使用目标切换策略以一定概率引入随机临时目标点，通过动态目标偏向调整采样点。随后应用区域概率采样和APF优化采样点。扩展阶段采用动态步长策略调整步长。新节点加入后，算法执行ChooseParent和Rewire操作优化路径。双向结构允许从起点和终点同时搜索。

---

<a id="s4"></a>
## 4 实验结果

<a id="S008"></a>
**Source:** p.18-22 §4

**Original:** The algorithm was tested in 3D environments with randomly generated mountain peaks. Compared with RRT*, Bi-APF-RRT* achieved: computational time reduced 59.6% (5.97s → 2.41s), path length shortened 20.6% (691.56 → 549.21), path angle reduced (33.28° → 29.53°), node count reduced 45.8% (381.17 → 206.5), and success rate improved (95% → 100%).

**中文:** 算法在随机生成山峰的3D环境中测试。与RRT*相比，Bi-APF-RRT*实现了：计算时间减少59.6%（5.97s→2.41s），路径长度缩短20.6%（691.56→549.21），路径角降低（33.28°→29.53°），节点数减少45.8%（381.17→206.5），成功率提高（95%→100%）。

**关键对比:**

| 指标 | RRT* | Bi-APF-RRT* | 改善 |
|---|---|---|---|
| 计算时间(s) | 5.97 | **2.41** | -59.6% |
| 路径长度 | 691.56 | **549.21** | -20.6% |
| 平均路径角 | 33.28° | **29.53°** | -11.3% |
| 节点数 | 381.17 | **206.5** | -45.8% |
| 成功率 | 95% | **100%** | +5% |

---

<a id="s5"></a>
## 5 结论

<a id="S009"></a>
**Source:** p.22-23 §5

**Original:** This paper proposes Bi-APF-RRT*, an improved algorithm integrating an enhanced APF with bidirectional RRT*. The algorithm introduces dynamic repulsive force coefficients, dynamic goal biasing, target switching, dynamic step size, and region-based adaptive sampling probability. These strategies effectively control sampling direction and spatial distribution during the path search process, avoiding local optima and significantly improving the success rate and quality of path planning. The algorithm does not consider dynamic obstacles and time-varying environments, which is a limitation.

**中文:** 本文提出Bi-APF-RRT*，一种将增强APF与双向RRT*集成的改进算法。算法引入动态斥力系数、动态目标偏向、目标切换、动态步长和区域自适应采样概率。这些策略有效控制路径搜索过程中的采样方向和空间分布，避免局部最优，显著提高路径规划的成功率和质量。算法未考虑动态障碍物和时变环境，这是一个局限性。

---

<a id="terms"></a>
## 术语表

| English | 中文 |
|---|---|
| Artificial Potential Field | 人工势场 |
| Bidirectional RRT* | 双向RRT* |
| Dynamic goal biasing | 动态目标偏向 |
| Dynamic step size | 动态步长 |
| Target switching | 目标切换 |
| Region-based sampling probability | 区域采样概率 |
| Repulsive force coefficient | 斥力系数 |
| Decay factor | 衰减因子 |
| Obstacle density | 障碍物密度 |
| Local minima | 局部极小值 |
| ChooseParent / Rewire | 选择父节点 / 重连 |

---

## 阅读提示

### 论文定位

Drones (MDPI) 2024，面向 UAV 3D 路径规划，提出 Bi-APF-RRT* 算法，集成五项改进策略。论文较长（26页），包含大量伪代码和详细解释，属于 MDPI 期刊的典型风格。

### 与你的工作的对比

| 维度 | Bi-APF-RRT* (Huang 2024) | 你的 Wind-Aware RRT* |
|---|---|---|
| **目标维度** | 3D（地形山峰） | 2D + 3D |
| **代价函数** | 距离（无风场） | 距离 + 逆风 + 侧风 - 顺风 + 转弯 |
| **采样改进** | 动态目标偏向 + 区域概率 + APF引导 | CNN引导 + 风场有利性偏置 |
| **步长改进** | 动态步长（基于障碍物密度） | 自适应步长（基于ESDF/风场梯度） |
| **双向搜索** | Bi-RRT* 结构 | 单向 |
| **后处理** | 无 | 切线剪枝 + 风场代价捷径 + 横向调整 |
| **计算时间** | 2.41s（对比RRT* 5.97s） | ~1-10s |

### 关键启发

1. **五项策略的集成思路**：该论文同时集成五项改进（动态斥力、动态目标偏向、目标切换、动态步长、区域采样概率），你的工作也集成了四项（CNN采样、自适应步长、风场代价、后处理）。两者都证明了"多策略协同"比单一改进更有效。
2. **动态步长公式**：StepSize = StepSize_max · e^(-λ·N_obs) 用指数衰减，你的 ESDF 线性映射更简单但物理含义更清晰。
3. **区域采样概率**：P_sample = e^(-d_line²/2σ²) 高斯分布偏向起点-目标连线，你的有利性网格也是类似的思路但基于风场而非几何距离。
4. **局限性**：完全不考虑风场/能耗，仅基于几何和障碍物密度——这正是你的工作的核心差异点。

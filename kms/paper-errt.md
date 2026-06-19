# An Enhanced RRT* Algorithm with Biased Sampling and Dynamic Stepsize Strategy for Ship Route Planning in High-Risk Areas

**中英文对照精读版**

---

**来源期刊**: Ocean Engineering (Elsevier) 2025, Vol. 332, 121466
**作者**: Chengli Liu, Fangliang Xiao, Yong Ma, Huihui Chen, Yixin Wu, Zhixiong Li, Liang Guo
**机构**: 武汉理工大学 航海学院 + 波兰奥波莱工业大学 + 海军研究院
**发表**: 2025年（Ocean Engineering）

---

## 目录

- [摘要](#abstract)
- [1 引言](#s1)
- [2 预备知识](#s2)
- [3 ERRT* 算法设计](#s3)
  - [3.1 可变概率目标偏向策略](#s3-1)
  - [3.2 自适应动态步长更新函数](#s3-2)
  - [3.3 扩展方向实时调整方法](#s3-3)
- [4 数值实验](#s4)
- [5 结论](#s5)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.1 Abstract

**Original:** Route planning is one of the core issues in navigation of ocean-going ships. The existence of high-risk areas, such as war-torn and pirate-infested waters, seriously affects the safety of ships. Hence we propose an enhanced rapidly-exploring random tree star (ERRT*) algorithm for ship route planning. To address the limitations of strong randomness and slow convergence rate of the traditional RRT* algorithm, we design three strategies. Firstly, the variable probability goal biased strategy is introduced to guide the generation of random sampling points. Secondly, the adaptive dynamic stepsize update function is utilized to adjust the expansion amplitude of random trees. Finally, the extended directional real-time adjustment method is applied to control the expansion direction of the random tree. Numerical cases verified that the ship route planned via the ERRT* algorithm is faster and shorter.

**中文:** 路径规划是远洋船舶航行的核心问题之一。高风险区域（如战乱和海盗水域）的存在严重影响船舶安全。为此，我们提出增强型快速扩展随机树星（ERRT*）算法用于船舶路径规划。针对传统RRT*算法随机性强、收敛速度慢的局限，设计了三项策略。首先，引入可变概率目标偏向策略引导随机采样点的生成。其次，利用自适应动态步长更新函数调整随机树的扩展幅度。最后，应用扩展方向实时调整方法控制随机树的扩展方向。数值案例验证了ERRT*算法规划的船舶路径更快更短。

---

<a id="s3"></a>
## 3 ERRT* 算法设计

<a id="s3-1"></a>
### 3.1 可变概率目标偏向策略

<a id="S002"></a>
**Source:** p.5 §3.1

**Original:** The static goal biased strategy cannot be adjusted according to the current environment. The variable probability goal biased strategy dynamically adjusts the goal biased probability based on environmental feedback. When expansion toward the goal is collision-free, the probability is incrementally increased to intensify directional search efficiency. Conversely, upon detecting obstacle collisions during node expansion, the strategy reduces and resets the goal biased probability to amplify random sampling for obstacle circumvention. p_goal = (1 + λ1·ln(D_j/D_0))·p_0 if collision-free, else p_0.

**中文:** 静态目标偏向策略无法根据当前环境调整。可变概率目标偏向策略基于环境反馈动态调整目标偏向概率。当向目标扩展无碰撞时，概率逐步增加以增强定向搜索效率。相反，当检测到节点扩展中的障碍物碰撞时，策略减小并重置目标偏向概率，增加随机采样以绕过障碍物。

---

<a id="s3-2"></a>
### 3.2 自适应动态步长更新函数

<a id="S003"></a>
**Source:** p.5-6 §3.2

**Original:** When exploring obstacle-free regions, a fixed stepsize constrains the expansion efficiency of the random tree. The algorithm initiates with a base stepsize. If no obstacle is encountered during tree expansion, the stepsize increments cumulatively in subsequent iterations: ε_k = ε_init + λ2·ε_{k-1}. Upon collision detection, the stepsize resets to ε_init to minimize collision probability. This adaptive mechanism reduces blind exploration while accelerating tree expansion.

**中文:** 在探索无障碍物区域时，固定步长限制了随机树的扩展效率。算法以基础步长开始。如果树扩展过程中未遇到障碍物，步长在后续迭代中累积递增：ε_k = ε_init + λ2·ε_{k-1}。检测到碰撞时，步长重置为ε_init以最小化碰撞概率。这种自适应机制减少了盲目探索，同时加速了树的扩展。

---

<a id="s3-3"></a>
### 3.3 扩展方向实时调整方法

<a id="S004"></a>
**Source:** p.6 §3.3

**Original:** The extended directional real-time adjustment method integrates the APF algorithm to control the expansion direction. The resultant force at each node consists of: (1) Attractive force from the goal point F_att1, (2) Attractive force from the sample point F_att2, (3) Repulsive force from obstacles F_rep1 (with additional repulsive force toward the goal to avoid local minima), (4) Repulsive force from high-risk areas F_rep2, and (5) Wind force F_wind. The total force F_total = F_att + F_rep + F_wind determines the new expansion direction. This overcomes the blind exploration inherent in traditional methods.

**中文:** 扩展方向实时调整方法集成APF算法控制扩展方向。每个节点的合力由以下部分组成：（1）来自目标点的引力F_att1，（2）来自采样点的引力F_att2，（3）来自障碍物的斥力F_rep1（含附加朝目标的斥力以避免局部极小），（4）来自高风险区域的斥力F_rep2，（5）风力F_wind。合力F_total = F_att + F_rep + F_wind决定新的扩展方向。这克服了传统方法中固有的盲目探索问题。

---

<a id="s4"></a>
## 4 数值实验

<a id="S005"></a>
**Source:** p.7-10 §4

**Original:** The algorithm was tested in the pirate-infested Strait of Malacca and the war-torn Red Sea, with planning results compared against RRT*, Informed-RRT*, and Q-RRT*. ERRT* showed significant advantages in all key performance indicators.

**中文:** 算法在海盗出没的马六甲海峡和战乱的红海中测试，与RRT*、Informed-RRT*和Q-RRT*进行对比。ERRT*在所有关键性能指标上显示出显著优势。

**马六甲海峡对比:**

| 指标 | RRT* | Informed-RRT* | Q-RRT* | **ERRT*** |
|---|---|---|---|---|
| 平均路径长度(nm) | 562.13 | 546.32 | 518.46 | **476.37** |
| 平均运行时间(s) | 24.68 | 18.73 | 16.52 | **6.83** |
| 平均迭代次数 | 249 | 213 | 142 | **64** |
| 平均路径点数 | 30 | 26 | 23 | **11** |

ERRT* 相比 RRT*：路径长度减少 **15.26%**，运行时间减少 **72.33%**，迭代次数减少 **74.30%**，节点数减少 **63.33%**。

---

<a id="s5"></a>
## 5 结论

<a id="S006"></a>
**Source:** p.10 §5

**Original:** To ensure the safety of ocean-going ship navigation, this paper presents the ERRT* algorithm for route planning in high-risk areas. The algorithm adopts a variable probability goal-biased strategy to guide the generation of random sampling points, reducing the number of required samples. An adaptive dynamic stepsize update function is introduced to adjust the expansion step of random trees, improving the convergence rate. An extended real-time directional adjustment method is applied to control the expansion direction of the random tree, effectively addressing the issue of blind exploration. Future work will focus on modeling dynamic high-risk areas and exploring ship route planning under dynamic environmental constraints.

**中文:** 为确保远洋船舶航行安全，本文提出ERRT*算法用于高风险区域路径规划。算法采用可变概率目标偏向策略引导随机采样点生成，减少所需采样数量。引入自适应动态步长更新函数调整随机树的扩展步长，提高收敛速度。应用扩展方向实时调整方法控制随机树的扩展方向，有效解决传统方法中固有的盲目探索问题。未来工作将聚焦于动态高风险区域建模和动态环境约束下的船舶路径规划。

---

<a id="terms"></a>
## 术语表

| English | 中文 |
|---|---|
| Enhanced RRT* (ERRT*) | 增强型RRT* |
| Variable probability goal biased strategy | 可变概率目标偏向策略 |
| Adaptive dynamic stepsize | 自适应动态步长 |
| Extended directional real-time adjustment | 扩展方向实时调整 |
| High-risk areas | 高险区 |
| Pirate-infested areas | 海盗出没区域 |
| War-torn areas | 战乱区域 |
| Artificial Potential Field (APF) | 人工势场 |
| Attractive force / Repulsive force | 引力 / 斥力 |
| Convergence rate | 收敛速度 |
| Node update function | 节点更新函数 |

---

## 阅读提示

### 论文定位

Ocean Engineering 2025，武汉理工大学，面向远洋船舶在**高风险区域**（海盗区、战乱区）的路径规划。核心是三项 RRT* 改进策略，特别之处在于将高风险区域和风场都作为斥力源融入 APF。

### 与你的工作的对比

| 维度 | ERRT* (Liu 2025) | 你的 Wind-Aware RRT* |
|---|---|---|
| **目标平台** | 远洋船舶 | UAV |
| **环境约束** | 高风险区 + 障碍物 + 风场 | 风场 + 障碍物 |
| **采样改进** | 可变概率目标偏向（环境反馈自适应） | CNN引导 + 风场有利性偏置 |
| **步长改进** | 累积递增 + 碰撞重置 | ESDF/风场梯度自适应 |
| **方向控制** | APF合力（引力+障碍物斥力+高风险区斥力+风力） | 风场代价函数引导 |
| **代价函数** | 距离 + 风场 + 高风险区惩罚 | 距离 + 逆风 + 侧风 - 顺风 + 转弯 |

### 关键启发

1. **"高风险区斥力"概念**：该论文将海盗区/战乱区建模为与障碍物类似的斥力源，使路径自动远离高风险区。类比你的工作中，逆风区也可以被视为"高能耗风险区"，通过代价函数自动规避。
2. **可变概率目标偏向的环境反馈机制**：碰撞→降低目标偏向（增加随机性），无碰撞→提高目标偏向（增强方向性）。这个自适应逻辑比固定概率更智能，可以考虑借鉴。
3. **步长累积递增策略**：无碰撞时 ε_k = ε_init + λ2·ε_{k-1}，碰撞时重置。比你的 ESDF 线性映射更简单但物理含义不同——基于碰撞历史而非距离场。
4. **风场作为合力的一部分**：该论文将风力 F_wind 直接加入 APF 合力中影响扩展方向，你的做法是将风场融入代价函数。两种思路可以互补。

# TIG*: Enhanced Tangent Intersection Guidance for Efficient 3D UAV Path Planning in Complex Environments

**中英文对照精读版**

---

**来源期刊**: IEEE Open Journal of Vehicular Technology (OJVT) 2026, Vol. 7
**DOI**: 10.1109/OJVT.2026.3659786
**作者**: Hichem Cheriet, Khellat Kihel Badra, Chouraqui Samira
**机构**: Université des Sciences et de la Technologie USTO-MB, 阿尔及利亚
**发表**: 2026年1月30日（IEEE 开放获取）

---

## 目录

- [摘要](#abstract)
- [1 引言](#s1)
- [2 相关工作](#s2)
- [3 问题描述](#s3)
- [4 TIG* 算法设计](#s4)
  - [4.1 静态 S-TIG*](#s4-1)
  - [4.2 在线 O-TIG*（完全未知环境）](#s4-2)
  - [4.3 在线 O-TIG*（部分已知环境）](#s4-3)
  - [4.4 计算复杂度分析](#s4-4)
- [5 实验设置](#s5)
- [6 结果与讨论](#s6)
- [7 结论](#s7)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.1 Abstract

**Original:** Navigating autonomous aerial vehicles (UAVs) efficiently and safely in complex 3D environments, especially those with unknown maps, remains a significant challenge. This paper introduces TIG*, an improved version of the Tangent Intersection Guidance algorithm designed to address this challenge by generating shorter and smoother paths with minimal computational time in environments with irregular shapes. TIG* operates by identifying obstacles and selecting optimal avoidance tangents using an optimized heuristic cost function. The evaluations in static environments show that TIG* outperforms static 3D-TG, PRM*, RRT*, and Informed RRT* across key metrics. In many cases, TIG* is capable of generating paths in less than 0.05 seconds. Furthermore, for online scenarios, the proposed O-TIG* algorithm offers real-time adaptability, smoothly modifying paths in response to unforeseen obstacles.

**中文:** 在复杂3D环境中安全高效地导航自主飞行器（UAV），尤其是在未知地图中，仍然是一个重大挑战。本文提出TIG*——切线交叉引导算法的改进版本，旨在通过在不规则形状环境中生成更短、更平滑的路径和最小化计算时间来解决这一挑战。TIG*通过识别障碍物并使用优化的启发式代价函数选择最优避障切线来工作。静态环境中的评估表明，TIG*在路径长度、平滑性、成功率和计算时间等关键指标上优于3D-TG、PRM*、RRT*和Informed RRT*。在许多情况下，TIG*能在不到0.05秒内生成路径。此外，对于在线场景，O-TIG*算法提供实时适应性，能平滑地修改路径以应对未预见的障碍物。

---

<a id="s1"></a>
## 1 引言

<a id="S002"></a>
**Source:** p.1-2 §I

**Original:** UAVs have significantly transformed numerous fields, including cooperative combat, surveillance and security, disaster rescue, package delivery, and traffic inspection. Path planning strategies are generally classified into static and dynamic approaches. Static path planning computes a complete route under the assumption of full environmental knowledge. Dynamic path planning enables UAVs to adapt their paths online by continuously incorporating sensor feedback. Classical static path planning algorithms, including A*, Dijkstra, and their variants, have demonstrated effectiveness in structured environments. However, their applicability to UAV navigation is limited by the discrete and often non-smooth paths they generate, as well as their increasing computational complexity in three-dimensional spaces.

**中文:** 无人机已深刻改变了包括协同作战、监视安防、灾害救援、包裹配送和交通巡检在内的众多领域。路径规划策略通常分为静态和动态方法。静态路径规划在假设完全已知环境信息的情况下计算完整路径。动态路径规划使UAV能通过持续融入传感器反馈在线适应路径。经典的静态路径规划算法（包括A*、Dijkstra及其变体）在结构化环境中证明了有效性。但它们对UAV导航的适用性受限于生成的离散且通常不平滑的路径，以及在三维空间中不断增长的计算复杂度。

---

<a id="s3"></a>
## 3 问题描述

<a id="S003"></a>
**Source:** p.3-4 §III

**Original:** The UAV is required to navigate from a start position S to a target position T in an environment populated with a high density of obstacles, including buildings, infrastructure, terrain features, and other potential threats. These obstacles are irregular most of the time. To solve this, this paper uses a convex hull algorithm to model and process complex, irregularly shaped obstacles. Each obstacle is initially represented by an arbitrary set of 2D boundary points obtained from pre-mapped data or onboard sensors.

**中文:** UAV需要从起始位置S导航到目标位置T，环境中充满高密度障碍物，包括建筑物、基础设施、地形特征和其他潜在威胁。这些障碍物大多数时候是不规则的。为解决此问题，本文使用凸包算法建模和处理复杂的不规则形状障碍物。每个障碍物最初由从预测绘数据或机载传感器获得的任意2D边界点集合表示。

---

<a id="s4"></a>
## 4 TIG* 算法设计

<a id="s4-1"></a>
### 4.1 静态 S-TIG*

<a id="S004"></a>
**Source:** p.4-6 §IV-A

**Original:** TIG* identifies all obstacles between S and T, extracts the first encountered one, and generates avoidance strategies. In 3D environments with prism-shaped obstacles, an infinite number of tangents can be drawn from a point to an obstacle. To manage this complexity, we select only three tangent lines per obstacle: one on the left, one on the right, and one at the top. The z-coordinate of each tangent point is determined using linear interpolation based on the XY position relative to S and T. The algorithm then evaluates candidate waypoints using a heuristic cost function H(w) = D(S, w) + D(w, T) + turn_penalty, which balances path length and smoothness. The key improvement over original TIG: TIG* identifies all obstacles intersecting the guidance line at once and selects the best tangent that skips unnecessary intermediate waypoints.

**中文:** TIG*识别S和T之间的所有障碍物，提取第一个遇到的障碍物并生成避障策略。在具有棱柱形障碍物的3D环境中，从一个点可以画出无限多条切线到障碍物。为管理这种复杂性，每个障碍物仅选择三条切线：左侧一条、右侧一条、顶部一条。每个切点的z坐标通过基于切点相对于S和T的XY位置的线性插值确定。算法使用启发式代价函数H(w) = D(S, w) + D(w, T) + turn_penalty评估候选航路点，平衡路径长度和平滑性。相比原始TIG的关键改进：TIG*一次识别所有与引导线相交的障碍物，选择跳过不必要中间航路点的最优切线。

<a id="S005"></a>
**Source:** p.6 (Turn penalty formula)

**Original:** The turn penalty strongly discourages candidate waypoints from generating sharp turns by evaluating the alignment between consecutive segments. If the angle θ between consecutive path segments exceeds a threshold θ_sharp, a large penalty λ_max is applied. This formulation guides the search toward smoother paths while preserving computational efficiency.

**中文:** 转弯惩罚通过评估连续段之间的对齐程度，强烈阻止候选航路点产生急转弯。如果连续路径段之间的夹角θ超过阈值θ_sharp，则施加大惩罚λ_max。该公式引导搜索朝更平滑的路径方向进行，同时保持计算效率。

---

<a id="s4-2"></a>
### 4.2 在线 O-TIG*（完全未知环境）

<a id="S006"></a>
**Source:** p.6-7 §IV-B

**Original:** The O-TIG* algorithm operates in completely unknown environments with limited sensing range. At each position, the UAV uses onboard sensors to detect obstacles within its sensing range. If the target is within range and reachable, the UAV proceeds directly. Otherwise, it creates a maximum-range waypoint on the guidance line and runs S-TIG* locally toward that waypoint. This process repeats iteratively as the UAV advances, with the environment being continuously updated through sensor feedback.

**中文:** O-TIG*算法在具有有限感知范围的完全未知环境中运行。在每个位置，UAV使用机载传感器检测感知范围内的障碍物。如果目标在范围内且可达，UAV直接前进。否则，在引导线上创建最大范围航路点，并局部运行S-TIG*朝该航路点前进。随着UAV推进，通过传感器反馈持续更新环境，该过程迭代重复。

---

<a id="s4-3"></a>
### 4.3 在线 O-TIG*（部分已知环境）

<a id="S007"></a>
**Source:** p.7 §IV-C

**Original:** In partially known environments, the UAV initially generates a path based on static obstacle information using S-TIG*. At each position, it relies on onboard sensors to verify whether the current path remains feasible. If the path is still valid, the UAV proceeds to the next position; otherwise, the O-TIG* planner promptly updates the current path to ensure a safe transition to the next node.

**中文:** 在部分已知环境中，UAV最初基于静态障碍物信息使用S-TIG*生成路径。在每个位置，依靠机载传感器验证当前路径是否仍然可行。如果路径仍然有效，UAV前进到下一个位置；否则，O-TIG*规划器立即更新当前路径以确保安全过渡到下一个节点。

---

<a id="s4-4"></a>
### 4.4 计算复杂度分析

<a id="S008"></a>
**Source:** p.8 §IV-C.1

**Original:** The TIG* planner relies on local waypoint expansion rather than global graph construction. A one-time convex hull preprocessing step is performed with complexity O(n log n). During planning, each iteration expands the current best waypoint using the waypoint generation procedure. Let k ≪ n denote the number of obstacles intersecting the guidance line and I the number of waypoint expansions. The overall computational complexity of S-TIG* is O(n log n) + O(I · (n + k)). In practice, both k and I remain small due to the greedy, goal-directed expansion strategy, which explains the near-constant execution times observed even in dense environments.

**中文:** TIG*规划器依赖于局部航路点扩展而非全局图构建。一次性凸包预处理步骤的复杂度为O(n log n)。规划过程中，每次迭代使用航路点生成过程扩展当前最优航路点。设k≪n为与引导线相交的障碍物数量，I为航路点扩展次数。S-TIG*的总体计算复杂度为O(n log n) + O(I·(n+k))。实践中，由于贪心的、目标导向的扩展策略，k和I都保持很小，这解释了即使在密集环境中也能观察到的近恒定执行时间。

---

<a id="s6"></a>
## 6 结果与讨论

<a id="S009"></a>
**Source:** p.11-14 §VI (Static results)

**Original:** S-TIG* outperforms 3D-STG, PRM*, RRT*, and Informed RRT* across all metrics. Key results: S-TIG* reduces path length by approximately 17% compared to PRM* and 11% compared to RRT*, while outperforming Informed RRT* by 4.15%. Execution time savings of over 93% relative to PRM* and Informed RRT*, and regularly exceeds 78% compared to RRT*. Path smoothness is improved by more than 84% compared to PRM* and over 90% relative to 3D-STG. S-TIG* achieves a 100% success rate across all map categories.

**中文:** S-TIG*在所有指标上均优于3D-STG、PRM*、RRT*和Informed RRT*。关键结果：S-TIG*相比PRM*减少路径长度约17%，相比RRT*减少约11%，同时优于Informed RRT* 4.15%。执行时间相比PRM*和Informed RRT*节省超过93%，相比RRT*通常超过78%。路径平滑性相比PRM*提高超过84%，相比3D-STG超过90%。S-TIG*在所有地图类别中达到100%成功率。

<a id="S010"></a>
**Source:** p.12-14 §VI (Online results)

**Original:** O-TIG* consistently outperforms competing planners in completely unknown environments. Path length reduction of approximately 10% compared to APF and RH-RRT*. Execution-time reductions ranging from 70% to 97% compared to APF. Smoothness improvements: cumulative turning angles reduced by 61.09% relative to RH-RRT*, 46.09% compared to APF, and 43.64% compared to 3D-DTG. In partially known environments with pop-up obstacles, O-TIG* achieves execution-time reductions above 79% and turning angle reductions over 80%.

**中文:** O-TIG*在完全未知环境中始终优于竞争规划器。相比APF和RH-RRT*减少路径长度约10%。相比APF减少执行时间70%至97%。平滑性改善：累积转弯角相比RH-RRT*减少61.09%，相比APF减少46.09%，相比3D-DTG减少43.64%。在有弹出障碍物的部分已知环境中，O-TIG*减少执行时间超过79%，转弯角减少超过80%。

---

<a id="s7"></a>
## 7 结论

<a id="S011"></a>
**Source:** p.16-17 §VII

**Original:** TIG* demonstrates a strong capability to generate shorter and smoother paths with minimal computational resources. O-TIG* adopts real-time adaptability by modifying the initial TIG* path in response to new obstacles, ensuring smooth transitions and efficient navigation. Overall, the TIG* algorithm offers a robust and efficient solution for UAV navigation in both static and unknown online 3D spaces. Its ability to integrate geometric reasoning with heuristic-based methods makes it a promising approach for real-time path planning in complex aerial applications. Future work will focus on integrating with more advanced sensors, extending to handle dynamic environments with multiple moving obstacles, and enforcing UAV kinematic and steering constraints to guarantee curvature continuity.

**中文:** TIG*展示了以最小计算资源生成更短更平滑路径的强大能力。O-TIG*通过响应新障碍物修改初始TIG*路径实现实时适应性，确保平滑过渡和高效导航。总体而言，TIG*算法为静态和未知在线3D空间中的UAV导航提供了鲁棒高效的解决方案。其将几何推理与启发式方法集成的能力使其成为复杂空中应用中实时路径规划的有前途方法。未来工作将聚焦于集成更先进的传感器、扩展到处理具有多个移动障碍物的动态环境、以及强制UAV运动学和转向约束以保证曲率连续性。

---

<a id="terms"></a>
## 术语表

| English | 中文 |
|---|---|
| Tangent Intersection Guidance | 切线交叉引导 |
| Convex hull | 凸包 |
| Tangent line / Tangency point | 切线 / 切点 |
| Guidance line | 引导线（S→T 直线） |
| Waypoint | 航路点 |
| Heuristic cost function | 启发式代价函数 |
| Turn penalty | 转弯惩罚 |
| Pop-up obstacle | 弹出障碍物 |
| Sensing range | 感知范围 |
| Prism-shaped obstacle | 棱柱形障碍物 |
| Smoothness (cumulative turning angle) | 平滑性（累积转弯角） |
| Success rate | 成功率 |
| Static planning / Online planning | 静态规划 / 在线规划 |

---

## 阅读提示

### 论文定位

IEEE OJVT 2026，面向 UAV 3D 路径规划，提出基于切线几何的非采样类规划方法。核心优势是**极快的计算速度**（<0.05s）和**100% 成功率**，但不涉及风场或能耗优化。

### 与你的工作的对比

| 维度 | TIG* (Cheriet 2026) | 你的 Wind-Aware RRT* |
|---|---|---|
| **算法类型** | 几何切线法（非采样） | 采样法（RRT* 改进） |
| **环境维度** | 3D | 2D + 3D |
| **障碍物建模** | 凸包 + 棱柱体 | 栅格地图 |
| **代价函数** | 距离 + 转弯惩罚 | 距离 + 逆风 + 侧风 - 顺风 + 转弯 |
| **风场考虑** | 无 | 核心创新 |
| **计算速度** | <0.05s（极快） | ~1-10s（取决于迭代数） |
| **路径平滑性** | 84-90% 优于采样法 | 切线剪枝 + B样条后处理 |
| **未知环境** | O-TIG* 在线版本 | 未涉及（静态规划） |
| **成功率** | 100% | 高但未专门统计 |

### 关键启发

1. **切线几何法的速度优势**：TIG* 不做随机采样，直接用几何方法找切点，因此速度比 RRT* 快 2-3 个数量级。但代价是无法融入复杂的代价函数（如风场代价）。
2. **凸包建模方法**：用凸包算法处理不规则障碍物的思路可以借鉴——在你的 3D 场景中，建筑物等障碍物也可以用凸包近似。
3. **转弯惩罚设计**：TIG* 的 turn_penalty 与你的转弯代价设计思路一致——都是通过惩罚急转弯来提高路径平滑性。
4. **局限性**：完全不考虑风场/能耗，路径仅基于几何最优——这恰好是你的工作的核心价值所在。

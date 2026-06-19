# FC-RRT*: An Improved Path Planning Algorithm for UAV in 3D Complex Environment

**中英文对照精读版**

---

**来源期刊**: ISPRS International Journal of Geo-Information (2022) 11:112
**DOI**: https://doi.org/10.3390/ijgi11020112
**作者**: Yicong Guo, Xiaoxiong Liu, Xuhang Liu, Yue Yang, Weiguo Zhang
**机构**: 西北工业大学 自动化学院 + 陕西省飞行控制与仿真技术重点实验室
**发表**: 2022年2月5日（MDPI 开放获取）

---

## 目录

- [摘要](#abstract)
- [1 引言](#s1)
- [2 相关工作与问题描述](#s2)
  - [2.1 相关工作](#s2-1)
  - [2.2 问题描述](#s2-2)
- [3 FC-RRT* 算法](#s3)
  - [3.1 飞行代价函数评估](#s3-1)
  - [3.2 基于飞行代价函数的路径评估](#s3-2)
  - [3.3 基于启发信息的新节点扩展](#s3-3)
  - [3.4 基于飞行代价的父节点更新](#s3-4)
- [4 理论分析](#s4)
- [5 仿真与分析](#s5)
- [6 结论](#s6)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.1 Abstract

**Original:** In complex environments, path planning is the key for unmanned aerial vehicles (UAVs) to perform military missions autonomously. This paper proposes a novel algorithm called flight cost-based Rapidly-exploring Random Tree star (FC-RRT*) extending the standard RRT* to deal with the safety requirements and flight constraints of UAVs in a complex 3D environment. First, a flight cost function that includes threat strength and path length was designed to comprehensively evaluate the connection between two path nodes. Second, in order to solve the UAV path planning problem from the front-end, the flight cost function and flight constraints were used to inspire the expansion of new nodes. Third, the designed cost function was used to guide the update of the parent node to allow the algorithm to consider both the threat and the length of the path when generating the path.

**中文:** 在复杂环境中，路径规划是无人机（UAV）自主执行军事任务的关键。本文提出一种基于飞行代价的快速扩展随机树星算法（FC-RRT*），扩展标准RRT*以应对复杂3D环境中UAV的安全需求和飞行约束。首先，设计了包含威胁强度和路径长度的飞行代价函数，综合评估两个路径节点之间的连接代价。其次，为从前端解决UAV路径规划问题，使用飞行代价函数和飞行约束启发新节点的扩展。第三，使用设计的代价函数引导父节点更新，使算法在生成路径时同时考虑威胁和路径长度。

---

<a id="s1"></a>
## 1 引言

<a id="S002"></a>
**Source:** p.1-2 §1

**Original:** In the last decade, unmanned aerial vehicles (UAVs) have gradually come to play an important role in various military operations. Path planning is one of the most important problems that can take place during the autonomous navigation flight of UAVs, which is usually defined as autonomously finding an optimal path from the start node to the end node. Scholars have conducted a lot of research on the UAV path planning problem and proposed a series of algorithms. The improved RRT* algorithms by three different approaches are not suitable for UAV path planning because they take into account neither the impact of complex environments on the path safety of UAVs nor the flight constraints. Note that in this paper, path safety refers to how when the path of the UAV is affected by threats with detection or attack range, the planned path makes it possible for the UAV to avoid being threatened, ensuring its safety.

**中文:** 过去十年中，无人机在各种军事行动中逐渐发挥了重要作用。路径规划是UAV自主导航飞行中最重要的问题之一，通常定义为自主找到从起始节点到目标节点的最优路径。学者们对UAV路径规划问题进行了大量研究并提出了一系列算法。但三种不同改进途径的RRT*算法都不适合UAV路径规划，因为它们既未考虑复杂环境对UAV路径安全的影响，也未考虑飞行约束。本文中，路径安全指的是当UAV路径受到具有探测或攻击范围的威胁影响时，规划的路径使UAV能够避免被威胁，确保其安全。

<a id="S003"></a>
**Source:** p.3-4 §1 (Contributions)

**Original:** The contributions can be summarized as follows: (1) A flight cost function including threat strength and path length was established to improve the UAV path safety in complex environments. (2) An approach to guide the expansion of new nodes using heuristic information — both path length and threat strength cost as well as flight constraints should be considered when FC-RRT* performs new node expansion. (3) A new approach for updating the optimal parent node in the neighbor region — introducing the flight cost function and flight constraints to update the parent node to guarantee that the UAV is kept away from the threat while also obtaining the shortest path.

**中文:** 贡献总结如下：（1）建立了包含威胁强度和路径长度的飞行代价函数，以提高复杂环境中UAV的路径安全。（2）提出使用启发信息引导新节点扩展的方法——FC-RRT*在执行新节点扩展时同时考虑路径长度、威胁强度代价和飞行约束。（3）提出邻域内最优父节点更新的新方法——引入飞行代价函数和飞行约束来更新父节点，以保证UAV在获得最短路径的同时远离威胁。

---

<a id="s2"></a>
## 2 相关工作与问题描述

<a id="s2-1"></a>
### 2.1 相关工作

<a id="S004"></a>
**Source:** p.4 §2.1

**Original:** The RRT algorithm takes the starting point as the root node and constructs a fast search tree composed of feasible path segments incrementally. Compared to the RRT algorithm, the RRT* algorithm increases the optimization process when connecting sampling points during the search tree. The parent node selection method for x_new is as follows: find the set X_near of all of the nodes x_near within a certain distance of x_new and then select the point in X_near that can be connected with x_near without collision and that has the shortest length as the parent node.

**中文:** RRT算法以起始点为根节点，增量式地构建由可行路径段组成的快速搜索树。与RRT算法相比，RRT*算法在搜索树连接采样点时增加了优化过程。x_new的父节点选择方法如下：找到x_new一定距离内所有节点x_near的集合X_near，然后从X_near中选择可以无碰撞连接且路径最短的点作为父节点。

---

<a id="s2-2"></a>
### 2.2 问题描述

<a id="S005"></a>
**Source:** p.5 §2.2

**Original:** In real flight environments where UAVs are performing military operations, there will usually be many types of obstacles and threats, including terrain threats, radar threats, anti-aircraft gun threats, and no-fly zone threats. Different types of threats are handled in different ways. The definition of a complex environment in this paper: If the environment in which the UAV path planning takes place is a three-dimensional space with terrain threats, radar threats, anti-aircraft gun threats, and no-fly zone obstacles, and the same type of threat occurs many times, then the UAV path-planning environment is defined as being complex.

**中文:** 在UAV执行军事任务的真实飞行环境中，通常存在多种类型的障碍物和威胁，包括地形威胁、雷达威胁、高射炮威胁和禁飞区威胁。不同类型的威胁以不同方式处理。本文对复杂环境的定义：如果UAV路径规划发生的环境是一个包含地形威胁、雷达威胁、高射炮威胁和禁飞区障碍物的三维空间，且同种威胁多次出现，则该UAV路径规划环境被定义为复杂环境。

<a id="S006"></a>
**Source:** p.5-6 §2.2 (Flight constraints)

**Original:** Five flight constraints are defined: (1) Path length constraint — the total path length must not exceed the maximum flight distance L_max. (2) Turning angle constraint — the maximum turning angle φ_max is introduced to constrain path smoothness. (3) Climbing/gliding angle constraint — bounds the vertical maneuvering between -γ_max and γ_max. (4) Path segment constraint — the distance between adjacent path points must be larger than the minimum segment length l_min to reduce navigation errors. (5) Terrain limit — the UAV must maintain a minimum safe flight altitude H_safe above terrain.

**中文:** 定义了五项飞行约束：（1）路径长度约束——总路径长度不得超过最大飞行距离L_max。（2）转弯角约束——引入最大转弯角φ_max约束路径平滑性。（3）爬升/滑翔角约束——将垂直机动限制在-γ_max和γ_max之间。（4）路径段约束——相邻路径点之间的距离必须大于最短路径段长度l_min以减少导航误差。（5）地形限制——UAV必须在地形上方保持最小安全飞行高度H_safe。

---

<a id="s3"></a>
## 3 FC-RRT* 算法

<a id="s3-1"></a>
### 3.1 飞行代价函数评估

<a id="S007"></a>
**Source:** p.7-9 §3.1

**Original:** The flight cost function contains the path length cost and the threat strength cost, defined as f_c = λ_l · f_l + λ_t · f_t, where f_l is the length cost and f_t is the threat cost. λ_l and λ_t are weighting factors. For the threat cost calculation, the path segment is uniformly divided into N_0 pieces. The threat intensity at each dividing point is computed based on the shortest distance to each threat within the impact range. The probability of being detected by radar and attacked by anti-aircraft guns decreases as the distance between the UAV and the threat increases. Different from the cost function of the standard RRT*, the FC-RRT* algorithm improves the original path evaluation method by using length as the only cost.

**中文:** 飞行代价函数包含路径长度代价和威胁强度代价，定义为 f_c = λ_l · f_l + λ_t · f_t，其中f_l为长度代价，f_t为威胁代价。λ_l和λ_t为权重因子。威胁代价的计算中，路径段被均匀分成N_0段，每个分段点处的威胁强度基于其到影响范围内各威胁的最短距离计算。被雷达探测和高射炮攻击的概率随UAV与威胁之间的距离增大而减小。与标准RRT*仅用长度作为代价函数不同，FC-RRT*改进了路径评估方法。

<a id="S008"></a>
**Source:** p.9 §3.2 (Weight assignment for missions)

**Original:** For the allocation of weights λ_l and λ_t, path threat and path length can be prioritized according to different tasks: (1) Fast penetration and escape — the weight of path length occupies the dominant position. (2) Fast attack — both path threat and path length have certain requirements. (3) Reconnaissance and patrol — the impact of path threat is particularly important to ensure the UAV is not found by the enemy.

**中文:** 权重λ_l和λ_t可根据不同任务优先分配路径威胁和路径长度：（1）快速突防与逃脱——路径长度权重占主导地位。（2）快速打击——路径威胁和路径长度都有一定要求。（3）侦察巡逻——路径威胁的影响尤为重要，以确保UAV不被敌方发现。

---

<a id="s3-3"></a>
### 3.3 基于启发信息的新节点扩展

<a id="S009"></a>
**Source:** p.10 §3.3

**Original:** In FC-RRT*, we use the designed flight cost function f_c to inspire new node expansions and introduce flight constraints to screen new nodes. After obtaining the sample node p_rand, we use Heuristic_cost() to return the new node p_new. First, the Euclidean distances between each tree node p_v and p_rand are calculated. If the distance is within the maximum extension distance and greater than the minimum path segment constraint, then p_rand is determined as a potential new node. Otherwise, a vertex generated by extending length δ along the tree node direction is calculated as a potential new node. Then, environmental constraints and flight constraints are detected. If both are satisfied, the flight cost function is used to calculate the cost, and the potential new node with the minimum flight cost is selected.

**中文:** 在FC-RRT*中，我们使用设计的飞行代价函数f_c来启发新节点扩展，并引入飞行约束来筛选新节点。获得采样节点p_rand后，使用Heuristic_cost()返回新节点p_new。首先计算每个树节点p_v与p_rand之间的欧几里得距离。若距离在最大扩展距离内且大于最短路径段约束，则p_rand被确定为潜在新节点；否则，沿树节点方向扩展长度δ计算一个顶点作为潜在新节点。然后检测环境约束和飞行约束，若两者都满足，则用飞行代价函数计算代价，选择飞行代价最小的潜在新节点。

---

<a id="s3-4"></a>
### 3.4 基于飞行代价的父节点更新

<a id="S010"></a>
**Source:** p.11 §3.4

**Original:** In order to further guide path generation, the evaluation approach of using Euclidean distance as the updating parent node in standard RRT* should also be improved. Therefore, we introduce the flight cost function to the optimal parent node updating in FC-RRT* in order to plan an optimal path that can be evaluated simultaneously with threat strength and path length. The flight cost from the start node p_start through each p_near to p_new is calculated separately. The p_near with the lowest cost is selected as the parent node. Finally, lenth_max() is used to determine whether the maximum path length constraint is satisfied.

**中文:** 为进一步引导路径生成，标准RRT*中使用欧几里得距离更新父节点的评估方法也应改进。因此，我们将飞行代价函数引入FC-RRT*的最优父节点更新中，以规划可以同时用威胁强度和路径长度评估的最优路径。分别计算从起始节点p_start经每个p_near到p_new的飞行代价，选择代价最低的p_near作为父节点。最后，用lenth_max()判断最大路径长度约束是否满足。

---

<a id="s4"></a>
## 4 理论分析

<a id="S011"></a>
**Source:** p.12-14 §4

**Original:** Three theoretical properties are proven: (1) Probabilistic completeness — when the number of given samples is infinite, the probability of FC-RRT* finding a feasible solution is one. (2) Asymptotic optimality — FC-RRT* inherits the asymptotic optimality of standard RRT*. The cost function satisfies additivity (f_c(σ1) ≤ f_c(σ1|σ2)), continuity (Lipschitz continuous), and γ-spacing of obstacles. (3) Computational complexity — the asymptotic computational complexity of FC-RRT* is almost the same as RRT*. The difference is only in the Heuristic_cost() process, which also requires at least logarithmic time log(n) for nearest neighbor search.

**中文:** 证明了三个理论性质：（1）概率完备性——当采样数趋于无穷时，FC-RRT*找到可行解的概率为1。（2）渐近最优性——FC-RRT*继承了标准RRT*的渐近最优性。代价函数满足可加性、连续性（Lipschitz连续）和障碍物γ间距条件。（3）计算复杂度——FC-RRT*的渐近计算复杂度与RRT*几乎相同。差异仅在Heuristic_cost()过程中，该过程同样需要至少对数时间log(n)进行最近邻搜索。

---

<a id="s5"></a>
## 5 仿真与分析

<a id="S012"></a>
**Source:** p.14-20 §5

**Original:** The simulation environment contains terrain (using real Hawaii Island elevation data), radar threats (hemispherical model), anti-aircraft gun threats (cylindrical model), and control towers (cone model). Three weight configurations are tested: Case 1 (λ_l=0.1, λ_t=0.9) prioritizes safety; Case 2 (λ_l=0.5, λ_t=0.5) balances both; Case 3 (λ_l=0.9, λ_t=0.1) prioritizes short path. Compared with standard RRT*, FC-RRT* generates paths farther from threats (min distance 10.54m vs 0.41m), with lower threat cost (11.99 vs 286.44), and satisfies all flight constraints while RRT* violates turning and climbing angle constraints.

**中文:** 仿真环境包含地形（使用真实夏威夷岛高程数据）、雷达威胁（半球模型）、高射炮威胁（圆柱模型）和控制塔（锥形模型）。测试了三种权重配置：Case 1（λ_l=0.1, λ_t=0.9）优先考虑安全；Case 2（λ_l=0.5, λ_t=0.5）两者平衡；Case 3（λ_l=0.9, λ_t=0.1）优先考虑短路径。与标准RRT*相比，FC-RRT*生成的路径离威胁更远（最小距离10.54m vs 0.41m），威胁代价更低（11.99 vs 286.44），且满足所有飞行约束，而RRT*违反了转弯角和爬升角约束。

**关键对比数据:**

| 指标 | 标准 RRT* | FC-RRT* |
|---|---|---|
| 路径长度 (m) | 482.06 | 534.88 |
| 距威胁最小距离 (m) | 0.41 | 10.54 |
| 威胁代价 | 286.44 | 11.99 |
| 威胁路径占比 (%) | 95.34 | 56.62 |
| 成功率 (%) | 96 | 98 |

---

<a id="s6"></a>
## 6 结论

<a id="S013"></a>
**Source:** p.22 §6

**Original:** In this paper, we propose a path planning algorithm for UAVs in complex environments called FC-RRT*, which comprehensively considers the length of the path and the safety of the path. FC-RRT* improves and optimizes standard RRT*. First, we designed a flight cost function that includes both path threat strength and path length cost. Then, an approach using the flight cost function as heuristic information to guide the expansion of new nodes is proposed at the front-end. After that, we considered both the same flight cost function and flight constraints in the parent node update at the back-end. The path planned by FC-RRT* has the shortest distance and highest safety because it guides both the front-end and back-end. FC-RRT* is only suitable for static UAV path planning, which means that all environmental information needs to be known.

**中文:** 本文提出了一种面向复杂环境中UAV的路径规划算法FC-RRT*，综合考虑了路径长度和路径安全。FC-RRT*改进并优化了标准RRT*。首先设计了包含路径威胁强度和路径长度代价的飞行代价函数。然后在前端提出使用飞行代价函数作为启发信息引导新节点扩展的方法。在后端的父节点更新中同时考虑了飞行代价函数和飞行约束。FC-RRT*规划的路径具有最短距离和最高安全性，因为它同时引导了前端和后端。FC-RRT*仅适用于静态UAV路径规划，即需要已知所有环境信息。

---

<a id="terms"></a>
## 术语表

| English | 中文 | 缩写/符号 |
|---|---|---|
| Unmanned Aerial Vehicle | 无人机 | UAV |
| Flight Cost-based RRT* | 基于飞行代价的RRT* | FC-RRT* |
| Rapidly-exploring Random Tree* | 快速扩展随机树* | RRT* |
| Flight cost function | 飞行代价函数 | f_c |
| Path length cost | 路径长度代价 | f_l |
| Threat strength cost | 威胁强度代价 | f_t |
| Threat impact range | 威胁影响范围 | L_th |
| Maximum extension distance | 最大扩展距离 | δ |
| Turning angle constraint | 转弯角约束 | φ_max |
| Climbing/gliding angle constraint | 爬升/滑翔角约束 | γ_max |
| Minimum path segment length | 最短路径段长度 | l_min |
| Radar threat | 雷达威胁 | — |
| Anti-aircraft gun threat | 高射炮威胁 | — |
| No-fly zone | 禁飞区 | — |
| Probabilistic completeness | 概率完备性 | — |
| Asymptotic optimality | 渐近最优性 | — |
| Heuristic cost guidance | 启发代价引导 | — |
| Parent node updating | 父节点更新 | — |

---

## 阅读提示

### 与你的工作的关联

| 维度 | FC-RRT* (Guo 2022) | 你的 Wind-Aware RRT* |
|---|---|---|
| **目标平台** | UAV（军事用途，3D） | UAV（民用，2D/3D） |
| **代价函数** | 路径长度 + 威胁强度（雷达/防空炮） | 距离 + 逆风 + 侧风 - 顺风 + 转弯 |
| **代价融入方式** | 前端启发扩展 + 后端父节点更新（两次融入） | 后端边代价（一次融入） |
| **采样策略** | 无改进（标准随机采样） | CNN引导 + 风场偏置 + 自适应步长 |
| **飞行约束** | 转弯角、爬升角、路径段、地形、最大航程 | 风场梯度自适应步长 |
| **威胁模型** | 雷达（半球）、高射炮（圆柱）、塔（锥形） | 风场（密集2D/3D风矢量场） |
| **后处理** | 无 | 切线剪枝 + 风场代价捷径 + 横向调整 |
| **理论分析** | 证明了概率完备性和渐近最优性 | 未专门证明（继承RRT*理论） |

### 关键启发

1. **"两次融入"策略值得借鉴**：FC-RRT*在前端（节点扩展）和后端（父节点更新）都引入代价函数，你的工作目前主要在后端融入风场代价，前端仅通过采样偏置间接影响。
2. **代价函数的可调权重**：FC-RRT*的λ_l/λ_t可按任务类型调整（突防/打击/侦察），你的风场代价权重目前是固定的。
3. **理论分析**：FC-RRT*专门证明了新代价函数下的概率完备性和渐近最优性，这是开题答辩中可以提及的理论参考。
4. **局限性**：FC-RRT*仅适用于静态环境，且未考虑风场扰动——这正是你的工作的切入点。

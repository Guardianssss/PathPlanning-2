# Novel Path Planning of Unmanned Sailboats via Biased Sampling RRT* with Extended Rewire Mechanism

**中英文对照精读版**

---

**来源期刊**: Ocean Engineering (Elsevier) 2025, Vol. 340, 122261
**DOI**: ScienceDirect
**作者**: Yingjie Deng, Jingyi Zhao, Yifei Xu, Jing Yan, Ranqi Ma, Namkyun Im
**机构**: 燕山大学 机械工程学院 + 大连海事大学 + 韩国木浦海洋大学
**发表**: 2025年（Ocean Engineering）

---

## 目录

- [摘要](#abstract)
- [1 引言](#s1)
- [3 算法设计](#s3)
  - [3.1 整体框架](#s3-1)
  - [3.2 BetaSample 偏置采样](#s3-2)
  - [3.3 ExtendedRewire 扩展重连](#s3-3)
  - [3.4 TreePruning 树剪枝](#s3-4)
  - [3.5 BackendOptimization 后端优化](#s3-5)
  - [3.6 复杂度分析](#s3-6)
- [4 数值实验](#s4)
- [5 结论](#s5)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.1 Abstract

**Original:** While the sample-based path planning has been widely employed in unmanned vehicles for minimizing the path length, it is rarely used in unmanned sailboats for minimizing the travel time. How to eliminate the adverse effect of the wind field is the main challenge. This article proposes a novel path planning algorithm of unmanned sailboats in the wind field based on the RRT*. This algorithm contains four notable features: 1) a biased sampling mechanism called BetaSample with the adaptive parameter is proposed by using the Beta distribution, which takes into account the wind field; 2) a novel rewire mechanism called ExtendedRewire is originally devised by backtracking the child-parent relationship, which can utilize the previously sampled paths more efficiently; 3) the TreePruning mechanism is constructed to avoid the redundancy of sampling points; 4) the BackendOptimization mechanism is devised to smoothen the planned path by using dichotomy. The simulation results have verified that this algorithm is more efficient to plan the path with the shorter travel time in the wind field.

**中文:** 基于采样的路径规划已广泛用于无人车辆以最小化路径长度，但很少用于无人帆船以最小化旅行时间。如何消除风场的不利影响是主要挑战。本文提出一种基于RRT*的无人帆船风场路径规划新算法。该算法包含四个显著特点：（1）提出基于Beta分布的自适应参数偏置采样机制BetaSample，考虑了风场影响；（2）原创设计了通过回溯父子关系的新型重连机制ExtendedRewire，能更高效地利用先前采样的路径；（3）构建TreePruning机制避免采样点冗余；（4）设计BackendOptimization机制使用二分法平滑规划路径。仿真结果验证了该算法在风场中能更高效地规划出旅行时间更短的路径。

---

<a id="s1"></a>
## 1 引言

<a id="S002"></a>
**Source:** p.1-2 §1

**Original:** Different from the conventional power vessels, the path planning objective for unmanned sailboats is to find the path with the shortest travel time rather than the shortest length. However, the wind field will make the planning map of the unmanned sailboat a graph with nonconvex edge costs. Since most customary techniques can only address the path planning in the graph with convex edge costs, the path planning of unmanned sailboats is an intractable problem. The previous Rewire mechanism only considered the reselection of parents for the neighbors of x_new, but did not effectively utilized the paths formed by their ancestors. In fact, these non-optimal paths caused plenty of invalid sampling of waypoints, which largely impaired the search efficiency.

**中文:** 与传统动力船舶不同，无人帆船的路径规划目标是找到旅行时间最短的路径而非长度最短。然而，风场会使无人帆船的规划地图成为具有非凸边代价的图。由于大多数常规技术只能处理凸边代价图中的路径规划，无人帆船的路径规划是一个棘手的问题。先前的Rewire机制仅考虑x_new邻域的父节点重选，但未有效利用其祖先形成的路径。事实上，这些非最优路径导致大量无效的航路点采样，严重损害了搜索效率。

---

<a id="s3"></a>
## 3 算法设计

<a id="s3-1"></a>
### 3.1 整体框架

<a id="S003"></a>
**Source:** p.2-3 Algorithm 1

**Original:** The overall algorithm consists of three phases. The first phase searches the initial path using biased sampling RRT* with a constant k. The second phase uses the adaptive BetaSample, ExtendedRewire, and TreePruning to refine the searched path. The third phase conducts BackendOptimization to smoothen the path by using dichotomy. The key innovation: the second phase adaptively adjusts the sampling parameter k — when the new path has shorter travel time, k increases to concentrate more on the optimal direction; when not, k decreases to give more randomness and prevent local optimum.

**中文:** 整体算法由三个阶段组成。第一阶段使用常数k的偏置采样RRT*搜索初始路径。第二阶段使用自适应BetaSample、ExtendedRewire和TreePruning来细化已搜索的路径。第三阶段使用二分法进行BackendOptimization来平滑路径。关键创新：第二阶段自适应调整采样参数k——当新路径旅行时间更短时，k增大以更集中于最优方向；否则k减小以增加随机性，防止局部最优。

---

<a id="s3-2"></a>
### 3.2 BetaSample 偏置采样

<a id="S004"></a>
**Source:** p.3-4 §3.2

**Original:** The sailboat speed is determined according to the included angle between the sailboat's heading and the wind reverse direction. The upwind [−45°, 45°] may stall the sailboat and is deemed as the no-entry zone. The sailboat can achieve its maximum speed when the angle φ reaches 135° (corresponding to 0.75 in normalized [0,1]). The BetaSample uses the Beta distribution to bias sampling toward this optimal angle. The parameter ε = 0.75 defines the peak of the distribution, and β is tuned by k to control the concentration. When k increases, the distribution concentrates more around ε = 0.75, meaning samples are biased toward the optimal sailing angle. When k decreases, the distribution flattens, giving more randomness.

**中文:** 帆船速度由船航向与风反方向的夹角决定。迎风区[−45°, 45°]可能使帆船失速，被视为禁入区。帆船在夹角φ达到135°时达到最大速度（对应归一化[0,1]中的0.75）。BetaSample使用Beta分布将采样偏向这个最优角度。参数ε=0.75定义分布的峰值，β由k调节以控制集中度。当k增大时，分布更集中在ε=0.75附近，意味着采样偏向最优航行角度。当k减小时，分布变平坦，增加随机性。

---

<a id="s3-3"></a>
### 3.3 ExtendedRewire 扩展重连

<a id="S005"></a>
**Source:** p.4-5 §3.3

**Original:** The previous RRT* algorithms only consider the Rewire in X_near, namely the immediate neighbors. The old branches are not efficiently reutilized. In comparison, the proposed ExtendedRewire maximizes the reuse of old path branches by backtracking them. For each neighbor x_near of x_new, the algorithm first finds its parent node, then checks if rewiring through x_new reduces the travel time. If yes, the old edge is replaced. The algorithm then backtracks further to the parent's parent, continuing until the new path is no longer better. This demonstrates the higher utilization rate of path nodes and in turn enhances the searching efficiency.

**中文:** 先前的RRT*算法仅考虑X_near中的Rewire，即仅处理直接邻居。旧分支未被高效再利用。相比之下，所提ExtendedRewire通过回溯最大化旧路径分支的再利用。对x_new的每个邻居x_near，算法先找到其父节点，然后检查通过x_new重连是否减少旅行时间。若是，替换旧边。算法继续回溯到父节点的父节点，直到新路径不再更优。这展示了更高的路径节点利用率，从而增强了搜索效率。

---

<a id="s3-4"></a>
### 3.4 TreePruning 树剪枝

<a id="S006"></a>
**Source:** p.5 §3.4

**Original:** After the first path is searched, the total travel time along the searched path can be calculated. The sampled waypoints with the travel time larger than this path time are no longer required, which are deemed as redundant ones. The TreePruning mechanism is called every 50 iterations to promptly remove redundant nodes from the tree. All the nodes in the current tree are traversed, and the nodes with the travel time larger than t_min will be pruned.

**中文:** 第一条路径搜索完成后，可以计算沿已搜索路径的总旅行时间。旅行时间大于该路径时间的采样航路点不再需要，被视为冗余点。TreePruning机制每50次迭代调用一次，及时从树中移除冗余节点。遍历当前树中所有节点，旅行时间大于t_min的节点将被剪除。

---

<a id="s3-5"></a>
### 3.5 BackendOptimization 后端优化

<a id="S007"></a>
**Source:** p.5-6 §3.5 (Algorithm 5)

**Original:** The BackendOptimization further smoothens the planned path by using dichotomy. For each waypoint on the path, the algorithm tries to replace it with the midpoint between it and its neighbors. If the travel time decreases and the new segments are collision-free, the replacement is accepted. If not, the algorithm continues to bisect the interval until the distance is below the threshold. This process eliminates inflection points along the path and further shortens the travel time.

**中文:** BackendOptimization使用二分法进一步平滑规划路径。对路径上的每个航路点，算法尝试用它与邻居的中点替换。如果旅行时间减少且新段无碰撞，则接受替换。否则，算法继续二分区间直到距离低于阈值。该过程消除路径上的折点并进一步缩短旅行时间。

---

<a id="s3-6"></a>
### 3.6 复杂度分析

<a id="S008"></a>
**Source:** p.6-7 §3.6

**Original:** The proposed algorithm has the same computational complexity compared with other RRT* approaches: time complexity O(n log n) and space complexity O(n), where n denotes the number of total iterations. The proof is based on counting the calls of CollisionFree(·), which is the most time-consuming unit in the algorithm.

**中文:** 所提算法与其他RRT*方法具有相同的计算复杂度：时间复杂度O(n log n)，空间复杂度O(n)，其中n为总迭代次数。证明基于计算CollisionFree(·)的调用次数，这是算法中最耗时的操作。

---

<a id="s4"></a>
## 4 数值实验

<a id="S009"></a>
**Source:** p.7-10 §4

**Original:** The algorithm was tested in three environments: multiple geometries with constant wind, Seto inland sea with irregular wind, and Qiandao lake with irregular wind. Compared with RRT*, Q-RRT*, and Informed RRT*, the proposed algorithm always achieved the shortest travel time, though not always the shortest path length — which is the correct objective for sailboats.

**中文:** 算法在三种环境中测试：恒定风场的多重几何形状、不规则风场的濑户内海、不规则风场的千岛湖。与RRT*、Q-RRT*和Informed RRT*相比，所提算法始终获得最短旅行时间，虽然路径长度不总是最短——这对帆船来说是正确的目标。

**旅行时间对比 (px·s/m):**

| 算法 | 多重几何 | 濑户内海 | 千岛湖 |
|---|---|---|---|
| RRT* | 19.88 | 20.67 | 14.18 |
| Q-RRT* | 18.57 | 17.48 | 13.54 |
| Informed RRT* | 15.96 | 16.32 | 12.84 |
| **本算法** | **10.38** | **11.23** | **7.82** |

旅行时间相比 RRT* 减少 **48-55%**，相比 Informed RRT* 减少 **30-39%**。

---

<a id="s5"></a>
## 5 结论

<a id="S010"></a>
**Source:** p.10 §5

**Original:** This paper developed an improved RRT* algorithm for the sailboat in the irregular wind field. The proposed BetaSample can orient the waypoints according to the wind field. The ExtendedRewire traced back the child-parent relationship reversely to reutilize the old branches of the path tree. The TreePruning eliminated the invalid sampling of waypoints periodically. The BackendOptimization further smoothened the planned path by using dichotomy. The algorithm only concerned the static environment. In the future, we will investigate its feasibility for the dynamic environment with time-varying wind field and dynamic obstacles.

**中文:** 本文开发了面向不规则风场中帆船的改进RRT*算法。所提BetaSample能根据风场定向航路点。ExtendedRewire反向回溯父子关系以再利用路径树的旧分支。TreePruning周期性消除无效采样航路点。BackendOptimization使用二分法进一步平滑规划路径。该算法仅关注静态环境，未来将研究其在时变风场和动态障碍物的动态环境中的可行性。

---

<a id="terms"></a>
## 术语表

| English | 中文 |
|---|---|
| Unmanned sailboat | 无人帆船 |
| BetaSample | Beta分布偏置采样 |
| ExtendedRewire | 扩展重连机制 |
| TreePruning | 树剪枝 |
| BackendOptimization | 后端优化（二分法） |
| Beta distribution | Beta分布 |
| Travel time (vs path length) | 旅行时间（对比路径长度） |
| No-entry zone | 禁入区（迎风区 ±45°） |
| Optimal sailing angle | 最优航行角（135°） |
| Rewire / ChooseParent | 重连 / 选择父节点 |
| Adaptive parameter k | 自适应参数 k |
| Dichotomy | 二分法 |
| Nonconvex edge cost | 非凸边代价 |

---

## 阅读提示

### 论文定位

Ocean Engineering 2025，面向无人帆船在风场中的**时间最优**路径规划。核心贡献是对 RRT* 的四个机制改进，全部围绕"风场下的时间最优"这一目标。

### 与你的工作的高度相关性

这篇论文与你的 Wind-Aware RRT* **最为相似**——都是在风场环境中改进 RRT* 的采样、重连和后处理机制。以下是详细对比：

| 维度 | BetaSample RRT* (Deng 2025) | 你的 Wind-Aware RRT* |
|---|---|---|
| **优化目标** | 旅行时间最短 | 风场综合能耗最低 |
| **平台** | 无人帆船（水面） | UAV（空中） |
| **偏置采样** | Beta分布偏向最优航行角(135°) | CNN引导 + 风场有利性网格 |
| **重连机制** | ExtendedRewire（回溯祖先） | 标准RRT*重连 + 风场代价 |
| **树剪枝** | TreePruning（每50轮，删除高于t_min的节点） | 无 |
| **后处理** | BackendOptimization（二分法平滑） | 风场代价捷径 + 横向调整 + 切线剪枝 |
| **风场融入** | 采样阶段（BetaSample）+ 代价（时间） | 采样+步长+代价+后处理（四层融入） |
| **自适应** | 参数k自适应调整 | ESDF自适应步长 |
| **计算复杂度** | O(n log n)，与标准RRT*相同 | 同 |

### 关键启发

1. **ExtendedRewire 的回溯思想非常值得借鉴**：你的重连仅考虑直接邻居，该论文回溯到祖先节点，能更充分地利用已有路径树。在风场场景中，这意味着之前"绕顺风走"的旧分支可以被更高效地再利用。
2. **TreePruning 的思路**：每50轮删除代价高于当前最优的节点，减少后续迭代的搜索空间。你的实现中没有这个机制，加入后可能加速收敛。
3. **BetaSample vs CNN采样**：BetaSample 用数学分布（Beta分布）做偏置，你的 CNN 用神经网络学习偏置。BetaSample 更轻量但需要手动设计最优角度（135°），CNN 更通用但需要训练数据。
4. **时间最优 vs 能耗最优**：帆船追求最短时间（路径/速度），UAV追求最低能耗（逆风惩罚+侧风-顺风）。目标不同导致代价函数设计不同，但采样偏置的思路可以互通。

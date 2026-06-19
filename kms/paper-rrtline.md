# Wind Aware Planning Using the Introduced RRT*-line Algorithm

**中英文对照精读版**

---

**来源**: RAAD 2023 (Advances in Robot Kinematics), MMS 135, pp. 350–357
**DOI**: https://doi.org/10.1007/978-3-031-32606-6_41
**作者**: Dimitrios Pediaditis, Juan Galvis, Nikos A. Aspragathos
**机构**: Technology Innovation Institute (TII), 阿布扎比 + 帕特拉斯大学, 希腊
**发表**: 2023（Springer 会议论文）

---

## 目录

- [摘要](#abstract)
- [1 引言](#s1)
- [2 RRT*-line 算法](#s2)
- [3 风场感知代价函数](#s3)
- [4 实验结果](#s4)
- [5 结论](#s5)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.350 Abstract

**Original:** This paper introduces a new approach: the rapidly exploring random tree star-line (RRT*-line) algorithm for sub-optimal path planning based on distance, time, or energy with knowledge of the wind field. The proposed strategy is predicated on the concept that humans approach a target by aiming directly at it when it is visible. The RRT*-line is an extension of RRT*, which is an asymptotically optimal path planner. The proposed algorithm is tested in cluttered environments with obstacles, considering the optimal distance path, and optimal energy or time under wind load. A comparison between RRT, RRT*, Dijkstra, and RRT*-line shows that the proposed approach provides better results in various complex environments for wind-aware path planning based on distance, time, or energy.

**中文:** 本文提出一种新方法：基于距离、时间或能耗的次优路径规划算法 RRT*-line（快速扩展随机树星-直线），在已知风场的条件下工作。该策略基于一个直觉：当目标可见时，人类会直接朝目标前进。RRT*-line 是 RRT* 的扩展。在有障碍物的杂乱环境中测试了该算法，考虑了距离最优路径、以及风场下的能耗最优和时间最优路径。RRT、RRT*、Dijkstra 和 RRT*-line 的对比表明，在各种复杂环境中，RRT*-line 在基于距离、时间或能耗的风场感知路径规划方面均提供了更好的结果。

---

<a id="s1"></a>
## 1 引言

<a id="S002"></a>
**Source:** p.350-351 §1

**Original:** Nowadays unmanned aerial vehicles (UAVs), unmanned surface vehicles (USVs), and autonomous underwater vehicles (AUVs) are limited to following user-defined way-points in outdoor environments and are not invariably time and energy efficient under a random wind field. A noteworthy limitation in developing practical and compact, unmanned vehicles is the energy required for long-range and long-endurance operations. Researchers are considering UAV optimal path planning in flow fields using the traveling time and energy to be the optimization criteria. In this paper, a new path planner called the rapidly exploring random tree star-line (RRT*-line) is proposed. It emulates the way in which humans solve the path-planning problem. We introduce an additional step to the existing RRT* algorithm aiming to the goal, which reduces the computational time.

**中文:** 目前无人机（UAV）、无人水面车辆（USV）和自主水下车辆（AUV）在户外环境中仅限于跟随用户定义的航路点，在随机风场下不一定能实现时间和能耗效率。开发实用紧凑无人车辆的一个显著限制是长航程和长航时操作所需的能量。本文提出一种称为 RRT*-line 的新路径规划器，模拟人类解决路径规划问题的方式。我们在现有 RRT* 算法中引入一个额外的直接朝向目标的步骤，以减少计算时间。

---

<a id="s2"></a>
## 2 RRT*-line 算法

<a id="S003"></a>
**Source:** p.351-352 §2

**Original:** RRT*-line is a simple modification to the existing RRT* algorithm, which can find near-optimal solutions. The key modification: after the standard RRT* steps (random sampling, nearest neighbor, extension, rewiring), RRT*-line adds an "Aim Direct Towards the Goal" step — it searches for an optimal solution by directly connecting each new nearby vertex with the goal point if there is no obstacle collision. This extra step speeds up the optimization process without adding high computational effort. The algorithm also introduces an optimization state mechanism: once an initial solution is found, it continues optimizing for N additional iterations before returning the best path.

**中文:** RRT*-line 是对现有 RRT* 算法的一个简单修改，可以找到近优解。关键修改：在标准 RRT* 步骤（随机采样、最近邻、扩展、重连）之后，RRT*-line 增加了一个"直接瞄准目标"步骤——如果无障碍物碰撞，直接将每个新增的邻近顶点与目标点连接，搜索最优解。这个额外步骤加速了优化过程，且不增加大量计算开销。算法还引入了优化状态机制：一旦找到初始解，继续优化 N 次迭代后返回最优路径。

**核心算法流程:**
```
1. 初始化: 以起点为根节点
2. 循环:
   a. 随机采样点
   b. 找最近节点
   c. 生成新节点
   d. 检查邻近节点 + 重连
   e. 碰撞检测
   f. [新增] 直接瞄准目标: 若新节点与目标无碰撞，直连目标
   g. 将新节点加入树
3. 若找到初始解，继续优化 N 轮迭代
4. 返回最优路径
```

---

<a id="s3"></a>
## 3 风场感知代价函数

<a id="S004"></a>
**Source:** p.352-353 §3

**Original:** Three cost functions are used for optimal path planning based on distance, wind energy, and time by considering non-uniform wind flow constant at the time field.

**Time Minimizing Cost (Eq.1):** For the cost formula of the time optimal paths in a 2D planar wind field we consider the speed of the vehicle in still V_still = V_max, a fixed maximum still-speed for the vehicle.

**Energy Minimizing Cost (Eq.2):** The second cost function represents the consumed wind energy moving along a differential displacement [dx, dy]^T in time dt, where F_d = c_d · V_still is the drag force and the energy is dE = F_d · dx_still.

**中文:** 使用三种代价函数进行基于距离、风场能耗和时间的最优路径规划，考虑非均匀但时间恒定的风场。

**时间最小化代价（公式1）：** 在2D平面风场中，考虑车辆在静止空气中的速度V_still = V_max（固定最大静止速度），计算时间最优路径的代价。

**能量最小化代价（公式2）：** 第二个代价函数表示在时间dt内沿微分位移[dx, dy]^T移动所消耗的风场能量，其中F_d = c_d · V_still为阻力，能量dE = F_d · dx_still。

---

<a id="s4"></a>
## 4 实验结果

<a id="S005"></a>
**Source:** p.353-355 §4

**Original:** RRT*-line was tested in environments with a different number of obstacles. Comparison with RRT and RRT* confirmed that the proposed approach determines paths traveled in a shorter time with fewer vertices. Key results in Case A: RRT*-line uses only 6 vertices and 4ms vs RRT*'s 122 vertices and 84ms. The number of vertices of the provided path by the introduced method is much less compared to the two other planners, and the initial solution is closer to the optimal path.

**中文:** 在不同障碍物数量的环境中测试了 RRT*-line。与 RRT 和 RRT* 的对比证实，所提方法以更短时间和更少节点确定路径。Case A 关键结果：RRT*-line 仅用 6 个节点和 4ms，而 RRT* 需要 122 个节点和 84ms。所提方法的路径节点数远少于其他两种规划器，且初始解更接近最优路径。

**距离最优对比 (Case A):**

| 指标 | RRT | RRT* | RRT*-line |
|---|---|---|---|
| 节点数 | 186 | 122 | **6** |
| 时间(ms) | 145 | 84 | **4** |
| 最优代价 | 17.2 | 14.6 | **14.2** |

<a id="S006"></a>
**Source:** p.355-356 §4 (Wind-aware results)

**Original:** A grid map was used to simulate the wind field. Three cases of simulated wind fields were considered: (a) rotated tailwind, (b) tailwind and headwind configuration, (c) and (d) complex wind with multiple obstacles. In all cases, using RRT*-line the UAV avoided the headwind and followed the resolution optimal path. Compared with uniform graph Dijkstra, RRT*-line gives a shorter path (11.812 vs 13.071) with much less processing time (84ms vs 390ms). The energy optimal path of the uniform graph is more optimal (113.864 vs 293.150), but with 3× more execution time.

**中文:** 使用网格地图模拟风场。考虑了三种风场情况：（a）旋转顺风、（b）顺风和逆风配置、（c）（d）有多个障碍物的复杂风场。在所有情况下，RRT*-line 使 UAV 避开了逆风区域。与均匀图 Dijkstra 对比，RRT*-line 给出更短路径（11.812 vs 13.071），处理时间大幅减少（84ms vs 390ms）。均匀图的能耗最优路径更优（113.864 vs 293.150），但执行时间多 3 倍。

**风场感知对比:**

| 指标 | 均匀图 Dijkstra | RRT*-line |
|---|---|---|
| 距离最优 | 13.071 | **11.812** |
| 时间最优 | 0.318 | **0.249** |
| 能耗最优 | **113.864** | 293.150 |
| 处理时间(ms) | 390 | **84** |

---

<a id="s5"></a>
## 5 结论

<a id="S007"></a>
**Source:** p.356 §5

**Original:** This paper presents a new path planner called RRT*-line, which extends the RRT* by emulating the way humans approach a target. The proposed planner improves the convergence time and determines the energy and time-optimal paths, by providing a path that minimizes energy consumption caused by the known wind field or minimizes the travel time. The results show that RRT*-line gives better results in an environment with a wide free space compared to RRT*. The extra step seems to increase the computational cost in environments with a low percentage of free space. However, again the results seem better compared to RRT and RRT*. The study showed that RRT*-line has less dependence on the dimension and depends mostly on the number of obstacles between the current position and the goal. Future work would be to extend this approach to a three-dimensional wind field.

**中文:** 本文提出了一种名为 RRT*-line 的新路径规划器，通过模拟人类接近目标的方式扩展了 RRT*。所提规划器改善了收敛时间，通过提供最小化风场能耗或最短旅行时间的路径来确定能耗和时间最优路径。结果表明，在开阔空间环境中，RRT*-line 给出比 RRT* 更好的结果。额外步骤在自由空间比例低的环境中似乎增加了计算成本，但结果仍优于 RRT 和 RRT*。研究表明 RRT*-line 对维度的依赖较小，主要取决于当前位置与目标之间的障碍物数量。未来工作将把该方法扩展到三维风场。

---

<a id="terms"></a>
## 术语表

| English | 中文 |
|---|---|
| RRT*-line | 快速扩展随机树星-直线 |
| Wind field | 风场 |
| Energy-optimal path | 能耗最优路径 |
| Time-optimal path | 时间最优路径 |
| Distance-optimal path | 距离最优路径 |
| Headwind / Tailwind | 逆风 / 顺风 |
| Drag force | 阻力 |
| Rewiring | 重连 |
| Sub-optimal | 次优/近优 |

---

## 阅读提示

### 论文定位

这是一篇 **RAAD 2023 会议短文**（8 页），核心贡献非常简洁——在 RRT* 的每次迭代中增加一个"直接瞄准目标"步骤。论文的重点不是算法的理论深度，而是验证这个简单想法在风场感知路径规划中的有效性。

### 与你的工作的对比

| 维度 | RRT*-line (Pediaditis 2023) | 你的 Wind-Aware RRT* |
|---|---|---|
| **核心创新** | 每次迭代新增一步：直连目标（无碰撞即采纳） | CNN采样 + 自适应步长 + 风场代价 + 后处理 |
| **风场融入** | 代价函数中使用风场（时间/能耗代价） | 代价函数 + 采样偏置 + 步长 + 后处理 |
| **代价函数** | 时间代价（公式1）+ 能耗代价（公式2） | 逆风惩罚 + 侧风 - 顺风 + 转弯 |
| **风场模型** | 2D 网格风场，恒定非均匀 | 2D/3D 密集风场，走廊/多源 |
| **维度** | 仅 2D | 2D + 3D |
| **理论分析** | 无 | 无（继承 RRT* 理论） |
| **实验规模** | 小地图 (10×10)，少量障碍物 | 100×100 地图，~78 个障碍物 |

### 关键启发

1. **"直连目标"策略极其简单但有效**：仅增加一步判断，就将节点数从 122 降到 6、时间从 84ms 降到 4ms。这说明 RRT* 的树生长确实存在大量冗余，直接朝目标试探可以大幅减少。
2. **风场代价函数的数学形式**：论文中的时间代价（公式1）和能耗代价（公式2）来源于 Kularatne 等人 2016 年的工作（RSS 会议），有严格的流体力学推导。你的开题报告中可以引用这个数学框架作为"风场代价函数的理论基础"。
3. **局限性**：仅 2D、小地图、无障碍物密集场景、未考虑飞行约束（转弯角/爬升角）。这些正是你的工作可以扩展的方向。

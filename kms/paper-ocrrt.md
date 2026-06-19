# An Ocean Current-Guided RRT* Algorithm for Multi-USV Path Planning

**中英文对照精读版**

---

**来源期刊**: Ocean Engineering (Elsevier) 2026, Vol. 343, 123403
**作者**: Qinghua Luo, Xin Wang, Xiaozhen Yan, Fengrun Zhang, Enju Fan, Xinyue Zhou
**机构**: 哈尔滨工业大学（威海）信息科学与工程学院
**发表**: 2026年（Ocean Engineering）

---

## 目录

- [摘要](#abstract)
- [1 引言](#s1)
- [3 OCRRT* 方法](#s3)
  - [3.1 海洋环境建模](#s3-1)
  - [3.2 路径规划](#s3-2)
  - [3.3 算法流程](#s3-3)
  - [3.4 复杂度分析](#s3-4)
- [4 实验结果](#s4)
- [5 结论](#s5)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.1 Abstract

**Original:** To address the high energy consumption of multiple unmanned surface vehicles (USVs) in marine missions, this paper proposes an ocean current-guided Rapidly-exploring Random Tree Star (RRT*) algorithm. The method incorporates an adaptive multi-factor guidance strategy that integrates ocean current direction, target attraction, and obstacle repulsion to steer random node expansion, thereby mitigating the directional uncertainty of traditional RRT* in complex marine environments and reducing energy consumption. Furthermore, a comprehensive multi-objective cost function is designed for parent node reselection to improve the overall path quality. An early termination strategy is also introduced to accelerate convergence. Results demonstrate that OCRRT* achieves efficient task execution with minimal energy consumption.

**中文:** 为解决多无人水面车辆（USV）在海洋任务中的高能耗问题，本文提出一种海流引导的快速扩展随机树星（RRT*）算法。该方法融入自适应多因子引导策略，整合海流方向、目标吸引力和障碍物斥力来引导随机节点扩展，从而缓解传统RRT*在复杂海洋环境中的方向不确定性并降低能耗。此外，设计了综合多目标代价函数用于父节点重选以提升整体路径质量。还引入了早停策略以加速收敛。结果表明OCRRT*以最小能耗实现了高效的任务执行。

---

<a id="s3"></a>
## 3 OCRRT* 方法

<a id="s3-1"></a>
### 3.1 海洋环境建模

<a id="S002"></a>
**Source:** p.3 §3.1

**Original:** The ocean current is modeled using the Lamb vortex model. The wind stress is also considered, which drives seawater motion and generates wind-driven currents: τ = ρ_a · C_d · |U| · U. Multiple Lamb vortex models are superimposed to create complex current patterns.

**中文:** 海流使用Lamb涡旋模型建模。风应力也被考虑在内，它驱动海水运动并产生风生流：τ = ρ_a · C_d · |U| · U。多个Lamb涡旋模型叠加以创建复杂的流场模式。

---

<a id="s3-2"></a>
### 3.2 路径规划

<a id="S003"></a>
**Source:** p.4-6 §3.2.1 (Random node expansion)

**Original:** To incorporate the influence of ocean currents into the planning process, this study models the current as a virtual field. The overall virtual field combines contributions from ocean currents and obstacles: E3 = E1 + E2. The key innovation in random node expansion: instead of traditional random sampling across the entire space, the new random node is generated within a directional cone formed by the resultant vector of (1) the direction from the current node to the target, and (2) the local ocean current direction. This ensures the search tree grows primarily along the composite direction of current and target, reducing energy consumption.

**中文:** 为将海流影响融入规划过程，本研究将海流建模为虚拟场。综合虚拟场组合了海流和障碍物的贡献：E3 = E1 + E2。随机节点扩展的关键创新：与传统在整个空间随机采样不同，新随机节点在由（1）当前节点到目标的方向和（2）局部海流方向的合力方向形成的定向锥内生成。这确保搜索树主要沿海流和目标的合成方向生长，降低能耗。

<a id="S004"></a>
**Source:** p.5-6 §3.2.2 (Parent node reselection)

**Original:** In ocean current environments, if the USV solely pursues the shortest path length, it may result in routes that require traveling against the current, increasing energy consumption. The multi-objective cost function includes four factors: (1) path smoothness Cost_smoothness = Σ(π - θ_i), (2) path length Cost_length = Σ||q_{i+1} - q_i||, (3) travel time Cost_time (considering current velocity component), and (4) obstacle cost Cost_obs (penalty within safety distance). The total cost: Cost_total = w1·Cost_smoothness + w2·Cost_length + w3·Cost_time + w4·Cost_obs, with w1=0.3, w2=0.1, w3=0.4, w4=0.3. Travel time receives the highest weight because in ocean currents, minimizing travel time aligns well with energy saving. Path length receives the lowest weight because the shortest geometric path may go against the current.

**中文:** 在海流环境中，如果USV仅追求最短路径长度，可能产生需要逆流行驶的路径，增加能耗。多目标代价函数包含四个因子：（1）路径平滑性 Cost_smoothness = Σ(π - θ_i)，（2）路径长度 Cost_length = Σ||q_{i+1} - q_i||，（3）旅行时间 Cost_time（考虑海流速度分量），（4）障碍物代价 Cost_obs（安全距离内惩罚）。总代价：Cost_total = w1·Cost_smoothness + w2·Cost_length + w3·Cost_time + w4·Cost_obs，其中w1=0.3, w2=0.1, w3=0.4, w4=0.3。旅行时间权重最高，因为在海流中最小化旅行时间与节能高度一致。路径长度权重最低，因为最短几何路径可能逆流。

---

<a id="s3-3"></a>
### 3.3 早停策略

<a id="S005"></a>
**Source:** p.6-7 §3.3-3.4

**Original:** An early termination strategy is introduced: the algorithm stops immediately after generating its first feasible path, which occurs at iteration t (where t ≤ n). The effective time complexity becomes O(t²), which is substantially lower in practice since t is often much smaller than n. This strategy sacrifices asymptotic optimality, but thanks to the guided sampling heuristic that incorporates both ocean current and target direction, the first feasible path found is already of high quality.

**中文:** 引入早停策略：算法在生成第一条可行路径后立即停止，发生在第t次迭代处（t≤n）。有效时间复杂度变为O(t²)，实践中远低于O(n²)，因为t通常远小于n。该策略牺牲了渐近最优性，但由于融入了海流和目标方向的引导采样启发式，找到的第一条可行路径已经具有较高质量。

---

<a id="s4"></a>
## 4 实验结果

<a id="S006"></a>
**Source:** p.7-14 §4

**Original:** The algorithm was tested in three static maps (100×100 km) and one dynamic map (East China Sea). Compared with I-RRT*, SVF-RRT*, EC-FSM, GPP-SA*, and LCPP, OCRRT* achieved the lowest energy consumption (338.19×10³ kJ vs I-RRT*'s 456.69×10³ kJ) and shortest travel time (63.37×10³ s vs I-RRT*'s 67.16×10³ s), while maintaining zero collision risk. The path length was the longest (137.66 km vs I-RRT*'s 125.72 km) because the cost function prioritizes energy over length. Statistical significance was confirmed via paired t-tests (p < 0.001 for energy and travel time).

**中文:** 算法在三个静态地图（100×100 km）和一个动态地图（东海）中测试。与I-RRT*、SVF-RRT*、EC-FSM、GPP-SA*和LCPP相比，OCRRT*实现了最低能耗（338.19×10³ kJ vs I-RRT*的456.69×10³ kJ）和最短旅行时间（63.37×10³ s vs I-RRT*的67.16×10³ s），同时保持零碰撞风险。路径长度最长（137.66 km vs I-RRT*的125.72 km），因为代价函数优先考虑能耗而非长度。配对t检验确认了统计显著性（能耗和旅行时间p < 0.001）。

**单目标点对比:**

| 指标 | I-RRT* | SVF-RRT* | **OCRRT*** |
|---|---|---|---|
| 能耗(10³kJ) | 456.69 | 345.15 | **338.19** |
| 收敛时间(s) | 18.34 | 7.55 | **4.05** |
| 旅行时间(10³s) | 67.16 | 63.44 | **63.37** |
| 碰撞风险 | 10.8 | 0.9 | **0** |

---

<a id="s5"></a>
## 5 结论

<a id="S007"></a>
**Source:** p.14-15 §5

**Original:** This paper proposes an ocean current-guided RRT* algorithm for multi-USV path planning. The algorithm introduces an adaptive multi-factor guidance strategy that integrates ocean current direction, target attraction, and obstacle repulsion to steer random node expansion. A multi-objective cost function considers path smoothness, length, travel time, and safety. An early termination strategy accelerates convergence. Limitations: the algorithm operates in static or quasi-static environments and does not consider truly dynamic ocean current changes.

**中文:** 本文提出海流引导的RRT*算法用于多USV路径规划。算法引入自适应多因子引导策略，整合海流方向、目标吸引力和障碍物斥力引导随机节点扩展。多目标代价函数考虑路径平滑性、长度、旅行时间和安全性。早停策略加速收敛。局限性：算法在静态或准静态环境中运行，未考虑真正动态的海流变化。

---

<a id="terms"></a>
## 术语表

| English | 中文 |
|---|---|
| Ocean current-guided RRT* (OCRRT*) | 海流引导RRT* |
| Lamb vortex model | Lamb涡旋模型 |
| Adaptive multi-factor guidance | 自适应多因子引导 |
| Multi-objective cost function | 多目标代价函数 |
| Early termination strategy | 早停策略 |
| Wind stress | 风应力 |
| Virtual field | 虚拟场 |
| Directional cone | 定向锥 |
| Parent node reselection | 父节点重选 |
| Energy consumption | 能耗 |
| Collision risk | 碰撞风险 |
| Pareto optimization | 帕累托优化 |

---

## 阅读提示

### 论文定位

Ocean Engineering 2026，哈尔滨工业大学（威海），面向多USV在海流环境中的路径规划。核心是用海流方向引导RRT*采样，降低逆流行驶的能耗。

### 与你的工作的对比

| 维度 | OCRRT* (Luo 2026) | 你的 Wind-Aware RRT* |
|---|---|---|
| **流场建模** | Lamb涡旋模型（解析公式） | 密集风场（corridor/multi-source生成） |
| **引导方式** | 流场方向 + 目标方向 → 定向锥采样 | CNN引导 + 风场有利性偏置 |
| **代价函数** | 4因子加权（平滑0.3 + 长度0.1 + 时间0.4 + 安全0.3） | 逆风1.35 + 侧风0.85 - 顺风0.3 + 转弯0.25 |
| **优化目标** | 能耗最低（时间权重最高=0.4） | 风场综合能耗最低 |
| **多USV** | 支持（PSO任务分配） | 不支持 |
| **早停** | 有（找到第一条路径即停止） | 无（继续优化） |
| **后处理** | 无 | 切线剪枝 + 风场代价捷径 + 横向调整 |

### 关键启发

1. **"定向锥"采样策略非常直观**：将海流方向和目标方向合成一个锥形区域，在锥内随机采样。这比你的CNN引导更简单但物理含义更清晰——直接告诉树"往这个方向长"。
2. **代价函数权重分配**：w3(时间)=0.4 > w1(平滑)=w4(安全)=0.3 > w2(长度)=0.1。长度权重最低是因为"最短路径可能逆流"。你的代价函数中逆风惩罚权重1.35也是类似的思路。
3. **早停策略**：牺牲渐近最优性换取实时性。在你的场景中，如果对实时性有要求，也可以考虑。
4. **Lamb涡旋模型**：用解析公式生成多涡旋叠加的流场，比你的corridor wind更物理但计算更简单。可以考虑在你的3D场景中使用。

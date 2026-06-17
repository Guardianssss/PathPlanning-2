# HMA-RRT*: A Hybrid Multi-Strategy Adaptive RRT* Algorithm for USV Path Planning in Complex Maritime Environments

**中英文对照精读版**

---

**来源期刊**: Journal of King Saud University Computer and Information Sciences (2025) 38:15
**DOI**: https://doi.org/10.1007/s44443-025-00393-9
**作者**: Zhenpeng Jiang, Qingquan Liu, Ende Wang, Yu Wang, Jiyun Wang
**机构**: 沈阳理工大学 装备工程学院
**发表**: 2025年12月9日在线发表

---

## 目录

- [摘要](#abstract)
- [1 引言](#s1)
- [2 相关工作](#s2)
  - [2.1 RRT*](#s2-1)
  - [2.2 Bi-RRT*](#s2-2)
  - [2.3 GB-RRT*](#s2-3)
  - [2.4 APF-RRT*](#s2-4)
- [3 改进算法](#s3)
  - [3.1 动态区域采样策略](#s3-1)
  - [3.2 改进APF扩展策略](#s3-2)
  - [3.3 侧退逃逸机制](#s3-3)
  - [3.4 算法总流程](#s3-4)
- [4 路径优化](#s4)
  - [4.1 改进NSGA-II多目标优化](#s4-1)
  - [4.2 路径插值与B样条平滑](#s4-2)
- [5 仿真实验与分析](#s5)
  - [5.1 仿真场景](#s5-1)
  - [5.2 仿真结果分析](#s5-2)
  - [5.3 路径优化仿真](#s5-3)
  - [5.4 消融实验](#s5-4)
- [6 讨论](#s6)
- [7 结论](#s7)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.1 Abstract

**Original:** To address the global path planning challenge for Unmanned Surface Vehicles in complex maritime environments characterized by dense islands and narrow waterways, this paper proposes a Hybrid Multi-Strategy Adaptive RRT* algorithm. The method combines a dynamic region-based sampling strategy with an improved artificial potential field based dynamic extension strategy, which introduces random-node attraction, dynamic repulsion adjustments, and additional repulsive forces. Additionally, a hierarchical side-retreat escape mechanism is applied to enhance obstacle avoidance and search efficiency in complex environments. The algorithm also incorporates heading-angle constraints and adaptive step-size adjustment to ensure the path complies with USV kinematic properties. Furthermore, an improved NSGA-II algorithm is proposed to perform multi-objective optimization of path length, smoothness, and safety, and B-spline interpolation is used to generate continuous and executable paths. Simulation results show that, compared with the standard RRT* algorithm, the proposed HMA-RRT* algorithm achieves average reductions of 7.85% in path length, 66.96% in node count, 48.73% in computation time, and 25.7% in mean turning angle across four representative complex maritime environments.

**中文:** 为解决复杂海洋环境（密集岛屿与狭窄航道）中无人水面车辆（USV）的全局路径规划问题，本文提出一种混合多策略自适应RRT*算法（HMA-RRT*）。该方法将动态区域采样策略与改进的人工势场动态扩展策略相结合，引入随机节点吸引力、动态斥力调整和附加斥力机制。此外，采用分层侧退逃逸机制以增强复杂环境中的避障能力和搜索效率。算法还融入航向角约束和自适应步长调节，确保路径符合USV运动学特性。进一步地，提出改进的NSGA-II算法对路径长度、平滑性和安全性进行多目标优化，并采用B样条插值生成连续可执行路径。仿真结果表明，与标准RRT*算法相比，HMA-RRT*在四个代表性复杂海洋环境中平均降低路径长度7.85%、节点数66.96%、计算时间48.73%、平均转弯角度25.7%。

---

<a id="s1"></a>
## 1 引言

<a id="S002"></a>
**Source:** p.1-2 §1

**Original:** With the rapid advancement of intelligent maritime engineering and autonomous navigation technologies, Unmanned Surface Vessels (USVs) have emerged as a critical platform for maritime operations due to their ability to operate without onboard personnel, sustain long-duration missions, and adapt effectively to dynamic and complex environments. At present, USVs are widely deployed across diverse mission scenarios, including large-scale oceanographic monitoring and scientific exploration, port logistics and nearshore automation, emergency search-and-rescue and disaster response operations, as well as surveillance and reconnaissance tasks in high-risk waters.

**中文:** 随着智能海洋工程和自主导航技术的快速发展，无人水面车辆（USV）因其无需人员在船、可持续执行长时间任务、能有效适应动态复杂环境等优势，已成为海洋作业的关键平台。目前，USV广泛应用于大规模海洋监测与科学探索、港口物流与近岸自动化、应急搜救与灾害响应、以及高风险水域的监视侦察等多样化任务场景。

<a id="S003"></a>
**Source:** p.2 §1 (Core challenges)

**Original:** The core challenges in current USV path planning can be summarized in three aspects. First, environmental complexity in maritime scenarios. Second, path smoothness and controllability under heading constraints. Third, computational efficiency in large and complex search spaces.

**中文:** 当前USV路径规划的核心挑战可归纳为三个方面。第一，海洋场景的环境复杂性——USV在密集岛屿、复杂礁石群和狭窄岛间通道中航行，面临极其有限的航道宽度、受限的转弯空间和高度杂乱的地形障碍。第二，航向约束下的路径平滑性和可控性——USV的运动受动力学和操纵特性限制，突变的航向变化直接影响操纵难度和航行稳定性。第三，大型复杂搜索空间中的计算效率。

---

<a id="s2"></a>
## 2 相关工作

<a id="s2-1"></a>
### 2.1 RRT*

<a id="S004"></a>
**Source:** p.4 §2.1

**Original:** The RRT* algorithm is an improved version of the RRT algorithm. It incrementally constructs a tree that expands from the start point toward the goal region by randomly sampling points in the search space. In each iteration, a random sample is selected, and the node in the current tree that is nearest to this sample is identified. The algorithm then extends from this nearest node toward the sampled point by a fixed step size to generate a new node. A collision check is performed on the edge, and the algorithm selects the parent node with the minimum cost and rewires nearby nodes to optimize the path cost.

**中文:** RRT*算法是RRT算法的改进版本。它通过在搜索空间中随机采样点，从起点向目标区域增量式地构建一棵树。每次迭代中，选择一个随机采样点，找到当前树中距该采样点最近的节点，然后以固定步长从最近节点向采样点方向扩展生成新节点。对边进行碰撞检测后，选择代价最小的父节点，并对附近节点进行重连以优化路径代价。

---

<a id="s2-2"></a>
### 2.2 Bi-RRT*

<a id="S005"></a>
**Source:** p.4-5 §2.2

**Original:** Bi-RRT* simultaneously grows two search trees from the start and goal points, respectively. In each iteration, one tree extends toward the nearest node of the other, alternating between the two trees. This bidirectional expansion strategy significantly improves search efficiency compared to the unidirectional RRT* approach, especially in large-scale environments.

**中文:** Bi-RRT*同时从起点和目标点各生长一棵搜索树。每次迭代中，一棵树向另一棵树的最近节点方向扩展，两棵树交替进行。这种双向扩展策略相比单向RRT*方法显著提高了搜索效率，尤其在大规模环境中表现突出。

---

<a id="s2-3"></a>
### 2.3 GB-RRT*

<a id="S006"></a>
**Source:** p.5 §2.3

**Original:** GB-RRT* is an enhanced path planning algorithm that builds upon the RRT* framework by introducing a goal-biased sampling strategy. Instead of uniformly sampling the entire space, this method selects the goal point as the sampling target with a certain probability during each iteration. This targeted sampling significantly improves the efficiency of tree expansion toward the goal region, reduces unnecessary exploration, and accelerates the convergence process.

**中文:** GB-RRT*是在RRT*框架基础上引入目标偏向采样策略的增强型路径规划算法。该方法不是均匀采样整个空间，而是在每次迭代中以一定概率选择目标点作为采样目标。这种定向采样显著提高了搜索树向目标区域扩展的效率，减少了不必要的探索，加速了收敛过程。

---

<a id="s2-4"></a>
### 2.4 APF-RRT*

<a id="S007"></a>
**Source:** p.5-6 §2.4

**Original:** The APF-RRT* algorithm enhances RRT* by integrating the artificial potential field (APF) method to guide node generation and expedite tree expansion. The attractive potential field and repulsive potential field are combined to generate a total force that guides the expansion direction. This algorithm has significant advantages in terms of computational efficiency and obstacle avoidance. However, conventional potential field models are prone to local minima and target inaccessibility issues, and they fail to account for the actual kinematic and dynamic constraints of the USV.

**中文:** APF-RRT*算法通过融入人工势场（APF）方法来引导节点生成、加速树的扩展，从而增强RRT*。吸引力势场和斥力势场合并产生合力来引导扩展方向。该算法在计算效率和避障方面具有显著优势。然而，传统势场模型容易陷入局部极小值和目标不可达问题，且未考虑USV的实际运动学和动力学约束。

---

<a id="s3"></a>
## 3 改进算法

<a id="s3-1"></a>
### 3.1 动态区域采样策略

<a id="S008"></a>
**Source:** p.6-7 §3.1

**Original:** To enhance the efficiency and quality of path planning, we propose a dynamic region-based sampling strategy. Inspired by goal-biased and informed sampling, our method differs from prior approaches by employing a grid-based probabilistic model that incorporates obstacle occupancy and selection frequency, jointly considering the start–goal line, obstacle distribution, and exploration diversity, thereby optimizing random-point generation. Specifically, the map is divided into n × n equally sized grid regions. During the random sampling process, several bias factors, including the base probability of each region, distance bias based on proximity to the start–goal line, and area bias based on obstacle density, are combined to compute the sampling probability for each grid.

**中文:** 为提高路径规划的效率和质量，我们提出一种动态区域采样策略。受目标偏向采样和知情采样的启发，我们的方法与先前方法不同，采用基于网格的概率模型，融入障碍物占用率和选择频率，综合考虑起点-目标连线、障碍物分布和探索多样性，从而优化随机点的生成。具体地，将地图划分为 n×n 个等大小的网格区域。在随机采样过程中，将多个偏向因子（包括各区域的基础概率、基于起点-目标连线距离的距离偏向、基于障碍物密度的面积偏向）组合计算每个网格的采样概率。

<a id="S009"></a>
**Source:** p.7 (Formulas 8-13)

**Original:** The key formulas: σ_k denotes the steepness of the distance bias function (decreasing as obstacle intersections increase); P_line_bias uses a sigmoid function of normalized distance to the start-goal line; P_area_bias exponentially decreases with obstacle area ratio; the final probability P_i,j combines base probability, line bias (modulated by selection frequency), and area bias, then normalizes across the grid.

**中文:** 关键公式：σ_k 表示距离偏向函数的陡峭度（随障碍物交点数增加而减小）；P_line_bias 使用到起点-目标连线归一化距离的Sigmoid函数；P_area_bias 随障碍物面积比指数衰减；最终概率 P_i,j 组合基础概率、线偏向（由选择频率调制）和面积偏向，然后在整个网格空间上归一化。

---

<a id="s3-2"></a>
### 3.2 改进APF扩展策略

<a id="S010"></a>
**Source:** p.7-8 §3.2.1 (Improved APF)

**Original:** We optimized the attraction function so that, like the goal point, the random sampling points in the RRT* algorithm can also exert an attractive force on the current node. The combined attraction from both the goal point and the random sampling point acts on the current node. On this basis, the adjusted repulsive force incorporates the obstacle area ratio to dynamically adjust the repulsion magnitude, and an additional repulsive force term is introduced that enhances both obstacle avoidance and guidance towards the target, ensuring that the path does not linger near obstacles for too long.

**中文:** 我们优化了吸引力函数，使RRT*算法中的随机采样点和目标点一样，都能对当前节点产生吸引力。目标点和随机采样点的联合作用力作用于当前节点。在此基础上，调整后的斥力融入障碍物面积比以动态调节斥力大小，并引入附加斥力项以增强避障和目标引导能力，确保路径不会在障碍物附近逗留过久。

<a id="S011"></a>
**Source:** p.9 §3.2.2 (Heading constraint + Adaptive step)

**Original:** Unlike many USV studies that satisfy turning constraints only via path post-processing, we enforce a per-step heading-change limit during the expansion stage, curbing large turns at their source. The maximum allowable turning angle ψ_max is set to 60°. For adaptive step size, we set an angle threshold α_0 and a distance threshold d_0. When the angle α between the expansion direction and the direction to the nearest obstacle is less than α_0 and the distance d is smaller than d_0, the step size is reduced: s_adj = s × (0.5 + α / 2α_0). This allows increasing the step size in open areas for efficiency while reducing it near obstacles to avoid collisions.

**中文:** 与许多仅通过路径后处理来满足转弯约束的USV研究不同，我们在扩展阶段就强制执行每步航向变化限制，从源头抑制大角度转弯。最大允许转弯角 ψ_max 设为60°。对于自适应步长，设定角度阈值 α_0 和距离阈值 d_0。当扩展方向与最近障碍物方向之间的夹角 α 小于 α_0 且距离 d 小于 d_0 时，步长减小：s_adj = s × (0.5 + α/2α_0)。这允许在开阔区域增大步长以提高效率，同时在障碍物附近减小步长以避免碰撞。

---

<a id="s3-3"></a>
### 3.3 侧退逃逸机制

<a id="S012"></a>
**Source:** p.10 §3.3

**Original:** In relatively complex environments, this basic expansion strategy may stagnate due to obstacle interference or insufficient clearance. To address this issue, we propose a hierarchical side-push escape mechanism with three levels: (1) Half-step backward retraction — the expansion node is moved backward along its original direction by half the step size; (2) Side-shift exploration — rotation matrices with offset angles θ ∈ {10°, 20°, 30°, 40°, 50°} are applied for bidirectional symmetric exploration; (3) Chain-shift — if side-shift fails, a two-step reduced step size side-shift expansion is adopted. This hierarchical mechanism significantly enhances the algorithm's escape capability in narrow waterways and island-dense environments.

**中文:** 在相对复杂的环境中，基本扩展策略可能因障碍物干扰或间距不足而停滞。为解决此问题，我们提出分层侧推逃逸机制，包含三个层级：（1）半步回退——扩展节点沿原方向后退半个步长；（2）侧移探索——使用偏移角 θ ∈ {10°, 20°, 30°, 40°, 50°} 的旋转矩阵进行双向对称探索；（3）链式侧移——若侧移失败，采用两步减半步长的侧移扩展。该分层机制显著增强了算法在狭窄航道和岛屿密集环境中的逃逸能力。

---

<a id="s3-4"></a>
### 3.4 算法总流程

<a id="S013"></a>
**Source:** p.11 Algorithm 4

**Original:** Algorithm 4 (HMA-RRT*) combines all components: two trees T1 and T2 grow alternately. In each iteration, DynamicRegionSampling generates x_rand, ImprovedExpansion produces x_new using the improved APF with heading constraints and adaptive step size, and if blocked, the side-retreat escape mechanism is activated. After collision checking and rewiring, the algorithm attempts to connect the new node to the other tree. The tree with the lower cost is always expanded.

**中文:** 算法4（HMA-RRT*）组合所有组件：两棵树T1和T2交替生长。每次迭代中，DynamicRegionSampling生成x_rand，ImprovedExpansion使用带航向约束和自适应步长的改进APF产生x_new，若受阻则激活侧退逃逸机制。碰撞检测和重连后，算法尝试将新节点连接到另一棵树。始终扩展代价更低的树。

---

<a id="s4"></a>
## 4 路径优化

<a id="s4-1"></a>
### 4.1 改进NSGA-II多目标优化

<a id="S014"></a>
**Source:** p.11-12 §4.1

**Original:** Building on the NSGA-II paradigm, we develop an improved multi-objective optimization algorithm targeting three criteria: path length, safety, and smoothness. The path length L represents the overall travel distance. The smoothness metric S quantifies path continuity using second-order differences. The safety term Φ(D) is defined based on the minimum distance between each path segment and the nearest obstacle. Additionally, a two-stage early stopping mechanism is introduced: in the length-based stage, excessively long candidates are discarded; in the safety-based stage, paths with prohibitively high safety costs are eliminated. An adaptive crossover and mutation rate strategy dynamically balances exploration and exploitation.

**中文:** 基于NSGA-II范式，我们开发了面向三个目标的改进多目标优化算法：路径长度、安全性和平滑性。路径长度L表示总行程距离。平滑性指标S使用二阶差分量化路径连续性。安全性项Φ(D)基于每段路径到最近障碍物的最小距离定义。此外引入两阶段早停机制：长度阶段丢弃过长的候选路径；安全性阶段淘汰安全代价过高的路径。自适应交叉变异率策略动态平衡探索与利用。

---

<a id="s4-2"></a>
### 4.2 路径插值与B样条平滑

<a id="S015"></a>
**Source:** p.14 §4.2

**Original:** To transform the discrete waypoints generated by the multi-objective optimization algorithm into an executable continuous path, the path points are interpolated and densified to improve resolution. Subsequently, cubic B-spline curves are employed to fit and smooth the interpolated points, resulting in a continuous path that satisfies the kinematic constraints of USVs.

**中文:** 为将多目标优化算法生成的离散航路点转化为可执行的连续路径，对路径点进行插值加密以提高分辨率。随后，采用三次B样条曲线对插值点进行拟合和平滑，生成满足USV运动学约束的连续路径。

---

<a id="s5"></a>
## 5 仿真实验与分析

<a id="s5-1"></a>
### 5.1 仿真场景

<a id="S016"></a>
**Source:** p.12 §5.1

**Original:** Four representative simulation scenarios were designed. Scenario A is a densely distributed island environment with numerous small islands randomly placed, resulting in many narrow passages. Scenario B is a medium-scale island environment with a moderate number of islands and relatively wider waterways. Scenario C is a narrow waterway environment featuring intricate island layouts and highly constrained channel widths. Scenario D features a tortuous coastline with irregular shoreline configurations and constricted channels.

**中文:** 设计了四个代表性仿真场景。场景A为密集岛屿环境，大量小岛随机分布，形成众多狭窄通道。场景B为中等规模岛屿环境，岛屿数量适中，航道相对宽阔。场景C为狭窄航道环境，岛屿布局复杂，航道宽度高度受限。场景D具有曲折海岸线，海岸线构型不规则且航道狭窄。

---

<a id="s5-2"></a>
### 5.2 仿真结果分析

<a id="S017"></a>
**Source:** p.15-20 Tables 1-4

**Original:** Across all four scenarios, HMA-RRT* consistently outperforms RRT*, Bi-RRT*, GB-RRT*, BAI-RRT*, and Bi-APF-RRT*. Key results: In Scenario A, compared with BAI-RRT*, HMA-RRT* achieves 6.2% reduction in path length, 32.1% decrease in node count, 30.6% reduction in computation time, and 47.3% decrease in mean turning angle. In Scenario D, relative to RRT*, HMA-RRT* exhibits a 62.9% reduction in exploration redundancy and a 47.6% reduction in computation time.

**中文:** 在全部四个场景中，HMA-RRT*始终优于RRT*、Bi-RRT*、GB-RRT*、BAI-RRT*和Bi-APF-RRT*。关键结果：场景A中，相比BAI-RRT*，HMA-RRT*路径长度减少6.2%、节点数减少32.1%、计算时间减少30.6%、平均转弯角减少47.3%。场景D中，相比RRT*，HMA-RRT*探索冗余减少62.9%、计算时间减少47.6%。

**场景A结果 (密集岛屿):**

| 算法 | 平均路径长度 | 平均节点数 | 平均时间(s) | 平均角度(°) |
|---|---|---|---|---|
| RRT* | 167.83 | 253.5 | 1.42 | 21.15 |
| Bi-RRT* | 172.52 | 183.5 | 1.28 | 24.93 |
| GB-RRT* | 165.28 | 293.5 | 1.71 | 20.28 |
| BAI-RRT* | 165.44 | 143.0 | 1.34 | 23.17 |
| Bi-APF-RRT* | 166.89 | 165.0 | 1.55 | 26.58 |
| **HMA-RRT*** | **155.19** | **97.0** | **0.93** | **12.23** |

---

<a id="s5-3"></a>
### 5.3 路径优化仿真

<a id="S018"></a>
**Source:** p.18 §5.3

**Original:** The improved NSGA-II algorithm effectively reduces path length and smoothness cost while maintaining safety clearance. After B-spline smoothing, the final path is continuous and executable, satisfying USV kinematic constraints.

**中文:** 改进的NSGA-II算法有效降低了路径长度和平滑性代价，同时保持安全间距。经B样条平滑后，最终路径连续可执行，满足USV运动学约束。

---

<a id="s5-4"></a>
### 5.4 消融实验

<a id="S019"></a>
**Source:** p.18 §5.4

**Original:** Ablation studies in Scenario A (30 independent trials each) show: removing the dynamic region-based sampling strategy increases path length by 9.34%, nodes by 41.26%, and planning time by 16.91%. Replacing the improved APF with standard APF increases path length and turning angle. Removing the side-retreat escape mechanism reduces success rate in dense obstacle environments. These results confirm that each module contributes meaningfully to overall performance.

**中文:** 在场景A中的消融实验（每种配置30次独立试验）表明：移除动态区域采样策略后，路径长度增加9.34%，节点数增加41.26%，规划时间增加16.91%。用标准APF替换改进APF后，路径长度和转弯角均增加。移除侧退逃逸机制后，在密集障碍环境中的成功率下降。这些结果确认每个模块对整体性能均有显著贡献。

---

<a id="s6"></a>
## 6 讨论

<a id="S020"></a>
**Source:** p.21-22 §6

**Original:** The enhanced performance mainly arises from the synergistic effects of: (1) dynamic region-based sampling adaptively adjusting sampling weights to guide the tree toward feasible regions; (2) improved APF-based extension ensuring expansion feasibility and compliance with USV kinematics; (3) hierarchical lateral retreat mechanism providing escape capability in narrow waterways; (4) improved NSGA-II combined with B-spline ensuring path continuity and executability. Limitations: This study is based on static maps and does not model dynamic ocean disturbances such as ocean currents and wind direction; a kinematics-only simplification is adopted without incorporating ship hydrodynamic characteristics.

**中文:** 性能提升主要源于以下机制的协同效应：（1）动态区域采样自适应调整采样权重，引导搜索树向可行区域扩展；（2）改进APF扩展确保扩展方向的可行性并符合USV运动学；（3）分层侧退机制提供狭窄航道中的逃逸能力；（4）改进NSGA-II结合B样条确保路径连续可执行。局限性：本研究基于静态地图，未建模海流、风向等动态海洋扰动；采用仅运动学简化，未融入船舶水动力学特性。

---

<a id="s7"></a>
## 7 结论

<a id="S021"></a>
**Source:** p.22 §7

**Original:** This paper proposes HMA-RRT*, a hybrid multi-strategy adaptive RRT* algorithm for USV path planning in complex maritime environments. The algorithm integrates four key innovations: dynamic region-based sampling, improved APF expansion with heading constraints and adaptive step size, hierarchical side-retreat escape, and NSGA-II multi-objective optimization with B-spline smoothing. Simulation results across four complex maritime scenarios demonstrate significant improvements over existing methods.

**中文:** 本文提出HMA-RRT*——一种面向复杂海洋环境USV路径规划的混合多策略自适应RRT*算法。该算法整合四项关键创新：动态区域采样、带航向约束和自适应步长的改进APF扩展、分层侧退逃逸、以及NSGA-II多目标优化结合B样条平滑。在四个复杂海洋场景中的仿真结果表明，相比现有方法取得了显著改进。

---

<a id="terms"></a>
## 术语表

| English | 中文 | 缩写 |
|---|---|---|
| Unmanned Surface Vehicle | 无人水面车辆 | USV |
| Rapidly-exploring Random Tree* | 快速扩展随机树* | RRT* |
| Artificial Potential Field | 人工势场 | APF |
| Non-dominated Sorting Genetic Algorithm II | 非支配排序遗传算法II | NSGA-II |
| Bidirectional RRT* | 双向RRT* | Bi-RRT* |
| Goal-Biased RRT* | 目标偏向RRT* | GB-RRT* |
| B-spline | B样条 | — |
| Dynamic region-based sampling | 动态区域采样 | — |
| Side-retreat escape mechanism | 侧退逃逸机制 | — |
| Heading-angle constraint | 航向角约束 | — |
| Adaptive step size | 自适应步长 | — |
| Crowding distance | 拥挤距离 | — |
| Non-dominated sorting | 非支配排序 | — |
| Pareto front | 帕累托前沿 | — |
| Early stopping | 早停 | — |

---

## 阅读提示

1. **与你的工作的关联**：该论文面向USV（水面）而非UAV（空中），但其四项创新（动态区域采样、改进APF扩展、侧退逃逸、NSGA-II优化）与你的Wind-Aware RRT*有结构上的对应——都是在RRT*框架上叠加多种改进策略。
2. **风场处理的差异**：该论文未建模风场扰动（明确在局限性中指出），而你的工作将风场作为核心约束融入代价函数、采样策略和后处理。
3. **采样策略对比**：该论文的"动态区域采样"基于网格概率模型（距离偏向+面积偏向），你的"CNN引导采样"基于神经网络学习，方法论上有本质区别。
4. **步长自适应对比**：该论文基于"扩展方向与障碍物方向的夹角"调节步长，你的方法基于ESDF距离或风场梯度调节步长，你的方法更通用。
5. **消融实验**：该论文的消融实验方法值得借鉴——逐一移除每个模块，量化各模块的贡献。

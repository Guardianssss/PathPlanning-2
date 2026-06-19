# Urban Aircraft Path Planning in Wind Fields

**中英文对照精读版**

---

**来源**: AIAA SciTech 2025 Forum, 6-10 January 2025, Orlando, FL
**DOI**: 10.2514/6.2025-2427
**作者**: Christopher Milcsik, Eric Johnson (Penn State), Thanakorn Khamvilai (Texas Tech)
**机构**: Pennsylvania State University + Texas Tech University
**发表**: 2025年1月（AIAA 会议论文）

---

## 目录

- [摘要](#abstract)
- [引言](#s1)
- [路径生成](#s3)
- [飞行器动力学](#s4)
- [风场建模](#s5)
- [仿真设置](#s6)
- [结果](#s7)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.1 Abstract

**Original:** What are the effects of wind on the planning of the path when creating a path based on distance, time, and energy? For an Unmanned Aerial System, this question can be answered by conducting Monte Carlo simulations. By repeating this over various environments and constraint weights, a Pareto Frontier surface can be created. The first conclusion is the effect of parameter weights on path generation. The second involves relating the environment's size and complexity to how it impacts path generation when considering wind. At some Environmental Scale Factor, there will be an environment where its size and complexity will make a flat Pareto Frontier surface, due to the parameter weights having a negligible effect on creating the path.

**中文:** 当基于距离、时间和能耗创建路径时，风场对路径规划有什么影响？对于无人航空系统，可以通过蒙特卡洛模拟来回答这个问题。通过在不同环境和约束权重下重复实验，可以创建帕累托前沿曲面。第一个结论是参数权重对路径生成的影响。第二个结论涉及环境大小和复杂度与考虑风场时路径生成的关系。在某个环境尺度因子下，会存在一个环境，其大小和复杂度将使帕累托前沿曲面变平坦，因为参数权重对路径创建的影响可以忽略不计。

---

<a id="s3"></a>
## 路径生成

<a id="S002"></a>
**Source:** p.3-5 §III

**Original:** The path-planning approach uses the A* algorithm over a probabilistic road map (PRM). The adjacency matrix was expanded into three dimensions, with each layer corresponding to a specific parameter (distance, time, energy). Each segment parameter is normalized relative to the best case path parameter before being combined into a segment cost. The cost function is: J_CN = a·(G_D/H_D) + b·(G_T/H_T) + c·(G_E/H_E), where G is the edge parameter, H is the best-case path parameter, and a,b,c are weights. A bi-directional A* approach is used with a node addition mechanism when paths are not found.

**中文:** 路径规划方法在概率路图（PRM）上使用A*算法。邻接矩阵扩展为三维，每层对应一个特定参数（距离、时间、能耗）。每段参数相对于最优路径参数归一化后组合为段代价。代价函数为：J_CN = a·(G_D/H_D) + b·(G_T/H_T) + c·(G_E/H_E)，其中G为边参数，H为最优路径参数，a,b,c为权重。使用双向A*方法，当路径未找到时有节点添加机制。

---

<a id="s4"></a>
## 飞行器动力学

<a id="S003"></a>
**Source:** p.5-6 §IV

**Original:** The rigid-body dynamic equations model a quadrotor with a linearly cascaded controller. The energy calculation includes profile power and induced power for each rotor. The wind enters through the relative velocity: V_r = x_{4:6} - V_wind, which affects drag force, hub force, and the energy derivative. The vehicle is a 9 kg quadrotor with max velocity 23 m/s, propeller radius 0.265 m. Energy is computed as the sum of (C_q + C_t·V_rb(3)/rpm)·rpm³ for each motor.

**中文:** 刚体动力学方程建模了一个带线性级联控制器的四旋翼。能耗计算包括每个旋翼的剖面功率和诱导功率。风场通过相对速度进入：V_r = x_{4:6} - V_wind，影响阻力、桨毂力和能耗导数。飞行器为9kg四旋翼，最大速度23m/s，旋翼半径0.265m。能耗计算为每个电机的(C_q + C_t·V_rb(3)/rpm)·rpm³之和。

---

<a id="s5"></a>
## 风场建模

<a id="S004"></a>
**Source:** p.6-7 §V

**Original:** The wind model is based on a simplified three-dimensional potential flow field, where buildings are represented as cylinders. This simplification reduces computational complexity while preserving the overall integrity of the calculations. The cylindrical representation compensates for the intricate geometries typical of real-world urban environments. Calculations are performed every 10 meters, striking a balance between sufficient detail and minimizing computational cost.

**中文:** 风场模型基于简化的三维势流场，建筑物表示为圆柱体。这种简化降低了计算复杂度同时保持了计算的整体完整性。圆柱表示补偿了真实城市场景中典型的复杂几何形状。每10米进行一次计算，在足够的细节和最小化计算成本之间取得平衡。

---

<a id="s6"></a>
## 仿真设置

<a id="S005"></a>
**Source:** p.7 §VI

**Original:** Monte Carlo simulations were conducted across Environmental Scale Factors (ESF) 1 to 4. ESF is a dimensionless parameter that quantifies the size and complexity of the environment. The length and width increase linearly starting from 750m, height fixed at 50m, initial buildings set to 40 and increasing non-linearly. 19 different weight combinations were tested (Table 2), ranging from single-objective (distance-only, time-only, energy-only) to multi-objective combinations with various weights. For each ESF, 30 urban environments were generated with multiple trials per environment.

**中文:** 在环境尺度因子（ESF）1到4的范围内进行了蒙特卡洛模拟。ESF是一个无量纲参数，量化环境的大小和复杂度。长宽从750m线性增加，高度固定为50m，初始建筑数设为40并非线性增加。测试了19种不同的权重组合（表2），从单目标（仅距离、仅时间、仅能耗）到各种权重的多目标组合。每个ESF生成30个城市环境，每个环境进行多次试验。

---

<a id="s7"></a>
## 结果

<a id="S006"></a>
**Source:** p.8-13 §VII

**Original:** Key findings: (1) A* consistently generated paths that traverse above and around buildings — the vehicle executes an aggressive climb near the start to reach an altitude with minimal obstacles, cruises at level flight, then performs an aggressive descent near the destination. (2) Energy-optimized paths are more roundabout, following favorable wind patterns. (3) After path refinement, differences between weight combinations diminish, suggesting that at some ESF, the Pareto Frontier surface becomes flat and weight choice becomes negligible. (4) Wind effects become more pronounced at higher ESFs (larger, more complex environments).

**中文:** 关键发现：（1）A*一致生成在建筑物上方和周围穿过的路径——飞行器在起点附近急剧爬升到障碍物最少的高度，平飞巡航，然后在目的地附近急剧下降。（2）能耗优化路径更加迂回，跟随有利的风场模式。（3）路径精炼后，权重组合之间的差异减小，表明在某个ESF下，帕累托前沿曲面变平坦，权重选择变得可以忽略。（4）风场效应在更高的ESF（更大更复杂的环境）中更加显著。

---

<a id="terms"></a>
## 术语表

| English | 中文 |
|---|---|
| Environmental Scale Factor (ESF) | 环境尺度因子 |
| Pareto Frontier | 帕累托前沿 |
| Probabilistic Road Map (PRM) | 概率路图 |
| Monte Carlo simulation | 蒙特卡洛模拟 |
| Potential flow field | 势流场 |
| Adjacency matrix | 邻接矩阵 |
| Heuristic cost | 启发式代价 |
| Profile power / Induced power | 剖面功率 / 诱导功率 |
| Relative velocity | 相对速度 |
| Bi-directional A* | 双向A* |

---

## 阅读提示

### 论文定位

AIAA SciTech 2025（航空航天顶级会议），Penn State + Texas Tech。核心贡献是**帕累托前沿分析**——在距离/时间/能耗三个目标之间，不同权重组合在不同环境复杂度下如何影响路径生成。

### 与你的工作的对比

| 维度 | Milcsik 2025 (AIAA) | 你的 Wind-Aware RRT* |
|---|---|---|
| **规划算法** | A* on PRM | RRT* 改进 |
| **代价函数** | 距离/时间/能耗三目标加权，归一化到最优路径 | 逆风+侧风-顺风+转弯+距离 |
| **风场建模** | 简化3D势流场（建筑物=圆柱体） | 密集2D/3D风场（corridor/multi-source） |
| **能耗模型** | 完整四旋翼动力学（旋翼功率） | 简化风场代价 |
| **分析方法** | 蒙特卡洛+帕累托前沿 | 单次规划对比 |
| **核心发现** | 高复杂度环境下权重选择影响变小 | 风场感知采样和代价降低能耗 |

### 关键启发

1. **"环境越复杂，权重选择越不重要"的结论**：在高度复杂的城市环境中，所有权重组合的路径趋于相似——因为避障需求压倒了能耗优化。这对你的工作的启示是：在障碍物非常密集的场景中，风场感知的优势可能被避障需求所淹没。
2. **"急爬升-平飞-急下降"的飞行模式**：A* 一致采用这个策略——先爬到障碍物最少的高度再飞。这与 Qin 2026 (ICLR) 的"顺风爬升、逆风下降"发现互补。
3. **三目标代价函数的归一化方法**：G/H 的归一化方式（相对于最优路径）比直接加权更robust，可以考虑借鉴。
4. **势流场风场模型**：建筑物=圆柱体的简化比你的corridor wind更物理但比CFD简单，是一个实用的中间方案。

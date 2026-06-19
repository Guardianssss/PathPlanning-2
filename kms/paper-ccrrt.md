# Wind Uncertainty Modeling and Robust Trajectory Planning for Autonomous Parafoils

**中英文对照精读版**

---

**来源期刊**: Journal of Guidance, Control, and Dynamics (AIAA) 2016, Vol. 39, No. 7, pp. 1614–1630
**DOI**: 10.2514/1.G001043
**作者**: Brandon Luders, Aaron Ellertson, Jonathan P. How (MIT), Ian Sugel (Orbital Sciences)
**机构**: Massachusetts Institute of Technology (MIT)
**发表**: 2016（AIAA 顶级期刊，MIT 开放获取）

---

## 目录

- [摘要](#abstract)
- [1 引言](#s1)
- [2 问题描述](#s2)
- [3 实时风场建模](#s3)
- [4 解析不确定性采样与鲁棒规划](#s4)
- [5 代价函数设计](#s5)
- [6 结论](#s6)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.2 Abstract

**Original:** A key challenge facing modern airborne delivery systems, such as parafoils, is the ability to accurately and consistently deliver supplies into difficult, complex terrain. Robustness is a primary concern, given that environmental wind disturbances are often highly uncertain and time-varying. This paper presents a new on-line trajectory planning algorithm that enables a large, autonomous parafoil with under-actuated dynamics to robustly execute collision avoidance and precision landing on mapped terrain, even with significant wind uncertainties. Real-time wind modeling and classification is used to anticipate future disturbances, while a novel uncertainty-sampling technique ensures that robustness to future variation is efficiently maintained. The designed cost-to-go function enables selection of partial paths which intelligently trade off between current and reachable future states, while encouraging upwind landings.

**中文:** 现代空投系统（如翼伞）面临的一个关键挑战是能够准确一致地将物资投放到复杂地形中。鲁棒性是首要考虑因素，因为环境风扰动通常具有高度不确定性和时变性。本文提出一种新的在线轨迹规划算法，使大型自主翼伞在下动力学条件下能够鲁棒地执行避障和精确着陆，即使存在显著的风场不确定性。使用实时风场建模和分类来预测未来扰动，同时采用新型不确定性采样技术确保对未来变化的鲁棒性。设计的代价函数能够智能地在当前和可达未来状态之间权衡选择部分路径，同时鼓励逆风着陆。

---

<a id="s1"></a>
## 1 引言

<a id="S002"></a>
**Source:** p.4-6 §I (Literature review summary)

**Original:** The general body of parafoil terminal guidance algorithms is subject to some or all of the following limitations: (1) an artificially-constrained solution space, often based on preconceived notions of the solution form; (2) implicit or explicit constraints on the initial altitude; and (3) a reactive approach to handling the effect of wind uncertainty. This paper addresses these limitations, giving a real-time trajectory planner that enables a large, autonomous parafoil to robustly execute collision avoidance and precision landing on mapped terrain, even with significant wind uncertainties. This paper builds upon chance-constrained rapidly-exploring random trees (CC-RRT), an on-line framework for robust motion planning in cluttered, non-convex environments.

**中文:** 翼伞终端引导算法普遍存在以下一个或多个局限：（1）人为约束的解空间，通常基于对解形式的先验假设；（2）对初始高度的隐式或显式约束；（3）对风场不确定性影响的被动式处理。本文解决了这些局限，提出一种实时轨迹规划器，使大型自主翼伞能够在复杂地形上鲁棒地执行避障和精确着陆，即使存在显著的风场不确定性。本文基于机会约束快速扩展随机树（CC-RRT）——一种面向杂乱非凸环境中鲁棒运动规划的在线框架。

---

<a id="s3"></a>
## 3 实时风场建模

<a id="S003"></a>
**Source:** p.11-15 §III

**Original:** The wind model is designed to satisfy three objectives: (1) improve predictability of future wind effects; (2) capture the uncertainty of future wind effects, giving the planner knowledge of a distribution over possible outcomes; (3) keep the model simple for real-time operation. The wind estimate at each timestep takes the form w_t = w̄ + δw_t, comprising a persistent mean wind estimate w̄ (FIR filter over recent observations) and a variational estimate δw_t (multi-modal linear dynamics with Gaussian noise). Using 194 wind profiles from Draper Laboratories, three distinct wind classes were identified via DP-means clustering. Feature vectors capture mean/max wind magnitude, rate of change of magnitude, and rate of change of direction. For each class, the variational dynamics (A_c, B_c) are tuned by matching analytic CDFs to empirical miss-distance distributions. Online classification uses SVM to select the appropriate wind class in real-time.

**中文:** 风场模型设计满足三个目标：（1）提高未来风效应的可预测性；（2）捕捉未来风效应的不确定性，为规划器提供可能结果的概率分布；（3）保持模型简洁以支持实时运行。每个时间步的风场估计采用 w_t = w̄ + δw_t 形式，包含持久均值风估计 w̄（最近观测的FIR滤波器）和变分估计 δw_t（带高斯噪声的多模态线性动力学）。使用Draper实验室的194条风场剖面，通过DP-means聚类识别出三个不同的风场类别。特征向量捕捉风速均值/最大值、风速变化率和风向变化率。对每个类别，通过将解析CDF与经验偏差距离分布匹配来调优变分动力学 (A_c, B_c)。在线分类使用SVM实时选择合适的风场类别。

**风场三类别分类：**
- **Class 1**：低风速、低变化率（平静环境）
- **Class 2**：中等风速、中等变化率（一般环境）
- **Class 3**：高风速、高变化率（恶劣环境）

---

<a id="s4"></a>
## 4 解析不确定性采样与鲁棒规划

<a id="S004"></a>
**Source:** p.16-20 §IV

**Original:** This section presents a novel framework for modeling future uncertainty in trajectory predictions, based on CC-RRT. The key insight: though the parafoil dynamics are nonlinear, the effect of wind uncertainty is linear-Gaussian. As a result, uncertainty distributions can be derived analytically a priori at all future timesteps. The variational dynamics δx_{t+1} = A·δx_t + B·v_t are linear with Gaussian noise, meaning all future state distributions are Gaussian: x_t ∈ N(x̂_t, P_t). The covariance P_t can be propagated analytically via P_{t+1} = A·P_t·A^T + B·B^T. Equi-spaced samples of the uncertainty distribution are checked for collision against the terrain map, enabling efficient path-wise probabilistic feasibility evaluation. This analytic-sampling approach achieves higher robustness to wind than replanning and/or mean-wind estimation alone.

**中文:** 本节提出基于CC-RRT的轨迹预测中未来不确定性建模新框架。关键洞察：虽然翼伞动力学是非线性的，但风场不确定性的影响是线性高斯的。因此，不确定性分布可以在所有未来时间步解析地先验推导。变分动力学 δx_{t+1} = A·δx_t + B·v_t 是带高斯噪声的线性系统，意味着所有未来状态分布都是高斯的：x_t ∈ N(x̂_t, P_t)。协方差 P_t 可以通过 P_{t+1} = A·P_t·A^T + B·B^T 解析传播。不确定性分布的等间距采样与地形图进行碰撞检测，实现高效的路径级概率可行性评估。这种解析采样方法比单纯重规划和/或均值风估计实现了更高的风场鲁棒性。

---

<a id="s5"></a>
## 5 代价函数设计

<a id="S005"></a>
**Source:** p.20-22 §V

**Original:** The cost-to-go function utilizes a fixed-horizon discrete approximation of the parafoil reachability set, enabling selection of partial paths from any altitude that intelligently trade off between current and reachable future states. A novel terminal cost-to-go function encourages upwind landings by incorporating landing speed penalties. Simulation results demonstrate that these penalties can significantly reduce landing speed in order to encourage upwind landings, with minimal effect on accuracy.

**中文:** 代价函数利用翼伞可达集的固定时域离散近似，能够从任意高度选择部分路径，在当前和可达未来状态之间智能权衡。新型终端代价函数通过融入着陆速度惩罚鼓励逆风着陆。仿真结果表明这些惩罚可以显著降低着陆速度以鼓励逆风着陆，且对精度影响极小。

---

<a id="s6"></a>
## 6 结论

<a id="S006"></a>
**Source:** p.36-37 §VIII

**Original:** Three contributions to the RRT framework yield superior performance on the parafoil terminal guidance problem. First, a novel wind uncertainty model using real-time observed wind data to classify and anticipate the wind uncertainty environment online. Second, this multi-class wind model is utilized to derive the analytic a priori uncertainty distribution over future possible trajectories. Third, the relative value of paths is assessed via a novel terminal cost-to-go function. Simulation results show that parafoil CC-RRT can achieve superior landing accuracy in both average-case and worst-case performance. The analytic-sampling approach achieves higher robustness to wind than replanning and/or mean-wind estimation alone. The planner is largely invariant to changes in altitude or terrain.

**中文:** 对RRT框架的三项贡献在翼伞终端引导问题上实现了优越性能。第一，使用实时观测风场数据在线分类和预测风场不确定性环境的新型风场不确定性模型。第二，利用该多类别风场模型推导未来可能轨迹的解析先验不确定性分布。第三，通过新型终端代价函数评估路径的相对价值。仿真结果表明，翼伞CC-RRT在平均和最差情况下均能实现优越的着陆精度。解析采样方法比单纯重规划和/或均值风估计实现了更高的风场鲁棒性。该规划器对高度和地形变化基本不敏感。

---

<a id="terms"></a>
## 术语表

| English | 中文 |
|---|---|
| Chance-Constrained RRT (CC-RRT) | 机会约束RRT |
| Wind uncertainty model | 风场不确定性模型 |
| Variational estimate | 变分估计 |
| Persistent estimate | 持久估计（均值风） |
| Analytic uncertainty sampling | 解析不确定性采样 |
| Cost-to-go function | 代价函数（到目标的代价） |
| Reachability set | 可达集 |
| Upwind landing | 逆风着陆 |
| DP-means clustering | DP-means 聚类 |
| SVM classification | SVM 分类 |
| Feature vector | 特征向量 |
| Probabilistic feasibility | 概率可行性 |
| Chance constraint | 机会约束 |
| Parafoil | 翼伞 |
| Miss distance | 偏差距离 |

---

## 阅读提示

### 论文定位

JGCD 2016（AIAA 顶级期刊），MIT Jonathan How 组的工作。这是**风场不确定性建模 + 鲁棒轨迹规划**的经典论文，在无人机风场感知规划领域被广泛引用（200+次）。虽然面向翼伞，但其风场建模和不确定性处理方法具有很强的通用性。

### 与你的工作的高度相关性

| 维度 | CC-RRT (Luders 2016) | 你的 Wind-Aware RRT* |
|---|---|---|
| **风场建模** | 多类别风场模型（3类）+ 实时SVM分类 + 解析不确定性传播 | 预建模密集风场（corridor/multi-source） |
| **不确定性处理** | 解析推导未来状态的高斯分布，机会约束保证鲁棒性 | 无不确定性建模，风场视为确定已知 |
| **代价函数** | 代价函数 + 可达集近似 + 逆风着陆惩罚 | 逆风惩罚 + 侧风代价 - 顺风收益 + 转弯代价 |
| **规划框架** | CC-RRT（在线重规划） | Wind-Aware RRT*（离线规划） |
| **实时性** | 是（在线规划+实时风场分类） | 否（静态规划） |
| **平台** | 翼伞（10000磅级） | UAV |

### 关键启发

1. **"风场不确定性是线性高斯的"这个洞察极其重要**：即使动力学非线性，风场对位置的影响仍然是线性的，因此不确定性分布可以解析推导——不需要蒙特卡洛采样。这为你的工作中引入风场不确定性提供了理论基础。
2. **多类别风场模型**：将风场分为3类（平静/一般/恶劣），每类有独立的不确定性参数。在线用SVM实时分类。这个思路可以扩展到你的场景——不同天气条件下的风场可以用不同模型描述。
3. **机会约束**：要求路径在所有可能的风场实现中以至少 p_safe 的概率满足约束（如不碰撞地形）。这比确定性规划更鲁棒，是你的工作可以扩展的方向。
4. **代价函数中鼓励逆风着陆**：终端代价包含着陆速度惩罚，鼓励逆风着陆以降低着陆速度。类似地，你的代价函数中逆风惩罚也是鼓励路径避开逆风区。

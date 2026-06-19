# A Wind Field–Perception Hybrid Algorithm for UAV Path Planning in Strong Wind Conditions

**中英文对照精读版**

---

**来源期刊**: Algorithms (MDPI) 2026, 19, 97
**DOI**: https://doi.org/10.3390/a19020097
**作者**: Hongping Pu, Xinshuai Liu, Shiyong Yang, Chunlan Luo, Yuanyuan He, Mingju Chen, Xiaoxia Zheng
**机构**: 成都航空职业技术学院 + 四川轻化工大学 + 宜宾学院 + 平顶山学院
**发表**: 2026年1月26日（MDPI 开放获取）

---

## 目录

- [摘要](#abstract)
- [1 引言](#s1)
- [3 城市场景风场建模](#s3)
- [4 动态比例BA-CS混合算法](#s4)
  - [4.1 双反馈动态比例调节](#s4-1)
  - [4.2 风场感知协同优化](#s4-2)
  - [4.3 子种群协同与抗风精调](#s4-3)
  - [4.4 多约束适应与路径后处理](#s4-4)
- [5 实验结果](#s5)
- [6 结论](#s6)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.1 Abstract

**Original:** This paper presents a dynamic-proportion Bat–Cuckoo Search (BA-CS) Hybrid Algorithm enhanced with wind field perception to tackle the challenges of UAV path planning in urban environments with strong winds. The algorithm integrates a dual-feedback mechanism that dynamically modifies the ratio of the BA/CS subpopulations in accordance with real-time iteration progress and population diversity. By incorporating wind field perception into population initialization, interpopulation information exchange, and wind resistance perturbation strategies, it attains efficient path optimization under multiple constraints. Experimental results under strong winds with speeds ranging from 10.8 to 13.8 m/s indicate that the proposed algorithm achieves a superior average wind resistance cost of 0.92, which is 9.8%, 17.1%, and 52.6% lower than those of the A*, RRT, and PSO algorithms, respectively.

**中文:** 本文提出一种融合风场感知的动态比例蝙蝠-布谷鸟搜索（BA-CS）混合算法，以应对强风城市环境中UAV路径规划的挑战。算法集成双反馈机制，根据实时迭代进度和种群多样性动态调整BA/CS子种群比例。通过将风场感知融入种群初始化、种群间信息交换和抗风扰动策略，在多约束下实现高效路径优化。在10.8至13.8 m/s强风条件下的实验表明，所提算法实现了0.92的优异平均抗风代价，分别比A*、RRT和PSO算法低9.8%、17.1%和52.6%。

---

<a id="s3"></a>
## 3 城市场景风场建模

<a id="S002"></a>
**Source:** p.7-9 §3

**Original:** The wind field model integrates four components: (1) Gaussian attenuation under building shielding — occlusion_strength = 0.7·exp(-d²/(2·(R/3)²)), where R is 2.2× the maximum building dimension; (2) Vertical height attenuation factor — height_factor = max(0, 1-(z-h_building)/8), wind above building+8m is unaffected; (3) High-low altitude layered wind profile — near-surface (z≤5m): linear attenuation, upper layer (z>5m): power-law V(z)=V₁₀·(z/10)^0.2; (4) Turbulent disturbance — ΔV = I_turb·N(0,1), Δθ = 12·N(0,1), turbulence intensity I_turb=0.18.

**中文:** 风场模型整合四个组件：（1）建筑物遮蔽下的高斯衰减——occlusion_strength = 0.7·exp(-d²/(2·(R/3)²))，其中R为建筑物最大尺寸的2.2倍；（2）垂直高度衰减因子——height_factor = max(0, 1-(z-h_building)/8)，建筑高度+8m以上不受影响；（3）高低空分层风剖面——近地面(z≤5m)线性衰减，高层(z>5m)幂律V(z)=V₁₀·(z/10)^0.2；（4）湍流扰动——ΔV = I_turb·N(0,1)，Δθ = 12·N(0,1)，湍流强度I_turb=0.18。

---

<a id="s4"></a>
## 4 动态比例BA-CS混合算法

<a id="s4-1"></a>
### 4.1 双反馈动态比例调节

<a id="S003"></a>
**Source:** p.10-11 §4.1

**Original:** A dual-feedback proportioning regulation mechanism dynamically allocates the proportions of BA and CS subpopulations. Based on iteration progress t: early stage (t≤0.3): CS dominates at 80% for global exploration via Lévy flight; middle stage (0.3<t≤0.7): BA:CS = 4:6 for collaborative optimization; late stage (t>0.7): BA dominates at 60% for local refinement. Additionally, population diversity feedback fine-tunes the proportion: when diversity is low, increase BA proportion for local perturbation; when diversity is high, increase CS proportion to focus on high-quality regions.

**中文:** 双反馈比例调节机制动态分配BA和CS子种群比例。基于迭代进度t：早期(t≤0.3)CS占80%通过Lévy飞行进行全局探索；中期(0.3<t≤0.7)BA:CS=4:6协同优化；后期(t>0.7)BA占60%进行局部精调。此外，种群多样性反馈微调比例：多样性低时增加BA比例引入局部扰动；多样性高时增加CS比例聚焦高质量区域。

---

<a id="s4-2"></a>
### 4.2 风场感知协同优化

<a id="S004"></a>
**Source:** p.11-12 §4.2

**Original:** Wind field perception is integrated into three stages: (1) Wind field-guided population initialization — initial paths are biased toward downwind direction with 70% weight on wind vector and 30% on random perturbation. (2) BA subpopulation wind-adaptive update — velocity update incorporates a wind field-guided vector g_wind that combines downwind direction (60%), target direction (30%), and ideal path position (10%). (3) CS subpopulation wind-adaptive update — Lévy flight step size incorporates wind field influence factor ζ(θ_wind) = 0.8 + 0.4·sin(θ_wind), increasing exploration under downwind and focusing local optimization under upwind.

**中文:** 风场感知融入三个阶段：（1）风场引导种群初始化——初始路径偏向顺风方向，风向量权重70%，随机扰动30%。（2）BA子种群风场自适应更新——速度更新融入风场引导向量g_wind，组合顺风方向(60%)、目标方向(30%)和理想路径位置(10%)。（3）CS子种群风场自适应更新——Lévy飞行步长融入风场影响因子ζ(θ_wind) = 0.8 + 0.4·sin(θ_wind)，顺风时增大探索，逆风时聚焦局部优化。

---

<a id="s4-3"></a>
### 4.3 子种群协同与抗风精调

<a id="S005"></a>
**Source:** p.12-13 §4.3

**Original:** Two mechanisms: (1) Cross-population elite migration — every 8 iterations, 30% worst individuals learn from top 30% elites of the other subpopulation, with weighted learning and Gaussian perturbation to avoid homogenization. (2) Wind resistance optimization perturbation — when the angle between path direction and wind direction exceeds 120°, the waypoint is fine-tuned along the downwind direction by Δl=0.5m to reduce severe headwind segments.

**中文:** 两个机制：（1）跨种群精英迁移——每8代迭代，30%最差个体向另一种群的前30%精英学习，加权学习和高斯扰动避免同质化。（2）抗风优化扰动——当路径方向与风向夹角超过120°时，航路点沿顺风方向微调Δl=0.5m以减少严重逆风段。

---

<a id="s4-4"></a>
### 4.4 多约束适应与路径后处理

<a id="S006"></a>
**Source:** p.13 §4.4

**Original:** Multi-objective fitness function: f = λL·L + λW·CW + λCol·CCol + λS·S + λP·(PW+PSW) + λLR·max(0, L/L_straight-1). Key weights: λW=12 (wind resistance, highest priority), λCol=2000 (collision penalty, mandatory avoidance), λL=0.3 (path length), λS=0.2 (smoothness). Post-processing: Douglas-Peucker key point extraction, spline smoothing, turning angle ≤60° constraint.

**中文:** 多目标适应度函数：f = λL·L + λW·CW + λCol·CCol + λS·S + λP·(PW+PSW) + λLR·max(0, L/L_straight-1)。关键权重：λW=12（抗风，最高优先级），λCol=2000（碰撞惩罚，强制避障），λL=0.3（路径长度），λS=0.2（平滑性）。后处理：Douglas-Peucker关键点提取、样条平滑、转弯角≤60°约束。

---

<a id="s5"></a>
## 5 实验结果

<a id="S007"></a>
**Source:** p.15-16 §5

**Original:** Tested in 80m×80m urban scenario with 20 static buildings and 3 dynamic obstacles, wind speed 10.8-13.8 m/s. Results: average wind resistance cost 0.92 (A*: 1.02, RRT: 1.11, PSO: 1.94), total wind resistance cost 356.69 (A*: 1210.58, RRT: 558.25, PSO: 611.67), path length 168.80m, runtime 3.95s, collision count 0. Complies with GB/T 38930-2020 standard for Grade III UAV operations.

**中文:** 在80m×80m城市场景中测试，含20栋静态建筑和3个动态障碍物，风速10.8-13.8 m/s。结果：平均抗风代价0.92（A*: 1.02, RRT: 1.11, PSO: 1.94），总抗风代价356.69（A*: 1210.58, RRT: 558.25, PSO: 611.67），路径长度168.80m，运行时间3.95s，碰撞次数0。符合GB/T 38930-2020标准三级无人机作业要求。

---

<a id="s6"></a>
## 6 结论

<a id="S008"></a>
**Source:** p.21-22 §6

**Original:** This paper proposes a dynamic-proportion BA-CS hybrid algorithm enhanced with wind field perception for UAV path planning in strong wind urban conditions. The algorithm achieves a dual-feedback dynamic proportioning mechanism, wind field–perception collaborative optimization, and multi-constraint adaptation. Experimental results confirm the algorithm's superior wind resistance, obstacle avoidance safety, and path quality. Limitations: computational time (3.95s) may not meet ultra-real-time requirements; wind field model parameters are based on empirical values.

**中文:** 本文提出融合风场感知的动态比例BA-CS混合算法，用于强风城市条件下的UAV路径规划。算法实现了双反馈动态比例机制、风场感知协同优化和多约束适应。实验结果证实了算法在抗风性、避障安全性和路径质量方面的优越性。局限性：计算时间（3.95s）可能不满足超实时要求；风场模型参数基于经验值。

---

<a id="terms"></a>
## 术语表

| English | 中文 |
|---|---|
| Bat Algorithm (BA) | 蝙蝠算法 |
| Cuckoo Search (CS) | 布谷鸟搜索 |
| Wind field perception | 风场感知 |
| Dynamic proportioning | 动态比例调节 |
| Dual-feedback mechanism | 双反馈机制 |
| Lévy flight | Lévy飞行 |
| Wind resistance cost | 抗风代价 |
| Building shielding attenuation | 建筑遮蔽衰减 |
| Turbulent disturbance | 湍流扰动 |
| Power-law wind profile | 幂律风剖面 |
| Elite migration | 精英迁移 |
| Douglas-Peucker algorithm | Douglas-Peucker算法 |

---

## 阅读提示

### 论文定位

Algorithms (MDPI) 2026，面向强风城市环境中UAV路径规划。核心是将风场感知融入蝙蝠-布谷鸟混合智能优化算法。与采样类方法（RRT*）不同，该论文使用群体智能优化。

### 与你的工作的对比

| 维度 | BA-CS (Pu 2026) | 你的 Wind-Aware RRT* |
|---|---|---|
| **算法类型** | 群体智能优化（BA+CS混合） | 采样法（RRT*改进） |
| **风场建模** | 高斯衰减+高度分层+湍流扰动（4组件） | 密集风场（corridor/multi-source） |
| **风场融入** | 种群初始化+速度更新+抗风扰动+适应度函数 | 代价函数+采样偏置+自适应步长+后处理 |
| **代价函数** | 抗风12 + 碰撞2000 + 长度0.3 + 平滑0.2 | 逆风1.35 + 侧风0.85 - 顺风0.3 + 转弯0.25 |
| **实时性** | 3.95s | ~1-10s |
| **环境** | 3D城市（20建筑+3动态障碍物） | 2D/3D静态 |

### 关键启发

1. **风场建模的四组件方法值得参考**：建筑遮蔽高斯衰减+高度分层幂律+湍流扰动，比你的corridor wind更贴近真实城市环境。
2. **"逆风>120°触发微调"的抗风扰动机制**：与你的风场感知后处理思路一致——检测到逆风段时主动调整路径。
3. **代价函数权重设计**：碰撞惩罚权重2000远高于其他项，确保"强制避障"优先。你的代价函数中逆风权重1.35相对温和。
4. **群体智能 vs 采样法**：该论文用BA+CS混合优化，你的RRT*是采样法。两者在风场场景中各有优劣——群体智能更容易融入复杂代价函数，采样法更适合实时在线规划。

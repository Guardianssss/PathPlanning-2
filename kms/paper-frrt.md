# Improved F-RRT* Algorithm for Flight-Path Optimization in Hazardous Weather

**中英文对照精读版**

---

**来源期刊**: International Journal of Aerospace Engineering (Hindawi) 2022, Article 1166968
**DOI**: 10.1155/2022/1166968
**作者**: Xue Qiu, Yaohui Li, Rui Jin, Zhi Zhao, Jiajun Li, Donglin Lu, Linhui Ma
**机构**: 中国民航飞行学院 空中交通管理学院
**发表**: 2022年8月22日（Hindawi 开放获取）

---

## 目录

- [摘要](#abstract)
- [1 引言](#s1)
- [2 危险天气飞行限制区划定](#s2)
- [3 路径优化模型](#s3)
- [4 F-RRT* 算法](#s4)
- [5 仿真分析](#s5)
- [6 结论](#s6)
- [术语表](#terms)

---

<a id="abstract"></a>
## 摘要

<a id="S001"></a>
**Source:** p.1 Abstract

**Original:** Hazardous weather has become a major cause of flight delays in recent years. In this study, radar data were used as the basis for the initial flight-restricted area under hazardous weather conditions, and the Graham algorithm was used to delineate the dynamic flight-restricted area by comprehensively considering the hazardous weather boundary changes along with the speed and direction. An improved F-RRT* algorithm was developed to solve the model. The algorithm can overcome the problems of traditional path planning algorithms, such as strong randomness, poor guidance, slow convergence speed, unsmooth paths, and poor tracing smoothness.

**中文:** 危险天气近年来已成为航班延误的主要原因。本研究以雷达数据为基础确定危险天气条件下的初始飞行限制区，并使用Graham算法综合考虑危险天气边界变化及速度和方向来划定动态飞行限制区。提出改进的F-RRT*算法求解模型。该算法能克服传统路径规划算法随机性强、引导性差、收敛速度慢、路径不平滑和跟踪平滑性差等问题。

---

<a id="s2"></a>
## 2 危险天气飞行限制区划定

<a id="S002"></a>
**Source:** p.2-3 §2

**Original:** The flight-restricted area was determined based on the radar echo map. The area of radar weather echo intensity ≥41 dBZ was determined as the dangerous flight area according to the characteristics of heavy rainfall. The Graham algorithm was used for dynamic prediction of the flight-restricted area through three steps: (1) determine reference points, (2) extend polar angles and sort to form a simple polygon, (3) remove concave points and join convex points to form a convex polygon. Time complexity is O(n log n). A movement prediction model was established considering uniform motion and uniform acceleration/deceleration of thunderstorms.

**中文:** 基于雷达回波图确定飞行限制区。根据强降雨特征，将雷达天气回波强度≥41 dBZ的区域确定为危险飞行区。使用Graham算法通过三步进行飞行限制区的动态预测：（1）确定参考点，（2）向外延伸极角排序形成简单多边形，（3）去除凹点、连接凸点形成凸多边形。时间复杂度为O(n log n)。建立了考虑雷暴匀速运动和匀加速/匀减速运动的运动预测模型。

---

<a id="s3"></a>
## 3 路径优化模型

<a id="S003"></a>
**Source:** p.4-5 §3

**Original:** The path optimization model considers three objectives: path length cost Cl, corner number cost Ct, and turning angle change cost Ca, with weights ω1, ω2, ω3. Constraints include: minimum distance to flight-restricted area ≥10 km, minimum distance between turning points ≥7.4 km, maximum turning angle ≤90°, maximum number of turns ≤7-8. The model was constructed as a grid environment model.

**中文:** 路径优化模型考虑三个目标：路径长度代价Cl、转弯点数量代价Ct和转弯角变化代价Ca，权重为ω1、ω2、ω3。约束包括：距飞行限制区最小距离≥10km、转弯点间最小距离≥7.4km、最大转弯角≤90°、最大转弯次数≤7-8。模型在栅格环境模型下构建。

---

<a id="s4"></a>
## 4 F-RRT* 算法

<a id="S004"></a>
**Source:** p.5-7 §4

**Original:** The improved F-RRT* algorithm includes four improvements: (1) Target bias strategy — target points are used as sampling points with probability P, reducing randomness and accelerating convergence. (2) Angle-constrained metric function — introduces angle constraint while considering distance, making paths smoother: M(xi,xj) = Ld·L(i,j) + Mθ·θ(i,j). (3) Path pruning — redundant nodes are removed using a greedy algorithm. (4) Cubic B-spline smoothing — path is smoothed using cubic B-spline interpolation for better tracking smoothness. Additionally, bidirectional tree growth strategy is used to improve convergence speed.

**中文:** 改进的F-RRT*算法包含四项改进：（1）目标偏向策略——以概率P将目标点作为采样点，减少随机性并加速收敛。（2）角度约束度量函数——在考虑距离的同时引入角度约束，使路径更平滑：M(xi,xj) = Ld·L(i,j) + Mθ·θ(i,j)。（3）路径剪枝——使用贪心算法去除冗余节点。（4）三次B样条平滑——使用三次B样条插值平滑路径以提高跟踪平滑性。此外，使用双向树生长策略提高收敛速度。

---

<a id="s5"></a>
## 5 仿真分析

<a id="S005"></a>
**Source:** p.8-11 §5

**Original:** The algorithm was tested on the Guiyang-Guangzhou route in China as an example, with radar data from hazardous weather (thunderstorms). The F-RRT* algorithm was compared with traditional RRT*, Bi-RRT*, and PAVS-RRT*. Results showed that F-RRT* had shorter planning time, fewer turning points, smaller turning angle, and smoother path than the other algorithms. The flight-restricted area was divided into three categories: block-shaped, strip-shaped, and scattered.

**中文:** 以中国贵阳-广州航线为例进行仿真测试，使用危险天气（雷暴）的雷达数据。将F-RRT*算法与传统RRT*、Bi-RRT*和PAVS-RRT*进行对比。结果表明F-RRT*比其他算法具有更短的规划时间、更少的转弯点、更小的转弯角和更平滑的路径。飞行限制区按形状和分布特征分为三类：块状、条带状和散点状。

---

<a id="s6"></a>
## 6 结论

<a id="S006"></a>
**Source:** p.12 §6

**Original:** This paper presented an in-depth study on the redirecting strategy of flight paths under hazardous weather conditions. An improved F-RRT* algorithm based on the target-biasing strategy combined with angle restriction was proposed. The algorithm solved the problems of traditional path planning algorithms such as strong randomness, poor guidance, slow convergence speed, poor path curvature, and tracing smoothness. Future work includes more detailed dynamic environment model, 3D modeling of flight paths, and multi-flight multi-route planning.

**中文:** 本文对危险天气条件下的飞行路径改航策略进行了深入研究。提出了一种基于目标偏向策略结合角度限制的改进F-RRT*算法。该算法解决了传统路径规划算法随机性强、引导性差、收敛速度慢、路径曲率差和跟踪平滑性差等问题。未来工作包括更精细的动态环境模型、飞行路径三维建模和多航班多航线规划。

---

<a id="terms"></a>
## 术语表

| English | 中文 |
|---|---|
| F-RRT* (Flight RRT*) | 飞行RRT* |
| Flight-restricted area | 飞行限制区 |
| Graham algorithm | Graham算法（凸包） |
| Radar echo | 雷达回波 |
| Target bias strategy | 目标偏向策略 |
| Metric function | 度量函数 |
| Path pruning | 路径剪枝 |
| B-spline smoothing | B样条平滑 |
| Hazardous weather | 危险天气 |
| Turning angle / Turning point | 转弯角 / 转弯点 |
| Flight diversion | 航线改航 |

---

## 阅读提示

### 论文定位

International Journal of Aerospace Engineering 2022，中国民航飞行学院，面向**民航航线**在危险天气（雷暴）下的改航路径规划。核心是将RRT*适配到飞行场景（F-RRT*），加入目标偏向+角度约束+路径剪枝+B样条平滑。

### 与你的工作的对比

| 维度 | F-RRT* (Qiu 2022) | 你的 Wind-Aware RRT* |
|---|---|---|
| **场景** | 民航航线改航（雷暴区域） | UAV路径规划（风场环境） |
| **环境建模** | 雷达回波 + Graham凸包划定限制区 | 密集风场（corridor/multi-source） |
| **改进策略** | 目标偏向 + 角度约束 + 路径剪枝 + B样条 | CNN采样 + 自适应步长 + 风场代价 + 后处理 |
| **代价函数** | 路径长度 + 转弯数 + 转弯角（加权） | 距离 + 逆风 + 侧风 - 顺风 + 转弯 |
| **风场融入** | 无（仅将危险天气作为禁飞区） | 核心创新（融入代价、采样、步长） |
| **维度** | 2D（航线平面） | 2D + 3D |

### 关键启发

1. **"危险天气作为禁飞区"的思路与你的"风场融入代价"形成对比**：该论文将雷暴区域视为完全不可通行的禁区，而你的工作中风场不是"禁飞区"而是"高代价区"——逆风可以飞但代价高，这更符合物理实际。
2. **角度约束度量函数**：M(xi,xj) = Ld·L + Mθ·θ 同时考虑距离和角度，使路径更平滑。你的转弯代价设计思路类似。
3. **Graham凸包算法划定限制区**：用凸包算法处理不规则的雷暴区域边界，可以考虑在你的3D场景中用类似方法处理不规则障碍物。

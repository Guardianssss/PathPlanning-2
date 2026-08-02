## Review setup

- 输入范围：[中文论文稿](/D:/UAV/PathPlanning-2/paper/paper-zh.tex)、当前规划器实现、数据生成/训练代码、最新50组对比结果。
- 评估边界：未看到真实飞行实验、CFD网格无关性报告、完整消融结果和最新统计CSV。
- 总体判断：当前工作已经具备一篇应用型算法论文的核心，但现稿尚不适合直接投稿。完成关键修正后，可以支撑专业领域期刊；距离强调广泛科学影响的顶级综合期刊仍有明显差距。
- 最强结果：CNN-RRT*能耗比RRT*低15.2%，仅比A*教师高约0.8%，但规划时间约为教师的1/10.7。这是比单纯“相对RRT*节能”更有说服力的性能—效率折中。

## Reviewer 1：技术可靠性侧重

### Overall assessment

系统实现完整，CFD—教师路径—PatchCNN—RRT*链路具有工程价值，但基准归因、教师最优性和物理模型有效性尚未充分建立。建议“大修后重新评估”。

### Major strengths

- 四算法在50个场景均达到100%成功率。
- CNN-RRT*接近教师能耗，同时明显快于A*和教师A*。
- 当前benchmark已能记录配对统计、扩展节点、首解效率、净空、平滑性和能耗分解。

### Major concerns

**Concern ID: R1-M1**

- Axis：technical soundness
- Claim pointer：论文声称A*教师启发式“可采纳且一致”。
- Evidence pointer：[paper-zh.tex:88](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:88)，教师实现见 [energy_dijkstra_teacher_3d.py](/D:/UAV/PathPlanning-2/3D/energy_dijkstra_teacher_3d.py)。
- Concern：当前启发式为 \(h=\kappa V_c^2d\)。对于水平顺风且侧风为零的边，真实单位距离气动代价为
  \[
  \frac{\kappa V_c^3}{V_c+w_\parallel}<\kappa V_c^2
  \]
  因此启发式可能高估剩余代价，并不一定可采纳。这样“A*教师近似最优/参考最优”的基础会动摇。
- Resolution test：改用经证明的风场全局下界，或直接使用 \(h=0\) 的Dijkstra生成教师；重新验证教师能耗并给出可采纳性、一致性证明。

**Concern ID: R1-M2**

- Axis：experimental design
- Claim pointer：能耗下降被归因于CNN引导采样。
- Evidence pointer：[paper-zh.tex:153](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:153)。
- Concern：RRT*基线使用欧氏距离代价，而CNN-RRT*同时使用CNN采样和混合风能代价。因此15.2%的改善不能单独归因于CNN。
- Resolution test：至少增加以下消融：

  1. 欧氏代价 + 均匀采样；
  2. 混合风能代价 + 均匀采样；
  3. 混合代价 + 无CNN多尺度树冠采样；
  4. 混合代价 + CNN但无候选队列；
  5. 完整CNN-RRT*。

同时报告候选队列、停滞逃逸和目标偏置各自的贡献。

**Concern ID: R1-M3**

- Axis：engineering validity
- Claim pointer：方法被描述为城市无人机节能路径规划。
- Evidence pointer：[paper-zh.tex:143](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:143)、能量模型见 [paper-zh.tex:70](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:70)。
- Concern：目前主要是单一5 m/s稳态、k-\(\epsilon\) CFD和简化能量模型。缺少网格无关性、CFD收敛、实验/高保真数据校准，以及无人机转弯半径、速度、加速度和控制可跟踪性验证。
- Resolution test：至少补充多风速/多风向敏感性、CFD网格无关性、能量模型参数来源，并在真实飞行或高保真六自由度仿真中验证若干路径。

### Nature-style criteria

原创性中等，工程意义明确，技术可靠性目前受教师定义和消融不足限制；跨学科影响尚未建立。

---

## Reviewer 2：创新性与意义侧重

### Overall assessment

真正有价值的创新不是单独的能量公式或B样条，而是“局部三维风场特征学习 + 多尺度树冠采样 + 批量候选复用”的实时近教师规划框架。但现稿没有准确呈现这一最新贡献。

### Major strengths

- 82,001参数模型确实轻量。
- 3D局部风场特征避免了直接编码完整 \(100^3\) 状态空间。
- 最新结果形成了较好的Pareto点：接近教师能耗，但计算成本大幅降低。

### Major concerns

**Concern ID: R2-M1**

- Axis：originality
- Claim pointer：论文提出“三项集成创新”。
- Evidence pointer：[paper-zh.tex:31](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:31)、[paper-zh.tex:203](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:203)。
- Concern：风能代价、PatchCNN和B样条分别都有较强的既有方法基础；B样条只用于教师标签精调，并不是在线CNN-RRT*规划器的核心阶段。将其作为第三项算法创新容易被认为贡献包装过度。
- Resolution test：把贡献重组为：

  1. CFD风场条件下的局部3D学习采样表示；
  2. 目标导向多尺度树冠—CNN候选队列机制；
  3. 接近能量教师但显著降低规划时间的系统级验证。

B样条降为数据生成/标签质量控制方法。

**Concern ID: R2-M2**

- Axis：data independence
- Claim pointer：论文声称在保留测试集上获得可泛化改善。
- Evidence pointer：数据验证地图由末尾20%地图产生，[generate_dataset_3d.py:273](/D:/UAV/PathPlanning-2/3D/generate_dataset_3d.py:273)；benchmark默认读取排序后的前若干地图，[benchmark_rrt_vs_cnn.py](/D:/UAV/PathPlanning-2/3D/benchmark_rrt_vs_cnn.py)。
- Concern：若模型使用前40张地图训练，而benchmark默认测试前10张地图，则存在地图级训练—测试重叠。模型名 `all_p9` 还暗示可能使用全部地图训练。此外，训练场景只保留教师比普通A*节能至少10%的案例，构成性能富集选择。
- Resolution test：建立不可交叉的 `train_maps/val_maps/test_maps` 清单；最终测试地图不能参与训练、阈值筛选或模型选择。另在未经10%改善筛选的自然场景分布上测试。

**Concern ID: R2-M3**

- Axis：significance
- Claim pointer：方法产生“显著且可泛化”的改进。
- Evidence pointer：[paper-zh.tex:203](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:203)。
- Concern：当前环境由矩形建筑、单入口风速和同一CFD配置生成。它证明的是受控合成城市布局上的泛化，而非真实城市、不同风况或不同CFD域上的广泛泛化。
- Resolution test：增加未见建筑分布、不同障碍密度、不同风速/方向、不同湍流配置以及至少一个真实城市几何。否则将结论限定为“在所测试的稳态CFD城市布局上”。

### Nature-style criteria

专业领域内有清晰价值，但目前更接近有竞争力的工程算法整合，而非具有广泛、深远影响的基础性突破。

---

## Reviewer 3：论文一致性与可复现性侧重

### Overall assessment

目前最大的投稿障碍不是结果不够好，而是论文描述的算法已经不是产生最新结果的算法。

### Major strengths

- 方法链条可以用较清晰的示意图向非专业读者解释。
- 新benchmark的统计结构比原稿15组、取最优值的报告方式明显更可靠。
- 代码具备种子、运行级记录和地图分层统计基础。

### Major concerns

**Concern ID: R3-M1**

- Axis：reproducibility
- Claim pointer：论文方法使用80% CNN、50候选、随机树节点高斯采样。
- Evidence pointer：[paper-zh.tex:104](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:104)；当前实现见 [rrt_star_cnn_3d.py:53](/D:/UAV/PathPlanning-2/python_motion_planning-2.0/src/python_motion_planning/path_planner/sample_search/rrt_star_cnn_3d.py:53)。
- Concern：当前代码实际采用5%目标采样、60% CNN、20%树冠采样、15%全局采样、30候选、Top-6队列、多尺度椭球和100步停滞逃逸。现有伪代码、方法、讨论和复杂度分析全部过时。
- Resolution test：完全重写方法集成、伪代码、参数表和复杂度分析，并以当前代码重新跑全部论文实验。

**Concern ID: R3-M2**

- Axis：statistical rigor
- Claim pointer：原稿以15对起终点、每对3次、取最优能耗作为主要证据。
- Evidence pointer：[paper-zh.tex:153](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:153)、[paper-zh.tex:182](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:182)。
- Concern：取最低能耗运行及其时间会产生选择偏差；15个场景不足以支撑“一致、显著、可泛化”。最新50组结果尚未同步到论文，也尚未展示置信区间和校正检验。
- Resolution test：采用当前新benchmark重新运行预先固定的测试集和种子，报告地图为独立单位的95% CI、效应量、Holm校正检验、失败案例和运行级分布。

**Concern ID: R3-M3**

- Axis：writing clarity / source integrity
- Claim pointer：稿件将现有结果、旧算法参数和未充分验证的机制解释写成确定性结论。
- Evidence pointer：讨论中的感受野机制解释见 [paper-zh.tex:197](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:197)；参考文献中仍有占位条目见 [paper-zh.tex:210](/D:/UAV/PathPlanning-2/paper/paper-zh.tex:210)。
- Concern：15×15模型效果更好被归因于“更丰富的边代价特征”，但没有消融或可解释性证据；参考文献仍包含 `Author 3, Journal` 占位项。非专业读者也难以分辨教师、CNN标签、在线规划和B样条之间的关系。
- Resolution test：删除未经验证的机制性解释或增加特征/感受野消融；逐条核验参考文献；增加一张完整流程图，区分离线训练和在线规划。

### Nature-style criteria

可读性和可复现性目前不足以支撑直接投稿，但这些问题主要是可修复的论文—代码同步与实验报告问题。

---

## Cross-review synthesis

### Consensus strengths

- 工程问题明确：复杂风场下兼顾能耗与规划速度。
- 最新50组结果强于原稿结果，尤其是CNN-RRT*接近教师能耗但快约10倍。
- 轻量3D PatchCNN与采样规划结合具有专业领域发表价值。
- 当前benchmark已经具备形成可靠论文主表的基础。

### Consensus technical risks

1. A*教师启发式可采纳性可能不成立，必须首先修正。
2. CNN效果与混合能量代价、多尺度树冠采样、候选队列相互混杂，必须消融。
3. 训练地图与benchmark地图可能重叠，当前“保留测试/可泛化”主张不安全。
4. 论文描述严重落后于当前代码和最新50组结果。
5. 物理验证局限于稳态合成CFD与简化能量模型。

### Broad-interest / significance readout

- 对专业UAV、机器人规划、风场感知导航领域：经过大修后，贡献足以支撑投稿。
- 对高影响力综合期刊：目前缺少真实物理验证、跨环境普适性和足够基础性的科学结论。
- 最合理的论文定位是“面向稳态城市CFD风场的近教师、低延迟学习增强采样规划框架”，而不是泛化到真实城市自主飞行的普遍方法。

### 投稿前优先级

- P0：修正教师启发式及重新生成/验证教师数据。
- P0：建立严格地图级独立测试集。
- P0：同步当前算法、伪代码和全部结果。
- P1：完成代价模型、树冠采样、CNN、队列、停滞逃逸的逐项消融。
- P1：补充多风况、CFD可信度和动力学可执行性验证。
- P1：使用新benchmark形成主表、置信区间、效应量和失败分析。
- P2：重新定位B样条贡献并清理参考文献。

## Risk / unsupported claims

当前不宜继续使用以下未经修正的表述：

- “A*教师启发式可采纳且一致”；
- “CNN导致15.2%能耗下降”；
- “显著且一致地改进”；
- “可泛化到复杂城市风场”；
- “B样条是在线CNN-RRT*的核心创新”；
- “A*教师代表能量全局最优”。

结论：项目的创新点能够支撑一篇专业领域论文，但必须经过一次实质性大修，而不是只更新结果表。最关键的是先解决教师正确性、测试集独立性和消融归因；这三项如果不解决，漂亮的50组均值仍可能被审稿人认为证据链不成立。

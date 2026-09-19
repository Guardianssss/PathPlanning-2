# 对比基线名称、正式引用和年份补充

本记录接续 reference-audit-2026-09-16.md；当前参考文献为 20 条，旧报告的 18 条与编号只描述上一版。

## 正式文献

- [13] M. Feng, S. Li, and X. Yin, “RRT*former: Environment-aware sampling-based motion planning using Transformer,” IROS 2025, pp. 12681–12688. DOI: https://doi.org/10.1109/IROS60139.2025.11247457 。正式会议论文替代软件仓库条目；GitHub 实现来源仍可从论文找到。
- [17] P. E. Hart, N. J. Nilsson, and B. Raphael, “A formal basis for the heuristic determination of minimum cost paths,” IEEE Trans. Syst. Sci. Cybern., vol. SSC-4, no. 2, pp. 100–107, 1968. DOI: https://doi.org/10.1109/TSSC.1968.300136 。Energy A* 明确为本文能耗代价改编。
- [19] I. Ko, B. Kim, and F. C. Park, “Randomized path planning on vector fields,” Int. J. Robot. Res., vol. 33, no. 13, pp. 1664–1682, 2014. DOI: https://doi.org/10.1177/0278364914545812 。原算法名为 VF-RRT，不是 VF-RRT*。

三条新增/替换书目均核对 Crossref，记录位于 qa/baseline-reference-metadata.json；并对照 IEEE Xplore、SAGE 出版页和 Stanford 作者保存的 A* 原文：https://ai.stanford.edu/~nilsson/OnlinePubs-Nils/PublishedPapers/astar.pdf 。

## 名称和实验解释

| 原显示名称 | 当前名称 | 来源年份 | 实现边界 |
|---|---|---|---|
| NRRT*-3D | NIRRT*† | 2024 | 来自官方 NIRRT* 仓库的 PointNet++ 预测器；项目包装器使用全局自由空间点云，没有原论文完整的椭球细化。正文明确指出这一点。 |
| Energy-Goal VFRRT | VF-RRT† | 2014 | 以向量场规划为思想来源的自建 RRT* 对照；固定目标/风/净空混合取代原文 upstream 驱动扩展。不能视为原论文逐项复现。 |
| RRT*former-3D | RRT*former† | 2025 | 项目三维适配，共享训练划分和教师。 |

表 1 新增 Year 列，每项外部基线直接附引用；年份是所引基础论文的出版年份，不是项目适配年份。Wind-Cone-RRT* 标 2026（OCRRT* 正式卷年份），Energy A* 标 1968（A* 原文），本文方法标 Ours。消融表是本文模块控制，不虚构外部发表年份。

VF-RRT 同步更新正文、表格、收敛图和作图脚本；保留实验内部键和全部数值。仅运行 convergence()，未覆盖用户指定的图 1。

实现核查位置：3D/external/nirrt_star/project_nrrt_star_3d.py 和 python_motion_planning-2.0/src/python_motion_planning/path_planner/sample_search/rrt_star_p0_3d.py。

## 最终检查

编译、引用顺序、20 条全部实际引用、表中年份和引用键对应关系检查通过。五页 PDF 逐页目视检查完成；正文四页，文献第五页；无 Overfull 或未定义引用，字体全嵌入，gao.pdf 与 icassp.pdf 相同。长稿与实验代码未改动。

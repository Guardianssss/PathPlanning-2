# ICASSP 文献扩充与 IEEE 著录核查（2026-09-16）

## 结果

参考文献由 12 条增至 18 条，新增 6 条均来自 `paper/main.tex` 的参考文献。MDPI 长稿未修改。正文保持四页，第五页仅参考文献；模板、字号、图表与实验数值保持不变。

## 新增文献与正文位置

| 新编号 | 文献 | 引用用途 |
|---|---|---|
| [5] | Bi-APF-RRT*, Drones 2024 | 引言：势场与双向树生长 |
| [6] | FC-RRT*, ISPRS IJGI 2022 | 引言：飞行代价与约束参与扩展和父节点更新 |
| [9] | Wind field-perception hybrid, Algorithms 2026 | 引言：强风环境下的风场感知优化 |
| [11] | MPN-RRT*, Sensors 2025 | 引言：城市切片地图上的学习引导 |
| [16] | Zeng and Zhang, IEEE TWC 2017 | 方法：立方速度项为寄生功率，本文省略更完整模型的诱导功率和加速度项 |
| [18] | Arslan and Tsiotras, ICRA 2013 | 结果：补齐图 2 中 RRT# 基线出处 |

## 格式依据与修正

依据用户指定的 [IEEE Citation Guidelines](https://ieee-dataport.org/sites/default/files/analysis/27/IEEE%20Citation%20Guidelines.pdf)，已读取本地保存的原 PDF（qa/ieee-citation-guidelines.pdf）；网络工具对该地址受 robots 限制。文章编号用 Art. no.，参照 [IEEE Reference Guide](https://journals.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/7/IEEE_Reference_Guide.pdf) 的文章编号体例。

- 作者采用名前缩写、姓在后；文章/会议论文标题加引号；期刊和论文集名称斜体。
- 按首次引用顺序编号，重复引用保持原编号；18 条均在正文实际引用，无未定义引用，无仅列出未引用条目。
- 连续页码用 pp. 和页码范围；8 条文章编号均用 Art. no.，没有把单个编号写成 pp.。
- 补齐期号：[3] 30(7)、[4] 34(4)、[14] 9(1)、[15] 15(1)，以及新增期刊条目的期号。
- [7] 补齐论文集编辑，改为“书名、编辑、出版地：出版社、年份、页码”顺序。官方 IEEEbib.bst 未修改；该条用显式 @misc 字段兼容旧样式。
- [13] 软件仓库作者用可核实的 GitHub 所有者标识 fengmingyang666，替换无明确署名依据的 RRT*former contributors；保留软件资源类型、URL 和访问日期。未将其冒充正式会议论文。
- [1] 补充 [Online]. Available；研讨会信息由作者履历和论文首页交叉核实，不编造页码或 DOI。
- [18] 长稿页码 2413--2420 与正式 DOI 元数据不符，采用 Crossref 与第一作者主页一致的 2421--2428。
- 保留此前已更正的 [15] 作者 Qi, Jiang, Huang, Yang, Wang, Xu，不沿用长稿错误的合作者列表。
- [8] 的 DOI 含 2025，但正式卷 343 为 2026，按正式卷年份著录。
- DOI 保存在 .bib 和核查记录中，官方旧样式不会打印所有 DOI；用户示例不要求每项显示 DOI。
- 参考文献按模板双栏、悬挂缩进排版，各条目不跨栏续接；超链接无可见边框。

## 逐条书目信息核查

16 条 DOI 论文逐项对照 Crossref 的作者及顺序、题名、出版物、年、卷期与页码/文章编号。下表明确区分单源字段核查与额外交叉来源，不将所有条目表述为多源独立一致。

| 编号 | BibTeX 键 | 核实的卷期/页码或编号 | 主核查来源 |
|---|---|---|
| [1] | `ref_crossscale` | ICLR workshop, 2026；无固定页码 | [论文首页](https://openreview.net/pdf?id=ibCtuKVezf)、[作者履历](https://fuyuanlyu.github.io/assets/pdf/CV_Fuyuan_Lyu.pdf) |
| [2] | `ref_wind_triangle` | 13 / no. 3 / e0194690 | [Crossref](https://api.crossref.org/works/10.1371/journal.pone.0194690) |
| [3] | `ref4` | 30 / no. 7 / 846-894 | [Crossref](https://api.crossref.org/works/10.1177/0278364911406761) |
| [4] | `ref5` | 34 / no. 4 / 966-984 | [Crossref](https://api.crossref.org/works/10.1109/tro.2018.2830331) |
| [5] | `ref_biapf` | 8 / no. 12 / 760 | [Crossref](https://api.crossref.org/works/10.3390/drones8120760) |
| [6] | `ref_fcrrt` | 11 / no. 2 / 112 | [Crossref](https://api.crossref.org/works/10.3390/ijgi11020112) |
| [7] | `ref_rrtline` | 350-357 | [Crossref](https://api.crossref.org/works/10.1007/978-3-031-32606-6_41) |
| [8] | `ref_ocr` | 343 / 123403 | [Crossref](https://api.crossref.org/works/10.1016/j.oceaneng.2025.123403) |
| [9] | `ref_bacs` | 19 / no. 2 / 97 | [Crossref](https://api.crossref.org/works/10.3390/a19020097) |
| [10] | `ref_neur` | 7087-7094 | [Crossref](https://api.crossref.org/works/10.1109/icra.2018.8460730) |
| [11] | `ref_mpnrrt` | 25 / no. 13 / 4142 | [Crossref](https://api.crossref.org/works/10.3390/s25134142) |
| [12] | `ref_nirrt` | 8742-8748 | [Crossref](https://api.crossref.org/works/10.1109/icra57147.2024.10611099) |
| [13] | `ref_rrtformer_repo` | 软件仓库，2025；访问 2026-09-16 | [GitHub](https://github.com/fengmingyang666/RRTformer) |
| [14] | `ref_drone_drag_energy` | 9 / no. 1 / 409 | [Crossref](https://api.crossref.org/works/10.1038/s41467-017-02411-5) |
| [15] | `ref_climb_energy` | 15 / no. 1 / 14755 | [Crossref](https://api.crossref.org/works/10.1038/s41598-025-99001-z) |
| [16] | `ref_fixedwing_energy` | 16 / no. 6 / 3747-3760 | [Crossref](https://api.crossref.org/works/10.1109/twc.2017.2688328) |
| [17] | `ref_rrt_connect` | 2 / 995-1001 | [Crossref](https://api.crossref.org/works/10.1109/robot.2000.844730) |
| [18] | `ref_rrt_sharp` | 2421-2428 | [Crossref](https://api.crossref.org/works/10.1109/icra.2013.6630906) |

补充交叉证据：[RRT# 第一作者主页](https://arslan.ai/publications/)、[RAAD 出版方书目及第 3 页目录](https://link.springer.com/book/10.1007/978-3-031-32606-6?page=3)、[NIRRT* 作者预印本](https://arxiv.org/abs/2309.14595)、[Zeng/Zhang 作者全文及能耗附录](https://arxiv.org/html/1608.01828v1)、[FC-RRT* 出版方](https://www.mdpi.com/2220-9964/11/2/112)。新增 MDPI 文献的引用范围经注册摘要或出版方正文核对。

## 验证与范围

LaTeX/BibTeX 全流程构建成功；五页 PDF 已逐页渲染并目视检查。自动检查全部通过：四页技术内容加一页文献、无 Overfull、无未解析引用、全字体嵌入、图中文字至少 9 pt、投稿副本与主 PDF 字节一致。参考文献页无条目跨栏。

核查原始记录：`qa/all-reference-metadata.json`；排版检查：`qa/verification.json`。本次是书目字段、引用位置与呈现核查，不等同于对所有参考论文研究结论的独立复现。

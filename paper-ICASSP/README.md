# ICASSP 精简稿

交付文件：`icassp.tex`、`icassp.pdf`；投稿使用同内容副本 `gao.pdf`。采用所提供 `Template.tex` 的 article/spconf 排版体系；原模板、`spconf.sty`、`IEEEbib.bst` 均未修改，`paper/main.tex` 长稿保持原样。

## 内容与页数

- 第 1–4 页：摘要、引言、方法、实验、结论。摘要 133 词，正文 10 pt，标题 14 pt。
- 第 5 页：20 条参考文献，双栏平衡，无附录或技术正文。
- 两幅图：离线训练与在线规划概览、固定预算收敛图。PDF 为矢量图，宽度分别为 178 mm 和 86 mm，图中文字为 9.2 pt。
- 两张表：8 行主实验（含离散 Energy A* 参照）、7 行消融与对照。
- 四个核心公式：风场能耗、训练损失、多尺度采样、父节点选择。

短稿聚焦局部 CNN 表征与前沿候选机制，保留有向能量连接、数据划分、统计协议和模型适用范围。详细网络表、冗长算法说明、全部基线/分层结果及附录未整体搬入短稿。

## 数据来源与统计口径

表格直接引用 `../paper/generated/results-zh.tex` 中已冻结的结果宏。主实验 WING-RRT* 时间 2.41 s，消融完整模型时间 2.88 s，未混用不同协议。配对改善率沿用原始九比较的 Holm 校正口径，没有因展示行数减少而重新降低校正范围。

`generate_assets.py` 从 `../3D/benchmark_results/paper_final_2026` 和原论文 `result_cohorts.py` 读取既有数据。收敛曲线采用每种方法在三个预算均成功的固定运行集合；样本数和 30 个几何簇写入图注，逐点数据与区间见 `figures/convergence-source.csv`。没有新增规划实验或生成实验结果。

参考文献从原稿所引文献中筛选并转为 BibTeX；2026-09-15 已核实并修正 [2]、[6]、[10]、[11] 的选定字段及 [9] 在线信息，详见 `format-fixes-2026-09-15.md`；其余条目未开展完整外部审计。

## 构建与检查

在仓库根目录运行：

```powershell
python paper-ICASSP/build_paper.py
python paper-ICASSP/verify_paper.py
```

构建需要 TeX Live（pdflatex、bibtex）。QA 脚本需要 PyMuPDF。只有需重新生成图时才运行 `python paper-ICASSP/generate_assets.py`，需要原始实验数据和 NumPy、pandas、matplotlib。

本次最终编译和逐页目视检查完成：5 页、正文与参考文献边界正确；无溢出框、无未解析引用；所有字体已嵌入，无 Type 3 字体；图中文字不少于 9 pt，未通过缩小正文字号或改变页边距压缩篇幅。数学上下标使用模板默认字号。日志保留 2 条轻微 Underfull 提示，检查未发现遮挡、裁切或越界。

机器检查结果见 `qa/verification.json`，逐页预览见 `qa/page-1.png` 至 `qa/page-5.png`。本地 QA 不等同于会议投稿系统的 PDF 验证。

格式依据：用户提供的模板，以及 [ICASSP 2027 Author Guidelines](https://2027.ieeeicassp.org/author-guidelines/) 和 [Author Kit](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php)。


2026-09-15 图 1 更新：使用用户提供的 `figures/f1.pdf`，按 (a) 多尺度采样、(b) CNN 感知、(c) 路径生成同步题注与正文。`prepare_f1.py` 将本地 Times New Roman 字体嵌入到 `figures/f1-embedded.pdf`，保留原图绘制内容；LaTeX 裁去外围空白后按 178 mm 放置，图内文字约 9.03 pt。原始 f1.pdf 未改动。图 2 仍为 convergence.pdf。

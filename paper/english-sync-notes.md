# 中英文论文同步说明

同步日期：2026-09-12。

以当前 `paper-zh.tex` 为内容基准，将标题、摘要、关键词、正文、算法、表格、图注、结论、附录、作者贡献和声明完整翻译至 `main.tex`。英文稿保留 MDPI 模板，正文结构跟随中文版；中文版及其实验数据未修改。

## 主要变更

- 独立同步问题建模，保留代理能耗模型、方向性、地速下限及适用边界。
- 更新方法为目标条件支路与中心–上下文融合结构，网络参数量为 84,193。
- 同步最新首次解、固定预算、采样对比、分层、能耗分解、消融和比例敏感性实验。
- 复用 `generated/results-zh.tex` 中的数值宏；文件名中的 `zh` 不影响英文稿使用。
- 新增 `generated/sampling-comparison-table-en.tex`，数值单元格与中文版逐项相同。
- 将 `generate_algorithm_path_comparison.draw` 扩展为支持 `language='en'`，英文图保存至 `figures/generated/algorithm_path_comparison/en/`。默认中文行为和命令行参数不变；本次仅使用已保存路径重绘标签，未重跑规划实验或改写原始数据。
- 其他引用图经检查已含英文标签，直接复用，包括文件名含 `_zh` 的结果图。
- 同步作者、单位、邮箱和 ORCID；删除旧模板虚构的收稿、修订、录用和出版日期。英文姓名采用常规拼音写法 Delong Gao、Erdong Yuan。
- 调整英文表格宽度、算法浮动位置、附录编号和一处强制分页，使英文正文适应 MDPI 模板。

## 术语

| 中文 | 英文 |
|---|---|
| 风场感知 | wind-aware |
| 代理能耗 | surrogate energy / surrogate energy cost |
| 模型能耗 | modeled energy |
| 目标条件化 | goal-conditioned |
| 中心–上下文融合 | center–context fusion |
| 树冠锚定 | frontier-anchored（正文说明以叶节点近似搜索前沿） |
| 候选请求位置 | candidate request location |
| 有向能耗父节点选择 | directed energy-based parent selection |
| 候选复用 | candidate reuse |

## 验证结果

- 65 个源文件标签一一对应；英文标签去除 `_cn` 后缀并同步全部引用。
- 41 处引用调用、36 条参考文献条目一致，参考文献正文逐字保留。
- 338 次结果宏调用一致；14 组陈列公式内容一致。
- 主文表格数值单元格及新增采样对比表的 9 行数值一致。
- 英文正文、英文表格和 PDF 提取文本中无中文残留；所有交叉引用目标、图片依赖存在。
- 连续三次 pdfLaTeX 编译成功，最终 PDF 共 24 页；无未定义引用、缺图、Overfull/Underfull 警告。已检查全稿页面缩略图及关键表格、算法、附录页面。
- 模板仍提示未指定具体期刊，以及重复加载 xcolor 的选项提示；均不影响编译。未自行指定投稿期刊。

以上为翻译一致性与排版检查，不等同于对实验实现或参考文献真实性的重新审计。机器可读核对结果见 `english-sync-verification.json`。

## 保留并提示的源稿问题

1. 中文摘要末句泛称“更低的规划时间开销”，但结果宏显示相对标准 RRT* 时间增加 19.1%，相对 RRT*former-3D 增加 4.8%；相对 NRRT*-3D 则减少 25.7%。英文忠实保留摘要原意，建议后续中英文一起限定比较对象。
2. 中文稿仅提供第一作者邮箱，未提供通讯作者邮箱；英文仅注明通讯作者 Erdong Yuan，未补造邮箱。投稿前还需核实作者惯用英文署名及单位正式英文名称。
3. 现有示意图中的 “Energy-A Teacher Path” 标签缺少 A* 的星号。本次保留原图；正文与图注按 A* 翻译。

## 重新生成

在 `paper` 目录执行以下命令，必要时重复至交叉引用稳定：

```powershell
pdflatex -interaction=nonstopmode -halt-on-error -synctex=1 main.tex
```

在仓库根目录重新导出英文路径对比图：

```powershell
python -c "import sys; sys.path.insert(0,'paper/scripts'); import generate_algorithm_path_comparison as g; g.draw(compact_only=True, language='en')"
```

若后续重新生成中文采样对比表，应同时更新其英文对应文件并再次核对数值。共享结果宏会直接供两份稿件使用。

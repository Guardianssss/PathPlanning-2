# 格式问题修正记录（2026-09-15）

本记录更新 2026-09-14 审查报告中的对应问题状态。正文和实验数据未改动。

- [2]、[6]、[10]、[11] 已删除错误的 `pages` 字段，以兼容原版 IEEEbib.bst 的 `note={Art. no. ...}` 输出文章编号；[2] 补充期号 3。
- [6] 补齐六位作者；[11] 根据出版方与 Crossref 更正为 Y. Qi, H. Jiang, G. Huang, L. Yang, F. Wang, Y. Xu。原有后五位作者与该论文不匹配。
- [9] 仓库可访问；补齐实际访问日期 Sep. 15, 2026 和 `[Online]. Available:`，保留软件仓库作为所引对象。
- 已设置 `hidelinks`，所有 24 个链接的边框宽度为 0，保留点击功能；补齐 PDF 标题和作者元数据。
- 标题固定分为两行，第二行完整显示 FOR 3D UAV PATH PLANNING，仍为 14 pt。
- 参考文献禁止在条目内部跨栏拆分；[7] 现完整位于右栏，末页两栏高度接近。
- 构建脚本每次生成内容一致的 `icassp.pdf` 和投稿副本 `gao.pdf`。

核验依据：

| 文献 | DOI / 来源 | 确认结果 |
|---|---|---|
| [2] | https://doi.org/10.1371/journal.pone.0194690 | PLOS 与 Crossref：13(3)，2018，e0194690 |
| [6] | https://doi.org/10.1016/j.oceaneng.2025.123403 | Crossref：343，2026，article-number=123403，六位作者；DOI 中 2025 不替代卷年 2026 |
| [10] | https://doi.org/10.1038/s41467-017-02411-5 | Nature 与 Crossref：9，2018，article-number=409 |
| [11] | https://doi.org/10.1038/s41598-025-99001-z | Nature 与 Crossref：15，2025，article-number=14755，核对作者顺序 |
| [9] | https://github.com/fengmingyang666/RRTformer | 原软件仓库在线访问成功 |

Crossref 记录保存在 `qa/reference-fixes-crossref.json`。最初的 429 限流已通过后续成功查询解决。未对其余参考文献开展完整书目审计。

最终检查：四页正文加一页参考文献；无 Overfull、无未解析引用；全部字体嵌入；四个 Art. no. 标签正确；无可见链接边框；投稿副本与构建 PDF 字节一致。逐页检查图表和公式完整，源模板未修改。日志余下两条轻微 Underfull 不造成越界。

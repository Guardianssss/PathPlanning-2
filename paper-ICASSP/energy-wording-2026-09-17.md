# 能耗术语修订（ICASSP 与 MDPI）

| 使用位置 | 统一表达 |
|---|---|
| 摘要、结论和方法首次定义 | modeled energy |
| 后续方法与结果正文 | energy / energy cost |
| 可独立阅读的既有图轴与题注 | 保留 modeled energy |
| 功率公式 | aerodynamic power term |

两份英文稿均移除 surrogate / surrogate energy 表述，包括 MDPI 方法标题、算法输出和图注。明确 energy 指本文给定公式的模型值；保留阻力、正爬升及未计入项等数学假设。不新增实飞标定局限性段落，并移除此前相关重复说明及标定未来工作表述。

ICASSP 摘要中遗留的 CNN-RRT* 同步为 WING-RRT*。所有实验数值宏、数学环境、引用顺序保持不变。

ICASSP 为四页正文加一页参考文献；MDPI 保持 24 页。两份编译均无 Overfull 和未解析引用，已渲染检查。MDPI 因 main.aux 无法写入，使用独立目录完成两轮编译后更新 paper/main.pdf。原英文同步报告保留为历史记录；本次修改的前后哈希与内容检查见 qa/energy-terminology-2026-09-17.json。

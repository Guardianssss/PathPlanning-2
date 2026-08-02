# CFD 批量工况与质量控制

## 1. 几何分层

正式批次默认轮换 `sparse/normal/dense` 和 `low/mixed/high`，每个模型使用独立、可复现的子种子：

```powershell
python 3D/batch_generate_geometry.py --count 90 --seed 42
```

文件名直接包含密度标签，例如 `building_sparse_0000.dsco`、`building_normal_0001.dsco`、`building_dense_0002.dsco`。每个 `.dsco` 都有同名 JSON，批次索引为 `geometry_manifest.json`。JSON 保存实际建筑数量、平面面积率、高度统计、最小间距、种子和文件 SHA-256。生成不完整或布尔操作失败会让该模型失败，不再静默接受。

网格时必须按 JSON 中的 `boundary_naming_contract` 创建命名面。多风向不能只改变入口速度分量：每个方向必须使用真实的上游面和下游面，并保持对应面为 `velocity-inlet` 和 `pressure-outlet`。若同一网格无法同时保存这些类型，应为每个方向另存一份网格，并为该批次提供相应 zone map。

## 2. 工况矩阵

旧网格只有 `inlet/outlet` 时，可先运行 +Z、三档风速：

```powershell
python 3D/batch_run_fluent.py --mesh-family legacy --wind-speeds 2 5 8
```

`--wind-speeds` 表示参考高度处的风速，而不是整个入口的常数速度。默认入口采用城市地形幂律风廓线：

```text
U(y) = U_ref * (max(y, y_min) / y_ref)^alpha
y_ref = 10 m, y_min = 0.5 m, alpha = 0.22
```

例如需要 10 m 高度风速 5 m/s、指数 0.30：

```powershell
python 3D/batch_run_fluent.py --wind-speeds 5 `
  --reference-height 10 --power-law-exponent 0.30
```

默认边界命名和类型必须为：`inlet` = velocity-inlet、`outlet` = pressure-outlet、`symmetry` = 左右侧及天空、`wall` = 地面、`wall_buildings` = 建筑表面。脚本在求解前逐项验证，不匹配时终止该工况。

按文件名选择需要计算的 CFD 建筑环境：

```powershell
python 3D/batch_run_fluent.py --mesh-family sparse --wind-speeds 2 5 8
python 3D/batch_run_fluent.py --mesh-family normal --wind-speeds 2 5 8
python 3D/batch_run_fluent.py --mesh-family dense --wind-speeds 2 5 8
```

也可以一次选择多类。下面命令会对 sparse、normal、dense 的每个网格分别运行
2、5、8 m/s 三个参考风速工况：

```powershell
python 3D/batch_run_fluent.py --mesh-family sparse normal dense --wind-speeds 2 5 8
```

`legacy` 匹配 `building_0000.msh`，三种密度分别匹配
`building_sparse_0000.msh`、`building_normal_0000.msh` 和
`building_dense_0000.msh`；`all` 计算所有受支持名称。可用
`--start-index/--end-index` 限制编号，例如只测试前两个密集网格：

```powershell
python 3D/batch_run_fluent.py --mesh-family dense --start-index 0 --end-index 1 `
  --wind-speeds 5 --iterations 20
```

所有网格固定使用 `inlet/outlet/symmetry/wall/wall_buildings` 边界契约，
流向为入口面法向指向出口。不同物理风向应另行生成对应网格，不在本脚本中通过反转速度伪造。

先审查工况而不启动 Fluent（清单按选择写为
`case_manifest_legacy.json`、`case_manifest_sparse.json` 等，互不覆盖）：

```powershell
python 3D/batch_run_fluent.py --plan-only --wind-speeds 2 5 8
```

## 3. QC 输出与接受准则

每个工况写入 `results/qc/<case_id>.json`，包含：网格哈希与可获取的网格统计、边界清单和实际速度向量、湍流模型及参数、Fluent/PyFluent 版本、残差收敛历史、入口/出口质量流量、速度场完整性以及 case-data 存档。原始求解记录同时保存在 `results/transcripts/`。

默认接受准则为：

- 导出文件非空，至少有一行有效数据，六个坐标/速度字段全部为有限值；
- 残差监控数据能够从 Fluent 读取；
- continuity、三个速度分量、k 和 epsilon 的最终缩放残差均不高于 `1e-3`；
- 质量守恒相对误差不超过 1%；
- 上述任一数据无法取得时标记 `qc_failed`，不会假定通过。

不同 PyFluent/Fluent 版本无法提供的网格质量项保留为 `null`，不得人工填入猜测值。

20 次左右的快速运行通常只用于检查流程。需要保留未收敛的冒烟测试输出时可加
`--allow-unconverged`；正式批次不要使用该参数。残差阈值可通过
`--residual-threshold` 调整。

## 4. 网格无关性

对同一几何和工况至少制作粗/中/细三套网格，分别运行：

```powershell
python 3D/batch_run_fluent.py --mesh-dir 3D/fluent_batch/mesh_coarse `
  --output-dir 3D/fluent_batch/qc_coarse --mesh-level coarse --nominal-local-size 4
python 3D/batch_run_fluent.py --mesh-dir 3D/fluent_batch/mesh_medium `
  --output-dir 3D/fluent_batch/qc_medium --mesh-level medium --nominal-local-size 2
python 3D/batch_run_fluent.py --mesh-dir 3D/fluent_batch/mesh_fine `
  --output-dir 3D/fluent_batch/qc_fine --mesh-level fine --nominal-local-size 1
```

比较相同采样面上的平均速度、建筑尾流区速度和压降；生产网格应位于这些量随网格细化已基本稳定的区间。当前脚本负责保存比较所需的网格等级、尺寸、哈希和流场，不会用单一网格冒充“网格无关性结果”。

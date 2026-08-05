# Fluent 批量仿真操作指南

## 工作流程

```
┌─────────────────────────────────────────────────────────────┐
│  阶段 1: 自动生成几何 (已完成)                                │
│  输出：3D/fluent_batch/geometry/*.scdoc                      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  阶段 2: 手动设置边界 + 网格 (用户操作)                       │
│  输入：*.scdoc 文件                                           │
│  输出：*.msh.h5 文件 → 3D/fluent_batch/meshed/              │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  阶段 3: 自动仿真 + 导出 (程序自动化)                         │
│  输入：*.msh.h5 文件                                          │
│  输出：*.csv 速度场 → 3D/fluent_batch/results/              │
─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  阶段 4: 映射到 Grid (程序自动化)                             │
│  输入：*.csv 文件                                             │
│  输出：wind_3d.npy → 3D/fluent_batch/wind_fields/           │
└─────────────────────────────────────────────────────────────┘
```

---

## 阶段 2：手动操作指南

### 步骤 1: 打开几何文件

```
Fluent → File → Open → 选择 3D/fluent_batch/geometry/building_sparse_0000.dsco
```

### 步骤 2: 设置边界条件

在 **Boundary Conditions** 面板中:

| 边界名称 | 类型 | 设置 |
|---------|------|------|
| Inlet (-X 面) | velocity-inlet | Velocity Magnitude: **5 m/s** |
| Outlet (+X 面) | pressure-outlet | Gauge Pressure: **0 Pa** |
| Sides (Y 面) | wall | 默认 |
| Top (+Z 面) | wall 或 symmetry | 默认 |
| Bottom (-Z 面) | wall | 默认 |

### 步骤 3: 生成网格

```
Meshing → Generate Mesh
```

推荐设置:
- 网格尺寸：1-2m
- 边界层：可选

### 步骤 4: 保存网格文件

**关键！保存为 .msh.h5 格式**

```
File → Write → Mesh...
```

- **文件名**: 与几何同名，例如 `building_sparse_0000.msh.h5`
- **保存位置**: `3D/fluent_batch/meshed/`
- **格式**: Fluent Mesh (.msh.h5)

**重复以上步骤处理所有 .scdoc 文件**

---

## 阶段 3：自动仿真

```bash
python 3D/batch_run_fluent.py --mesh-dir 3D/fluent_batch/meshed/ --mesh-family normal
```

程序会自动:
1. 加载每个 .msh.h5 文件
2. 设置流模型 (k-epsilon)
3. 求解 100 迭代
4. 提取速度场
5. 导出 CSV 文件

输出: `3D/fluent_batch/results/building_*.csv`

---

## 阶段 4：映射到 Grid

```bash
python 3D/batch_map_to_grid_fast.py \
  --csv-dir 3D/fluent_batch/results \
  --mesh-family sparse normal dense \
  --wind-speeds 2 5 8 \
  --qc-policy velocity-usable \
  --method linear --workers 1
```

程序会自动:
1. 读取 CSV 速度场
2. 插值到 100×100×100 Grid
3. 保存为 .npy 文件

输出: `3D/fluent_batch/wind_fields/building_*.npy`

默认 Grid 使用半开区域 `X=[155,255)`、`Y=[0,100)`、`Z=[155,255)`，
坐标分别为 `155..254`、`0..99`、`155..254`，因此严格对应 1 m/格。

- `--method linear`：正式线性插值；同一建筑的不同风速复用空间权重。
- `--method idw --neighbors 4`：快速反距离加权，需先与 linear 做精度对比。
- `--qc-policy velocity-usable`：仅映射导出、质量守恒和三项速度残差通过的工况。
- `--skip-existing`：断点续跑，不重复生成已有 `.npy`。
- 默认保存 `float32 .npy`；需要 mask 和坐标时额外指定 `--save-npz`。
- 16 GB 内存运行 linear 时建议 `--workers 1`，不要同时构建多个 3D Delaunay。

### 可视化新版风场

程序会根据工况名自动从 `wind_fields` 选择风场，并从对应的
`geometry_sparse/normal/dense` 目录读取建筑元数据：

```bash
# 20 m 高度二维切片
python 3D/visualize_fluent_building_wind.py \
  --case building_sparse_0011__u8 --slice-z 20

# 三维箭头和建筑视图
python 3D/visualize_fluent_building_wind.py \
  --mesh-family sparse --index 11 --wind-speed 8

# 关闭风场箭头，只显示建筑和多算法规划路径
python 3D/visualize_fluent_building_wind.py \
  --case building_sparse_0011__u8 --no-wind \
  --planners astar energy_dijkstra rrt_star \
  --start 2 2 20 --goal 97 97 20

# 同时比较 A*、RRT* 和 CNN-RRT*，显示风场并保存截图
python 3D/visualize_fluent_building_wind.py \
  --case building_sparse_0011__u8 --show-wind \
  --planners astar rrt_star cnn_rrt_star \
  --screenshot output/path_comparison.png
```

离屏保存二维切片时增加 `--off-screen --slice-output output/slice.png`；
直接指定文件仍可使用 `--wind-npy <path>`。`--show-wind`/`--no-wind`控制
二维和三维风场箭头；`--planners`支持 `astar`、`energy_dijkstra`、
`rrt_star`、`cnn_rrt_star`，成功路径会以不同颜色叠加并在图例中显示能耗与耗时。
起终点使用 Grid 索引坐标；未指定时程序会自动选择一组可通行端点。
路径线宽、起终点球体和标题字号可分别通过 `--path-linewidth`、
`--point-size`、`--title-font-size` 调整，默认值为 3、10、10。
3D视图保留原始世界坐标刻度，不绘制完整立方体包围框；XY、XZ和YZ三个
坐标面采用不透明白色填充和10 m分辨率黑色网格。坐标轴字号可通过
`--axes-font-size` 调整。

### 制作三维训练数据集

`--num-maps`表示三类合计的几何模型数量，每个模型会保留全部指定风速；设置为0
表示使用所有完整模型。同一建筑的2/5/8 m/s工况使用相同起终点，并始终划入
相同的train、val或test集合。每个场景同时保存距离最短A*基线、相对节能率和
neutral/weak/strong质量标签。

```bash
# 当前只有稀疏风场时
python 3D/generate_dataset_3d.py \
  --mesh-family sparse --wind-speeds 2 5 8 \
  --qc-policy velocity-usable --require-complete-winds \
  --num-maps 0 --accepted-per-case 8 --max-tries-per-map 300 \
  --quality-policy stratified --quality-ratios 0.25 0.30 0.45 \
  --candidate-multiplier 2 \
  --validation-fraction 0.2 --test-fraction 0.2 \
  --workers 2 --seed 42 \
  --output datasets/scenarios_3d_sparse_u258_seed42

# 三类风场全部映射完成后
python 3D/generate_dataset_3d.py \
  --mesh-family sparse normal dense --wind-speeds 2 5 8 \
  --qc-policy velocity-usable --require-complete-winds \
  --num-maps 0 --accepted-per-case 8 --max-tries-per-map 300 \
  --quality-policy stratified --quality-ratios 0.25 0.30 0.45 \
  --candidate-multiplier 2 \
  --validation-fraction 0.2 --test-fraction 0.2 \
  --workers 2 --seed 42 \
  --output datasets/scenarios_3d_all_u258_seed42
```

`candidate-multiplier=1/2/3`分别表示每个建筑先计算8/16/24组配对候选；倍数越高，
质量比例越容易达到目标，但教师计算量近似同比增长。建议先用2；只做流程测试时使用
`--quality-policy annotate --candidate-multiplier 1`。中断后使用相同命令并增加
`--skip-existing`。16 GB内存建议最多使用2个教师进程；如果出现换页或内存不足，
改为 `--workers 1`。

场景生成后提取PatchCNN shard：

```bash
python 3D/extract_shards.py \
  --input datasets/scenarios_3d_all_u258_seed42/scenarios \
  --output datasets/shards_3d_all_u258_seed42 \
  --shard-size 3000 --patch-size 9 \
  --max-positives-per-scenario 128 --seed 42
```

输出目录中的`quality_distribution.json`按split、建筑密度和风速记录场景质量分布；
shard中的`quality_codes`及`extract_config.json`记录最终Patch级质量分布。
默认仅对训练集执行25%/30%/45%的质量分层，验证集和测试集保留自然分布；如需
三者全部分层，可增加`--no-quality-stratify-train-only`。

16 GB内存电脑训练时使用流式Shard加载：

```bash
python 3D/train_patch_cnn_3d.py \
  --dataset datasets/shards_3d_all_u258_quality_seed42 \
  --output models/patch_cnn_3d_u258_quality_p9_seed42.pt \
  --epochs 80 --batch-size 64 \
  --quality-ratios 0.25 0.30 0.45 \
  --loader-workers 0 --early-stop 15 --seed 42
```

该训练器一次只解压一个Shard；质量分层通过每个epoch轮换下采样完成，不复制Patch，
验证集仍按自然分布完整评估。

---

## 文件结构

```
3D/fluent_batch/
├── geometry/          # 阶段 1: 自动生成的 .scdoc 文件
│   ├── building_sparse_0000.dsco
│   ├── building_normal_0001.dsco
│   └── ...
├── meshed/            # 阶段 2: 手动保存的 .msh.h5 文件
│   ├── building_sparse_0000.msh.h5
│   ├── building_normal_0001.msh.h5
│   └── ...
├── results/           # 阶段 3: 自动导出的 CSV 文件
│   ├── building_sparse_0000__u5__dz.csv
│   ├── building_normal_0001__u5__dz.csv
│   └── ...
└── wind_fields/       # 阶段 4: 映射后的 .npy 文件
    ├── building_sparse_0000__u5__dz.npy
    ├── building_normal_0001__u5__dz.npy
    ── ...
```

---

## 快速命令

```bash
# 1. 生成几何 (30 个文件)
python 3D/batch_generate_geometry.py --count 30

# 2. 手动处理 (Fluent GUI)
#    打开每个 .scdoc → 设置边界 → 网格 → 保存为 .msh.h5

# 3. 批量仿真
python 3D/batch_run_fluent.py --mesh-dir 3D/fluent_batch/meshed/ --mesh-family all

# 4. 映射到 Grid
python 3D/batch_map_to_grid_fast.py --csv-dir 3D/fluent_batch/results/ --mesh-family sparse normal dense --wind-speeds 2 5 8 --qc-policy velocity-usable --method linear --workers 1
```

---

## 注意事项

1. **保存格式**: 必须保存为 `.msh.h5` (Fluent Mesh HDF5 格式)
2. **保存位置**: `3D/fluent_batch/meshed/` 文件夹
3. **文件命名**: 网格保持与 `.dsco` 相同的完整文件干，包括密度标签。
4. **入口风速**: 5 m/s (在边界条件中设置)
5. **出口压力**: 0 Pa (表压)

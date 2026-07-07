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
Fluent → File → Open → 选择 3D/fluent_batch/geometry/building_0000.scdoc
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

- **文件名**: `building_0000.msh.h5`
- **保存位置**: `3D/fluent_batch/meshed/`
- **格式**: Fluent Mesh (.msh.h5)

**重复以上步骤处理所有 .scdoc 文件**

---

## 阶段 3：自动仿真

```bash
python 3D/batch_run_fluent.py --mesh-dir 3D/fluent_batch/meshed/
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
python 3D/batch_map_to_grid.py --csv-dir 3D/fluent_batch/results/
```

程序会自动:
1. 读取 CSV 速度场
2. 插值到 100×100×100 Grid
3. 保存为 .npy 文件

输出: `3D/fluent_batch/wind_fields/building_*.npy`

---

## 文件结构

```
3D/fluent_batch/
├── geometry/          # 阶段 1: 自动生成的 .scdoc 文件
│   ├── building_0000.scdoc
│   ├── building_0001.scdoc
│   └── ...
├── meshed/            # 阶段 2: 手动保存的 .msh.h5 文件
│   ├── building_0000.msh.h5
│   ├── building_0001.msh.h5
│   └── ...
├── results/           # 阶段 3: 自动导出的 CSV 文件
│   ├── building_0000.csv
│   ├── building_0001.csv
│   └── ...
└── wind_fields/       # 阶段 4: 映射后的 .npy 文件
    ├── building_0000.npy
    ├── building_0001.npy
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
python 3D/batch_run_fluent.py --mesh-dir 3D/fluent_batch/meshed/

# 4. 映射到 Grid
python 3D/batch_map_to_grid.py --csv-dir 3D/fluent_batch/results/
```

---

## 注意事项

1. **保存格式**: 必须保存为 `.msh.h5` (Fluent Mesh HDF5 格式)
2. **保存位置**: `3D/fluent_batch/meshed/` 文件夹
3. **文件命名**: 保持与 .scdoc 相同的编号 (building_0000, building_0001, ...)
4. **入口风速**: 5 m/s (在边界条件中设置)
5. **出口压力**: 0 Pa (表压)

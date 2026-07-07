# AGENTS.md

> 最后验证：2026-06-25，基于 `git status` 和实际文件系统确认。

---

## 1. 项目概览

基于 `python_motion_planning-2.0` 的 UAV 路径规划实验仓库。研究重点：**复杂风场环境下的 2D/3D RRT\* 变体算法**（风场感知采样、CNN 引导采样、多目标路径规划）。

---

## 2. 运行方式

所有顶层脚本通过 `sys.path.insert` 加载 `python_motion_planning-2.0/src`，**无需 pip install**。修改 `src/` 下源码后直接生效。

地图脚本位于 `maps/2D/` 和 `maps/3D/`，通过 `importlib.util` 动态加载，同样不依赖安装。

---

## 3. 目录结构

### 3.1 实际存在的 demo 文件

| 文件 | 用途 |
|---|---|
| `demo-2D.py` | 2D 基础路径规划（12 种规划器） |
| `demo-3D.py` | 3D 基础路径规划（11 种规划器） |
| `demo-2D-wind.py` | 2D 风场感知 RRT*（完整可视化） |
| `demo-2D-wind-multi.py` | 2D 多目标风场感知 RRT*（贪心 TSP） |
| `demo-3D-wind.py` | 3D 风场感知 UAV RRT* |
| `demo-3D-wind-enhanced.py` | 3D 风场增强采样 RRT* |
| `demo_3d_wind_visual.py` | 3D 风场可视化 |
| `demo_generate_wind.py` | 风场生成演示 |
| `demo_lbm_map.py` | LBM 风场生成与可视化（一体式） |
| `demo_wind_multi_source.py` | 多源风场可视化 |
| `generate_2d_lbm_wind.py` | 2D LBM 风场数据生成（分离式） |
| `visualize_2d_wind.py` | 2D 风场可视化 + 路径规划（分离式） |

### 3.2 其他顶层脚本

| 文件 | 用途 |
|---|---|
| `astar_wind_teacher.py` | A* 风场教师脚本 |
| `generate_dataset_v10.py` | 数据集生成（v10） |
| `test_patchcnn.py` | PatchCNN 测试 |
| `wind_io.py` | 风场 I/O 工具 |

### 3.3 关键子目录

| 目录 | 说明 |
|---|---|
| `maps/2D/` | 2D 地图脚本（`map2D-1.py` ~ `map2D-7.py`） |
| `maps/3D/` | 3D 地图脚本（`map3D-1.py`、`map3D-cbd-1.py`、`map3D-complex-1.py`、`map3D-wind-1.py`） |
| `python_motion_planning-2.0/src/` | 底层规划库源码 |
| `scripts/` | CNN 数据生成与训练脚本 |
| `datasets/` | 训练数据集（已 gitignore） |
| `wind_data/` | 3D 风场数据文件（已 gitignore） |
| `wind_data_2d/` | 2D 风场数据文件（已 gitignore） |
| `models/` | 训练好的模型权重（.pt，未 gitignore） |
| `kms/` | 论文分析笔记（13 篇参考论文拆解） |
| `paper/` | LaTeX 论文源文件 |
| `pic/` | 论文插图、LaTeX 论文 `main.tex` |
| `_archive_demos/` | 归档的旧版 demo（12 个文件） |

---

## 4. 地图系统

所有地图统一暴露 `build_map()` 入口。

**2D 地图**（`maps/2D/`，均 100×100）：

| 文件 | 地图名 | 特点 |
|---|---|---|
| `map2D-1.py` | `map2D1` | 水平条状障碍 |
| `map2D-2.py` | `map2D2` | 密集随机矩形障碍（~78 个），主实验地图 |
| `map2D-3.py` | `map2D3` | 随机矩形障碍变体 |
| `map2D-4.py` | `map2D4` | 中心块 + 对角簇障碍（~62 个） |
| `map2D-5.py` | `map2D5` | 随机矩形障碍变体 |
| `map2D-6.py` | `map2D6` | 新增 2D 地图 |
| `map2D-7.py` | `map2D7` | 新增 2D 地图 |

**3D 地图**（`maps/3D/`）：

| 文件 | 地图名 | 大小 | 特点 |
|---|---|---|---|
| `map3D-1.py` | `map3D1` | 100³ | 双核城市，十字走廊 |
| `map3D-wind-1.py` | `map3DWind1` | 110×110×90 | 城市 + 3 层风场 |
| `map3D-complex-1.py` | `map3DComplex1` | 120×120×100 | 复杂城市 + 风险区 |
| `map3D-cbd-1.py` | `map3DCBD1` | 100³ | CBD 径向城市 + 3 层风场 |

**注意**：`demo-2D.py` 的 `MAP_FILES` 当前只注册了 `map2D1`~`map2D5`，`map2D6`/`map2D7` 存在但未在该 demo 中注册。新增地图时需在对应 demo 的 `MAP_FILES` 中注册。

---

## 5. 规划器继承体系

```
BasePathPlanner
  └─ RRT
      ├─ RRTConnect → RRTConnectTANGENT (2D) / RRTConnectTANGENT3D (3D)
      └─ RRTStar
          ├─ RRTStarTangent (2D) / RRTStarTangent3D (3D)
          ├─ UAVRRTStar3D (3D UAV 代价，使用 faiss)
          │   └─ RRTStarUAV3DWind (3D 风场)
          │       └─ RRTStarUAV3DWindEnhanced (+采样偏置+自适应+横向调整)
          └─ WindAwareRRTStar2D (2D 风场+NN)

独立包装器（非继承）：
  ComplexUAVRRTStar3D         — 多目标点路径复用
  WindAwareRRTStar2DMulti     — 2D 贪心 TSP
  RRTStarUAV3DWindMulti       — 3D 贪心 TSP
```

### `__init__.py` 导出

`sample_search/__init__.py` 仅导出 10 个模块：`rrt`、`rrt_star`、`rrt_star_uav3d`、`rrt_star_tangent`、`rrt_star_tangent3D`、`rrt_connect`、`rrt_connect_tangent`、`rrt_connect_tangent3D`、`rrt_star_2d_wind`、`rrt_star_2d_wind_multi`

**未导出**（demo 中用全路径导入）：`rrt_star_uav3d_wind`、`rrt_star_uav3d_wind_enhanced`、`rrt_star_uav3d_complex`、`rrt_star_uav3d_wind_multi`、`nn_sampling_patch`

---

## 6. 风场系统

2D 风场存在两套并行约定：

- **Grid 正式接口**：`set_dense_wind_2d()`、`wind_at_point()`、`average_wind_along_segment()`
- **脚本侧鸭子类型**：`wind2d_enabled`、`wind2d_base` 等字段挂在 Grid 对象上

3D 风场：`Grid.set_wind_field()` / `wind_at_point()` / `average_wind_along_segment()`

风场生成工具（`common/wind/corridor_wind.py`）：`generate_corridor_wind()`、`generate_multi_source_wind()`

---

## 7. PatchCNN 训练流程

```bash
# 正式管线（推荐）
python scripts/generate_sampling_patch_dataset.py -n 200 -o datasets/sampling_patch_v6
python scripts/train_patch_cnn.py -d datasets/sampling_patch_v6 -e 40 -o models/patch_cnn_v6.pt
```

数据集格式：`datasets/sampling_patch_v6/{train,val}/shard-*.npz`，含 `features: (N, C, 25, 25)` + `labels: (N,)`。

使用：`WindAwareRRTStar2D(..., use_nn_patch_sample=True, nn_patch_model_path="models/patch_cnn_v6.pt")`

---

## 8. 依赖

**核心**：`numpy`、`scipy`、`matplotlib`、`faiss-cpu`、`pyvista`、`pyvistaqt`

**CNN**：`torch`

**上游库额外**：`osqp`、`gymnasium`

---

## 9. `.gitignore`

忽略：`__pycache__/`、`*.py[cod]`、`.vendor_docx/`、`*.png`、`*.docx`、`datasets/`、`wind_data/`、`wind_data_2d/`

**注意**：`models/` 目录（.pt 文件）未 gitignore。

---

## 10. 开发规则

- **新增规划器**：改三处 — ① `sample_search/` 实现文件 ② `__init__.py` 导出 ③ demo 的 `PLANNER_REGISTRY`
- **新增地图**：保持 `build_map()` 入口，在对应 demo 的 `MAP_FILES` 注册
- **修改 CLI 参数/默认值**：同步更新 `README.md`
- **修改 `corridor_wind.py` 后**：清除 `__pycache__`
- **CLAUDE.md 与 AGENTS.md**：更新一份时考虑同步另一份
- **工作区状态**：操作前先 `git status`，不要假设文件处于已提交状态
- 多条实验线（2D 风场、3D 风场增强、NN 引导、LBM 流体）并行存在，改动前确认影响范围
- 部分旧 demo 已归档到 `_archive_demos/`，改动前确认是否有链路依赖

---

## 11. 快速导航

| 想了解 | 先看 |
|---|---|
| 2D 基础入口 | `demo-2D.py` |
| 2D 风场单目标/多目标 | `demo-2D-wind.py`、`demo-2D-wind-multi.py` |
| 3D UAV 主线 | `demo-3D.py`、`rrt_star_uav3d.py` |
| 3D 风场主线 | `demo-3D-wind.py`、`rrt_star_uav3d_wind.py` |
| 3D 风场增强 | `demo-3D-wind-enhanced.py`、`rrt_star_uav3d_wind_enhanced.py` |
| NN 引导采样 | `nn_sampling_patch.py` |
| 数据集与训练 | `scripts/generate_sampling_patch_dataset.py`、`scripts/train_patch_cnn.py` |
| LBM 风场 | `demo_lbm_map.py`、`demo_wind_multi_source.py` |
| 论文笔记 | `kms/` |
| LaTeX 论文 | `pic/main.tex` |

---

## 12. PyFluent CFD 集成（2026-07-03 验证）

### 12.1 环境配置

- **PyFluent 版本**: 0.40.1
- **Fluent 版本**: 26.1 (2026 R1)
- **安装**: `pip install ansys-fluent-core ansys-geometry-core`
- **许可证**: `ansyslmd` 服务运行在端口 1055

### 12.2 启动 Fluent

```python
import ansys.fluent.core as pyfluent

# Meshing 模式
meshing = pyfluent.launch_fluent(
    product_version='26.1',
    mode=pyfluent.FluentMode.MESHING,
    processor_count=2,
    cleanup_on_exit=False,
    start_timeout=180,
    cwd=work_dir,
)

# Solver 模式
solver = pyfluent.launch_fluent(
    product_version='26.1',
    mode=pyfluent.FluentMode.SOLVER,
    processor_count=2,
    start_timeout=180,
)
```

**常见错误**: 启动超时 → 清理残留进程 `taskkill /F /IM fluent.exe`

### 12.3 几何导入

```python
workflow = meshing.workflow
workflow.InitializeWorkflow(WorkflowType='Watertight Geometry')

import_geom = workflow.TaskObject['Import Geometry']
import_geom.Arguments.set_state({
    'FileName': geometry_path,
    'FileFormat': 'CAD',
    'ImportType': 'Single File',  # 关键参数！
    'LengthUnit': 'mm',  # Discovery 导出使用 mm
})
import_geom.Execute()
```

### 12.4 网格生成

```python
workflow.TaskObject['Add Local Sizing'].Execute()
workflow.TaskObject['Generate the Surface Mesh'].Execute()
workflow.TaskObject['Describe Geometry'].Execute()
workflow.TaskObject['Update Boundaries'].Execute()
workflow.TaskObject['Generate the Volume Mesh'].Execute()
```

### 12.5 边界条件设置

```python
solver = meshing.switch_to_solver()
solver.settings.setup.models.viscous.model = 'k-epsilon'

bc = solver.settings.setup.boundary_conditions
bc_state = bc.get_state()

# 入口速度
if 'velocity_inlet' in bc_state and bc_state['velocity_inlet']:
    inlet_name = list(bc_state['velocity_inlet'].keys())[0]
    bc.velocity_inlet[inlet_name].velocity_magnitude = 5.0  # m/s

# 出口压力
if 'pressure_outlet' in bc_state and bc_state['pressure_outlet']:
    outlet_name = list(bc_state['pressure_outlet'].keys())[0]
    bc.pressure_outlet[outlet_name].gauge_pressure = 0  # Pa (表压)
```

**关键**: 必须设置边界条件，否则速度场全为 0！

### 12.6 求解

```python
solver.settings.solution.initialization.hybrid_initialize()
solver.settings.solution.run_calculation.iterate(iter_count=100)
```

### 12.7 表面创建

```python
# 创建 Y=20m 平面
solver.results.surfaces.plane_surface.create(name="y-slice")
solver.results.surfaces.plane_surface["y-slice"].method = "zx-plane"
solver.results.surfaces.plane_surface["y-slice"].y = 20.0
```

### 12.8 数据导出（推荐方法）

```python
solver.settings.file.export.ascii(
    file_name="velocity.csv",
    surface_name_list=["y-slice"],
    quantities=["x-velocity", "y-velocity", "z-velocity",
                "x-coordinate", "y-coordinate", "z-coordinate"],
)
```

**注意**: 参数名是 `quantities`，不是 `cell_func_domain`！

### 12.9 场数据提取（备选方法）

```python
field_data = solver.fields.field_data

# 获取可用表面
surfaces = field_data.surfaces()

# 提取速度分量
vx_data = field_data.get_scalar_field_data("x-velocity", ["surface-name"])
vy_data = field_data.get_scalar_field_data("y-velocity", ["surface-name"])
vz_data = field_data.get_scalar_field_data("z-velocity", ["surface-name"])

# 处理数据
if isinstance(vx_data, dict) and "surface-name" in vx_data:
    vx = vx_data["surface-name"]
    vy = vy_data.get("surface-name", np.zeros_like(vx))
    vz = vz_data.get("surface-name", np.zeros_like(vx))
```

### 12.10 常见问题

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| 启动超时 | 残留进程 | `taskkill /F /IM fluent.exe` |
| 速度场为 0 | 未设置边界条件 | 设置入口速度和出口压力 |
| 导出失败 | 参数名错误 | 使用 `quantities` 而非 `cell_func_domain` |
| 平面表面无数据 | 表面未关联流场 | 使用 `get_scalar_field_data` 提取 |
| 导入几何失败 | ImportType 缺失 | 添加 `'ImportType': 'Single File'` |

### 12.11 完整示例

见 `3D/run_fluent_simple.py` 和 `3D/test_velocity_extraction.py`

### 12.12 替代方案：合成 CFD 风场

如果 Fluent 无法使用，可使用合成风场（已验证有效）：

```python
from fluent_cfd_wind import generate_synthetic_cfd_wind
wind_3d = generate_synthetic_cfd_wind(map_, wind_speed=5.0, wind_direction="x")
map_.set_dense_wind_3d(wind_3d)
```

特点：
- 包含 Venturi 加速、尾流减速、高度切变、上升气流
- 计算快速（<1 秒）
- 物理真实性约 60-80%（vs 真实 CFD 95%+）

---

**最后更新**: 2026-07-03

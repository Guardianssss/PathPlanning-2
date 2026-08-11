可以迁移，但不建议直接修改现有旧版 `CNNRRTStar2D`。当前二维实现与成熟三维算法在特征、能耗模型、候选队列和停止准则上并不一致。更稳妥的方案是新建一条“Fluent切片—二维教师—二维CNN—CNN-RRT*”完整链路，验证后再替换旧实现。

## 一、总体流程

```text
Fluent三维风场
    ↓ 固定物理高度切片、坐标/矢量转换
二维障碍栅格 + 平面风速(wx, wy)
    ↓
距离最短教师 + 能耗最优教师
    ↓
生成二维Patch样本和困难负样本
    ↓
训练二维PatchCNN
    ↓
CNN候选排序 + 前沿采样 + 候选队列
    ↓
二维能耗RRT*父节点选择、重连和目标连接
    ↓
首路径停止评测、消融和泛化实验
```

---

## 二、第一阶段：从Fluent三维场提取二维切片

### 1. 明确坐标关系

当前项目中的转换约定已经写在 [visualize_fluent_building_wind.py](D:/UAV/PathPlanning-2/3D/visualize_fluent_building_wind.py:358)：

\[
(X,Y,Z)_{\mathrm{Fluent}}
\rightarrow
(X,Z,Y)_{\mathrm{Grid}}
\]

\[
(v_x,v_y,v_z)_{\mathrm{Fluent}}
\rightarrow
(v_x,v_z,v_y)_{\mathrm{Grid}}
\]

也就是说：

- Fluent的 \(Y\) 是物理高度；
- Grid的 \(Z\) 是高度；
- 二维水平规划平面是Grid的 \(X-Y\) 平面；
- 二维平面风速为：

\[
w_x=v_x^{\mathrm{Fluent}},\qquad
w_y=v_z^{\mathrm{Fluent}}
\]

- Fluent的 \(v_y\) 是垂直风速，不能直接当作二维 \(y\) 方向风速。

如果先调用现有三维转换函数，则高度为 \(z_k\) 的二维风场可表示为：

```python
wind_slice = wind_grid[:, :, k, :]
wind_x = wind_slice[:, :, 0]
wind_y = wind_slice[:, :, 1]
vertical_wind = wind_slice[:, :, 2]  # 可选辅助信息
```

任意物理高度不应简单取整，建议对相邻两个高度层线性插值。

### 2. 障碍物也必须按同一高度切片

二维障碍图不能直接使用建筑物地面投影，而应取：

```python
obstacle_2d = occupancy_3d[:, :, k]
```

这样低于飞行高度的建筑不再是障碍，高于该高度的建筑仍然阻挡航路。

这相当于研究“固定高度二维飞行”。论文中需要明确：

> 无人机保持给定巡航高度，仅在水平平面内进行路径规划，不考虑规划过程中的主动升降。

### 3. 建议切片数据格式

每个切片保存为单独的 `.npz`：

```text
geometry_id
case_id
wind_speed_mps
slice_altitude_m
resolution_m
bounds
axis_mapping
obstacle_map       (W,H)
wind_x             (W,H)
wind_y             (W,H)
vertical_wind      (W,H，可选)
valid_mask         (W,H)
source_file
```

建议新增：

```text
2D/extract_fluent_slices_2d.py
```

必须先根据Fluent有效区域生成障碍和有效掩膜，再处理NaN。不能先对风场执行 `nan_to_num()`，否则固体建筑内部可能被错误转换成“零风速可通行区域”。

---

## 三、第二阶段：统一二维能耗模型

现有二维规划器 [rrt_star_cnn.py](D:/UAV/PathPlanning-2/python_motion_planning-2.0/src/python_motion_planning/path_planner/sample_search/rrt_star_cnn.py:92) 和 [rrt_star_2d_wind.py](D:/UAV/PathPlanning-2/python_motion_planning-2.0/src/python_motion_planning/path_planner/sample_search/rrt_star_2d_wind.py:163) 使用的是旧版加权代价，不宜直接用于“3D算法逻辑迁移”。

建议新增共享模型：

```text
python_motion_planning-2.0/src/python_motion_planning/common/wind/uav_energy_2d.py
```

对于二维线段 \(p_i\rightarrow p_j\)：

\[
L=\|p_j-p_i\|,\qquad
\mathbf{u}=\frac{p_j-p_i}{L}
\]

取线段上的平均平面风：

\[
\bar{\mathbf{w}}=
\frac{1}{N}\sum_{n=1}^{N}\mathbf{w}(p_n)
\]

顺航向和横风分量：

\[
w_{\parallel}=\bar{\mathbf{w}}\cdot\mathbf{u}
\]

\[
w_{\perp}=
\left\|
\bar{\mathbf{w}}-w_{\parallel}\mathbf{u}
\right\|
\]

地速：

\[
V_g=\max(V_{\min},V_c+w_{\parallel})
\]

等效空速：

\[
V_a=\sqrt{V_c^2+w_{\perp}^2}
\]

飞行时间和边能耗：

\[
t=\frac{L}{V_g}
\]

\[
E_{ij}=k_d V_a^3 t
\]

二维固定高度模型不包含爬升和下降能耗。该同一函数必须同时用于：

- Energy A*/Dijkstra教师；
- RRT*父节点选择；
- RRT*重连；
- 目标连接；
- 路径后处理；
- 最终独立评价。

否则会出现训练目标、规划目标和论文评价目标不一致。

---

## 四、第三阶段：二维教师数据集

建议新增：

```text
2D/generate_dataset_2d_fluent.py
2D/energy_dijkstra_teacher_2d.py
```

每个切片至少生成两条教师路径：

- 距离教师：最短距离A*/Dijkstra；
- 能耗教师：采用上述统一能耗模型。

距离教师用于计算风场带来的能耗改善：

\[
\eta=
\frac{E_{\mathrm{distance}}-E_{\mathrm{energy}}}
     {E_{\mathrm{distance}}}
\]

据此把场景分为弱、中、强风场收益场景，训练时分层采样。

### 数据集划分原则

必须首先按 `geometry_id` 划分训练、验证和测试集，然后再生成：

- 不同风速；
- 不同高度；
- 不同端点；
- Patch样本。

同一城市几何的不同风速和高度不能分别进入训练集与测试集，否则会产生严重的建筑布局泄漏。

如果希望测试高度泛化，应单独设计“未见高度测试”；不要把它与“未见城市泛化”混成同一个结论。

---

## 五、第四阶段：二维Patch特征和CNN

不建议继续使用旧版2D网络中的5～7通道和25×25 Patch。建议建立与三维主线语义一致的二维特征版本，例如：

```python
FEATURE_VERSION = "uav_energy_2d_8ch_v1"
CHANNEL_NAMES = [
    "traversable",
    "clearance",
    "wind_x",
    "wind_y",
    "wind_goal_alignment",
    "goal_dx",
    "goal_dy",
    "goal_distance",
]
```

各通道需要归一化：

\[
\hat w_x=\frac{w_x}{w_{\mathrm{ref}}},
\qquad
\hat w_y=\frac{w_y}{w_{\mathrm{ref}}}
\]

\[
a_w=
\frac{\mathbf{w}\cdot\mathbf{g}}
     {\|\mathbf{w}\|\|\mathbf{g}\|+\epsilon}
\]

其中 \(\mathbf g\) 是候选位置指向目标的单位向量。

如果一个模型同时覆盖多个飞行高度，可以增加第9通道：

```text
slice_altitude
```

如果垂直气流只作为环境上下文，也可增加 `vertical_wind`，但不能将它混入二维沿程风矢量。主实验建议先使用8通道，垂直风作为后续消融。

### 网络结构

建立新的 [nn_sampling_patch_2d.py](D:/UAV/PathPlanning-2/python_motion_planning-2.0/src/python_motion_planning/path_planner/sample_search/nn_sampling_patch_2d.py)，采用三维模型的二维对应结构：

```text
Conv2d → GroupNorm → ReLU → Pool
Conv2d → GroupNorm → ReLU
Conv2d → GroupNorm → ReLU
中心位置特征 + 全局平均特征
MLP → 候选质量分数
```

对于1 m分辨率地图，建议首先使用9×9 Patch，与当前三维P9模型保持近似物理感受野。之后再测试5、9、15的窗口敏感性。

### 样本构成

建议保持三维数据管线的困难负样本逻辑：

- 正样本：能耗教师路径上的节点；
- 35%：教师路径附近但不在路径上的替代点；
- 30%：与正样本目标距离相近的负样本；
- 20%：局部能耗负担较高的位置；
- 15%：障碍物附近或随机位置。

正负样本比例可先保持1:3。

二维旋转和镜像增强时，必须同步变换：

- `wind_x/wind_y`；
- `goal_dx/goal_dy`；
- Patch空间位置。

不能只旋转图像而不旋转矢量通道。

---

## 六、第五阶段：二维CNN引导RRT*

建议新增类：

```text
sample_search/rrt_star_cnn_2d_fluent.py
CNNRRTStar2DFluent
```

先保留旧版 `CNNRRTStar2D`，避免破坏现有二维实验。

### 迁移的核心逻辑

保持三维成熟版本的采样比例：

- 目标采样：5%；
- CNN候选队列：60%；
- 前沿采样：20%；
- 全局随机采样：15%。

每次CNN推理生成30个候选点：

- 14个局部候选；
- 8个中距离候选；
- 4个远距离候选；
- 4个全局候选。

二维候选分布只需要：

- 沿目标方向的纵向方差；
- 垂直目标方向的横向方差。

删除三维候选中的竖直基向量和高度方差。

CNN对30个候选一次性排序，然后保留得分最高且空间上不过度聚集的6个候选进入队列。后续多个迭代直接消费队列，可以显著降低CNN调用次数。

### 停滞自适应

连续100次扩展没有明显进展时：

```text
CNN采样率：60% → 45%
全局采样率：15% → 30%
```

其余比例保持或归一化。

### 停止准则

主对比实验建议继续采用“第一次找到可行路径即停止”：

```text
--stop-policy first_solution
```

这样比较的是不同引导方法找到首条路径的能力，也能避免上千次CNN推理带来的巨大耗时。固定预算模式只用于收敛性和路径精炼敏感性实验。

---

## 七、第六阶段：训练和评测闭环

建议最终形成这些文件：

```text
2D/extract_fluent_slices_2d.py
2D/generate_dataset_2d_fluent.py
2D/energy_dijkstra_teacher_2d.py
2D/extract_shards_2d.py
2D/train_patch_cnn_2d.py
2D/eval_patch_cnn_2d.py
2D/benchmark_planner_suite_2d.py
2D/visualize_fluent_slice_wind.py

python_motion_planning-2.0/src/.../common/wind/uav_energy_2d.py
python_motion_planning-2.0/src/.../sample_search/nn_sampling_patch_2d.py
python_motion_planning-2.0/src/.../sample_search/rrt_star_cnn_2d_fluent.py
```

以下是建议的CLI接口，脚本完成后可按一条流水线运行：

```powershell
python 2D/extract_fluent_slices_2d.py --input 3D/fluent_cases --altitudes 10 20 30 50 70 --output datasets/fluent_slices_2d; python 2D/generate_dataset_2d_fluent.py --slices datasets/fluent_slices_2d --pairs-per-slice 4 --seed 42 --output datasets/scenarios_2d_fluent; python 2D/extract_shards_2d.py --input datasets/scenarios_2d_fluent --patch-size 9 --negative-ratio 3 --output datasets/shards_2d_fluent_8ch_p9_seed42; python 2D/train_patch_cnn_2d.py --dataset datasets/shards_2d_fluent_8ch_p9_seed42 --epochs 80 --batch-size 64 --loader-workers 0 --output models/patch_cnn_2d_fluent_p9_seed42.pt; python 2D/eval_patch_cnn_2d.py --dataset datasets/shards_2d_fluent_8ch_p9_seed42 --checkpoint models/patch_cnn_2d_fluent_p9_seed42.pt; python 2D/benchmark_planner_suite_2d.py --cases datasets/fluent_slices_2d --planners rrt_star energy_rrt_star neural_rrt_star cnn_rrt_star --cnn-checkpoint models/patch_cnn_2d_fluent_p9_seed42.pt --endpoint-pairs 3 --runs 1 --stop-policy first_solution --workers 4 --output 2D/benchmark_results/fluent_2d_first_solution
```

这些是建议的新接口，当前还不能直接运行，需要先实现上述脚本。

---

## 八、必须完成的验证

在正式训练前，至少通过以下检查：

1. 给Fluent输入纯 \(+X\) 风，二维图上箭头必须指向 \(+x\)。
2. 给Fluent输入纯 \(+Z\) 风，二维图上箭头必须指向 \(+y\)。
3. 建筑切片高度低于楼顶时为障碍，高于楼顶时为自由空间。
4. 顺风边能耗低于无风边，逆风边能耗高于无风边。
5. 教师、RRT*和最终评价对同一条路径计算出完全相同的能耗。
6. 模型加载时严格检查特征版本、通道顺序、Patch尺寸和风速归一化常数。
7. 无风场输入时，算法仍能找到路径，且不会出现NaN。
8. 相同随机种子下候选生成和首路径结果可复现。

## 九、主要风险

- Fluent轴顺序和NumPy数组转置错误；
- 把垂直风速误当成二维水平风速；
- 障碍切片与风场切片使用了不同高度索引；
- 先清除NaN导致建筑内部变为自由区域；
- 同一城市不同风速或高度跨训练/测试集泄漏；
- 教师和规划器使用不同能耗公式；
- 直接加载旧版二维CNN或三维checkpoint；
- 多高度混合训练却没有记录或输入高度信息；
- 用固定高度二维结果声称具备三维绕障能力；
- 将预算3000的精炼结果与首路径停止结果放在同一公平对比表中。

最合理的实施顺序是：先完成切片和坐标验证，再统一二维能耗模型，然后制作教师数据，最后迁移CNN候选排序和RRT*逻辑。切片或代价模型一旦有误，后面的模型即使PR-AUC很高，也只是在学习错误标签。
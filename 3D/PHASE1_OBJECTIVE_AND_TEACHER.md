# 第一阶段：统一纯能耗目标与全局最优教师

## 最终研究目标

教师算法与 CNN-RRT* 优化 UAV 总能耗：

```text
J(path) = E(path) = Σ E_edge
```

普通 A* 和普通 RRT* 保持原始欧氏距离优化逻辑，作为几何最短基线。CNN-RRT* 的树代价使用能耗，但仍需用欧氏距离完成最近邻、扩展半径和目标可达性等几何操作。所有算法输出后统一用同一个能耗评估器计算路径能耗，并同时报告路径长度、成功率和计算时间。

## 统一科学能耗模型

唯一实现位于 `common/wind/uav_energy_3d.py`。教师、CNN-RRT*、路径后评估和 benchmark 均调用相同的 `edge_energy()` / `path_energy()`。普通 A*/RRT* 不用该模型指导搜索，但其最终路径仍由该模型统一评价：

```text
ground_speed = max(min_ground_speed, cruise_speed + along_wind)
airspeed = sqrt(cruise_speed² + crosswind²)
flight_time = edge_length / ground_speed
E_aero = drag_factor * airspeed³ * flight_time
E_vertical = mass * gravity * Δz / climb_efficiency   (Δz > 0)
           = 0                                          (Δz <= 0)
E_edge = E_aero + E_vertical
```

默认质量为 1.0 kg、重力加速度为 9.80665 m/s²、爬升效率为 0.80，因此默认爬升附加能耗为 12.258 J/m。下降阶段不假设再生发电，也不提供负能耗奖励；气动飞行能耗仍正常累计。该结构具有明确物理量纲，但在论文报告绝对能耗前，必须按具体机型校准质量、迎风面积、阻力系数、推进效率和爬升效率。算法间比较必须锁定同一份参数配置。

## 教师的全局最优性边界

数据集教师固定使用 `h=0` Dijkstra。由于所有边能耗非负，它保证在以下有限有向图中得到全局最小能耗路径：

- 节点：可通行的 3D 栅格；
- 边：通过防穿角检查的 26 邻域移动；
- 边权：统一 UAV 风场能耗 `E_edge`。

这不应表述为“连续三维空间的理论全局最优”。更准确的论文表述是：

> global minimum-energy path on the finite directed 26-neighbour grid graph under the adopted UAV energy model.

改进的可采纳 A* 使用风速上界构造能耗下界，经验证与 Dijkstra 返回相同最优代价；但制作数据集时不重视计算时间，因此固定使用更容易审计的 `h=0` 教师。

## 数据集标签规则

- `teacher_raw_path`：Dijkstra 原始全局最小能耗路径，用于提取训练标签；
- 教师与数据集生成链路不执行路径简化或 B 样条；
- 数据集生成阶段不运行几何 A*，也不保存基线能耗或改善率；
- 几何 A* 只在后续 benchmark 中运行；
- 元数据明确记录目标、搜索方式和全局最优性的适用范围。

## 正确性验证

```powershell
python -m unittest tests.test_energy_dijkstra_teacher_3d -v
```

测试验证教师返回代价等于正向路径能耗、独立 Dijkstra 参考与教师结果一致、教师和 Energy-RRT* 的逐边能耗完全一致，以及爬升势能计算正确。

# 3D 能耗教师与 CNN-RRT* 路线

## 已完成：第一阶段问题闭环

- 统一科学能耗模型：阻力推进能耗 + 爬升势能，顺/逆/侧风通过地速与空速进入模型。
- 教师算法改为 `h=0` 的能耗 Dijkstra。在有限、定向、26 邻域栅格图上返回全局能耗最优路径。
- 教师生成链不再运行几何 A*，不再筛选“A* 改善率”，不再使用 B 样条或路径简化。
- CNN-RRT* 的父节点选择、重布线、子树代价传播和终点连接均使用同一能耗模型。
- 普通 A* 与普通 RRT* 保持原几何距离搜索；最终比较统一报告路径长度与同模型复算的能耗。
- 数据按建筑几何划分 train/val/test；同一建筑的不同风场工况不得跨分区。
- Patch 输入升级为固定语义的 12 通道，旧 8 通道数据和 checkpoint 明确拒绝加载。

## 12 通道定义

| 序号 | 通道 | 含义 |
|---:|---|---|
| 0 | traversable | 可通行掩码 |
| 1 | clearance | 障碍净空 |
| 2–4 | wind_x/y/z | 按固定参考风速归一化的三维风矢量 |
| 5 | wind_goal_alignment | 局部风向与局部目标方向的对齐度 |
| 6–8 | goal_dx/dy/dz | 到目标的归一化三维位移 |
| 9 | goal_distance | 到目标的归一化距离 |
| 10 | z_relative | 相对飞行高度 |
| 11 | vertical_clearance | 垂直边界与障碍联合净空 |

## 正式数据与训练流程

```powershell
python 3D/generate_dataset_3d.py -n 50 --accepted-per-map 12 --val-fraction 0.2 --test-fraction 0.2 --output datasets/scenarios_3d_energy
python 3D/extract_shards.py -i datasets/scenarios_3d_energy/scenarios -o datasets/patches_3d_12ch --patch-size 12
python 3D/train_patch_cnn_3d.py -d datasets/patches_3d_12ch -o models/patch_cnn_3d_12ch.pt
```

训练仅读取 train/val；test 只供算法和模型冻结后的最终评估。现存旧数据集、旧模型和旧 benchmark 结果不再具有可比性，必须重新生成。

## 下一阶段实验

1. 在验证集完成 patch 尺寸、候选数和采样比例消融，然后冻结参数。
2. 最终测试比较 RRT*、CNN-RRT*、普通 A* 和能耗 Dijkstra 教师。
3. 随机算法使用固定多种子，报告成功率、能耗、路径长度、规划时间、首解时间和净空。
4. 对测试地图进行风速、风向、障碍密度和高度分层，并报告失败案例。
5. 完成统计分析后再更新论文；不得沿用旧 8 通道模型或旧 A* 教师结果。

# 3D 能耗教师 → 12 通道 CNN → CNN-RRT*

核心文件：

- `energy_dijkstra_teacher_3d.py`：离散图全局能耗最优教师。
- `generate_dataset_3d.py`：只生成教师原始路径场景，不运行 A* 或 B 样条。
- `extract_shards.py`：提取 12 通道 patch 与分层困难负样本。
- `train_patch_cnn_3d.py`：中心/上下文双分支分类器，按验证集 PR-AUC 选模型。
- `rrt_star_cnn_3d.py`：加载严格版本化 checkpoint，并用共享能耗模型重布线。

共享边代价单位为 J：沿边以 1 m 间隔平均采样风场，阻力推进能耗采用
`0.5*rho*Cd*A/eta * airspeed^3 * flight_time`，爬升附加能耗采用
`m*g*max(dz,0)/climb_efficiency`。下降不假设能量回收，因而没有负能耗。

完整调用：

```powershell
python 3D/generate_dataset_3d.py --geometry 3D/fluent_batch/geometry --wind 3D/fluent_batch/wind_fields -n 50 --accepted-per-map 12 --val-fraction 0.2 --test-fraction 0.2 --workers 1 --output datasets/scenarios_3d_energy
python 3D/extract_shards.py --input datasets/scenarios_3d_energy/scenarios --output datasets/patches_3d_12ch_p12 --patch-size 12 --wind-reference-speed 15 --negatives-per-positive 3
python 3D/train_patch_cnn_3d.py --dataset datasets/patches_3d_12ch_p12 --output models/patch_cnn_3d_12ch.pt --epochs 80
python 3D/benchmark_rrt_vs_cnn.py --model models/patch_cnn_3d_12ch.pt --map-list datasets/scenarios_3d_energy/test_maps.txt --teacher
```

Python 中调用规划器：

```python
from python_motion_planning.path_planner.sample_search.rrt_star_cnn_3d import CNNRRTStar3D

planner = CNNRRTStar3D(
    model_path="models/patch_cnn_3d_12ch.pt",
    map_=map_, start=start, goal=goal,
    max_sample_step=3000,
)
path, info = planner.plan()
```

旧 checkpoint 不包含 12 通道的版本、顺序、patch 尺寸和风速标尺，加载时会直接报错；不能静默兼容。

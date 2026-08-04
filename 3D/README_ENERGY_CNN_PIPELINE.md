# 3D 能耗教师 → 12 通道 CNN → CNN-RRT*

核心文件：

- `energy_dijkstra_teacher_3d.py`：离散图全局能耗最优教师（Dijkstra参考实现 + 可采纳下界A*加速实现）。
- `generate_dataset_3d.py`：只生成教师原始路径场景，不运行 A* 或 B 样条。
- `extract_shards.py`：提取 12 通道 patch 与分层困难负样本。
- `train_patch_cnn_3d.py`：中心/上下文双分支分类器，按验证集 PR-AUC 选模型。
- `rrt_star_cnn_3d.py`：加载严格版本化 checkpoint，并用共享能耗模型重布线。

共享边代价单位为 J：沿边以 1 m 间隔平均采样风场，阻力推进能耗采用
`0.5*rho*Cd*A/eta * airspeed^3 * flight_time`，爬升附加能耗采用
`m*g*max(dz,0)/climb_efficiency`。下降不假设能量回收，因而没有负能耗。

完整调用：

```powershell
python 3D/generate_dataset_3d.py --mesh-family sparse normal dense --wind-speeds 2 5 8 --num-maps 0 --accepted-per-case 8 --quality-policy stratified --quality-ratios 0.25 0.30 0.45 --candidate-multiplier 2 --validation-fraction 0.2 --test-fraction 0.2 --workers 2 --output datasets/scenarios_3d_energy
python 3D/extract_shards.py --input datasets/scenarios_3d_energy/scenarios --output datasets/patches_3d_12ch_p12 --patch-size 12 --wind-reference-speed 15 --negatives-per-positive 3 --max-positives-per-scenario 128
python 3D/train_patch_cnn_3d.py --dataset datasets/patches_3d_12ch_p12 --output models/patch_cnn_3d_12ch.pt --epochs 80 --batch-size 64 --quality-ratios 0.25 0.30 0.45 --loader-workers 0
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

训练器按压缩Shard流式读取，每次只在内存中保留一个Shard，适用于16 GB内存电脑。
`--quality-ratios`仅对训练集执行逐epoch轮换下采样，验证集保持自然分布；
`--loader-workers 0`内存占用最低。每次验证PR-AUC刷新时立即保存最佳checkpoint。

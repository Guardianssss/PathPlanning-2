# UAV Path Planning — 演示程序说明

基于 `python_motion_planning-2.0` 的 UAV 路径规划实验仓库，支持 2D/3D 多种规划器及风场扰动场景。

---

## 1. 2D 基础路径规划

### `demo-2D.py`

支持 12 种规划器的 2D 路径规划。

```bash
python demo-2D.py --planner astar --map map2D1
python demo-2D.py --planner dijkstra --map map2D1
python demo-2D.py --planner gbfs --map map2D1
python demo-2D.py --planner jps --map map2D1
python demo-2D.py --planner theta_star --map map2D1
python demo-2D.py --planner lazy_theta_star --map map2D1
python demo-2D.py --planner rrt --map map2D1
python demo-2D.py --planner rrt_connect --map map2D1
python demo-2D.py --planner rrt_connect_tangent --map map2D1
python demo-2D.py --planner rrt_star --map map2D1
python demo-2D.py --planner rrt_star_tangent --map map2D1
python demo-2D.py --planner voronoi --map map2D1
```

常用选项：

```bash
python demo-2D.py --planner astar --map map2D5 --start 5 5 --goal 95 95
python demo-2D.py --planner rrt_star_tangent --map map2D3 --inflate-radius 1
python demo-2D.py --planner rrt_connect --map map2D3 --no-tree
python demo-2D.py --planner astar --map map2D2 --no-show
```

可选规划器：`astar` `dijkstra` `gbfs` `jps` `theta_star` `lazy_theta_star` `rrt` `rrt_connect` `rrt_connect_tangent` `rrt_star` `rrt_star_tangent` `voronoi`

可选地图：`map2D1` `map2D2` `map2D3` `map2D4` `map2D5`

---

## 2. 2D 风场感知路径规划

### `demo-2D-wind.py`

单次风场感知 RRT* 规划（完整可视化）。

```bash
python demo-2D-wind.py
python demo-2D-wind.py --map map2D2 --seed 42
python demo-2D-wind.py --map map2D2 --start 5 5 --goal 95 95 --max-sample-step 3000
```

### `demo-2D-wind-single.py`

单次风场感知 RRT* 规划（精简版，输出更简洁）。

```bash
python demo-2D-wind-single.py
python demo-2D-wind-single.py --map map2D2 --seed 42
python demo-2D-wind-single.py --map map2D1 --start 10 10 --goal 90 90
```

### `demo-2D-wind-compare.py`

**基线 RRT* vs 风场感知 RRT* 对比实验**，左右并排展示两种规划器在同地图上的路径差异。

```bash
python demo-2D-wind-compare.py
python demo-2D-wind-compare.py --map map2D2 --seed 0
python demo-2D-wind-compare.py --start 5 5 --goal 95 95 --max-sample-step 5000 --no-show
```

### `demo-2D-wind-v2.py`

**三路对比实验**：基线 RRT* (纯几何) vs 均匀步长风场 RRT* vs 创新版风场 RRT* (自适应采样+采样偏置+后处理)。

```bash
python demo-2D-wind-v2.py --map map2D2
python demo-2D-wind-v2.py --map map2D2 --seed 42 --no-show
```

---

## 3. 多目标点风场感知路径规划

### `demo-2D-wind-multi.py`

**多目标点风场感知 RRT***，一次规划依次访问多个目标点，自动求解最优访问顺序使风场综合代价最小。

```bash
# 默认 3 个目标点
python demo-2D-wind-multi.py

# 自定义目标点 (x1 y1 x2 y2 ...)
python demo-2D-wind-multi.py --goals 80 20 20 80 50 50

# 单目标 (快速路径)
python demo-2D-wind-multi.py --goals 80 20

# 换地图、调步数
python demo-2D-wind-multi.py --map map2D1 --goals 80 70 30 85 60 20 --max-sample-step 4000

# 关闭风场 (退化为几何 TSP)
python demo-2D-wind-multi.py --no-wind

# 关闭风场感知采样偏置 / 自适应步长
python demo-2D-wind-multi.py --no-wind-sample --no-adaptive
```

核心参数：

| 参数 | 说明 |
|------|------|
| `--goals x1 y1 x2 y2 ...` | 目标点坐标列表 |
| `--no-wind` | 关闭风场，退化为几何代价 TSP |
| `--no-wind-sample` | 关闭风场感知采样偏置 |
| `--no-adaptive` | 关闭梯度自适应风场采样 |
| `--no-tree` | 隐藏采样树 |

### `demo-2D-wind-order-compare.py`

**访问顺序对比实验**：在特殊设计的风场（上半区←/下半区→）和障碍物布局下，对比原始 RRT* 与风场感知 RRT* 的多目标访问顺序差异。

```bash
# 默认场景
python demo-2D-wind-order-compare.py

# 自定义起点和目标
python demo-2D-wind-order-compare.py --start 25 50 --goals 88 50 60 82

# 调整风场权重
python demo-2D-wind-order-compare.py --headwind-weight 1.0 --tailwind-credit 0.7

# 保存对比图
python demo-2D-wind-order-compare.py --save --no-show

# 隐藏采样树 (路径更清晰)
python demo-2D-wind-order-compare.py --no-tree
```

核心参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--start X Y` | `25 50` | 起点坐标 |
| `--goals x1 y1 ...` | `88 50 60 82` | 目标点列表 |
| `--headwind-weight` | `1.0` | 逆风惩罚权重 |
| `--tailwind-credit` | `0.7` | 顺风加成权重 |
| `--crosswind-weight` | `0.85` | 侧风惩罚权重 |

---

## 4. 3D 基础路径规划

### `demo-3D.py`

支持 11 种规划器的 3D 路径规划。

```bash
python demo-3D.py --planner astar --map map3D1
python demo-3D.py --planner dijkstra --map map3D1
python demo-3D.py --planner gbfs --map map3D1
python demo-3D.py --planner theta_star --map map3D1
python demo-3D.py --planner lazy_theta_star --map map3D1
python demo-3D.py --planner rrt --map map3D1
python demo-3D.py --planner rrt_connect --map map3D1
python demo-3D.py --planner rrt_connect_tangent3d --map map3D1
python demo-3D.py --planner rrt_star --map map3D1
python demo-3D.py --planner rrt_star_tangent3d --map map3D1
python demo-3D.py --planner rrt_star_uav3d --map map3D1
```

常用选项：

```bash
python demo-3D.py --planner astar --map map3D1 --start 8 8 6 --goal 92 92 20
python demo-3D.py --planner rrt_star_uav3d --map map3D1 --start 5 5 5 --goal 95 95 5
python demo-3D.py --planner rrt_star_tangent3d --map map3D1 --max-dist 4.0
python demo-3D.py --planner rrt_connect --map map3D1 --continuous
python demo-3D.py --planner astar --map map3D1 --no-tree
```

可选规划器：`astar` `dijkstra` `gbfs` `theta_star` `lazy_theta_star` `rrt` `rrt_connect` `rrt_connect_tangent3d` `rrt_star` `rrt_star_tangent3d` `rrt_star_uav3d`

可选地图：`map3D1`

---

## 5. 3D 复杂场景 + 风场规划

### `demo-3D-wind.py`

**3D 风场感知 UAV RRT\***，支持风场层可视化、可调风速/巡航速度/风场权重。

```bash
python demo-3D-wind.py
python demo-3D-wind.py --planner rrt_star_uav3d_wind --seed 42
python demo-3D-wind.py --planner rrt_star_uav3d --map map3DWind1 --start 8 8 8 --goal 98 98 12
python demo-3D-wind.py --cruise-speed 12.0 --headwind-weight 1.8 --no-show-wind-field
```

可选规划器：`rrt_star` `rrt_star_uav3d` `rrt_star_uav3d_wind`

可选地图：`map3D1` `map3DWind1`

### `demo-3D-complex.py`

**3D 复杂城市场景 UAV RRT\***，支持多目标点路径复用、危险区域避让、推荐走廊/安全区域采样偏置。

```bash
python demo-3D-complex.py
python demo-3D-complex.py --planner complex_uav_rrt_star3d --seed 42
python demo-3D-complex.py --planner astar --no-show --headwind-weight 1.5 --risk-weight 2.0
```

可选规划器：`astar` `theta_star` `rrt_star` `rrt_star_uav3d` `complex_uav_rrt_star3d`

可选地图：`map3DComplex1`

---

## 6. 可用地图一览

### 2D 地图 (100×100)

| 地图名 | 文件 | 特点 |
|--------|------|------|
| `map2D1` | `map2D-1.py` | 水平条状障碍物 |
| `map2D2` | `map2D-2.py` | 密集随机矩形障碍 |
| `map2D3` | `map2D-3.py` | 密集障碍变体 |
| `map2D4` | `map2D-4.py` | 中心块+对角簇障碍 |
| `map2D5` | `map2D-5.py` | 密集障碍变体 |

### 3D 地图

| 地图名 | 文件 | 特点 |
|--------|------|------|
| `map3D1` | `map3D-1.py` | 100×100×30 双城区建筑群 |
| `map3DCBD1` | `map3D-cbd-1.py` | 100×100×50 中央商务区 |
| `map3DComplex1` | `map3D-complex-1.py` | 120×120×100 密集街区 + 风场 + 风险区 |
| `map3DWind1` | `map3D-wind-1.py` | 110×110×90 风场扰动城市场景 |

---

## 7. 公共 CLI 参数

大多数 demo 支持以下通用参数：

| 参数 | 说明 |
|------|------|
| `--start X Y [Z]` | 起点坐标 |
| `--goal X Y [Z]` / `--goals x1 y1 ...` | 目标点坐标 |
| `--seed N` | 随机种子 |
| `--max-sample-step N` | RRT* 最大采样步数 |
| `--inflate-radius N` | 障碍物膨胀半径 |
| `--no-show` | 不弹出可视化窗口 |
| `--no-tree` | 不显示采样树 |
| `--save` | 保存图片 |
### 3D CNN-RRT* sampling defaults

`CNNRRTStar3D` uses a goal-directed multi-scale frontier sampler by default: 5% direct
goal samples, 60% CNN-ranked samples, 20% unscored frontier samples, and 15% global
samples. A CNN batch scores 30 candidates and queues six spatially separated high-score
points for reuse. If the tree makes no meaningful goal progress for 100 steps, global
exploration temporarily increases to 30%.

The batch benchmark keeps A* comparisons optional. Enable either planner independently,
or enable both at once:

```bash
python 3D/benchmark_rrt_vs_cnn.py --astar
python 3D/benchmark_rrt_vs_cnn.py --teacher
python 3D/benchmark_rrt_vs_cnn.py --all-planners
```

`--no-astar` and `--no-teacher` explicitly disable the corresponding optional planner.

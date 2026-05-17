# 2D Demo Commands

Use `demo-2D.py` with different planners like this:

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

Common options:

```bash
python demo-2D.py --planner astar --map map2D5 --start 5 5 --goal 95 95
python demo-2D.py --planner rrt_star_tangent --map map2D3 --inflate-radius 1
python demo-2D.py --planner rrt_connect_tangent --map map2D3 --inflate-radius 1
python demo-2D.py --planner rrt_connect --map map2D4 --no-tree
python demo-2D.py --planner astar --map map2D2 --no-show
```

Available planners:

- `astar`
- `dijkstra`
- `gbfs`
- `jps`
- `theta_star`
- `lazy_theta_star`
- `rrt`
- `rrt_connect`
- `rrt_connect_tangent`
- `rrt_star`
- `rrt_star_tangent`
- `voronoi`

Available maps:

- `map2D1`
- `map2D2`
- `map2D3`
- `map2D4`
- `map2D5`

# 3D Demo Commands

Use `demo-3D.py` with different planners like this:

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

Common options:

```bash
python demo-3D.py --planner astar --map map3D1 --start 8 8 6 --goal 92 92 20
python demo-3D.py --planner rrt_star_tangent3d --map map3D1 --max-dist 4.0 --max-sample-step 5000
python demo-3D.py --planner rrt_star_uav3d --map map3D1 --start 5 5 5 --goal 95 95 5
python demo-3D.py --planner rrt_connect_tangent3d --map map3D1 --max-dist 4.0 --max-sample-step 5000
python demo-3D.py --planner rrt_connect --map map3D1 --continuous
python demo-3D.py --planner astar --map map3D1 --no-tree
python demo-3D.py --planner astar --map map3D1 --no-show
```

Available planners:

- `astar`
- `dijkstra`
- `gbfs`
- `theta_star`
- `lazy_theta_star`
- `rrt`
- `rrt_connect`
- `rrt_connect_tangent3d`
- `rrt_star`
- `rrt_star_tangent3d`
- `rrt_star_uav3d`

Available maps:

- `map3D1`

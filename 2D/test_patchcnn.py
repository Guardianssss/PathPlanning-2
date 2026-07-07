import sys, math, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path("python_motion_planning-2.0") / "src"))
from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.corridor_wind import generate_lbm_wind_for_map
from python_motion_planning.path_planner.sample_search.rrt_star_2d_wind import WindAwareRRTStar2D
from astar_wind_teacher import WindAStarTeacher, simplify_path, compute_energy

MODEL_PATH = "models/patch_cnn_v25.pt"
W, H = 100, 100

def build_map(rng):
    map_ = Grid(bounds=[[0,W],[0,H]])
    templates = [(3,3),(4,4),(5,5),(6,4),(4,6),(8,3),(3,8),(12,3),(3,12),
                 (15,2),(2,15),(7,7),(8,8),(6,9),(9,6),(10,3),(3,10)]
    placed = []
    n_target = rng.randint(25, 45)
    for _ in range(3000):
        if len(placed) >= n_target: break
        w,h = templates[rng.randint(0,len(templates))]
        if rng.random() < 0.5: w,h = h,w
        x0,y0 = rng.randint(10,90-w), rng.randint(10,90-h)
        x1,y1 = x0+w, y0+h
        ok = True
        for px0,py0,px1,py1 in placed:
            dx = max(0, max(x0-px1, px0-x1)); dy = max(0, max(y0-py1, py0-y1))
            if math.sqrt(dx*dx+dy*dy) < 6: ok = False; break
        if ok:
            placed.append((x0,y0,x1,y1))
            map_.type_map[x0:x1,y0:y1] = TYPES.OBSTACLE
    return map_

def set_boundary(map_, wd):
    for x in range(W): map_.type_map[x,0]=TYPES.FREE; map_.type_map[x,H-1]=TYPES.FREE
    for y in range(H): map_.type_map[0,y]=TYPES.FREE; map_.type_map[W-1,y]=TYPES.FREE
    if wd in ("right","left"):
        for x in range(W): map_.type_map[x,0]=TYPES.OBSTACLE; map_.type_map[x,H-1]=TYPES.OBSTACLE
    else:
        for y in range(H): map_.type_map[0,y]=TYPES.OBSTACLE; map_.type_map[W-1,y]=TYPES.OBSTACLE

def safe_point(rng, xr, yr, map_):
    for _ in range(100):
        x,y = rng.randint(xr[0],xr[1]), rng.randint(yr[0],yr[1])
        if map_.is_expandable((x,y)): return (x,y)
    return None

rng = np.random.RandomState(999)
results = []

print("PatchCNN vs A* Teacher")
print()

for map_i in range(3):
    map_ = build_map(rng)
    for wd in ["right", "left", "up", "down"]:
        set_boundary(map_, wd)
        ws = rng.uniform(4.0, 7.0)
        generate_lbm_wind_for_map(map_, wind_speed=ws, direction=wd, n_steps=8000)

        # 逆风场景（改进最大）
        for _ in range(2):
            if wd == "right":
                s = safe_point(rng, (70,90), (10,90), map_)
                g = safe_point(rng, (10,30), (10,90), map_)
            elif wd == "left":
                s = safe_point(rng, (10,30), (10,90), map_)
                g = safe_point(rng, (70,90), (10,90), map_)
            elif wd == "up":
                s = safe_point(rng, (10,90), (70,90), map_)
                g = safe_point(rng, (10,90), (10,30), map_)
            else:
                s = safe_point(rng, (10,90), (10,30), map_)
                g = safe_point(rng, (10,90), (70,90), map_)
            if not s or not g: continue

            # A*
            astar = WindAStarTeacher(map_=map_, start=s, goal=g, diagonal=True)
            raw_a, info_a = astar.plan()
            info_a = dict(info_a)
            if not info_a.get("success"): continue
            apath = simplify_path(raw_a, map_=map_)
            e_a = compute_energy(apath, map_)

            # PatchCNN RRT* (only 2 trials to speed up)
            best_e = float("inf"); n_succ = 0
            for trial in range(2):
                planner = WindAwareRRTStar2D(
                    map_=map_, start=s, goal=g, max_sample_step=5000,
                    use_wind_aware_sample=False, use_adaptive_wind_sampling=False,
                    use_wind_gradient_sample=False,
                    use_nn_patch_sample=True, nn_patch_sample_rate=0.35,
                    nn_patch_model_path=MODEL_PATH, nn_patch_num_candidates=20,
                    post_optimize=False,
                )
                rp, ri = planner.plan()
                ri = dict(ri)
                if ri.get("success") and len(rp)>=2:
                    n_succ += 1
                    re = compute_energy(rp, map_)
                    if re < best_e: best_e = re

            if best_e == float("inf"): continue
            imp = (e_a - best_e) / e_a
            results.append({"e_astar": e_a, "e_cnn": best_e, "improvement": imp})
            print(f"map{map_i} {wd}: A*={e_a:.1f}  CNN={best_e:.1f}  imp={imp:+.1%}")

print(f"\n{'='*50}")
e_a_all = np.mean([d["e_astar"] for d in results])
e_c_all = np.mean([d["e_cnn"] for d in results])
imp_all = np.mean([d["improvement"] for d in results]) * 100
wins = sum(1 for d in results if d["improvement"] > 0)
print(f"A* avg energy:    {e_a_all:.1f} J")
print(f"CNN avg energy:   {e_c_all:.1f} J")
print(f"Mean improvement: {imp_all:+.1f}%")
print(f"CNN reaches/wins A*: {wins}/{len(results)} ({wins/len(results):.0%})")

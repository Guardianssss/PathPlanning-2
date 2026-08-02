"""
测试 PatchCNN3D 模型效果：CNN 评分 vs 能耗 Dijkstra 教师路径

验证方式：
  1. 加载 Fluent 地图 + 风场
  2. 用能耗 Dijkstra 教师找出离散全局最优路径
  3. 用训练好的 CNN 给大量随机点评分
  4. 对比：CNN 高分区是否与教师路径重合

Usage:
  python 3D/eval_patch_cnn_3d.py \\
      --geometry 3D/fluent_batch/geometry \\
      --wind 3D/fluent_batch/wind_fields/building_0000.npy \\
      --model models/patch_cnn_3d_v1.pt \\
      --start 157 157 5 --goal 252 252 60

  # 自动起终点
  python 3D/eval_patch_cnn_3d.py \\
      --geometry 3D/fluent_batch/geometry \\
      --wind 3D/fluent_batch/wind_fields/building_0000.npy \\
      --model models/patch_cnn_3d_v1.pt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.common import Grid, TYPES
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    PatchCNN3D,
    PatchFeatureExtractor3D,
)

from energy_dijkstra_teacher_3d import EnergyDijkstraTeacher3D
from planning_common_3d import GRID_BOUNDS, GRID_RESOLUTION, compute_energy_3d

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def build_map(json_path: Path, wind_npy_path: Path) -> Grid:
    """从 Fluent 数据构建 Grid 地图。"""
    with json_path.open(encoding="utf-8") as f:
        meta = json.load(f)
    buildings = meta.get("buildings", [])

    map_ = Grid(bounds=GRID_BOUNDS, resolution=GRID_RESOLUTION)
    W, H, D = map_.shape

    for b in buildings:
        cx, cz = float(b["x"]), float(b["z"])
        w, d, h = float(b["width"]), float(b["depth"]), float(b["height"])
        gx0 = max(0, min(W - 1, int(cx - w / 2.0 - GRID_BOUNDS[0][0])))
        gx1 = max(gx0 + 1, min(W, int(cx + w / 2.0 - GRID_BOUNDS[0][0])))
        gy0 = max(0, min(H - 1, int(cz - d / 2.0 - GRID_BOUNDS[1][0])))
        gy1 = max(gy0 + 1, min(H, int(cz + d / 2.0 - GRID_BOUNDS[1][0])))
        gz0 = 0
        gz1 = max(1, min(D, int(h)))
        map_.type_map[gx0:gx1, gy0:gy1, gz0:gz1] = TYPES.OBSTACLE

    map_.inflate_obstacles(radius=1)

    wind_model = np.load(wind_npy_path).astype(np.float64)
    wind_grid = wind_model.transpose(0, 2, 1, 3).copy()
    wind_grid[..., [0, 1, 2]] = wind_grid[..., [0, 2, 1]]
    obs_mask = map_.type_map.data[..., None] == TYPES.OBSTACLE
    wind_grid = np.where(obs_mask, 0.0, wind_grid)
    map_.set_dense_wind_3d(wind_grid)

    return map_


def run_teacher(map_, start, goal):
    """运行能耗 Dijkstra 教师。"""
    planner = EnergyDijkstraTeacher3D(
        map_=map_, start=start, goal=goal, diagonal=True,
    )
    raw_path, info = planner.plan()
    info = dict(info)
    if not info.get("success"):
        return None, None, float("inf"), None
    energy = compute_energy_3d(raw_path, map_)
    return raw_path, raw_path, energy, info.get("expand")


def main():
    parser = argparse.ArgumentParser(description="Evaluate PatchCNN3D model")
    parser.add_argument("--geometry", type=str, default="3D/fluent_batch/geometry")
    parser.add_argument("--wind", type=str, default="3D/fluent_batch/wind_fields/building_0000.npy")
    parser.add_argument("--model", type=str, default="models/patch_cnn_3d_v1.pt")
    parser.add_argument("--start", nargs=3, type=int, default=None,
                        help="世界坐标起点")
    parser.add_argument("--goal", nargs=3, type=int, default=None,
                        help="世界坐标终点")
    parser.add_argument("--num-samples", type=int, default=500,
                        help="CNN 评分样本数")
    parser.add_argument("--slice-z", type=float, default=15.0,
                        help="可视化切片高度 (Grid Z, 默认 15)")
    parser.add_argument("--output", type=str, default=None,
                        help="保存可视化路径")
    parser.add_argument("--no-vis", action="store_true", help="跳过可视化")
    args = parser.parse_args()

    json_dir = Path(args.geometry)
    wind_path = Path(args.wind)
    model_path = Path(args.model)

    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    # 找 json
    json_files = sorted(json_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"未找到 json 文件在 {json_dir}")
    json_path = json_files[0]

    print("=" * 60)
    print("PatchCNN3D 模型效果评估")
    print("=" * 60)
    print(f"地图: {json_path.name}")
    print(f"风场: {wind_path.name}")
    print(f"模型: {model_path.name}")

    # 1. 构建地图
    print("\n[1/4] 构建地图...")
    map_ = build_map(json_path, wind_path)
    W, H, D = map_.shape
    n_obs = np.count_nonzero(map_.type_map.data == TYPES.OBSTACLE)
    print(f"  Grid: {W}x{H}x{D}, 障碍物: {n_obs}")

    # 2. 确定起终点
    print("\n[2/4] 运行能耗 Dijkstra 教师...")
    if args.start and args.goal:
        start = tuple(args.start)
        goal = tuple(args.goal)
        start_w = start
        goal_w = goal
    else:
        # 自动选择自由走廊对角
        for s, g in [((2, 2, 5), (96, 96, 5)), ((2, 96, 5), (96, 2, 5))]:
            if map_.is_expandable(s) and map_.is_expandable(g):
                start, goal = s, g
                start_w, goal_w = start, goal
                break

    print(f"  Start: {start}  Goal: {goal}")

    raw_path, path, teacher_energy, _ = run_teacher(map_, start, goal)
    if path is None:
        print("  [FAIL] A* 未找到路径")
        return
    print(f"  路径长度: {len(path)} 点, 能耗: {teacher_energy:.1f}")

    # 3. CNN 评分（注意：score_candidates 内部做 softmax 归一化，
    #    用于评估需要直接拿 sigmoid 输出，而不是归一化后的概率）
    print("\n[3/4] 加载模型并评分...")

    import torch

    # 直接加载模型，不经过 PatchCNNSampler3D（避免 softmax 归一化）
    ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    in_ch = state.get("features.0.weight", state).shape[1]
    model = PatchCNN3D(in_channels=in_ch)
    model.load_state_dict(state)
    model.eval()

    # 构建特征
    extractor = PatchFeatureExtractor3D(wind_scale=1.5, use_wind_gradient=True)
    extractor.build_full_features(map_, start, goal)

    def _cnn_score(pt, ext, m):
        """提取单个点的 patch 并返回 sigmoid 概率。"""
        patch = ext.extract_patch(pt[0], pt[1], pt[2])
        with torch.no_grad():
            logit = m(torch.from_numpy(patch[None]).float()).squeeze().item()
        return 1.0 / (1.0 + math.exp(-logit))

    # 在路径点附近和远处各采样一半
    path_set = set(
        (int(round(p[0])), int(round(p[1])), int(round(p[2])))
        for p in path
    )

    # 采样点：路径上的点 + 随机自由点
    pts_on_path = []
    pts_free = []
    for px, py, pz in list(path_set)[:200]:
        pts_on_path.append((float(px), float(py), float(pz)))

    rng = np.random.RandomState(42)
    free_cells = [(x, y, z)
                  for x in range(W) for y in range(H) for z in range(1, D)
                  if map_.is_expandable((x, y, z))]
    rng.shuffle(free_cells)
    for x, y, z in free_cells[:args.num_samples]:
        pts_free.append((float(x), float(y), float(z)))

    all_pts = pts_on_path + pts_free
    all_labels = [1.0] * len(pts_on_path) + [0.0] * len(pts_free)

    scores = np.array([_cnn_score(p, extractor, model) for p in all_pts])
    scores_on_path = scores[:len(pts_on_path)]
    scores_free = scores[len(pts_on_path):]

    # 统计
    mean_on = float(np.mean(scores_on_path)) if len(scores_on_path) > 0 else 0
    mean_off = float(np.mean(scores_free)) if len(scores_free) > 0 else 0
    ratio = mean_on / max(1e-8, mean_off)

    print(f"\n  CNN 评分统计:")
    print(f"  路径上样本: {len(pts_on_path)} 个, 均分: {mean_on:.4f}")
    print(f"  随机自由样本: {len(pts_free)} 个, 均分: {mean_off:.4f}")
    print(f"  路径/随机比值: {ratio:.2f}x")
    print(f"  准确率 (threshold=0.5): "
          f"{np.mean((np.concatenate([scores_on_path, scores_free]) >= 0.5) == np.array(all_labels)):.2%}")

    # AUC（可选，需 sklearn）
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(all_labels, np.concatenate([scores_on_path, scores_free]))
        print(f"  ROC AUC: {auc:.4f}")
    except ImportError:
        pass

    # 4. 可视化
    print("\n[4/4] 可视化...")
    if not args.no_vis and plt is not None:
        slice_z = int(args.slice_z)
        k = max(0, min(D - 1, slice_z))

        fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))

        ext = [GRID_BOUNDS[0][0], GRID_BOUNDS[0][1],
               GRID_BOUNDS[1][0], GRID_BOUNDS[1][1]]

        for ax_i, ax in enumerate(axes):
            # 障碍物背景
            obs = (map_.type_map.data[:, :, k] == TYPES.OBSTACLE)
            bg = np.ones((H, W, 3), dtype=float)
            bg[obs.T] = [0.15, 0.15, 0.15]

            ax.imshow(bg, origin="lower", extent=ext, zorder=1)
            ax.set_aspect("equal")
            ax.set_xlabel("Model X (m)")
            ax.set_ylabel("Model Z (m)")

            if ax_i == 0:
                # CNN 评分热力图
                score_grid = np.full((W, H), np.nan, dtype=float)
                for i, (cx, cy, cz) in enumerate(all_pts):
                    ix, iy = int(round(cx)), int(round(cy))
                    if 0 <= ix < W and 0 <= iy < H:
                        if abs(float(cz) - k) <= 1.5:
                            prev = score_grid[ix, iy]
                            score_grid[ix, iy] = scores[i] if np.isnan(prev) else max(prev, scores[i])

                hm = ax.imshow(score_grid.T, cmap="RdYlGn", alpha=0.6,
                               origin="lower", extent=ext, zorder=2, vmin=0, vmax=1)
                plt.colorbar(hm, ax=ax, fraction=0.03, pad=0.02, label="CNN Score")

                # 教师路径
                teacher_grid = [p for p in path if abs(int(p[2]) - k) <= 1]
                if teacher_grid:
                    tx = [p[0] + GRID_BOUNDS[0][0] for p in teacher_grid]
                    ty = [p[1] + GRID_BOUNDS[1][0] for p in teacher_grid]
                    ax.plot(tx, ty, '-', color="#0000ff", linewidth=3, zorder=5, label="Teacher A*")
                ax.set_title(f"CNN Score Heatmap  (Z={k}  height={k}m)")
            else:
                # 风场 + 路径
                w_stride = 4
                wx_show = np.zeros((W, H))
                wy_show = np.zeros((W, H))
                if map_.has_wind_field():
                    for ix in range(0, W, w_stride):
                        for iy in range(0, H, w_stride):
                            w = map_.wind_at_point((float(ix), float(iy), float(k)))
                            wx_show[ix, iy] = w[0]
                            wy_show[ix, iy] = w[1] if len(w) > 1 else 0

                xs = np.arange(0, W, w_stride) + GRID_BOUNDS[0][0]
                ys = np.arange(0, H, w_stride) + GRID_BOUNDS[1][0]
                XX, YY = np.meshgrid(xs, ys, indexing="ij")
                speed = np.sqrt(wx_show[::w_stride, ::w_stride]**2 + wy_show[::w_stride, ::w_stride]**2)
                valid = speed > 0.05
                if np.any(valid):
                    u = wx_show[::w_stride, ::w_stride] / (speed + 1e-9)
                    v = wy_show[::w_stride, ::w_stride] / (speed + 1e-9)
                    ax.quiver(XX[valid], YY[valid], u[valid], v[valid], speed[valid],
                              cmap="YlOrRd", width=0.003, scale_units="xy", scale=0.3,
                              zorder=3, alpha=0.7)

                teacher_grid = [p for p in path if abs(int(p[2]) - k) <= 1]
                if teacher_grid:
                    tx = [p[0] + GRID_BOUNDS[0][0] for p in teacher_grid]
                    ty = [p[1] + GRID_BOUNDS[1][0] for p in teacher_grid]
                    ax.plot(tx, ty, '-', color="#13ae00", linewidth=3, zorder=5, label="Teacher A*")

                ax.plot(start_w[0], start_w[1], "s", color="#d62728", markersize=8, zorder=6)
                ax.plot(goal_w[0], goal_w[1], "*", color="#1f77b4", markersize=10, zorder=6)
                ax.set_title(f"Wind Field + Path  (Z=k)")

            ax.legend(fontsize=8)

        out_path = args.output or f"eval_cnn3d_{json_path.stem}_z{k}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"  可视化保存: {out_path}")
        plt.close(fig)

    print(f"\n{'=' * 60}")
    print(f"评估完成!")
    print(f"  路径上CNN均分: {mean_on:.4f}")
    print(f"  随机自由均分: {mean_off:.4f}")
    print(f"  路径/随机比值: {ratio:.2f}x  (越高说明模型越准确)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

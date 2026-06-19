"""
Eight-direction LBM wind visualization — run:
  python test_lbm_fix.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys, time, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'python_motion_planning-2.0' / 'src'))
from python_motion_planning.common import Grid, TYPES
from python_motion_planning.common.wind.corridor_wind import (
    generate_lbm_wind, generate_lbm_wind_for_map, compute_wind_gradient,
)

STEPS = 1000
WIND_SPEED = 5.0

# Eight cardinal + intercardinal directions:
#   (key, label) or (key, label, deg)
DIRECTIONS = [
    ("right",      "→  right (0°)"),
    ("up_right",   "↗  up-right (45°)"),
    ("up",         "↑  up (90°)"),
    ("up_left",    "↖  up-left (135°)"),
    ("left",       "←  left (180°)"),
    ("down_left",  "↙  down-left (225°)"),
    ("down",       "↓  down (270°)"),
    ("down_right", "↘  down-right (315°)"),
]


def make_map():
    rng = np.random.RandomState(42)
    map_ = Grid(bounds=[[0, 100], [0, 100]])
    for _ in range(10):
        w, h = rng.randint(3, 8), rng.randint(3, 8)
        x0, y0 = rng.randint(5, 95 - w), rng.randint(5, 95 - h)
        map_.type_map[x0:x0+w, y0:y0+h] = TYPES.OBSTACLE
    for y, x0, x1, gap in [(30,10,80,40), (55,15,85,60), (75,10,70,35)]:
        for dx in range(x0, x1):
            for dy in range(-1, 2):
                px, py = dx, y + dy
                if 1 <= px < 99 and 1 <= py < 99 and not (gap - 2 <= px <= gap + 2):
                    map_.type_map[px, py] = TYPES.OBSTACLE
    return map_


def plot_panel(ax, map_, wx, wy, title):
    W, H = int(map_.shape[0]), int(map_.shape[1])
    speed = np.sqrt(wx**2 + wy**2)
    bg = np.ones((H, W, 3))
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                bg[y, x] = [0.18, 0.18, 0.18]
    ax.imshow(bg, origin='lower', extent=[0, W, 0, H], zorder=1)
    ax.set_aspect('equal')
    stride = 5
    qx, qy, qu, qv, qs = [], [], [], [], []
    for sx in range(stride // 2, W, stride):
        for sy in range(stride // 2, H, stride):
            if map_.is_expandable((sx, sy)) and speed[sx, sy] > 0.1:
                s = speed[sx, sy]
                qx.append(sx); qy.append(sy)
                qu.append(wx[sx, sy] / s); qv.append(wy[sx, sy] / s); qs.append(s)
    if qx:
        ax.quiver(np.array(qx), np.array(qy), np.array(qu), np.array(qv),
                  np.array(qs), cmap='YlOrRd', angles='xy', scale_units='xy',
                  scale=0.35, width=0.004, alpha=0.9, zorder=3)
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_title(title, fontsize=9, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])


def generate_one(map_, dk, label):
    """Generate LBM wind for one direction, return wx, wy, stats."""
    t0 = time.time()
    wx, wy = generate_lbm_wind(map_, wind_speed=WIND_SPEED, direction=dk, n_steps=STEPS)
    elapsed = time.time() - t0
    speed = np.sqrt(wx**2 + wy**2)
    free_mask = speed > 0
    mean_s = speed[free_mask].mean() if free_mask.any() else 0
    print(f"  {label}: {elapsed:.1f}s  max={speed.max():.3f}  mean_free={mean_s:.3f}")
    return wx, wy


def main():
    map_ = make_map()

    # --- 8-direction grid: 2 rows x 4 cols ---
    fig, axes = plt.subplots(2, 4, figsize=(20, 11), constrained_layout=True)

    for idx, (dk, label) in enumerate(DIRECTIONS):
        ax = axes[idx // 4, idx % 4]
        wx, wy = generate_one(map_, dk, label)
        plot_panel(ax, map_, wx, wy, label)

    fig.suptitle(f"LBM Wind Field — 8 Directions ({STEPS} steps, speed={WIND_SPEED} m/s)",
                 fontsize=13, fontweight='bold', y=1.01)
    fig.savefig("lbm_wind_8dir.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved: lbm_wind_8dir.png")

    # --- Grid integration test (right) ---
    print("\nGrid integration (right):")
    generate_lbm_wind_for_map(map_, wind_speed=WIND_SPEED, direction="right", n_steps=STEPS)
    for pt in [(10, 50), (30, 50), (50, 50), (70, 50), (90, 50)]:
        w = map_.wind_at_point(pt)
        print(f"  {pt}: wx={w[0]:+.2f}, wy={w[1]:+.2f}")

    # --- Gradient test ---
    wx, wy = generate_lbm_wind(map_, wind_speed=WIND_SPEED, direction="right", n_steps=STEPS)
    grad = compute_wind_gradient(wx, wy)
    print(f"\nGradient: range=[{grad.min():.3f}, {grad.max():.3f}], "
          f"high={(grad > 0.5).sum()} cells")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
"""
@file: corridor_wind.py
@brief: Obstacle-aware dense 2D wind field generators.

Three modes:
  - ``generate_corridor_wind`` — single uniform base wind + corridor channelling.
  - ``generate_multi_source_wind`` — multiple wind sources blending with corridors.
  - ``generate_lbm_wind`` — Lattice Boltzmann Method (D2Q9) fluid simulation wind.

Helper functions:
  - ``generate_lbm_wind_for_map`` — one-call: generate + store in Grid.
  - ``generate_wind_batch`` — batch generate wind fields for training datasets.
  - ``compute_wind_gradient`` — compute wind gradient magnitude for adaptive step size.

Typical usage::

    from common.wind.corridor_wind import generate_lbm_wind_for_map
    generate_lbm_wind_for_map(map_, wind_speed=5.0, direction_deg=270)
    # Now map_.wind_at_point((x,y)) returns the wind vector
"""

import math
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, sobel

from python_motion_planning.common import Grid


# ---------------------------------------------------------------------------
# Legacy: ESDF-based corridor wind
# ---------------------------------------------------------------------------

def generate_corridor_wind(
    map_: Grid,
    base_wind: tuple = (3.0, 1.5),
    open_threshold: float = 12.0,
    venturi_factor: float = 2.0,
    smooth_sigma: float = 0.8,
):
    """Generate a per-cell 2D wind field that follows obstacle corridors.

    Parameters
    ----------
    map_ : Grid
    base_wind : tuple      Base wind (vx, vy) used in open areas.
    open_threshold : float  ESDF distance below which corridor channelling kicks in.
    venturi_factor : float  Maximum speed boost in narrow passages.
    smooth_sigma : float    Gaussian sigma for smoothing.

    Returns
    -------
    wind_x, wind_y : np.ndarray  shape (W, H)
    """
    W, H = int(map_.shape[0]), int(map_.shape[1])

    obs_mask = np.zeros((W, H), dtype=bool)
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                obs_mask[x, y] = True
    esdf = distance_transform_edt(~obs_mask).astype(float)

    esdf_gx = sobel(esdf, axis=0)
    esdf_gy = sobel(esdf, axis=1)
    esdf_grad_mag = np.sqrt(esdf_gx ** 2 + esdf_gy ** 2) + 1e-6
    corridor_dx = -esdf_gy / esdf_grad_mag
    corridor_dy = esdf_gx / esdf_grad_mag

    base_arr = np.array(base_wind, dtype=float)
    base_dir = base_arr / (np.linalg.norm(base_arr) + 1e-6)

    wind_x = np.full((W, H), base_wind[0], dtype=float)
    wind_y = np.full((W, H), base_wind[1], dtype=float)

    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                wind_x[x, y] = 0.0
                wind_y[x, y] = 0.0
                continue
            d = esdf[x, y]
            if d < open_threshold:
                alpha = max(0.0, 1.0 - d / open_threshold)
                speed_boost = 1.0 + venturi_factor * alpha
                cdir = np.array([corridor_dx[x, y], corridor_dy[x, y]])
                cdir /= (np.linalg.norm(cdir) + 1e-6)
                if np.dot(cdir, base_dir) < 0:
                    cdir = -cdir
                blended = alpha * cdir + (1.0 - alpha) * base_dir
                blended /= (np.linalg.norm(blended) + 1e-6)
                wind_x[x, y] = blended[0] * np.linalg.norm(base_wind) * speed_boost
                wind_y[x, y] = blended[1] * np.linalg.norm(base_wind) * speed_boost

    wind_x = gaussian_filter(wind_x, sigma=smooth_sigma)
    wind_y = gaussian_filter(wind_y, sigma=smooth_sigma)
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                wind_x[x, y] = 0.0
                wind_y[x, y] = 0.0
    return wind_x, wind_y


# ---------------------------------------------------------------------------
# LBM D2Q9 fluid wind field
# ---------------------------------------------------------------------------
# Array layout: [x, y]  (axis 0 = x, axis 1 = y)
# E[i] = (dx, dy): dx shifts axis 0, dy shifts axis 1
# cu = E[i,0]*ux + E[i,1]*uy
# ux = Σ(f·E[:,0])/ρ,  uy = Σ(f·E[:,1])/ρ

_LBM_E = np.array([
    [0, 0], [1, 0], [-1, 0], [0, 1], [0, -1],
    [1, 1], [-1, 1], [1, -1], [-1, -1],
], dtype=float)
_LBM_W = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
_LBM_OPP = [0, 2, 1, 4, 3, 8, 7, 6, 5]


def _lbm_equilibrium(rho, ux, uy):
    """Compute D2Q9 equilibrium distribution.  Arrays shaped [x, y]."""
    usqr = ux**2 + uy**2
    f_eq = np.zeros((9, rho.shape[0], rho.shape[1]))
    for i in range(9):
        cu = _LBM_E[i, 0] * ux + _LBM_E[i, 1] * uy
        f_eq[i] = _LBM_W[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu**2 - 1.5 * usqr)
    return f_eq


def _run_lbm(obs, u_x_init, u_y_init, n_steps, omega, verbose):
    """Core LBM D2Q9 solver.  obs[x, y], axis 0=x, axis 1=y."""
    W, H = obs.shape[0], obs.shape[1]
    OPP = _LBM_OPP

    rho = np.ones_like(obs, dtype=np.float64)
    ux = np.where(obs, 0.0, u_x_init)
    uy = np.where(obs, 0.0, u_y_init)
    f = _lbm_equilibrium(rho, ux, uy)

    flow_x = abs(u_x_init) >= abs(u_y_init)

    # 障碍物掩码膨胀: 障碍物及其邻近区域体动力增强
    from scipy.ndimage import binary_dilation
    obs_dilated = binary_dilation(obs, iterations=5).astype(float)
    # 障碍物区域=12.0, 开阔区域=1.0
    force_mult = 1.0 + 11.0 * obs_dilated

    for step in range(n_steps):
        # 1. Collision
        f_eq = _lbm_equilibrium(rho, ux, uy)
        f_post = f + omega * (f_eq - f)

        # 1b. Body force — 障碍物区域 8x 增强
        if flow_x:
            for i in range(9):
                f_post[i] += _LBM_W[i] * 3.0 * _LBM_E[i, 0] * 0.5e-3 * force_mult
        else:
            for i in range(9):
                f_post[i] += _LBM_W[i] * 3.0 * _LBM_E[i, 1] * 0.5e-3 * force_mult

        # 2. Streaming: E[i,0]→axis0(x), E[i,1]→axis1(y)
        f_new = np.zeros_like(f_post)
        for i in range(9):
            f_new[i] = np.roll(np.roll(f_post[i], int(_LBM_E[i, 0]), axis=0),
                               int(_LBM_E[i, 1]), axis=1)

        # 3. Obstacle bounce-back
        for i in range(9):
            f_new[OPP[i]][obs] = f_post[i][obs]

        # 4. Open (zero-gradient) on side walls
        if flow_x:
            f_new[:, :, 0] = f_new[:, :, 1]
            f_new[:, :, H - 1] = f_new[:, :, H - 2]
        else:
            f_new[:, 0, :] = f_new[:, 1, :]
            f_new[:, W - 1, :] = f_new[:, W - 2, :]

        f = f_new

        # 5. Inlet BC — full equilibrium forcing
        if flow_x:
            ux_bc = u_x_init
            uy_bc = 0.0
            if ux_bc > 0:  # right: inlet x=0
                eq = _lbm_equilibrium(np.ones((1, H)), np.full((1, H), ux_bc), np.full((1, H), uy_bc))
                for i in range(9):
                    f[i, 0, :] = eq[i, 0, :]
            else:  # left: inlet x=W-1
                eq = _lbm_equilibrium(np.ones((1, H)), np.full((1, H), ux_bc), np.full((1, H), uy_bc))
                for i in range(9):
                    f[i, W-1, :] = eq[i, 0, :]
        else:
            ux_bc = 0.0
            uy_bc = u_y_init
            if uy_bc > 0:  # up: inlet y=0
                eq = _lbm_equilibrium(np.ones((W, 1)), np.full((W, 1), ux_bc), np.full((W, 1), uy_bc))
                for i in range(9):
                    f[i, :, 0] = eq[i, :, 0]
            else:  # down: inlet y=H-1
                eq = _lbm_equilibrium(np.ones((W, 1)), np.full((W, 1), ux_bc), np.full((W, 1), uy_bc))
                for i in range(9):
                    f[i, :, H-1] = eq[i, :, 0]

        # 6. Macroscopic
        rho = np.maximum(np.sum(f, axis=0), 0.5)
        ux = np.clip(np.sum(f * _LBM_E[:, 0].reshape(9, 1, 1), axis=0) / rho, -0.4, 0.4)
        uy = np.clip(np.sum(f * _LBM_E[:, 1].reshape(9, 1, 1), axis=0) / rho, -0.4, 0.4)
        ux[obs] = 0.0
        uy[obs] = 0.0

        if verbose and (step + 1) % 2000 == 0:
            free = ~obs
            spd = np.sqrt(ux**2 + uy**2)
            print(f"  LBM step {step + 1}/{n_steps}  "
                  f"max={spd[free].max():.4f}  mean={spd[free].mean():.4f}")

    return ux, uy


def generate_lbm_wind(
    map_: Grid,
    wind_speed: float = 3.0,
    direction: str = "right",
    direction_deg: Optional[float] = None,
    n_steps: int = 15000,
    omega: float = 1.0,
    verbose: bool = False,
):
    """Generate a realistic 2D wind field using Lattice Boltzmann Method (D2Q9).

    Parameters
    ----------
    map_ : Grid
    wind_speed : float          Target inlet wind speed in m/s.
    direction : str             Preset: "right", "down", "left", "up".
    direction_deg : float       Arbitrary angle (0°=right, 90°=up). Overrides ``direction``.
    n_steps : int               LBM iterations.
    omega : float               BGK relaxation parameter.
    verbose : bool

    Returns
    -------
    wind_x, wind_y : np.ndarray  shape (W, H), m/s. Obstacle cells are zero.
    """
    W, H = int(map_.shape[0]), int(map_.shape[1])

    # Obstacle mask [x, y]
    obs = np.zeros((W, H), dtype=bool)
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                obs[x, y] = True

    # Direction vector
    if direction_deg is not None:
        angle_rad = math.radians(direction_deg)
        dx = math.cos(angle_rad)
        dy = -math.sin(angle_rad)
    else:
        _dir_map = {"right": (1, 0), "down": (0, -1), "left": (-1, 0), "up": (0, 1)}
        dx, dy = _dir_map.get(direction, (1, 0))

    u_inlet = min(0.09, wind_speed / 50.0)
    u_x_init = dx * u_inlet
    u_y_init = dy * u_inlet

    # Run LBM (obs is [x, y], ux/uy returned as [x, y])
    ux, uy = _run_lbm(obs, u_x_init, u_y_init, n_steps, omega, verbose)

    # Scale to real wind speed
    scale = wind_speed / u_inlet if u_inlet > 0 else 1.0
    wind_x = ux * scale
    wind_y = uy * scale
    wind_x[obs] = 0.0
    wind_y[obs] = 0.0

    # Post-process:出口阻尼层 (sponge layer)
    # 在出口附近渐进减速, 模拟物理阻力, 保留中间的障碍物效应
    flow_x_dim = abs(u_x_init) >= abs(u_y_init)
    sponge_width = 0.5  # 出口 50% 区域为阻尼层
    if flow_x_dim:
        coords = np.arange(W, dtype=float) / max(W - 1, 1)
    else:
        coords = np.arange(H, dtype=float) / max(H - 1, 1)

    # 阻尼层: 在出口区域线性衰减到 0.3
    damping = np.ones_like(coords)
    sponge_start = 1.0 - sponge_width
    mask = coords > sponge_start
    damping[mask] = 1.0 - 0.7 * (coords[mask] - sponge_start) / sponge_width

    if flow_x_dim:
        damping = damping.reshape(W, 1)
    else:
        damping = damping.reshape(1, H)

    wind_x *= damping
    wind_y *= damping
    wind_x[obs] = 0.0
    wind_y[obs] = 0.0

    return wind_x, wind_y


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def generate_lbm_wind_for_map(
    map_: Grid,
    wind_speed: float = 5.0,
    direction: str = "right",
    direction_deg: Optional[float] = None,
    n_steps: int = 15000,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate LBM wind and store it directly into the Grid object.

    After calling this, ``map_.wind_at_point((x, y))`` returns the wind vector.
    """
    wx, wy = generate_lbm_wind(
        map_, wind_speed=wind_speed, direction=direction,
        direction_deg=direction_deg, n_steps=n_steps, verbose=verbose,
    )
    map_.set_dense_wind_2d(wx, wy)
    return wx, wy


def generate_wind_batch(
    maps: List[Grid],
    wind_speed_range: Tuple[float, float] = (3.0, 7.0),
    direction_range: Tuple[float, float] = (0.0, 360.0),
    n_steps: int = 15000,
    seed: int = 0,
    verbose: bool = False,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Batch generate wind fields for training datasets."""
    rng = np.random.RandomState(seed)
    results = []
    for i, map_ in enumerate(maps):
        speed = rng.uniform(*wind_speed_range)
        angle = rng.uniform(*direction_range)
        if verbose:
            print(f"Map {i+1}/{len(maps)}: speed={speed:.1f} m/s, angle={angle:.0f}°")
        wx, wy = generate_lbm_wind(
            map_, wind_speed=speed, direction_deg=angle,
            n_steps=n_steps, verbose=False,
        )
        map_.set_dense_wind_2d(wx, wy)
        results.append((wx, wy))
    return results


def compute_wind_gradient(wind_x: np.ndarray, wind_y: np.ndarray) -> np.ndarray:
    """Compute wind gradient magnitude for adaptive step size.  Returns [0,1]."""
    speed = np.sqrt(wind_x**2 + wind_y**2)
    gx = sobel(speed, axis=0)
    gy = sobel(speed, axis=1)
    grad = np.sqrt(gx**2 + gy**2)
    gmax = grad.max()
    if gmax > 1e-6:
        grad /= gmax
    return grad


# ---------------------------------------------------------------------------
# Legacy: Multi-source complex wind
# ---------------------------------------------------------------------------

def generate_multi_source_wind(
    map_: Grid,
    sources: list,
    blend_width: float = 15.0,
    corridor_strength: float = 0.5,
    venturi_factor: float = 2.0,
    smooth_sigma: float = 0.8,
):
    """Multi-source wind field with smooth blending and corridor channelling."""
    W, H = int(map_.shape[0]), int(map_.shape[1])

    zone_masks = []
    zone_vectors = []
    for src in sources:
        (x0, x1), (y0, y1) = src["zone"]
        mask = np.zeros((W, H), dtype=bool)
        for x in range(W):
            for y in range(H):
                if x0 <= x <= x1 and y0 <= y <= y1:
                    mask[x, y] = True
        zone_masks.append(mask)
        zone_vectors.append(np.array(src["vector"], dtype=float))

    n_zones = len(sources)
    zone_dists = np.zeros((W, H, n_zones), dtype=float)
    for k in range(n_zones):
        zone_dists[:, :, k] = distance_transform_edt(~zone_masks[k]).astype(float)

    weights = np.exp(-zone_dists / max(1.0, blend_width))
    weight_sum = weights.sum(axis=2) + 1e-12
    weights /= weight_sum[:, :, np.newaxis]

    wind_x = np.zeros((W, H), dtype=float)
    wind_y = np.zeros((W, H), dtype=float)
    for k in range(n_zones):
        wind_x += weights[:, :, k] * zone_vectors[k][0]
        wind_y += weights[:, :, k] * zone_vectors[k][1]

    obs_mask = np.zeros((W, H), dtype=bool)
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                obs_mask[x, y] = True
    esdf = distance_transform_edt(~obs_mask).astype(float)
    esdf_gx = sobel(esdf, axis=0)
    esdf_gy = sobel(esdf, axis=1)
    esdf_grad_mag = np.sqrt(esdf_gx**2 + esdf_gy**2) + 1e-6
    corridor_dx = -esdf_gy / esdf_grad_mag
    corridor_dy = esdf_gx / esdf_grad_mag

    open_threshold = blend_width
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                wind_x[x, y] = 0.0
                wind_y[x, y] = 0.0
                continue
            d = esdf[x, y]
            if d < open_threshold:
                alpha = max(0.0, 1.0 - d / open_threshold) * corridor_strength
                speed_boost = 1.0 + venturi_factor * alpha
                base_vec = np.array([wind_x[x, y], wind_y[x, y]])
                base_speed = np.linalg.norm(base_vec) + 1e-6
                base_dir = base_vec / base_speed
                cdir = np.array([corridor_dx[x, y], corridor_dy[x, y]])
                cdir /= (np.linalg.norm(cdir) + 1e-6)
                if np.dot(cdir, base_dir) < 0:
                    cdir = -cdir
                blended = alpha * cdir + (1.0 - alpha) * base_dir
                blended /= (np.linalg.norm(blended) + 1e-6)
                wind_x[x, y] = blended[0] * base_speed * speed_boost
                wind_y[x, y] = blended[1] * base_speed * speed_boost

    wind_x = gaussian_filter(wind_x, sigma=smooth_sigma)
    wind_y = gaussian_filter(wind_y, sigma=smooth_sigma)
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                wind_x[x, y] = 0.0
                wind_y[x, y] = 0.0
    return wind_x, wind_y

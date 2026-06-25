"""
@file: corridor_wind_3d.py
@brief: Obstacle-aware dense 3D wind field generators.

Three generation modes:
  - ``generate_esdf_wind_3d`` — 3D ESDF-guided procedural wind (fastest,
    extends the 2D corridor concept to 3D with vertical structure).
  - ``generate_potential_flow_wind_3d`` — 3D potential flow via Laplace
    solver (physically grounded, captures obstacle blockage and wake).
  - ``generate_layered_lbm_wind_3d`` — run D2Q9 on key Z-slices with
    vertical interpolation (best fidelity/cost tradeoff for LBM fans).

Why NOT full D3Q19 LBM in 3D:
  - D3Q19 = 19 velocity vectors vs D2Q9's 9. For a 110x110x90 grid
    (~1M cells), the distribution function alone is ~150 MB/copy.
  - 15,000 timesteps x 19 directions x 1M cells ≈ prohibitive runtime.
  - The 2D LBM already takes ~30s for 100x100; 3D would be 200-1000x
    slower, making it impractical for path planning research.

Convenience helpers:
  - ``generate_3d_wind_for_map`` — pick a mode, generate + store in Grid.
  - ``compute_wind_gradient_3d`` — 3D wind gradient magnitude [0,1].

Typical usage::

    from common.wind.corridor_wind_3d import (
        generate_3d_wind_for_map,
        generate_esdf_wind_3d,
        generate_potential_flow_wind_3d,
        generate_layered_lbm_wind_3d,
    )

    # Fast ESDF-guided (recommended default)
    generate_3d_wind_for_map(map_, mode="esdf", wind_speed=5.0, direction_deg=270)

    # Physically-grounded potential flow
    generate_3d_wind_for_map(map_, mode="potential", wind_speed=5.0, direction_deg=270)

    # LBM-layered (best fidelity for critical experiments)
    generate_3d_wind_for_map(map_, mode="layered_lbm", wind_speed=5.0, direction_deg=270,
                             z_slices=5, n_steps=12000)
"""

import math
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    sobel,
)
from scipy.sparse.linalg import spsolve

from python_motion_planning.common import Grid
from python_motion_planning.common.env.types import TYPES
from python_motion_planning.common.wind.corridor_wind import _run_lbm


# ============================================================================
# Mode 1: 3D ESDF-guided procedural wind
# ============================================================================

def generate_esdf_wind_3d(
    map_: Grid,
    wind_speed: float = 5.0,
    direction_deg: float = 270.0,
    venturi_factor: float = 1.5,
    channel_half_width: float = 8.0,
    smooth_sigma: float = 0.8,
    vertical_shear_factor: float = 0.15,
    building_top_boost: float = 0.3,
    verbose: bool = False,
) -> np.ndarray:
    """Generate per-cell 3D wind via ESDF-guided corridor channelling.

    Extends the proven 2D corridor-wind concept to 3D. In open areas the
    wind matches the base direction. Near obstacles, the flow bends
    parallel to the nearest free-space gradient (corridor axis) with a
    Venturi speed boost. Vertical structure is added via altitude-dependent
    shear and building-top acceleration.

    Parameters
    ----------
    map_ : Grid (3D)
    wind_speed : float       Inlet wind speed in m/s.
    direction_deg : float    Compass heading (0=+X, 90=+Y, 180=-X, 270=-Y).
    venturi_factor : float   Speed multiplier in narrow passages.
    channel_half_width : float  ESDF distance over which channelling decays.
    smooth_sigma : float     Gaussian smoothing sigma on final wind field.
    vertical_shear_factor : float  Speed reduction per unit Z near ground
                                   (power-law shear profile).
    building_top_boost : float  Extra speed at building-top level.
    verbose : bool

    Returns
    -------
    wind_3d : np.ndarray    shape (W, H, D, 3), m/s. Obstacle cells are zero.
    """
    if map_.dim != 3:
        raise ValueError("generate_esdf_wind_3d requires a 3D Grid map.")

    W, H, D = int(map_.shape[0]), int(map_.shape[1]), int(map_.shape[2])

    # ----- 1. Direction vector -----
    angle_rad = math.radians(direction_deg)
    base_dx = math.cos(angle_rad)
    base_dy = -math.sin(angle_rad)
    base_dir = np.array([base_dx, base_dy, 0.0], dtype=float)
    base_dir /= (np.linalg.norm(base_dir) + 1e-6)

    # ----- 2. Obstacle mask & building heights (vectorised) -----
    # is_expandable = not OBSTACLE and not INFLATION
    type_data = map_.type_map.data  # (W, H, D), int8
    obs_3d = (type_data == TYPES.OBSTACLE) | (type_data == TYPES.INFLATION)  # (W, H, D)
    expandable_3d = ~obs_3d
    obs_mask = np.any(obs_3d, axis=2)  # (W, H)

    # First obstacle z for each (x,y) column (0 if no obstacle)
    building_heights = np.zeros((W, H), dtype=float)
    if obs_mask.any():
        # argmax on a bool array returns the first True index; for all-False rows it returns 0
        building_heights[obs_mask] = np.argmax(obs_3d[obs_mask], axis=1).astype(float)

    # ----- 3. Corridor direction from ESDF -----
    esdf_2d = distance_transform_edt(~obs_mask).astype(float)
    esdf_gx = sobel(esdf_2d, axis=0)
    esdf_gy = sobel(esdf_2d, axis=1)
    esdf_grad_mag = np.sqrt(esdf_gx**2 + esdf_gy**2) + 1e-6
    corridor_dx = -esdf_gy / esdf_grad_mag  # already unit vectors
    corridor_dy = esdf_gx / esdf_grad_mag

    # ----- 4. Build 3D wind field (vectorised) -----
    # Reference altitude for power-law shear
    ref_height = float(building_heights[obs_mask].mean()) if obs_mask.any() else 20.0
    ref_height = max(5.0, ref_height)

    # 4a. Horizontal blending per (x,y) column
    d = esdf_2d  # (W, H)
    near_obs = d < channel_half_width
    alpha = np.maximum(0.0, 1.0 - d / channel_half_width)  # (W, H)

    # Flip corridor direction to align with base wind
    dot_cb = corridor_dx * base_dir[0] + corridor_dy * base_dir[1]  # (W, H)
    flip = dot_cb < 0
    cdx = np.where(flip, -corridor_dx, corridor_dx)
    cdy = np.where(flip, -corridor_dy, corridor_dy)

    # Blend corridor + base direction
    hx = np.where(near_obs, alpha * cdx + (1.0 - alpha) * base_dir[0], base_dir[0])
    hy = np.where(near_obs, alpha * cdy + (1.0 - alpha) * base_dir[1], base_dir[1])
    h_norm = np.sqrt(hx**2 + hy**2) + 1e-6
    hx /= h_norm
    hy /= h_norm

    speed_mul = np.where(near_obs, 1.0 + venturi_factor * alpha, 1.0)  # (W, H)

    # 4b. Vertical profile (broadcast over Z)
    z_coords = np.arange(D, dtype=float)  # (D,)
    bh = building_heights  # (W, H)
    z_above = np.maximum(0.0, z_coords[np.newaxis, np.newaxis, :] - bh[:, :, np.newaxis])  # (W, H, D)

    # Updraft near building tops
    updraft_mask = (z_above > 0.0) & (z_above < 10.0)
    vz = np.where(updraft_mask,
                  building_top_boost * wind_speed * (1.0 - z_above / 10.0),
                  0.0)  # (W, H, D)

    # Power-law shear
    z_eff = np.maximum(1.0, z_coords)  # (D,)
    shear = (z_eff / ref_height) ** vertical_shear_factor  # (D,)
    shear = np.clip(shear, 0.5, 2.0)  # (D,)

    # 4c. Assemble
    spd = wind_speed * speed_mul[:, :, np.newaxis] * shear[np.newaxis, np.newaxis, :]  # (W, H, D)
    wind_3d = np.zeros((W, H, D, 3), dtype=float)
    wind_3d[:, :, :, 0] = hx[:, :, np.newaxis] * spd
    wind_3d[:, :, :, 1] = hy[:, :, np.newaxis] * spd
    wind_3d[:, :, :, 2] = vz

    # ----- 5. Smooth each spatial component -----
    for c in range(3):
        wind_3d[:, :, :, c] = gaussian_filter(wind_3d[:, :, :, c], sigma=smooth_sigma)

    # ----- 6. Zero out obstacle cells -----
    wind_3d[obs_3d] = 0.0

    if verbose:
        spd = np.sqrt((wind_3d**2).sum(axis=-1))
        free = spd[spd > 0.1]
        print(f"  ESDF 3D wind: max={spd.max():.2f}  "
              f"mean(free)={free.mean():.2f}  shape={wind_3d.shape}")

    return wind_3d


# ============================================================================
# Mode 2: 3D Potential flow (Laplace solver on ESDF)
# ============================================================================

def generate_potential_flow_wind_3d(
    map_: Grid,
    wind_speed: float = 5.0,
    direction_deg: float = 270.0,
    n_slice: int = 6,
    smooth_sigma: float = 0.6,
    verbose: bool = False,
) -> np.ndarray:
    """Generate 3D wind via potential flow on horizontal slices.

    Solves Laplace equation ∇²φ = 0 on each Z-slice with Neumann BC at
    obstacles (∂φ/∂n = 0) and Dirichlet BC at domain inlets. The gradient
    of the resulting potential φ gives a divergence-free, irrotational
    velocity field that naturally wraps around obstacles.

    This captures the physics of inviscid flow: speed increases where
    streamlines constrict (Venturi effect) and flow detours around
    obstacles — all a natural consequence of ∇²φ = 0.

    Vertical interpolation connects the slices into a full 3D field.

    Parameters
    ----------
    map_ : Grid (3D)
    wind_speed : float         Inlet wind speed in m/s.
    direction_deg : float      Compass heading (0°=+X, 90°=+Y).
    n_slice : int              Number of Z-slices to solve (more = better
                               + slower). Default 6.
    smooth_sigma : float       Post-solve Gaussian smoothing.
    verbose : bool

    Returns
    -------
    wind_3d : np.ndarray      shape (W, H, D, 3), m/s.
    """
    if map_.dim != 3:
        raise ValueError("generate_potential_flow_wind_3d requires a 3D Grid map.")

    W, H, D = int(map_.shape[0]), int(map_.shape[1]), int(map_.shape[2])

    # Compute Z-slices
    z_slices = np.linspace(2, D - 3, min(n_slice, D - 4)).astype(int).tolist()
    z_slices = sorted(set(max(1, min(D - 2, int(z))) for z in z_slices))

    # Direction vector
    angle_rad = math.radians(direction_deg)
    base_dx = math.cos(angle_rad)
    base_dy = -math.sin(angle_rad)

    # Pre-compute 3D expandable mask (vectorised)
    type_data = map_.type_map.data  # (W, H, D), int8
    expandable_3d = (type_data != TYPES.OBSTACLE) & (type_data != TYPES.INFLATION)

    slice_winds = []  # list of (z, wx, wy)

    for z in z_slices:
        # Build 2D obstacle mask at this Z-level (vectorised)
        obs_2d = ~expandable_3d[:, :, z]

        wx, wy = _potential_flow_slice(
            obs_2d, wind_speed, base_dx, base_dy, smooth_sigma,
        )
        slice_winds.append((z, wx, wy))

    if verbose:
        print(f"  Potential flow solved on Z={[s[0] for s in slice_winds]}")

    # Interpolate to full 3D volume (vectorised)
    wind_3d = np.zeros((W, H, D, 3), dtype=float)
    z_vals = np.array([s[0] for s in slice_winds], dtype=float)

    # Stack all slice wind arrays for vectorised interpolation
    wx_stack = np.stack([sw[1] for sw in slice_winds], axis=0)  # (n_slices, W, H)
    wy_stack = np.stack([sw[2] for sw in slice_winds], axis=0)

    for zi in range(D):
        if zi <= z_vals[0]:
            wind_3d[:, :, zi, 0] = wx_stack[0]
            wind_3d[:, :, zi, 1] = wy_stack[0]
        elif zi >= z_vals[-1]:
            wind_3d[:, :, zi, 0] = wx_stack[-1]
            wind_3d[:, :, zi, 1] = wy_stack[-1]
        else:
            idx = np.searchsorted(z_vals, zi)
            z_a, z_b = z_vals[idx - 1], z_vals[idx]
            t = (float(zi) - z_a) / (z_b - z_a)
            wind_3d[:, :, zi, 0] = wx_stack[idx - 1] * (1.0 - t) + wx_stack[idx] * t
            wind_3d[:, :, zi, 1] = wy_stack[idx - 1] * (1.0 - t) + wy_stack[idx] * t

        # Vertical component: weak upward component proportional to speed
        speed_xy = np.sqrt(wind_3d[:, :, zi, 0]**2 + wind_3d[:, :, zi, 1]**2)
        z_norm = float(zi) / max(1.0, D - 1.0)
        wind_3d[:, :, zi, 2] = speed_xy * 0.05 * max(0.0, z_norm - 0.1)

    # Zero obstacle cells (vectorised)
    wind_3d[~expandable_3d] = 0.0

    if verbose:
        spd = np.sqrt((wind_3d**2).sum(axis=-1))
        free = spd[spd > 0.1]
        print(f"  Potential flow 3D: max={spd.max():.2f}  "
              f"mean(free)={free.mean():.2f}  shape={wind_3d.shape}")

    return wind_3d


def _potential_flow_slice(
    obs_2d: np.ndarray,
    wind_speed: float,
    base_dx: float,
    base_dy: float,
    smooth_sigma: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve potential flow on a single 2D slice via Laplace equation."""
    from scipy.sparse import csr_matrix

    W, H = obs_2d.shape

    # Build index map: -1 for obstacles, 0..Nfree-1 for free cells
    idx_map = np.full((W, H), -1, dtype=int)
    free_cells = []
    for x in range(W):
        for y in range(H):
            if not obs_2d[x, y]:
                idx_map[x, y] = len(free_cells)
                free_cells.append((x, y))
    Nf = len(free_cells)
    if Nf == 0:
        return np.zeros((W, H)), np.zeros((W, H))

    # Build sparse Laplacian: row,col,data triplets for CSR construction
    row, col, data = [], [], []
    rhs = np.zeros(Nf, dtype=float)

    for i, (x, y) in enumerate(free_cells):
        diag_val = 0.0
        rhs_val = 0.0
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H:
                j = idx_map[nx, ny]
                if j >= 0:
                    # Neighbor is free — standard 5-point Laplacian
                    row.append(i); col.append(j); data.append(1.0)
                    diag_val -= 1.0
                # Obstacle neighbors are implicit Neumann (∂φ/∂n = 0)
            else:
                # Domain boundary: Dirichlet inlet/outlet
                # Enforce φ gradient in base wind direction
                # For Neumann on domain: the gradient at boundary = base_dir component
                if dy == 0:  # x-boundary
                    if x == 0:
                        rhs_val -= base_dx  # ∂φ/∂x = +base_dx at inlet → φ diff correction
                    elif x == W - 1:
                        rhs_val += base_dx
                if dx == 0:  # y-boundary
                    if y == 0:
                        rhs_val -= base_dy
                    elif y == H - 1:
                        rhs_val += base_dy
        diag_val = max(-1e-6, diag_val)  # ensure non-positive for stability
        row.append(i); col.append(i); data.append(diag_val)
        rhs[i] = rhs_val

    A = csr_matrix((data, (row, col)), shape=(Nf, Nf))
    rhs = np.asarray(rhs, dtype=float)

    # Fix rank deficiency: pin cell closest to domain center to 0
    center_i = min(range(Nf), key=lambda i: abs(free_cells[i][0] - W/2) + abs(free_cells[i][1] - H/2))
    A = A.tolil()
    A[center_i, :] = 0
    A[center_i, center_i] = 1.0
    rhs[center_i] = 0.0
    A = A.tocsr()

    phi_vec = spsolve(A, rhs)

    # Reconstruct φ on full grid
    phi = np.zeros((W, H), dtype=float)
    for i, (x, y) in enumerate(free_cells):
        phi[x, y] = phi_vec[i]

    # Velocity = gradient of potential (central differences where possible)
    ux = np.zeros((W, H), dtype=float)
    uy = np.zeros((W, H), dtype=float)
    for x, y in free_cells:
        # X-derivative
        if x + 1 < W and idx_map[x + 1, y] >= 0 and x > 0 and idx_map[x - 1, y] >= 0:
            ux[x, y] = (phi[x + 1, y] - phi[x - 1, y]) * 0.5
        elif x + 1 < W and idx_map[x + 1, y] >= 0:
            ux[x, y] = phi[x + 1, y] - phi[x, y]
        elif x > 0 and idx_map[x - 1, y] >= 0:
            ux[x, y] = phi[x, y] - phi[x - 1, y]
        # Y-derivative
        if y + 1 < H and idx_map[x, y + 1] >= 0 and y > 0 and idx_map[x, y - 1] >= 0:
            uy[x, y] = (phi[x, y + 1] - phi[x, y - 1]) * 0.5
        elif y + 1 < H and idx_map[x, y + 1] >= 0:
            uy[x, y] = phi[x, y + 1] - phi[x, y]
        elif y > 0 and idx_map[x, y - 1] >= 0:
            uy[x, y] = phi[x, y] - phi[x, y - 1]

    # Scale to target wind speed
    mag = np.sqrt(ux**2 + uy**2)
    mag_max = mag.max()
    if mag_max > 1e-6:
        scale = wind_speed / mag_max
    else:
        scale = 0.0
    ux *= scale
    uy *= scale

    # Zero out obstacle cells
    ux[obs_2d] = 0.0
    uy[obs_2d] = 0.0

    ux = gaussian_filter(ux, sigma=smooth_sigma)
    uy = gaussian_filter(uy, sigma=smooth_sigma)
    ux[obs_2d] = 0.0
    uy[obs_2d] = 0.0

    return ux, uy


# ============================================================================
# Mode 3: Layered 2D LBM with vertical interpolation
# ============================================================================

def generate_layered_lbm_wind_3d(
    map_: Grid,
    wind_speed: float = 5.0,
    direction_deg: float = 270.0,
    z_slices: int = 5,
    n_steps: int = 12000,
    omega: float = 1.0,
    smooth_sigma: float = 0.6,
    building_blend_width: float = 6.0,
    verbose: bool = False,
) -> np.ndarray:
    """Generate 3D wind by running D2Q9 LBM on key altitude slices.

    Strategy: Instead of full D3Q19 (prohibitive), run the mature 2D LBM
    on ~5 Z-slices, then interpolate vertically with building-aware
    blending. This preserves LBM's physical accuracy in the horizontal
    plane at a fraction of the cost.

    Z-slices are placed at altitudes meaningful for UAV flight:
      - Just above ground (ground effect)
      - Mid-building height (urban canyon flow)
      - Above most buildings (free-stream)

    Parameters
    ----------
    map_ : Grid (3D)
    wind_speed : float         Target inlet wind speed in m/s.
    direction_deg : float      Compass heading (0°=+X, 90°=+Y).
    z_slices : int             Number of LBM slices to compute (3-8).
    n_steps : int              LBM timesteps per slice.
    omega : float              BGK relaxation parameter.
    smooth_sigma : float       Vertical smoothing sigma.
    building_blend_width : float  Vertical blending width near building tops.
    verbose : bool

    Returns
    -------
    wind_3d : np.ndarray      shape (W, H, D, 3), m/s.
    """
    if map_.dim != 3:
        raise ValueError("generate_layered_lbm_wind_3d requires a 3D Grid map.")

    W, H, D = int(map_.shape[0]), int(map_.shape[1]), int(map_.shape[2])

    # ----- 1. Choose Z-slices -----
    # Distribute slices with emphasis on lower altitudes (more wind variation)
    z_candidates = np.unique(
        np.concatenate([
            np.linspace(2, D - 2, z_slices),
            np.linspace(2, max(10, D // 3), max(2, z_slices // 2)),
        ])
    ).astype(int)
    z_candidates = z_candidates[z_candidates < D - 1]
    z_slice_vals = sorted(set(int(z) for z in z_candidates))[:z_slices]
    z_slice_vals = sorted(set(z_slice_vals))

    # ----- 2. Direction vector -----
    angle_rad = math.radians(direction_deg)
    dx = math.cos(angle_rad)
    dy = -math.sin(angle_rad)
    u_inlet = min(0.09, wind_speed / 50.0)
    u_x_init = dx * u_inlet
    u_y_init = dy * u_inlet

    # Pre-compute 3D expandable mask (vectorised)
    type_data = map_.type_map.data  # (W, H, D), int8
    expandable_3d = (type_data != TYPES.OBSTACLE) & (type_data != TYPES.INFLATION)

    # ----- 3. Run LBM on each slice -----
    slice_winds = []  # list of (z, wx, wy)

    for z in z_slice_vals:
        # Build 2D obstacle mask at this Z-level (vectorised)
        obs_2d = ~expandable_3d[:, :, z]

        free_count = int((~obs_2d).sum())
        if free_count < 100:
            if verbose:
                print(f"  Z={z}: too few free cells ({free_count}), skipping LBM")
            wx = np.zeros((W, H), dtype=float)
            wy = np.zeros((W, H), dtype=float)
            wx[~obs_2d] = dx * wind_speed
            wy[~obs_2d] = dy * wind_speed
            slice_winds.append((z, wx, wy))
            continue

        if verbose:
            print(f"  LBM slice Z={z}: {free_count} free cells, {n_steps} steps...")

        # Reuse existing 2D LBM solver
        ux, uy = _run_lbm(obs_2d, u_x_init, u_y_init, n_steps, omega, False)

        # Scale to real wind speed
        scale = wind_speed / u_inlet if u_inlet > 0 else 1.0
        wx_2d = ux * scale
        wy_2d = uy * scale
        wx_2d[obs_2d] = 0.0
        wy_2d[obs_2d] = 0.0
        slice_winds.append((z, wx_2d, wy_2d))

    # ----- 4. Vertical interpolation with building-awareness (vectorised) -----
    wind_3d = np.zeros((W, H, D, 3), dtype=float)
    z_vals = np.array([s[0] for s in slice_winds], dtype=float)

    # Stack all slice wind arrays for vectorised interpolation
    wx_stack = np.stack([sw[1] for sw in slice_winds], axis=0)  # (n_slices, W, H)
    wy_stack = np.stack([sw[2] for sw in slice_winds], axis=0)

    for zi in range(D):
        if zi <= z_vals[0]:
            wind_3d[:, :, zi, 0] = wx_stack[0]
            wind_3d[:, :, zi, 1] = wy_stack[0]
        elif zi >= z_vals[-1]:
            wind_3d[:, :, zi, 0] = wx_stack[-1]
            wind_3d[:, :, zi, 1] = wy_stack[-1]
        else:
            idx = np.searchsorted(z_vals, zi)
            z_a, z_b = z_vals[idx - 1], z_vals[idx]
            t = (float(zi) - z_a) / (z_b - z_a)
            wind_3d[:, :, zi, 0] = wx_stack[idx - 1] * (1.0 - t) + wx_stack[idx] * t
            wind_3d[:, :, zi, 1] = wy_stack[idx - 1] * (1.0 - t) + wy_stack[idx] * t

    # ----- 5. Vertical component & building-top effects (vectorised) -----
    # Building heights per (x,y) column
    obs_3d = ~expandable_3d  # (W, H, D)
    obs_any = np.any(obs_3d, axis=2)  # (W, H)
    bh = np.zeros((W, H), dtype=float)
    if obs_any.any():
        bh[obs_any] = np.argmax(obs_3d[obs_any], axis=1).astype(float)

    # Compute vertical wind for all cells at once
    for zi in range(D):
        speed_xy = np.sqrt(wind_3d[:, :, zi, 0]**2 + wind_3d[:, :, zi, 1]**2)  # (W, H)
        z_above = np.maximum(0.0, float(zi) - bh)  # (W, H)
        blend_mask = (z_above > 0.0) & (z_above < building_blend_width) & expandable_3d[:, :, zi]
        not_blend = expandable_3d[:, :, zi] & ~blend_mask
        t_blend = (1.0 - z_above / building_blend_width) ** 2
        wind_3d[:, :, zi, 2][blend_mask] = speed_xy[blend_mask] * 0.12 * t_blend[blend_mask]
        wind_3d[:, :, zi, 2][not_blend] = speed_xy[not_blend] * 0.02

    # ----- 6. Vertical Gaussian smoothing -----
    for c in range(3):
        wind_3d[:, :, :, c] = gaussian_filter(
            wind_3d[:, :, :, c], sigma=(0.4, 0.4, smooth_sigma)
        )

    # ----- 7. Zero obstacle cells (vectorised) -----
    wind_3d[~expandable_3d] = 0.0

    if verbose:
        spd = np.sqrt((wind_3d**2).sum(axis=-1))
        free = spd[spd > 0.1]
        print(f"  Layered LBM 3D: max={spd.max():.2f}  "
              f"mean(free)={free.mean():.2f}  shape={wind_3d.shape}")

    return wind_3d


# ============================================================================
# Convenience helpers
# ============================================================================

def generate_3d_wind_for_map(
    map_: Grid,
    mode: str = "esdf",
    wind_speed: float = 5.0,
    direction_deg: float = 270.0,
    n_steps: int = 12000,
    z_slices: int = 5,
    verbose: bool = False,
) -> np.ndarray:
    """Generate 3D wind and store it directly into the Grid object.

    After calling this, ``map_.wind_at_point((x, y, z))`` returns the
    wind vector in O(1).

    Parameters
    ----------
    map_ : Grid (3D)
    mode : str      "esdf", "potential", or "layered_lbm".
    wind_speed : float         Target wind speed in m/s.
    direction_deg : float      Wind direction (0°=+X, 90°=+Y).
    n_steps : int              LBM iterations (layered_lbm mode only).
    z_slices : int             Number of Z-slices for potential/layered_lbm.
    verbose : bool

    Returns
    -------
    wind_3d : np.ndarray       shape (W, H, D, 3), m/s.
    """
    if mode == "esdf":
        wind_3d = generate_esdf_wind_3d(
            map_, wind_speed=wind_speed, direction_deg=direction_deg,
            verbose=verbose,
        )
    elif mode == "potential":
        wind_3d = generate_potential_flow_wind_3d(
            map_, wind_speed=wind_speed, direction_deg=direction_deg,
            n_slice=z_slices, verbose=verbose,
        )
    elif mode == "layered_lbm":
        wind_3d = generate_layered_lbm_wind_3d(
            map_, wind_speed=wind_speed, direction_deg=direction_deg,
            z_slices=z_slices, n_steps=n_steps, verbose=verbose,
        )
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose 'esdf', 'potential', or 'layered_lbm'.")

    map_.set_dense_wind_3d(wind_3d)

    # Store metadata for visualization
    map_.wind_metadata["generation_mode"] = mode
    map_.wind_metadata["speed_unit"] = "m/s"
    map_.wind_metadata["default_stride"] = (
        max(1, map_.shape[0] // 12),
        max(1, map_.shape[1] // 12),
        max(1, map_.shape[2] // 10),
    )
    # Choose a few representative Z-levels for quiver plots
    z_mid = map_.shape[2] // 2
    map_.wind_metadata["default_z_levels"] = [
        max(4, map_.shape[2] // 8),
        z_mid,
        min(map_.shape[2] - 4, map_.shape[2] * 3 // 4),
    ]
    map_.wind_metadata["direction_deg"] = direction_deg
    map_.wind_metadata["wind_speed"] = wind_speed

    return wind_3d


def compute_wind_gradient_3d(wind_3d: np.ndarray) -> np.ndarray:
    """Compute wind speed gradient magnitude for adaptive step size.

    Parameters
    ----------
    wind_3d : np.ndarray    shape (W, H, D, 3).

    Returns
    -------
    grad : np.ndarray       shape (W, H, D), normalized to [0, 1].
    """
    speed = np.sqrt((wind_3d**2).sum(axis=-1))
    gx = sobel(speed, axis=0)
    gy = sobel(speed, axis=1)
    gz = sobel(speed, axis=2)
    grad = np.sqrt(gx**2 + gy**2 + gz**2)
    gmax = grad.max()
    if gmax > 1e-6:
        grad /= gmax
    return grad

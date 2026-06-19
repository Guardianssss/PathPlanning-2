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

_LBM_E = np.array([
    [0, 0], [1, 0], [-1, 0], [0, 1], [0, -1],
    [1, 1], [-1, 1], [1, -1], [-1, -1],
], dtype=float)
_LBM_W = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
_LBM_OPP = [0, 2, 1, 4, 3, 8, 7, 6, 5]


def _lbm_equilibrium(rho, ux, uy):
    """Compute D2Q9 equilibrium distribution.

    Array layout is [y, x] (axis 0 = y, axis 1 = x).
    E[i,0] shifts along axis 0 (y), E[i,1] shifts along axis 1 (x).
    Macroscopic decode: ux = Σ(f·E[:,1])/ρ, uy = Σ(f·E[:,0])/ρ.
    To match: cu = E[i,1]*ux + E[i,0]*uy.
    """
    usqr = ux**2 + uy**2
    f_eq = np.zeros((9, rho.shape[0], rho.shape[1]))
    for i in range(9):
        cu = _LBM_E[i, 1] * ux + _LBM_E[i, 0] * uy
        f_eq[i] = _LBM_W[i] * rho * (1.0 + 3.0*cu + 4.5*cu**2 - 1.5*usqr)
    return f_eq


def _run_lbm(obs, u_x_init, u_y_init, n_steps, omega, verbose):
    """Core LBM D2Q9 solver.  obs[y,x]. u_x_init/u_y_init are scalar lattice velocities."""
    W, H = obs.shape[1], obs.shape[0]  # obs is [y, x]
    OPP = _LBM_OPP

    rho = np.ones_like(obs, dtype=np.float64)
    ux = np.where(obs, 0.0, u_x_init)
    uy = np.where(obs, 0.0, u_y_init)
    f = _lbm_equilibrium(rho, ux, uy)

    # Detect which axis is the flow axis
    flow_x = abs(u_x_init) >= abs(u_y_init)

    for step in range(n_steps):
        f_eq = _lbm_equilibrium(rho, ux, uy)
        f_post = f + omega * (f_eq - f)

        # Streaming — non-periodic: use pad+slice instead of np.roll
        #   np.roll creates periodic wraparound between opposite walls,
        #   which breaks symmetry. Pad with zeros, then slice to shift.
        #   Convention: E[i]=(dx,dy), dx shifts axis=1 (x), dy shifts axis=0 (y)
        #   Positive dy = shift up = values move from row r to row r+1
        #     → pad BOTTOM (axis=0, after), take [:H]
        #   Negative dy = shift down = values move from row r to row r-1
        #     → pad TOP (axis=0, before), take [(-dy):]
        f_new = np.zeros_like(f_post)
        for i in range(9):
            dx = int(_LBM_E[i, 0])  # x-shift (axis=1)
            dy = int(_LBM_E[i, 1])  # y-shift (axis=0)
            src = f_post[i]
            # Shift along x (axis=1)
            if dx > 0:
                src = np.pad(src, ((0,0),(dx,0)), mode='constant')[:, :W]
            elif dx < 0:
                src = np.pad(src, ((0,0),(0,-dx)), mode='constant')[:, -dx:]
            # Shift along y (axis=0)
            if dy > 0:
                src = np.pad(src, ((0,dy),(0,0)), mode='constant')[:H, :]
            elif dy < 0:
                src = np.pad(src, ((-dy,0),(0,0)), mode='constant')[-dy:, :]
            f_new[i] = src

        # Obstacle bounce-back
        for i in range(9):
            f_new[OPP[i]][obs] = f_post[i][obs]

        # Wall free-slip (on walls perpendicular to flow)
        #   obs layout [y,x]: axis 0 = y, axis 1 = x
        if flow_x:
            # Horizontal flow → free-slip on top/bottom (y=0, y=H-1)
            for d in [(3,4),(4,3),(5,8),(8,5),(6,7),(7,6)]:
                f_new[d[0], :, 0] = f_post[d[1], :, 0]
                f_new[d[0], :, H-1] = f_post[d[1], :, H-1]
        else:
            # Vertical flow → free-slip on left/right (x=0, x=W-1)
            for d in [(1,2),(2,1),(5,6),(6,5),(7,8),(8,7)]:
                f_new[d[0], 0, :] = f_post[d[1], 0, :]
                f_new[d[0], W-1, :] = f_post[d[1], W-1, :]
            # Also apply free-slip on the OUTLET side only (not inlet)
            if u_y_init > 0:
                # Upward: outlet at y=H-1, skip y=0 (inlet)
                for d in [(3,4),(4,3),(5,8),(8,5),(6,7),(7,6)]:
                    f_new[d[0], :, H-1] = f_post[d[1], :, H-1]
            else:
                # Downward: outlet at y=0, skip y=H-1 (inlet)
                for d in [(3,4),(4,3),(5,8),(8,5),(6,7),(7,6)]:
                    f_new[d[0], :, 0] = f_post[d[1], :, 0]

        f = f_new

        # Inlet BC — set equilibrium at inlet, simple copy at outlet
        #   For diagonal winds, BOTH components are applied at the inlet face.
        if flow_x:
            rho_col = np.ones((1, H))
            ux_col = np.full((1, H), abs(u_x_init))
            uy_col = np.full((1, H), u_y_init)
            f[:, 0, :] = _lbm_equilibrium(rho_col, ux_col, uy_col).reshape(9, H)
            f[:, W-1, :] = f[:, W-2, :]
        else:
            rho_row = np.ones((W, 1))
            ux_row = np.full((W, 1), u_x_init)
            uy_row = np.full((W, 1), u_y_init)
            if u_y_init > 0:
                # Upward flow: inlet at bottom (y=0), outlet at top (y=H-1)
                f[:, :, 0] = _lbm_equilibrium(rho_row, ux_row, uy_row).reshape(9, W)
                f[:, :, H-1] = f[:, :, H-2]
            else:
                # Downward flow: inlet at top (y=H-1), outlet at bottom (y=0)
                f[:, :, H-1] = _lbm_equilibrium(rho_row, ux_row, uy_row).reshape(9, W)
                f[:, :, 0] = f[:, :, 1]

        # Macroscopic — E[:,1]=x-component → ux, E[:,0]=y-component → uy
        rho = np.maximum(np.sum(f, axis=0), 0.5)
        ux = np.clip(np.sum(f * _LBM_E[:, 1].reshape(9, 1, 1), axis=0) / rho, -0.3, 0.3)
        uy = np.clip(np.sum(f * _LBM_E[:, 0].reshape(9, 1, 1), axis=0) / rho, -0.3, 0.3)
        ux[obs] = 0.0
        uy[obs] = 0.0

        # Enforce inlet BC on macroscopic fields (prevent numerical drift)
        if flow_x:
            # Horizontal flow: inlet at x=0 (first column)
            ux[:, 0] = abs(u_x_init)
            uy[:, 0] = u_y_init
        else:
            if u_y_init > 0:
                # Upward flow: inlet at y=0 (first row)
                ux[0, :] = u_x_init
                uy[0, :] = u_y_init
            else:
                # Downward flow: inlet at y=H-1 (last row)
                ux[H-1, :] = u_x_init
                uy[H-1, :] = u_y_init

        if verbose and (step + 1) % 2000 == 0:
            free = ~obs
            spd = np.sqrt(ux**2 + uy**2)
            print(f"  LBM step {step+1}/{n_steps}  "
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
    direction : str             Preset direction: "right" (0°), "down" (270°),
                                "left" (180°), "up" (90°).
    direction_deg : float       Arbitrary direction in degrees (0°=right, 90°=up,
                                180°=left, 270°=down). Overrides ``direction``.
    n_steps : int               LBM iterations (~15000 for 100×100).
    omega : float               BGK relaxation parameter.
    verbose : bool              Print convergence info.

    Returns
    -------
    wind_x, wind_y : np.ndarray  shape (W, H), m/s. Obstacle cells are zero.
    """
    W, H = int(map_.shape[0]), int(map_.shape[1])

    # Obstacle mask [y, x] for LBM
    obs = np.zeros((H, W), dtype=bool)
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                obs[y, x] = True

    # Determine wind direction vector
    if direction_deg is not None:
        angle_rad = math.radians(direction_deg)
        dx = math.cos(angle_rad)
        dy = -math.sin(angle_rad)  # screen coords: y-down
    else:
        _dir_map = {"right": (1, 0), "down": (0, -1), "left": (-1, 0), "up": (0, 1)}
        dx, dy = _dir_map.get(direction, (1, 0))

    # LBM lattice velocity (cap at 0.09 for stability)
    u_inlet = min(0.09, wind_speed / 50.0)
    u_x_init = dx * u_inlet
    u_y_init = dy * u_inlet

    # Run LBM
    ux, uy = _run_lbm(obs, u_x_init, u_y_init, n_steps, omega, verbose)

    # Scale to real wind speed
    scale = wind_speed / u_inlet
    wind_x = ux * scale
    wind_y = uy * scale
    wind_x[obs] = 0.0
    wind_y[obs] = 0.0

    # Convert from [y, x] to [x, y] output format
    out_x = np.zeros((W, H), dtype=np.float64)
    out_y = np.zeros((W, H), dtype=np.float64)
    for x in range(W):
        for y in range(H):
            out_x[x, y] = wind_x[y, x]
            out_y[x, y] = wind_y[y, x]

    return out_x, out_y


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

    Parameters
    ----------
    map_ : Grid
    wind_speed : float
    direction : str
    direction_deg : float       Overrides ``direction`` if set.
    n_steps : int
    verbose : bool

    Returns
    -------
    wind_x, wind_y : np.ndarray  shape (W, H)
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
    """Batch generate wind fields for a list of maps (for training datasets).

    Each map gets a random wind speed and direction drawn from the given ranges.

    Parameters
    ----------
    maps : list of Grid
    wind_speed_range : tuple   (min_speed, max_speed) in m/s.
    direction_range : tuple    (min_deg, max_deg) for wind direction.
    n_steps : int              LBM iterations per map.
    seed : int                 Random seed for reproducibility.
    verbose : bool

    Returns
    -------
    results : list of (wind_x, wind_y) tuples
    """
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
    """Compute wind gradient magnitude for adaptive step size.

    Uses Sobel filter to compute the gradient of the wind speed field.

    Parameters
    ----------
    wind_x, wind_y : np.ndarray  shape (W, H)

    Returns
    -------
    gradient : np.ndarray  shape (W, H), normalized to [0, 1].
    """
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
    """Multi-source wind field with smooth blending and corridor channelling.

    Parameters
    ----------
    map_ : Grid
    sources : list of dict
        Each source: ``{"zone": ((x0,x1),(y0,y1)), "vector": (vx,vy)}``.
    blend_width : float
    corridor_strength : float
    venturi_factor : float
    smooth_sigma : float

    Returns
    -------
    wind_x, wind_y : np.ndarray  shape (W, H)
    """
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

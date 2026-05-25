"""
@file: corridor_wind.py
@brief: Obstacle-aware dense 2D wind field generators.

Two modes:
  - ``generate_corridor_wind`` — single uniform base wind + corridor channelling.
  - ``generate_multi_source_wind`` — multiple wind sources blending in the
    middle, with corridor channelling on top.

Typical usage::

    from common.wind.corridor_wind import generate_multi_source_wind
    map_ = ...
    wx, wy = generate_multi_source_wind(map_, sources=[
        {"zone": ((0,50), (0,100)),  "vector": (5, 0)},   # left half -> right
        {"zone": ((0,100), (50,100)),"vector": (0, -4)},   # top half -> down
    ])
    map_.set_dense_wind_2d(wx, wy)
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, sobel

from python_motion_planning.common import Grid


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
        The map; ``is_expandable`` determines free / obstacle cells.
    base_wind : tuple
        Base wind (vx, vy) used in open areas.
    open_threshold : float
        ESDF distance below which a cell is considered "near obstacles"
        and corridor channelling kicks in.
    venturi_factor : float
        Maximum speed boost in the narrowest passages (actual boost =
        ``1 + venturi * alpha`` where alpha = 1 - d / open_threshold).
    smooth_sigma : float
        Gaussian sigma for smoothing the final wind field.

    Returns
    -------
    wind_x, wind_y : np.ndarray
        Two float arrays of shape ``(W, H)`` with the x/y wind components.
    """
    W, H = int(map_.shape[0]), int(map_.shape[1])

    # ----- ESDF --------------------------------------------------------
    obs_mask = np.zeros((W, H), dtype=bool)
    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                obs_mask[x, y] = True
    esdf = distance_transform_edt(~obs_mask).astype(float)

    # ----- corridor direction (perpendicular to ESDF gradient) ---------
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

    # ----- smoothing ---------------------------------------------------
    wind_x = gaussian_filter(wind_x, sigma=smooth_sigma)
    wind_y = gaussian_filter(wind_y, sigma=smooth_sigma)

    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                wind_x[x, y] = 0.0
                wind_y[x, y] = 0.0

    return wind_x, wind_y


# ---------------------------------------------------------------------------
# Multi-source complex wind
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
        Cells inside a zone get that source's full vector.  Cells between
        zones get a distance-weighted blend.
    blend_width : float
        Transition width (ESDF distance) for blending between zones.
    corridor_strength : float
        How strongly corridors deflect the blended wind (0=none, 1=full deflection).
    venturi_factor : float
        Speed multiplier in narrow gaps.
    smooth_sigma : float
        Gaussian sigma for final smoothing.

    Returns
    -------
    wind_x, wind_y : np.ndarray  shape (W, H)
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter, sobel

    W, H = int(map_.shape[0]), int(map_.shape[1])

    # Build zone masks and distance fields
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

    # Distance from each cell to each zone (outside zone = ESDF to zone boundary)
    zone_dists = np.zeros((W, H, n_zones), dtype=float)
    for k in range(n_zones):
        zone_dists[:, :, k] = distance_transform_edt(~zone_masks[k]).astype(float)

    # Weight: softmax over negative distance (cells inside zone have dist=0)
    # weight[k] = exp(-dist[k] / blend_width)
    weights = np.exp(-zone_dists / max(1.0, blend_width))
    weight_sum = weights.sum(axis=2) + 1e-12
    weights /= weight_sum[:, :, np.newaxis]

    # Blended base wind
    wind_x = np.zeros((W, H), dtype=float)
    wind_y = np.zeros((W, H), dtype=float)
    for k in range(n_zones):
        wind_x += weights[:, :, k] * zone_vectors[k][0]
        wind_y += weights[:, :, k] * zone_vectors[k][1]

    # ---- Corridor channelling on top of blended wind ----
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

    # Smooth
    wind_x = gaussian_filter(wind_x, sigma=smooth_sigma)
    wind_y = gaussian_filter(wind_y, sigma=smooth_sigma)

    for x in range(W):
        for y in range(H):
            if not map_.is_expandable((x, y)):
                wind_x[x, y] = 0.0
                wind_y[x, y] = 0.0

    return wind_x, wind_y

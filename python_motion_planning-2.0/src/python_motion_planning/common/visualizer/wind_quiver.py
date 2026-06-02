"""
@file: wind_quiver.py
@brief: Reusable wind field quiver visualization for 2D demos.

Provides a standardized wind quiver plot that normalizes arrow directions
and encodes wind speed in color (YlOrRd colormap). All demos should use
this module for consistent wind visualization.

Usage:
  from python_motion_planning.common.visualizer.wind_quiver import (
      quiver_data, plot_wind_quiver
  )

  # In your plot function:
  plot_wind_quiver(ax, map_, stride=5, min_speed=0.5)
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    _HAS_PLT = True
except ImportError:
    _HAS_PLT = False


def quiver_data(
    map_,
    stride: int = 5,
    min_speed: float = 0.5,
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract wind quiver data from a Grid map.

    Returns normalized arrow directions with raw speed for coloring.

    Args:
        map_: Grid map with dense 2D wind set via set_dense_wind_2d().
        stride: Sampling stride in grid cells.
        min_speed: Minimum wind speed to show an arrow.
        bounds: Optional (x_min, x_max, y_min, y_max). Defaults to map bounds.

    Returns:
        (qx, qy, qu, qv, qs) arrays:
          qx, qy: arrow positions (world coords)
          qu, qv: normalized direction components (unit vectors)
          qs:     raw wind speed (for color mapping)
    """
    b = map_.bounds
    x_min = float(b[0, 0]) + stride * 0.5 if bounds is None else bounds[0]
    x_max = float(b[0, 1]) if bounds is None else bounds[1]
    y_min = float(b[1, 0]) + stride * 0.5 if bounds is None else bounds[2]
    y_max = float(b[1, 1]) if bounds is None else bounds[3]

    xs = np.arange(x_min, x_max, stride, dtype=float)
    ys = np.arange(y_min, y_max, stride, dtype=float)

    qx, qy, qu, qv, qs = [], [], [], [], []
    for x in xs:
        for y in ys:
            # Skip obstacle cells
            pm = map_.world_to_map((x, y), discrete=True)
            if not map_.within_bounds(pm) or map_.type_map[pm] != 0:  # TYPES.FREE = 0
                continue

            try:
                w = map_.wind_at_point((x, y), map_frame=False)
            except Exception:
                continue
            s = float(np.linalg.norm(w))
            if s < min_speed:
                continue

            qx.append(x)
            qy.append(y)
            qu.append(w[0] / s)   # normalized direction
            qv.append(w[1] / s)   # normalized direction
            qs.append(s)           # raw speed for color

    return np.array(qx), np.array(qy), np.array(qu), np.array(qv), np.array(qs)


def plot_wind_quiver(
    ax,
    map_,
    stride: int = 5,
    min_speed: float = 0.5,
    cmap: str = "YlOrRd",
    scale: float = 0.36,
    width: float = 0.003,
    alpha: float = 0.82,
    zorder: int = 3,
    colorbar: bool = False,
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> None:
    """Plot wind field quiver on a matplotlib Axes.

    Arrows show normalized wind direction; color encodes wind speed
    using the YlOrRd colormap (yellow=slow, red=fast).

    Args:
        ax: matplotlib Axes to plot on.
        map_: Grid map with dense 2D wind.
        stride: Arrow spacing in grid cells (smaller = denser).
        min_speed: Minimum wind speed to display an arrow.
        cmap: Matplotlib colormap name for speed encoding.
        scale: Arrow scale (larger = shorter arrows).
        width: Arrow shaft width.
        alpha: Arrow transparency.
        zorder: Drawing order.
        colorbar: Whether to add a colorbar for wind speed.
        bounds: Optional (x_min, x_max, y_min, y_max).
    """
    qx, qy, qu, qv, qs = quiver_data(map_, stride, min_speed, bounds)
    if len(qx) == 0:
        return

    q = ax.quiver(
        qx, qy, qu, qv, qs,
        cmap=cmap,
        angles="xy",
        scale_units="xy",
        scale=scale,
        width=width,
        alpha=alpha,
        zorder=zorder,
        pivot="middle",
    )

    if colorbar:
        plt.colorbar(q, ax=ax, fraction=0.04, pad=0.02, label="Wind speed")

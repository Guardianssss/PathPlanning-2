"""
@file: visualizer_3d.py
@author: Wu Maojia
@update: 2025.12.20
"""
from typing import Union, Dict, List, Tuple, Any
from collections import namedtuple
import time
import os

import numpy as np
import pyvista as pv

from python_motion_planning.common.visualizer.base_visualizer import BaseVisualizer
from python_motion_planning.controller import BaseController
from python_motion_planning.common.env import TYPES, ToySimulator, Grid, CircularRobot, Node
from python_motion_planning.common.utils import Geometry

class Visualizer3D(BaseVisualizer):
    """
    Simple 3D visualizer for motion planning using pyvista.

    Args:
        window_size: Window size (width, height) (pyvista window size, unit: pixel).
        off_screen: `off_screen` argument for pyvista. Renders off screen when True. Useful for automated screenshots.
        show_axes: Whether to show axes for pyvista.
        cmap_dict: Color map for 3d voxel visualization.
    """
    def __init__(self,  
                window_size: tuple = (1200, 900),
                off_screen: bool = False,
                show_axes: bool = True,
                cmap_dict: dict = {
                    TYPES.FREE: "#ffffff",
                    TYPES.OBSTACLE: "#000000",
                    TYPES.START: "#ff0000",
                    TYPES.GOAL: "#1155cc",
                    TYPES.INFLATION: "#ffccff",
                    TYPES.EXPAND: "#eeeeee",
                    TYPES.CUSTOM: "#bbbbbb",
                }
            ):
        super().__init__()
        self.pv_plotter = pv.Plotter(window_size=list(window_size), off_screen=off_screen)
        if show_axes:
            self.pv_plotter.show_axes()
        self.pv_plotter.enable_trackball_style()
        self.pv_actors = {} 

        # colors
        self.cmap_dict = cmap_dict

    def plot_grid_map(self, grid_map: Grid, equal: bool = False, alpha_3d: dict = {
                            TYPES.FREE: 0.0,
                            TYPES.OBSTACLE: 0.1,
                            TYPES.START: 0.5,
                            TYPES.GOAL: 0.5,
                            TYPES.INFLATION: 0.0,
                            TYPES.EXPAND: 0.01,
                            TYPES.CUSTOM: 0.1,
                        }) -> None:
        '''
        Plot grid map with static obstacles.

        Args:
            map: Grid map or its type map.
            equal: Whether to set axis equal.
            alpha_3d: Alpha of occupancy for 3d visualization.
        '''
        if grid_map.dim != 3:
            raise ValueError(f"Grid map dimension must be 3.")
        
        self.grid_map = grid_map
        self.dim = grid_map.dim
        type_data = grid_map.type_map.data

        nx, ny, nz = type_data.shape

        for key, color in self.cmap_dict.items():
            alpha = alpha_3d.get(key, 0.0)
            if alpha < 1e-6:
                continue

            mask = (type_data == key)
            if not np.any(mask):
                continue

            # voxels
            points = np.argwhere(mask)

            # map → world
            points = np.array([
                self.grid_map.map_to_world(p)
                for p in points
            ])

            cloud = pv.PolyData(points)
            glyph = cloud.glyph(
                geom=pv.Cube(),
                orient=False,
                scale=False,
                factor=self.grid_map.resolution
            )

            actor = self.pv_plotter.add_mesh(
                glyph,
                color=color,
                opacity=alpha,
                show_edges=False
            )

            self.pv_actors[f"voxels_{key}"] = actor

    def plot_expand_tree(self, expand_tree: Dict[Union[Tuple[int, ...], Tuple[float, ...]], Node], 
                        edge_color: str = "#e377c2", 
                        linewidth: float = 1.0, 
                        node_alpha: float = 1.0,
                        edge_alpha: float = 1.0,
                        map_frame: bool = True) -> None:
        """
        Visualize an expand tree (e.g. RRT).
        
        Args:
            expand_tree: Dict mapping coordinate tuple -> Node (world frame).
            edge_color: Color of the edges (parent -> child).
            linewidth: Line width of edges.
            map_frame: whether path is in map frame or not (world frame)
        """
        if not isinstance(expand_tree, list):
            expand_tree = [expand_tree]

        points = []
        lines = []

        idx = 0
        for tree in expand_tree:
            for _, node in tree.items():
                cur = node.current
                if map_frame:
                    cur = self.grid_map.map_to_world(cur)

                points.append(cur)

                if node.parent is not None:
                    parent = node.parent
                    if map_frame:
                        parent = self.grid_map.map_to_world(parent)

                    points.append(parent)
                    lines.append([idx, idx + 1])
                    idx += 2
                else:
                    idx += 1

        if not points:
            return

        points = np.array(points)
        poly = pv.PolyData(points)

        if lines:
            cells = np.hstack([[2, l[0], l[1]] for l in lines])
            poly.lines = cells

        self.pv_plotter.add_mesh(
            poly,
            color=edge_color,
            line_width=linewidth
        )


    def plot_path(self, path: List[Union[Tuple[int, ...], Tuple[float, ...]]], 
                    color: str = "#13ae00", 
                    linewidth: float = 5, map_frame: bool = True) -> None:
        '''
        Plot path-like information.
        The meaning of parameters are similar to pyvista.Plotter.add_mesh (https://docs.pyvista.org/api/plotting/_autosummary/pyvista.plotter.add_mesh#pyvista.Plotter.add_mesh).

        Args:
            path: point list of path
            color: color of path
            linewidth: linewidth of path
            map_frame: whether path is in map frame or not (world frame)
        '''
        if len(path) == 0:
            return

        if map_frame:
            path = [self.grid_map.map_to_world(point) for point in path]

        path = np.array(path)

        path_line = pv.lines_from_points(path)
        self.pv_plotter.add_mesh(
            path_line,
            color=color,
            line_width=linewidth
        )

    def plot_points(
        self,
        points: List[Union[Tuple[int, ...], Tuple[float, ...]]],
        color: str = "#000000",
        point_size: float = 12,
        render_points_as_spheres: bool = True,
        map_frame: bool = True,
    ) -> None:
        """
        Plot standalone points.

        Args:
            points: point list
            color: point color
            point_size: rendered point size
            render_points_as_spheres: whether to render points as spheres
            map_frame: whether points are in map frame or not
        """
        if len(points) == 0:
            return

        if map_frame:
            points = [self.grid_map.map_to_world(point) for point in points]

        cloud = pv.PolyData(np.asarray(points))
        self.pv_plotter.add_mesh(
            cloud,
            color=color,
            point_size=point_size,
            render_points_as_spheres=render_points_as_spheres,
        )

    def plot_wind_field(
        self,
        grid_map: Grid,
        stride: Tuple[int, int, int] = (8, 8, 6),
        z_levels: List[float] = None,
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = None,
        scale: float = 2.0,
        min_magnitude: float = 0.1,
        opacity: float = 0.75,
        cmap: str = "viridis",
        show_scalar_bar: bool = True,
        map_frame: bool = True,
        speed_unit: str = None,
    ) -> None:
        points, vectors = grid_map.sample_wind_field(
            stride=stride,
            z_levels=z_levels,
            bounds=bounds,
            map_frame=map_frame,
            min_magnitude=min_magnitude,
        )
        if len(points) == 0:
            return

        magnitudes = np.linalg.norm(vectors, axis=1)
        cloud = pv.PolyData(points)
        cloud["vectors"] = vectors
        cloud["magnitude"] = magnitudes
        glyph = cloud.glyph(orient="vectors", scale="magnitude", factor=scale, geom=pv.Arrow())
        unit_label = speed_unit or grid_map.wind_metadata.get("speed_unit", "m/s")
        actor = self.pv_plotter.add_mesh(
            glyph,
            scalars="magnitude",
            cmap=cmap,
            opacity=opacity,
            show_scalar_bar=show_scalar_bar,
            scalar_bar_args={"title": f"Wind Speed ({unit_label})"},
        )
        self.pv_actors["wind_field"] = actor

    def plot_wind_layer_boxes(
        self,
        grid_map: Grid,
        opacity: float = 0.12,
        color: str = "#4ea3ff",
        show_labels: bool = False,
    ) -> None:
        if not grid_map.wind_layers:
            return
        actors = []
        for idx, layer in enumerate(grid_map.wind_layers):
            bounds = layer["bounds"]
            center_map = tuple((bounds[d][0] + bounds[d][1]) * 0.5 for d in range(3))
            size_x = bounds[0][1] - bounds[0][0] + 1.0
            size_y = bounds[1][1] - bounds[1][0] + 1.0
            size_z = bounds[2][1] - bounds[2][0] + 1.0
            center_world = grid_map.map_to_world(tuple(int(round(v)) for v in center_map))
            box = pv.Cube(center=center_world, x_length=size_x, y_length=size_y, z_length=size_z)
            actors.append(
                self.pv_plotter.add_mesh(box, color=color, opacity=opacity, style="wireframe")
            )
            if show_labels:
                label = layer.get("label", f"wind_{idx}")
                self.pv_plotter.add_point_labels(np.asarray([center_world]), [label], font_size=12, show_points=False)
        self.pv_actors["wind_layer_boxes"] = actors

    def clear_wind_field(self) -> None:
        for key in ["wind_field", "wind_layer_boxes"]:
            actor = self.pv_actors.pop(key, None)
            if actor is None:
                continue
            if isinstance(actor, list):
                for item in actor:
                    self.pv_plotter.remove_actor(item)
            else:
                self.pv_plotter.remove_actor(actor)

    def set_title(self, title: str) -> None:
        """
        Set title.

        Args:
            title: Title.
        """
        self.pv_plotter.add_text(title, position='upper_edge', font_size=14, color='black')

    def clean(self):
        """
        Clean plot.
        """
        self.pv_plotter.clear()
        self.pv_actors = {}

    def update(self):
        """
        Update plot.
        """
        self.pv_plotter.render()

    def savefig(self, filename, *args, **kwargs):
        """
        Save figure. 

        Args:
            filename: Filename to save.
            *args: See pyvista.Plotter.screenshot.
            **kwargs: See pyvista.Plotter.screenshot.
        """
        self.pv_plotter.screenshot(filename=filename, *args, **kwargs)

    def show(self):
        """
        Show plot.
        """
        self.pv_plotter.reset_camera()
        self.pv_plotter.enable_trackball_style()
        self.pv_plotter.show(interactive=True, auto_close=True)

    def close(self):
        """
        Close plot.
        """
        self.pv_plotter.close()

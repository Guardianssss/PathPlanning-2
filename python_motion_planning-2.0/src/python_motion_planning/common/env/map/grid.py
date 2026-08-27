"""
@file: grid.py
@author: Wu Maojia
@update: 2025.12.20
"""
from itertools import product
import math
from typing import Any, Iterable, Optional, Union, Tuple, Callable, List, Dict
import time

import numpy as np
from scipy import ndimage

from python_motion_planning.common.env.map.base_map import BaseMap
from python_motion_planning.common.env import Node, TYPES
from python_motion_planning.common.utils.geometry import Geometry


class GridTypeMap:
    """
    Class for Grid Type Map. It is like a np.ndarray, except that its shape and dtype are fixed.

    Args:
        type_map: The np.ndarray type map.

    Examples:
        >>> type_map = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.int8)
        >>> grid_type_map = GridTypeMap(type_map)
        >>> grid_type_map
        GridTypeMap(data=
        [[0 0 0]
         [0 1 0]
         [0 0 0]]
        , shape=(3, 3), dtype=int8)

        >>> grid_type_map.data
        array([[0, 0, 0],
               [0, 1, 0],
               [0, 0, 0]], dtype=int8)

        >>> grid_type_map.shape
        (3, 3)

        >>> grid_type_map.dtype
        dtype('int8')
    """
    def __init__(self, type_map: np.ndarray):
        self._data = np.asarray(type_map)
        self._shape = self._data.shape
        self._dtype = self._data.dtype
        
        self._dtype_options = [np.int8, np.int16, np.int32, np.int64]
        if self._dtype not in self._dtype_options:
            raise ValueError("Dtype must be one of {} instead of {}. If you are not sure, set it to `np.int8`.".format(self._dtype_options, self._dtype))

    def __str__(self) -> str:
        return "GridTypeMap(data=\n{}\n, shape={}, dtype={})".format(self._data, self._shape, self._dtype)

    def __repr__(self) -> str:
        return self.__str__()

    def __getitem__(self, idx):
        return self._data[idx]

    def __setitem__(self, idx, value):
        self._data[idx] = value

    @property
    def data(self) -> np.ndarray:
        return self._data.view()

    @property
    def shape(self) -> Tuple:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype


class Grid(BaseMap):
    """
    Class for Grid Map.
    The shape of each dimension of the grid map is determined by the base world and resolution.
    For each dimension, the conversion equation is: shape_grid = shape_world * resolution + 1
    For example, if the base world is (30, 40) and the resolution is 0.5, the grid map will be (30 * 0.5 + 1, 40 * 0.5 + 1) = (61, 81).

    Args:
        bounds: The size of map in the world (shape: (n, 2) (n>=2)). bounds[i, 0] means the lower bound of the world in the i-th dimension. bounds[i, 1] means the upper bound of the world in the i-th dimension.
        resolution: resolution of the grid map
        type_map: initial type map of the grid map (its shape must be the same as the converted grid map shape, and its dtype must be int)
        inflation_radius: radius of the inflation

    Examples:
        >>> grid_map = Grid(bounds=[[0, 51], [0, 31]], resolution=0.5)
        >>> grid_map
        Grid(bounds=[[ 0. 51.]
         [ 0. 31.]], resolution=0.5)

        >>> grid_map.bounds    # bounds of the base world
        array([[ 0., 51.],
               [ 0., 31.]])

        >>> grid_map.dim
        2

        >>> grid_map.resolution
        0.5

        >>> grid_map.shape   # shape of the grid map
        (102, 62)

        >>> grid_map.dtype
        dtype('int8')

        >>> grid_map.type_map
        GridTypeMap(data=
        [[0 0 0 ... 0 0 0]
         [0 0 0 ... 0 0 0]
         [0 0 0 ... 0 0 0]
         ...
         [0 0 0 ... 0 0 0]
         [0 0 0 ... 0 0 0]
         [0 0 0 ... 0 0 0]]
        , shape=(102, 62), dtype=int8)

        >>> grid_map.map_to_world((1, 2))
        (0.75, 1.25)

        >>> grid_map.world_to_map((0.5, 1.0))
        (0, 2)

        >>> grid_map.get_neighbors(Node((1, 2)))
        [Node((0, 1), (1, 2), 0, 0), Node((0, 2), (1, 2), 0, 0), Node((0, 3), (1, 2), 0, 0), Node((1, 1), (1, 2), 0, 0), Node((1, 3), (1, 2), 0, 0), Node((2, 1), (1, 2), 0, 0), Node((2, 2), (1, 2), 0, 0), Node((2, 3), (1, 2), 0, 0)]

        >>> grid_map.get_neighbors(Node((1, 2)), diagonal=False)
        [Node((2, 2), (1, 2), 0, 0), Node((0, 2), (1, 2), 0, 0), Node((1, 3), (1, 2), 0, 0), Node((1, 1), (1, 2), 0, 0)]

        >>> grid_map[1, 0] = TYPES.OBSTACLE     # place an obstacle
        >>> grid_map.get_neighbors(Node((0, 0)))    # limited within the bounds
        [Node((0, 1), (0, 0), 0, 0), Node((1, 1), (0, 0), 0, 0)]

        >>> grid_map.get_neighbors(Node((grid_map.shape[0] - 1, grid_map.shape[1] - 1)), diagonal=False)  # limited within the boundss
        [Node((100, 61), (101, 61), 0, 0), Node((101, 60), (101, 61), 0, 0)]

        >>> grid_map.line_of_sight((1, 2), (3, 6))
        [(1, 2), (1, 3), (2, 4), (2, 5), (3, 6)]

        >>> grid_map.line_of_sight((1, 2), (1, 2))
        [(1, 2)]

        >>> grid_map.in_collision((1, 2), (3, 6))
        False

        >>> grid_map[1, 3] = TYPES.OBSTACLE
        >>> grid_map.update_esdf()
        >>> grid_map.in_collision((1, 2), (3, 6))
        True
    """
    def __init__(self, 
                bounds: Iterable = [[0, 30], [0, 40]], 
                resolution: float = 1.0, 
                type_map: Union[GridTypeMap, np.ndarray] = None,
                inflation_radius: float = 0.0,
                ) -> None:
        super().__init__(bounds)

        self._resolution = resolution
        shape = tuple([int((self.bounds[i, 1] - self.bounds[i, 0]) / self.resolution) for i in range(self.dim)])

        if type_map is None:
            self.type_map = GridTypeMap(np.zeros(shape, dtype=np.int8))
        else:
            if type_map.shape != shape:
                raise ValueError("Shape must be {} instead of {} with given bounds={} and resolution={}".format(shape, type_map.shape, self.bounds, self.resolution))

            if isinstance(type_map, GridTypeMap):
                self.type_map = type_map
            elif isinstance(type_map, np.ndarray):
                self.type_map = GridTypeMap(type_map)        
            else:
                raise ValueError("Type map must be GridTypeMap or numpy.ndarray instead of {}".format(type(type_map)))

        self._precompute_offsets()
        
        self._esdf = np.zeros(self.shape, dtype=np.float32)
        # self.update_esdf()    # updated in self.inflate_obstacles()

        self.wind_field_enabled = False
        self.wind_base = np.zeros(3, dtype=float)
        self.wind_bias = np.zeros(3, dtype=float)
        self.wind_layers: List[Dict[str, Any]] = []
        self.wind_metadata: Dict[str, Any] = {}
        self.reference_altitude: Optional[float] = None
        # Per-cell dense 2D wind arrays (shape (W,H)), set by set_dense_wind_2d()
        self._dense_wind_x: Optional[np.ndarray] = None
        self._dense_wind_y: Optional[np.ndarray] = None
        # Per-cell dense 3D wind arrays (shape (W,H,D,3)), set by set_dense_wind_3d()
        self._dense_wind_3d: Optional[np.ndarray] = None
        self._segment_wind_cache: Dict[tuple, np.ndarray] = {}
        self._segment_wind_cache_limit = 65_536
        self._max_wind_speed_cache: Optional[float] = None

        self.inflation_radius = inflation_radius
        if self.inflation_radius >= 1:
            self.inflate_obstacles(self.inflation_radius)
    
    def __str__(self) -> str:
        return "Grid(bounds={}, resolution={})".format(self.bounds, self.resolution)

    def __repr__(self) -> str:
        return self.__str__()

    @property
    def resolution(self) -> float:
        return self._resolution
    
    @property
    def shape(self) -> tuple:
        return self.type_map.shape
    
    @property
    def dtype(self) -> np.dtype:
        return self.type_map.dtype
    
    @property
    def esdf(self) -> np.ndarray:
        return self._esdf
    
    @property
    def data(self) -> np.ndarray:
        return self.type_map.data
    
    def __getitem__(self, idx):
        return self.type_map[idx]

    def __setitem__(self, idx, value):
        self.type_map[idx] = value

    def map_to_world(self, point: tuple) -> Tuple[float, ...]:
        """
        Convert map coordinates to world coordinates.
        
        Args:
            point: Point in map coordinates.
        
        Returns:
            point: Point in world coordinates.
        """
        if len(point) != self.dim:
            raise ValueError("Point dimension does not match map dimension.")

        return tuple((x + 0.5) * self.resolution + float(self.bounds[i, 0]) for i, x in enumerate(point))

    def world_to_map(self, point: Tuple[float, ...], discrete: bool = True) -> tuple:
        """
        Convert world coordinates to map coordinates.
        
        Args:
            point: Point in world coordinates.
            discrete: Whether to round the coordinates to the nearest integer.
        
        Returns:
            point: Point in map coordinates.
        """
        if len(point) != self.dim:
            raise ValueError("Point dimension does not match map dimension.")
        
        point_map = tuple((x - float(self.bounds[i, 0])) * (1.0 / self.resolution) - 0.5 for i, x in enumerate(point))
        if discrete:
            point_map = self.point_float_to_int(point_map)
        return point_map

    def set_wind_field(
        self,
        wind_base: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        wind_layers: Optional[List[Dict[str, Any]]] = None,
        wind_bias: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        reference_altitude: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self.dim != 3:
            raise ValueError("Wind field is only supported for 3D Grid maps.")
        self.wind_base = np.asarray(wind_base, dtype=float)
        if self.wind_base.shape != (3,):
            raise ValueError("wind_base must be a 3D vector.")
        self.wind_bias = np.asarray(wind_bias, dtype=float)
        if self.wind_bias.shape != (3,):
            raise ValueError("wind_bias must be a 3D vector.")
        self.wind_layers = []
        for layer in wind_layers or []:
            bounds = layer.get("bounds")
            vector = np.asarray(layer.get("vector", (0.0, 0.0, 0.0)), dtype=float)
            if bounds is None or len(bounds) != 3:
                raise ValueError("Each wind layer must provide 3D bounds.")
            if vector.shape != (3,):
                raise ValueError("Each wind layer vector must be a 3D vector.")
            self.wind_layers.append(
                {
                    "bounds": tuple((float(low), float(high)) for low, high in bounds),
                    "vector": tuple(float(v) for v in vector.tolist()),
                    **{key: value for key, value in layer.items() if key not in {"bounds", "vector"}},
                }
            )
        self.reference_altitude = None if reference_altitude is None else float(reference_altitude)
        self.wind_metadata = dict(metadata or {})
        self.wind_field_enabled = bool(np.linalg.norm(self.wind_base + self.wind_bias) > 1e-9 or self.wind_layers)
        self._invalidate_wind_caches()

    def clear_wind_field(self) -> None:
        self.wind_field_enabled = False
        self.wind_base = np.zeros(3, dtype=float)
        self.wind_bias = np.zeros(3, dtype=float)
        self.wind_layers = []
        self.wind_metadata = {}
        self.reference_altitude = None
        self._dense_wind_x = None
        self._dense_wind_y = None
        self._dense_wind_3d = None
        self._invalidate_wind_caches()

    def set_dense_wind_2d(self, wind_x: "np.ndarray", wind_y: "np.ndarray") -> None:
        """Attach per-cell 2D wind vectors directly.

        ``wind_x`` and ``wind_y`` must be float arrays of shape ``(W, H)``
        matching the grid dimensions.  After calling, ``has_wind_field()``
        returns True and ``wind_at_point`` queries these arrays in O(1).
        """
        if wind_x.shape != (self.shape[0], self.shape[1]) or wind_y.shape != wind_x.shape:
            raise ValueError(
                f"wind arrays must have shape {tuple(self.shape)}, got {wind_x.shape} / {wind_y.shape}"
            )
        self._dense_wind_x = np.asarray(wind_x, dtype=float)
        self._dense_wind_y = np.asarray(wind_y, dtype=float)
        self.wind2d_enabled = True   # for 2D duck-typing compatibility
        self.wind_field_enabled = True
        self._invalidate_wind_caches()

    def set_wind_layers_2d(
        self,
        base: tuple = (0.0, 0.0),
        layers: list = None,
    ) -> None:
        """Bridge: accept old-style duck-typed layers, convert to dense wind.

        ``layers`` is a list of dicts with ``"bounds"`` and ``"vector"`` keys
        (the pre-dense-wind format).  Internally rasterises all layers into
        a dense array and calls ``set_dense_wind_2d``.
        """
        W, H = int(self.shape[0]), int(self.shape[1])
        wx = np.full((W, H), float(base[0]), dtype=float)
        wy = np.full((W, H), float(base[1]), dtype=float)
        for layer in (layers or []):
            v = np.asarray(layer["vector"], dtype=float)
            (x0, x1), (y0, y1) = layer["bounds"]
            x0i, x1i = max(0, int(x0)), min(W, int(x1) + 1)
            y0i, y1i = max(0, int(y0)), min(H, int(y1) + 1)
            wx[x0i:x1i, y0i:y1i] += v[0]
            wy[x0i:x1i, y0i:y1i] += v[1]
        self.set_dense_wind_2d(wx, wy)

    def has_dense_wind_2d(self) -> bool:
        return self._dense_wind_x is not None

    def has_wind_field(self) -> bool:
        return bool(self.wind_field_enabled or self._dense_wind_x is not None or self._dense_wind_3d is not None)

    def set_dense_wind_3d(self, wind_3d: "np.ndarray") -> None:
        """Attach per-cell 3D wind vectors directly.

        ``wind_3d`` must be a float array of shape ``(W, H, D, 3)`` matching
        the 3D grid dimensions.  After calling, ``has_wind_field()`` returns
        True and ``wind_at_point`` queries this array in O(1).
        """
        if self.dim != 3:
            raise ValueError("set_dense_wind_3d is only supported for 3D Grid maps.")
        expected = (self.shape[0], self.shape[1], self.shape[2], 3)
        if wind_3d.shape != expected:
            raise ValueError(
                f"wind_3d must have shape {expected}, got {wind_3d.shape}"
            )
        self._dense_wind_3d = np.asarray(wind_3d, dtype=float)
        self.wind_field_enabled = True
        self._invalidate_wind_caches()

    def _invalidate_wind_caches(self) -> None:
        self._segment_wind_cache.clear()
        self._max_wind_speed_cache = None

    def max_wind_speed(self) -> float:
        """Return a cached conservative upper bound on wind-vector magnitude."""
        if self._max_wind_speed_cache is not None:
            return self._max_wind_speed_cache
        if self._dense_wind_3d is not None:
            value = float(np.max(np.linalg.norm(self._dense_wind_3d, axis=-1)))
        elif self._dense_wind_x is not None:
            value = float(np.max(np.hypot(self._dense_wind_x, self._dense_wind_y)))
        else:
            # Layer boxes may overlap. Summing their magnitudes is conservative
            # even when it is looser than the true maximum field magnitude.
            value = float(np.linalg.norm(self.wind_base + self.wind_bias))
            value += sum(float(np.linalg.norm(layer["vector"])) for layer in self.wind_layers)
        self._max_wind_speed_cache = value
        return value

    def wind_at_point(self, point: Tuple[float, ...], map_frame: bool = True) -> np.ndarray:
        # --- 2D dense wind: O(1) per-cell lookup ---
        if self._dense_wind_x is not None:
            pm = tuple(float(v) for v in (point if map_frame else self.world_to_map(point, discrete=False)))
            x, y = int(pm[0]), int(pm[1])
            if 0 <= x < self.shape[0] and 0 <= y < self.shape[1] and self.is_expandable((x, y)):
                return np.array([self._dense_wind_x[x, y], self._dense_wind_y[x, y]], dtype=float)
            return np.zeros(max(2, self.dim), dtype=float)

        # --- 3D dense wind: O(1) per-cell lookup ---
        if self._dense_wind_3d is not None:
            pm = tuple(float(v) for v in (point if map_frame else self.world_to_map(point, discrete=False)))
            x, y, z = int(pm[0]), int(pm[1]), int(pm[2])
            if (0 <= x < self.shape[0] and 0 <= y < self.shape[1]
                    and 0 <= z < self.shape[2]
                    and self.is_expandable((x, y, z))):
                return self._dense_wind_3d[x, y, z, :].copy()
            return np.zeros(3, dtype=float)

        # --- 3D layer-based wind ---
        if self.dim != 3:
            raise ValueError("Wind field is only supported for 3D Grid maps or via set_dense_wind_2d().")
        point_map = tuple(float(v) for v in (point if map_frame else self.world_to_map(point, discrete=False)))
        if not self.within_bounds(self.point_float_to_int(point_map)):
            raise ValueError(f"Point {point} is outside map bounds.")

        wind = self.wind_base + self.wind_bias
        for layer in self.wind_layers:
            if self._point_in_box(point_map, layer["bounds"]):
                wind = wind + np.asarray(layer["vector"], dtype=float)
        return np.asarray(wind, dtype=float)

    def average_wind_along_segment(
        self,
        p1: Tuple[float, ...],
        p2: Tuple[float, ...],
        sample_step: float = 1.0,
        map_frame: bool = True,
    ) -> np.ndarray:
        start = np.asarray(
            p1 if map_frame else self.world_to_map(p1, discrete=False), dtype=float,
        )
        end = np.asarray(
            p2 if map_frame else self.world_to_map(p2, discrete=False), dtype=float,
        )
        cache_key = (
            tuple(float(value) for value in start),
            tuple(float(value) for value in end),
            float(sample_step),
        )
        cached = self._segment_wind_cache.get(cache_key)
        if cached is not None:
            return cached.copy()

        length = float(np.linalg.norm(end - start))
        steps = max(2, int(math.ceil(length / max(sample_step, 1e-6))))
        fractions = np.arange(steps + 1, dtype=float) / steps
        samples = start[None, :] + (end - start)[None, :] * fractions[:, None]

        if self._dense_wind_3d is not None:
            indices = samples.astype(np.intp)
            in_bounds = np.all(
                (indices >= 0) & (indices < np.asarray(self.shape, dtype=np.intp)), axis=1,
            )
            winds = np.zeros((len(samples), 3), dtype=float)
            if np.any(in_bounds):
                valid_indices = indices[in_bounds]
                cell_types = self.type_map.data[tuple(valid_indices.T)]
                expandable = (
                    (cell_types != TYPES.OBSTACLE) & (cell_types != TYPES.INFLATION)
                )
                valid_rows = np.flatnonzero(in_bounds)[expandable]
                selected = valid_indices[expandable]
                winds[valid_rows] = self._dense_wind_3d[tuple(selected.T)]
            result = np.mean(winds, axis=0)
        elif self._dense_wind_x is not None:
            indices = samples.astype(np.intp)
            in_bounds = np.all(
                (indices >= 0) & (indices < np.asarray(self.shape, dtype=np.intp)), axis=1,
            )
            winds = np.zeros((len(samples), 2), dtype=float)
            if np.any(in_bounds):
                valid_indices = indices[in_bounds]
                cell_types = self.type_map.data[tuple(valid_indices.T)]
                expandable = (
                    (cell_types != TYPES.OBSTACLE) & (cell_types != TYPES.INFLATION)
                )
                valid_rows = np.flatnonzero(in_bounds)[expandable]
                selected = valid_indices[expandable]
                winds[valid_rows, 0] = self._dense_wind_x[tuple(selected.T)]
                winds[valid_rows, 1] = self._dense_wind_y[tuple(selected.T)]
            result = np.mean(winds, axis=0)
        else:
            result = np.mean(
                [self.wind_at_point(tuple(point), map_frame=True) for point in samples],
                axis=0,
            )

        if len(self._segment_wind_cache) >= self._segment_wind_cache_limit:
            self._segment_wind_cache.pop(next(iter(self._segment_wind_cache)))
        self._segment_wind_cache[cache_key] = np.asarray(result, dtype=float)
        return np.asarray(result, dtype=float).copy()

    def sample_wind_field(
        self,
        stride: Tuple[int, int, int] = (8, 8, 6),
        z_levels: Optional[List[float]] = None,
        bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = None,
        map_frame: bool = True,
        min_magnitude: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.dim != 3:
            raise ValueError("Wind field is only supported for 3D Grid maps.")
        if not self.has_wind_field():
            return np.empty((0, 3), dtype=float), np.empty((0, 3), dtype=float)

        stride = tuple(max(1, int(v)) for v in stride)
        if bounds is None:
            x_bounds = (0.0, float(self.shape[0] - 1))
            y_bounds = (0.0, float(self.shape[1] - 1))
            z_bounds = (0.0, float(self.shape[2] - 1))
        else:
            x_bounds, y_bounds, z_bounds = bounds

        xs = range(max(0, int(math.floor(x_bounds[0]))), min(self.shape[0], int(math.ceil(x_bounds[1])) + 1), stride[0])
        ys = range(max(0, int(math.floor(y_bounds[0]))), min(self.shape[1], int(math.ceil(y_bounds[1])) + 1), stride[1])
        if z_levels is None:
            zs = range(max(0, int(math.floor(z_bounds[0]))), min(self.shape[2], int(math.ceil(z_bounds[1])) + 1), stride[2])
        else:
            zs = [int(round(z)) for z in z_levels]

        points = []
        vectors = []
        for x in xs:
            for y in ys:
                for z in zs:
                    if not self.within_bounds((x, y, z)):
                        continue
                    point_map = (float(x), float(y), float(z))
                    vector = self.wind_at_point(point_map, map_frame=True)
                    magnitude = float(np.linalg.norm(vector))
                    if magnitude < min_magnitude:
                        continue
                    if map_frame:
                        points.append(point_map)
                    else:
                        points.append(self.map_to_world((x, y, z)))
                    vectors.append(tuple(float(v) for v in vector.tolist()))

        if not points:
            return np.empty((0, 3), dtype=float), np.empty((0, 3), dtype=float)
        return np.asarray(points, dtype=float), np.asarray(vectors, dtype=float)

    def get_distance(self, p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        """
        Get the distance between two points.

        Args:
            p1: Start point.
            p2: Goal point.
        
        Returns:
            dist: Distance between two points.
        """
        return Geometry.dist(p1, p2, type='Euclidean')

    def within_bounds(self, point: Tuple[int, ...]) -> bool:
        """
        Check if a point is within the bounds of the grid map.
        
        Args:
            point: Point to check.
        
        Returns:
            bool: True if the point is within the bounds of the map, False otherwise.
        """
        # if point.dim != self.dim:
        #     raise ValueError("Point dimension does not match map dimension.")

        # return all(0 <= point[i] < self.shape[i] for i in range(self.dim))
        dim = self.dim
        shape = self.shape
        
        for i in range(dim):
            if not (0 <= point[i] < shape[i]):
                return False
        return True

    def _point_in_box(
        self,
        point: Tuple[float, ...],
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    ) -> bool:
        return all(bounds[d][0] <= point[d] <= bounds[d][1] for d in range(3))

    def _segment_sample_points(
        self,
        p1: Tuple[float, ...],
        p2: Tuple[float, ...],
        sample_step: float = 1.0,
        map_frame: bool = True,
    ) -> List[Tuple[float, ...]]:
        start = np.asarray(p1 if map_frame else self.world_to_map(p1, discrete=False), dtype=float)
        end = np.asarray(p2 if map_frame else self.world_to_map(p2, discrete=False), dtype=float)
        length = float(np.linalg.norm(end - start))
        steps = max(2, int(math.ceil(length / max(sample_step, 1e-6))))
        return [tuple((start + (end - start) * (i / steps)).tolist()) for i in range(steps + 1)]

    def is_expandable(self, point: Tuple[int, ...], src_point: Tuple[int, ...] = None) -> bool:
        """
        Check if a point is expandable.
        
        Args:
            point: Point to check.
            src_point: Source point.
        
        Returns:
            expandable: True if the point is expandable, False otherwise.
        """
        if not self.within_bounds(point):
            return False
        if src_point is not None:
            if self.type_map[src_point] == TYPES.INFLATION and self._esdf[point] >= self._esdf[src_point]:
                return True
                
        return not self.type_map[point] == TYPES.OBSTACLE and not self.type_map[point] == TYPES.INFLATION

    def get_neighbors(self, 
                    node: Node, 
                    diagonal: bool = True
                    ) -> list:
        """
        Get neighbor nodes of a given node.
        
        Args:
            node: Node to get neighbor nodes.
            diagonal: Whether to include diagonal neighbors.
        
        Returns:
            nodes: List of neighbor nodes.
        """
        if node.dim != self.dim:
            raise ValueError("Node dimension does not match map dimension.")
        
        offsets = self._diagonal_offsets if diagonal else self._orthogonal_offsets
        
        # Generate all neighbor positions
        # neighbor_positions = current_pos + offsets
        neighbors = [node + offset for offset in offsets]
        filtered_neighbors = []

        for neighbor in neighbors:
            if self.is_expandable(neighbor.current, node.current):
                filtered_neighbors.append(neighbor)
        
        return filtered_neighbors

    def line_of_sight(self, p1: Tuple[int, ...], p2: Tuple[int, ...]) -> List[Tuple[int, ...]]:
        """
        N-dimensional line of sight (Bresenham's line algorithm)
        
        Args:
            p1: Start point of the line.
            p2: End point of the line.
        
        Returns:
            points: List of point on the line of sight.
        """
        p1 = np.array(p1)
        p2 = np.array(p2)

        dim = len(p1)
        delta = p2 - p1
        abs_delta = np.abs(delta)
        
        # Determine the main direction axis (the dimension with the greatest change)
        primary_axis = np.argmax(abs_delta)
        primary_step = 1 if delta[primary_axis] > 0 else -1
        
        # Initialize the error variable
        error = np.zeros(dim, dtype=int)
        delta2 = 2 * abs_delta
        
        # Calculate the number of steps and initialize the current point
        steps = abs_delta[primary_axis]
        current = p1
        
        # Allocate the result array
        result = []
        result.append(tuple(int(x) for x in current))
        
        for i in range(1, steps + 1):
            current[primary_axis] += primary_step
            
            # Update the error for the primary dimension
            for d in range(dim):
                if d == primary_axis:
                    continue
                    
                error[d] += delta2[d]
                if error[d] > abs_delta[primary_axis]:
                    current[d] += 1 if delta[d] > 0 else -1
                    error[d] -= delta2[primary_axis]
            
            result.append(tuple(int(x) for x in current))

        return result

    def in_collision(self, p1: Tuple[int, ...], p2: Tuple[int, ...]) -> bool:
        """
        Check if the line of sight between two points is in collision.
        
        Args:
            p1: Start point of the line.
            p2: End point of the line.
        
        Returns:
            in_collision: True if the line of sight is in collision, False otherwise.
        """
        if not self.is_expandable(p1) or not self.is_expandable(p2, p1):
            return True

        # Corner Case: Start and end points are the same
        if p1 == p2:
            return False

        p1 = np.asarray(p1, dtype=float)
        p2 = np.asarray(p2, dtype=float)
        delta = p2 - p1

        # Use a conservative "supercover" sampling so a segment that grazes a cell
        # corner or edge is still treated as colliding with that occupied cell.
        steps = max(1, int(np.ceil(np.max(np.abs(delta)) * 2)))
        fractions = np.arange(steps + 1, dtype=float) / steps
        samples = p1[None, :] + delta[None, :] * fractions[:, None]
        lower = np.floor(samples).astype(np.intp)
        upper = np.ceil(samples).astype(np.intp)
        choices = np.asarray(tuple(product((0, 1), repeat=self.dim)), dtype=bool)
        cells = np.where(
            choices[None, :, :], upper[:, None, :], lower[:, None, :],
        ).reshape(-1, self.dim)
        cells = np.clip(cells, 0, np.asarray(self.shape, dtype=np.intp) - 1)
        _, first_indices = np.unique(cells, axis=0, return_index=True)
        cells = cells[np.sort(first_indices)]

        cell_types = self.type_map.data[tuple(cells.T)]
        if np.any(cell_types == TYPES.OBSTACLE):
            return True
        if not np.any(cell_types == TYPES.INFLATION):
            return False

        # Preserve the existing direction-aware inflation escape rule. The
        # common obstacle-free case has already returned through vectorized code.
        last_point = p1.astype(int)
        for cell in cells:
            cell_tuple = tuple(int(value) for value in cell)
            if not self.is_expandable(cell_tuple, tuple(last_point)):
                return True
            last_point = cell

        return False

    def fill_boundary_with_obstacles(self) -> None:
        """
        Fill the boundary of the map with obstacles.
        """
        for d in range(self.dim):
            # Create a tuple of slice objects to select boundary elements in current dimension
            # First boundary (start index)
            slices_start = [slice(None)] * self.dim
            slices_start[d] = 0
            self.type_map[tuple(slices_start)] = TYPES.OBSTACLE
            
            # Last boundary (end index)
            slices_end = [slice(None)] * self.dim
            slices_end[d] = -1
            self.type_map[tuple(slices_end)] = TYPES.OBSTACLE

    def inflate_obstacles(self, radius: float = 1.0) -> None:
        """
        Inflate the obstacles in the map.
        
        Args:
            radius: Radius of the inflation.
        """
        self.update_esdf()
        mask = (self.esdf <= radius) & (self.type_map.data == TYPES.FREE)
        self.type_map[mask] = TYPES.INFLATION
        self.inflation_radius = radius

    def fill_expands(self, expands: Dict[Tuple[int, ...], Node]) -> None:
        """
        Fill the expands in the map.
        
        Args:
            expands: List of expands.
        """
        for expand in expands.keys():
            if self.type_map[expand] != TYPES.FREE:
                continue
            self.type_map[expand] = TYPES.EXPAND

    def update_esdf(self) -> None:
        """
        Update the ESDF (signed Euclidean Distance Field) based on the obstacles in the map.
        - Obstacle grid ESDF = 0
        - Free grid ESDF > 0. The value is the di/stance to the nearest obstacle
        """
        obstacle_mask = (self.type_map.data == TYPES.OBSTACLE)
        free_mask = ~obstacle_mask

        # distance to obstacles
        dist_outside = ndimage.distance_transform_edt(free_mask, sampling=self.resolution)
        # distance to free space (internal distance of obstacles)
        dist_inside = ndimage.distance_transform_edt(obstacle_mask, sampling=self.resolution)

        self._esdf = dist_outside.astype(np.float32)
        self._esdf[obstacle_mask] = -dist_inside[obstacle_mask]

    def path_map_to_world(self, path: List[tuple]) -> List[Tuple[float, ...]]:
        """
        Convert path from map coordinates to world coordinates

        Args:
            path: a list of map coordinates
        
        Returns:
            path: a list of world coordinates
        """
        return [self.map_to_world(p) for p in path]

    def path_world_to_map(self, path: List[Tuple[float, ...]], discrete: bool = True) -> List[tuple]:
        """
        Convert path from world coordinates to map coordinates

        Args:
            path: a list of world coordinates
            discrete: whether to round the coordinates to the nearest integer
        
        Returns:
            path: a list of map coordinates
        """
        return [self.world_to_map(p, discrete) for p in path]

    def point_float_to_int(self, point: Tuple[float, ...]) -> Tuple[int, ...]:
        """
        Convert a point from float to integer coordinates.

        Args:
            point: a point in float coordinates
        
        Returns:
            point: a point in integer coordinates
        """
        point_int = []
        for d in range(self.dim):
            point_int.append(max(0, min(self.shape[d] - 1, int(round(point[d])))))
        point_int = tuple(point_int)
        return point_int

    def _precompute_offsets(self):
        # Generate all possible offsets (-1, 0, +1) in each dimension
        self._diagonal_offsets = np.array(np.meshgrid(*[[-1, 0, 1]]*self.dim), dtype=self.dtype).T.reshape(-1, self.dim)
        # Remove the zero offset (current node itself)
        self._diagonal_offsets = self._diagonal_offsets[np.any(self._diagonal_offsets != 0, axis=1)]
        # self._diagonal_offsets = [Node((offset.tolist(), dtype=self.dtype)) for offset in self._diagonal_offsets]
        self._diagonal_offsets = [Node(tuple(offset.tolist())) for offset in self._diagonal_offsets]

        # Generate only orthogonal offsets (one dimension changes by ±1)
        self._orthogonal_offsets = np.zeros((2*self.dim, self.dim), dtype=self.dtype)
        for d in range(self.dim):
            self._orthogonal_offsets[2*d, d] = 1
            self._orthogonal_offsets[2*d+1, d] = -1
        # self._orthogonal_offsets = [Node((offset.tolist(), dtype=self.dtype)) for offset in self._orthogonal_offsets]
        self._orthogonal_offsets = [Node(tuple(offset.tolist())) for offset in self._orthogonal_offsets]

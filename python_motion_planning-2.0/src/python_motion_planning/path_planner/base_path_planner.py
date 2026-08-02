"""
@file: base_path_planner.py
@author: Wu Maojia
@update: 2025.12.19
"""
from typing import List, Tuple, Dict, Any, Iterable, TypeAlias, TypedDict
from abc import ABC, abstractmethod
 
from python_motion_planning.common import BaseMap

PointType: TypeAlias = Tuple[float, ...]
PathType: TypeAlias = List[Tuple[float, ...]]

class PathInfoType(TypedDict, total=False):
    success: bool
    start: tuple
    goal: tuple
    length: float
    cost: float
    expand: Any

PlanResult: TypeAlias = Tuple[PathType, PathInfoType]

class BasePathPlanner(ABC):
    """
    Class for building path planner.

    Args:
        map_: The map which the planner is based on.
        start: The start point of the planner in the map coordinate system.
        goal: The goal point of the planner in the map coordinate system.
    """
    def __init__(self, map_: BaseMap, start: PointType, goal: PointType) -> None:
        super().__init__()
        self.map_ = map_
        self.map_.update_esdf()
        self.start: PointType = start
        self.goal: PointType = goal
        self.failed_info: PlanResult = ([], {"success": False, "start": None, "goal": None, "length": 0, "cost": 0, "expand": {}})

    def __str__(self) -> str:
        return "Base Path Planner"

    @property
    def dim(self) -> int:
        """
        Get the dimension of the map.

        Returns:
            dim (int): The dimension of the map.
        """
        return self.map_.dim

    @property
    def bounds(self) -> Iterable:
        """
        Get the bounds of the map.

        Returns:
            bounds (Iterable): The bounds of the map.
        """
        return self.map_.bounds

    @abstractmethod
    def plan(self) -> PlanResult:
        """
        Interface for planning.

        Returns:
            path: A list containing the path waypoints
            path_info: A dictionary containing the path information (success, length, cost, expand)
        """
        return self.failed_info

    def get_cost(self, p1: PointType, p2: PointType) -> float:
        """
        Get the cost between two points. (default: distance defined in the map)

        Args:
            p1: Start point.
            p2: Goal point.
        
        Returns:
            cost: Cost between two points.
        """
        return self.map_.get_distance(p1, p2)
    
    def get_heuristic(self, point: PointType) -> float:
        """
        Get the heuristic value of the point. (default: cost between current point and goal point)

        Args:
            point: Point.

        
        Returns:
            heuristic: Heuristic value of the point.
        """
        return self.get_cost(point, self.goal)

    
    def extract_path(self, closed_list: dict, start: PointType = None, goal: PointType = None) -> Tuple[PathType, float, float]:
        """
        Extract the path based on the CLOSED list.

        Args:
            closed_list: CLOSED list
            start: Start point. (default: self.start)
            goal: Goal point. (default: self.goal)

        Returns:
            path: A list containing the path waypoints
            length: Length of the path
            cost: Cost of the path
        """
        length = 0
        cost = 0

        if start is None:
            start = self.start
        if goal is None:
            goal = self.goal

        node = closed_list.get(goal)
        path = [node.current]

        while node.current != start:
            node_parent = closed_list.get(node.parent)
            length += self.map_.get_distance(node.current, node_parent.current)
            # Edge costs may be directed (wind, climb versus descent).  Path
            # reconstruction walks goal -> start, but cost must be evaluated
            # in the flown parent -> child direction.
            cost += self._path_edge_cost(node_parent.current, node.current)
            node = node_parent
            path.append(node.current)
        path = path[::-1]   # make the order: start -> goal
        
        return path, length, cost

    def _path_edge_cost(self, p1: PointType, p2: PointType) -> float:
        """Cost used when reporting a reconstructed path."""
        return self.get_cost(p1, p2)

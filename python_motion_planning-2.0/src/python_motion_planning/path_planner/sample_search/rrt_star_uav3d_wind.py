"""
@file: rrt_star_uav3d_wind.py
@author: OpenAI Codex
@update: 2026.5.18
"""
import math
from typing import Dict, List, Optional, Tuple, cast

import numpy as np

from python_motion_planning.path_planner.sample_search.rrt import TreeType
from python_motion_planning.path_planner.sample_search.rrt_star_uav3d import (
    UAVRRTStar3D,
    UAVRRTStar3DPathInfoType,
)


class WindUAVRRTStar3DPathInfoType(UAVRRTStar3DPathInfoType, total=False):
    headwind_cost: float
    crosswind_cost: float
    vertical_wind_cost: float
    wind_cost: float
    flight_time: float
    energy_like_cost: float
    length_cost: float
    descent_cost: float
    turn_cost: float


class RRTStarUAV3DWind(UAVRRTStar3D):
    """
    Static wind-aware 3D UAV RRT*.

    Extends the UAV-oriented planner by replacing pure geometric edge cost with a
    weighted sum of length, altitude, climb/descent, and wind disturbance terms.
    """

    def __init__(
        self,
        *args,
        length_weight: float = 1.0,
        descent_weight: float = 0.40,
        headwind_weight: float = 1.40,
        crosswind_weight: float = 0.95,
        vertical_wind_weight: float = 1.05,
        turn_weight: float = 0.30,
        cruise_speed: float = 10.0,
        min_ground_speed: float = 2.5,
        headwind_speed_penalty: float = 0.70,
        wind_sample_step: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.length_weight = length_weight
        self.descent_weight = descent_weight
        self.headwind_weight = headwind_weight
        self.crosswind_weight = crosswind_weight
        self.vertical_wind_weight = vertical_wind_weight
        self.turn_weight = turn_weight
        self.cruise_speed = cruise_speed
        self.min_ground_speed = min_ground_speed
        self.headwind_speed_penalty = headwind_speed_penalty
        self.wind_sample_step = wind_sample_step

    def __str__(self) -> str:
        return "RRT* UAV 3D Wind"

    def _edge_cost(
        self,
        from_point: Tuple[float, ...],
        to_point: Tuple[float, ...],
        prev_point: Optional[Tuple[float, ...]] = None,
    ) -> float:
        return self._edge_metrics(from_point, to_point, prev_point)["cost"]

    def _edge_metrics(
        self,
        from_point: Tuple[float, ...],
        to_point: Tuple[float, ...],
        prev_point: Optional[Tuple[float, ...]] = None,
    ) -> Dict[str, float]:
        start = np.asarray(from_point, dtype=float)
        end = np.asarray(to_point, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length <= 1e-9:
            return self._zero_metrics()

        unit_dir = delta / length
        dz = float(end[2] - start[2])
        climb_cost = self.climb_weight * max(0.0, dz)
        descent_cost = self.descent_weight * max(0.0, -dz)
        altitude_cost = self.altitude_weight * max(0.0, ((start[2] + end[2]) * 0.5) - self._reference_altitude())
        variation_cost = 0.0
        turn_cost = 0.0

        if prev_point is not None:
            prev = np.asarray(prev_point, dtype=float)
            variation_cost = self.z_variation_weight * abs(float(end[2] - 2.0 * start[2] + prev[2]))
            prev_dir = start - prev
            prev_norm = float(np.linalg.norm(prev_dir))
            if prev_norm > 1e-9:
                cos_angle = float(np.clip(np.dot(prev_dir / prev_norm, unit_dir), -1.0, 1.0))
                turn_cost = self.turn_weight * math.acos(cos_angle)

        avg_wind = self._average_wind_for_segment(from_point, to_point)
        along_wind = float(np.dot(avg_wind, unit_dir))
        headwind = max(0.0, -along_wind)
        crosswind = float(np.linalg.norm(avg_wind - along_wind * unit_dir))
        vertical_wind = abs(float(avg_wind[2]))

        flight_time = length / max(
            self.min_ground_speed,
            self.cruise_speed - self.headwind_speed_penalty * headwind,
        )

        headwind_cost = self.headwind_weight * headwind * flight_time
        crosswind_cost = self.crosswind_weight * crosswind * flight_time
        vertical_wind_cost = self.vertical_wind_weight * vertical_wind * flight_time
        length_cost = self.length_weight * length
        wind_cost = headwind_cost + crosswind_cost + vertical_wind_cost
        energy_like_cost = length_cost + climb_cost + descent_cost + altitude_cost + wind_cost + turn_cost
        total_cost = energy_like_cost + variation_cost

        return {
            "length": length,
            "cost": float(total_cost),
            "total_climb": abs(dz),
            "climb_cost": float(climb_cost),
            "altitude_cost": float(altitude_cost),
            "variation_cost": float(variation_cost),
            "headwind_cost": float(headwind_cost),
            "crosswind_cost": float(crosswind_cost),
            "vertical_wind_cost": float(vertical_wind_cost),
            "wind_cost": float(wind_cost),
            "flight_time": float(flight_time),
            "energy_like_cost": float(energy_like_cost),
            "length_cost": float(length_cost),
            "descent_cost": float(descent_cost),
            "turn_cost": float(turn_cost),
        }

    def _average_wind_for_segment(self, p1: Tuple[float, ...], p2: Tuple[float, ...]) -> np.ndarray:
        return self.map_.average_wind_along_segment(p1, p2, sample_step=self.wind_sample_step, map_frame=True)

    def _segment_sample_points(self, p1: Tuple[float, ...], p2: Tuple[float, ...]) -> List[Tuple[float, ...]]:
        start = np.asarray(p1, dtype=float)
        end = np.asarray(p2, dtype=float)
        length = float(np.linalg.norm(end - start))
        steps = max(2, int(math.ceil(length / max(self.wind_sample_step, 1e-6))))
        return [tuple((start + (end - start) * (i / steps)).tolist()) for i in range(steps + 1)]

    def _point_in_bounds(
        self,
        point: Tuple[float, ...],
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    ) -> bool:
        return all(bounds[d][0] <= point[d] <= bounds[d][1] for d in range(3))

    def _extract_uav_path_info(self, closed_list: TreeType) -> Tuple[List[Tuple[float, ...]], WindUAVRRTStar3DPathInfoType]:
        node = closed_list.get(self.goal)
        if node is None:
            return [], cast(WindUAVRRTStar3DPathInfoType, dict(self.failed_info[1]))

        path = [node.current]
        totals = self._zero_metrics()

        while node.current != self.start:
            parent = closed_list.get(node.parent)
            if parent is None:
                break
            metrics = self._edge_metrics(parent.current, node.current, parent.parent)
            self._accumulate_metrics(totals, metrics)
            node = parent
            path.append(node.current)

        path.reverse()
        z_profile = [float(point[2]) for point in path]
        info: WindUAVRRTStar3DPathInfoType = {
            "success": True,
            "start": self.start,
            "goal": self.goal,
            "length": totals["length"],
            "cost": totals["cost"],
            "raw_path": path,
            "optimized_path": path,
            "z_profile_raw": z_profile,
            "z_profile_final": z_profile,
            "total_climb": totals["total_climb"],
            "raw_total_climb": totals["total_climb"],
            "max_altitude": max(z_profile) if z_profile else 0.0,
            "raw_max_altitude": max(z_profile) if z_profile else 0.0,
            "climb_cost": totals["climb_cost"],
            "altitude_cost": totals["altitude_cost"],
            "variation_cost": totals["variation_cost"],
            "headwind_cost": totals["headwind_cost"],
            "crosswind_cost": totals["crosswind_cost"],
            "vertical_wind_cost": totals["vertical_wind_cost"],
            "wind_cost": totals["wind_cost"],
            "flight_time": totals["flight_time"],
            "energy_like_cost": totals["energy_like_cost"],
            "length_cost": totals["length_cost"],
            "descent_cost": totals["descent_cost"],
            "turn_cost": totals["turn_cost"],
            "post_optimized": False,
        }
        return path, info

    def _recompute_metrics(
        self,
        final_path: List[Tuple[float, ...]],
        raw_path: List[Tuple[float, ...]],
        raw_info: WindUAVRRTStar3DPathInfoType,
    ) -> WindUAVRRTStar3DPathInfoType:
        totals = self._path_metrics(final_path)
        z_profile_final = [float(point[2]) for point in final_path]
        info = cast(WindUAVRRTStar3DPathInfoType, dict(raw_info))
        info["raw_path"] = raw_path
        info["optimized_path"] = final_path
        info["length"] = totals["length"]
        info["cost"] = totals["cost"]
        info["z_profile_final"] = z_profile_final
        info["total_climb"] = totals["total_climb"]
        info["max_altitude"] = max(z_profile_final) if z_profile_final else 0.0
        info["climb_cost"] = totals["climb_cost"]
        info["altitude_cost"] = totals["altitude_cost"]
        info["variation_cost"] = totals["variation_cost"]
        info["headwind_cost"] = totals["headwind_cost"]
        info["crosswind_cost"] = totals["crosswind_cost"]
        info["vertical_wind_cost"] = totals["vertical_wind_cost"]
        info["wind_cost"] = totals["wind_cost"]
        info["flight_time"] = totals["flight_time"]
        info["energy_like_cost"] = totals["energy_like_cost"]
        info["length_cost"] = totals["length_cost"]
        info["descent_cost"] = totals["descent_cost"]
        info["turn_cost"] = totals["turn_cost"]
        info["post_optimized"] = final_path != raw_path
        return info

    def _path_metrics(self, path: List[Tuple[float, ...]]) -> Dict[str, float]:
        totals = self._zero_metrics()
        if len(path) <= 1:
            return totals
        for i in range(len(path) - 1):
            prev_point = path[i - 1] if i > 0 else None
            metrics = self._edge_metrics(path[i], path[i + 1], prev_point)
            self._accumulate_metrics(totals, metrics)
        return totals

    def _zero_metrics(self) -> Dict[str, float]:
        return {
            "length": 0.0,
            "cost": 0.0,
            "total_climb": 0.0,
            "climb_cost": 0.0,
            "altitude_cost": 0.0,
            "variation_cost": 0.0,
            "headwind_cost": 0.0,
            "crosswind_cost": 0.0,
            "vertical_wind_cost": 0.0,
            "wind_cost": 0.0,
            "flight_time": 0.0,
            "energy_like_cost": 0.0,
            "length_cost": 0.0,
            "descent_cost": 0.0,
            "turn_cost": 0.0,
        }

    def _accumulate_metrics(self, totals: Dict[str, float], metrics: Dict[str, float]) -> None:
        for key in totals.keys():
            totals[key] += float(metrics.get(key, 0.0))

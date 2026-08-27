"""Shared physically parameterised UAV edge-energy model for 3D planners."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class UAV3DEnergyModel:
    air_density: float = 1.225
    drag_coefficient: float = 0.30
    reference_area_m2: float = 0.04
    propulsion_efficiency: float = 0.60
    cruise_speed_m_s: float = 10.0
    min_ground_speed_m_s: float = 2.5
    mass_kg: float = 1.0
    gravity_m_s2: float = 9.80665
    climb_efficiency: float = 0.80

    def __post_init__(self) -> None:
        positive = (
            self.air_density, self.drag_coefficient, self.reference_area_m2,
            self.propulsion_efficiency, self.cruise_speed_m_s,
            self.min_ground_speed_m_s, self.mass_kg, self.gravity_m_s2,
            self.climb_efficiency,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("All UAV energy-model parameters must be positive.")
        if self.propulsion_efficiency > 1 or self.climb_efficiency > 1:
            raise ValueError("Efficiencies must not exceed 1.")

    @property
    def drag_factor(self) -> float:
        return (
            0.5 * self.air_density * self.drag_coefficient * self.reference_area_m2
            / self.propulsion_efficiency
        )

    @property
    def climb_energy_per_meter(self) -> float:
        return self.mass_kg * self.gravity_m_s2 / self.climb_efficiency

    def edge_components(self, p1, p2, map_) -> dict[str, float]:
        start = np.asarray(p1, dtype=float)
        end = np.asarray(p2, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length < 1e-12:
            return {
                "energy": 0.0, "aerodynamic_energy": 0.0,
                "climb_energy": 0.0, "flight_time": 0.0, "length": 0.0,
                "along_wind": 0.0, "crosswind": 0.0,
            }
        direction = delta / length
        if hasattr(map_, "average_wind_along_segment"):
            wind = np.asarray(
                map_.average_wind_along_segment(tuple(start), tuple(end), sample_step=1.0),
                dtype=float,
            )
        else:
            midpoint = tuple(((start + end) / 2.0).tolist())
            wind = np.asarray(map_.wind_at_point(midpoint), dtype=float)
        along = float(np.dot(wind, direction))
        crosswind = float(np.linalg.norm(wind - along * direction))
        ground_speed = max(
            self.min_ground_speed_m_s, self.cruise_speed_m_s + along
        )
        airspeed = math.sqrt(self.cruise_speed_m_s**2 + crosswind**2)
        flight_time = length / ground_speed
        aerodynamic = self.drag_factor * airspeed**3 * flight_time
        dz = float(delta[2])
        climb = self.climb_energy_per_meter * dz if dz > 0 else 0.0
        return {
            "energy": float(aerodynamic + climb),
            "aerodynamic_energy": float(aerodynamic),
            "climb_energy": float(climb), "flight_time": float(flight_time),
            "length": length, "along_wind": along, "crosswind": crosswind,
        }

    def edge_energy(self, p1, p2, map_) -> float:
        return self.edge_components(p1, p2, map_)["energy"]

    def edge_energy_lower_bound(self, p1, p2, map_) -> float:
        """Cheap admissible lower bound used to reject non-improving edges.

        The bound assumes the most favourable possible tailwind anywhere in
        the map, zero crosswind, and retains the unavoidable climb energy.
        It can therefore skip work but cannot discard a genuinely cheaper edge.
        """
        start = np.asarray(p1, dtype=float)
        end = np.asarray(p2, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length < 1e-12:
            return 0.0
        max_wind = (
            float(map_.max_wind_speed())
            if hasattr(map_, "max_wind_speed") else 0.0
        )
        maximum_ground_speed = max(
            self.min_ground_speed_m_s, self.cruise_speed_m_s + max_wind,
        )
        aerodynamic = (
            self.drag_factor * self.cruise_speed_m_s**3
            * length / maximum_ground_speed
        )
        climb = self.climb_energy_per_meter * max(0.0, float(delta[2]))
        return float(aerodynamic + climb)

    def path_energy(self, path: Iterable, map_) -> float:
        points = list(path)
        return float(sum(
            self.edge_energy(points[i], points[i + 1], map_)
            for i in range(len(points) - 1)
        ))


DEFAULT_UAV_ENERGY_MODEL_3D = UAV3DEnergyModel()

__all__ = ["UAV3DEnergyModel", "DEFAULT_UAV_ENERGY_MODEL_3D"]

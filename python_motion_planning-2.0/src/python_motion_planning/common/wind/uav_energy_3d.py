"""Single source of truth for the 3D fixed-throttle UAV energy model."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class UAV3DEnergyModel:
    """Wind-aware edge energy used by every 3D planner and evaluator."""

    drag_factor: float = 0.5 * 1.225 * 0.3 * 0.04 / 0.6
    cruise_speed: float = 10.0
    min_ground_speed: float = 2.5
    mass_kg: float = 1.0
    gravity_m_s2: float = 9.80665
    climb_efficiency: float = 0.80

    def __post_init__(self) -> None:
        values = (
            self.drag_factor, self.cruise_speed, self.min_ground_speed,
            self.mass_kg, self.gravity_m_s2, self.climb_efficiency,
        )
        if any(value < 0 for value in values):
            raise ValueError("UAV energy model parameters must be non-negative.")
        if self.cruise_speed <= 0 or self.min_ground_speed <= 0:
            raise ValueError("cruise_speed and min_ground_speed must be positive.")
        if self.mass_kg <= 0 or self.gravity_m_s2 <= 0:
            raise ValueError("mass_kg and gravity_m_s2 must be positive.")
        if not 0 < self.climb_efficiency <= 1:
            raise ValueError("climb_efficiency must be in (0, 1].")

    @property
    def climb_energy_per_meter(self) -> float:
        """Battery energy required per metre of positive altitude gain (J/m)."""
        return self.mass_kg * self.gravity_m_s2 / self.climb_efficiency

    def edge_components(self, p1, p2, map_) -> dict[str, float]:
        start = np.asarray(p1, dtype=float)
        end = np.asarray(p2, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length < 1e-12:
            return {
                "energy": 0.0, "aerodynamic_energy": 0.0,
                "vertical_energy": 0.0, "flight_time": 0.0,
                "length": 0.0, "along_wind": 0.0, "crosswind": 0.0,
            }

        direction = delta / length
        midpoint = tuple(((start + end) / 2.0).tolist())
        wind = np.asarray(map_.wind_at_point(midpoint), dtype=float)
        along = float(np.dot(wind, direction))
        crosswind = float(np.linalg.norm(wind - along * direction))
        ground_speed = max(self.min_ground_speed, self.cruise_speed + along)
        airspeed = math.sqrt(self.cruise_speed**2 + crosswind**2)
        flight_time = length / ground_speed
        aerodynamic = self.drag_factor * airspeed**3 * flight_time
        dz = float(delta[2])
        # Positive altitude gain must supply gravitational potential energy.
        # Descent has no negative credit: the default vehicle has no certified
        # regenerative system, so graph edges remain physically non-negative.
        vertical = self.climb_energy_per_meter * dz if dz > 0 else 0.0
        return {
            "energy": float(aerodynamic + vertical),
            "aerodynamic_energy": float(aerodynamic),
            "vertical_energy": float(vertical),
            "flight_time": float(flight_time), "length": length,
            "along_wind": along, "crosswind": crosswind,
        }

    def edge_energy(self, p1, p2, map_) -> float:
        return self.edge_components(p1, p2, map_)["energy"]

    def path_energy(self, path: Iterable, map_) -> float:
        points = list(path)
        return float(sum(
            self.edge_energy(points[index], points[index + 1], map_)
            for index in range(len(points) - 1)
        ))


DEFAULT_UAV_ENERGY_MODEL_3D = UAV3DEnergyModel()

__all__ = ["UAV3DEnergyModel", "DEFAULT_UAV_ENERGY_MODEL_3D"]

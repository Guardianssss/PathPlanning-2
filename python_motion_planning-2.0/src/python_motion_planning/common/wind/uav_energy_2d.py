"""Shared fixed-altitude UAV edge-energy model for two-dimensional planners."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class UAV2DEnergyModel:
    """Aerodynamic energy model used by every stage of the 2D pipeline.

    Coordinates are map-frame horizontal coordinates.  Positive along-track
    wind increases ground speed; crosswind increases equivalent airspeed.
    """

    air_density: float = 1.225
    drag_coefficient: float = 0.30
    reference_area_m2: float = 0.04
    propulsion_efficiency: float = 0.60
    cruise_speed_m_s: float = 10.0
    min_ground_speed_m_s: float = 2.5
    wind_sample_step: float = 1.0

    def __post_init__(self) -> None:
        values = (
            self.air_density,
            self.drag_coefficient,
            self.reference_area_m2,
            self.propulsion_efficiency,
            self.cruise_speed_m_s,
            self.min_ground_speed_m_s,
            self.wind_sample_step,
        )
        if any(value <= 0 for value in values):
            raise ValueError("All UAV 2D energy-model parameters must be positive.")
        if self.propulsion_efficiency > 1:
            raise ValueError("propulsion_efficiency must not exceed 1.")

    @property
    def drag_factor(self) -> float:
        return (
            0.5
            * self.air_density
            * self.drag_coefficient
            * self.reference_area_m2
            / self.propulsion_efficiency
        )

    def _mean_wind(self, start: np.ndarray, end: np.ndarray, map_) -> np.ndarray:
        if hasattr(map_, "average_wind_along_segment"):
            resolution = float(getattr(map_, "resolution", 1.0))
            wind = map_.average_wind_along_segment(
                tuple(start),
                tuple(end),
                sample_step=self.wind_sample_step / max(resolution, 1e-12),
            )
        elif hasattr(map_, "wind_at_point"):
            wind = map_.wind_at_point(tuple((start + end) / 2.0))
        else:
            wind = (0.0, 0.0)
        wind = np.asarray(wind, dtype=float).reshape(-1)
        if wind.size < 2 or not np.isfinite(wind[:2]).all():
            raise ValueError("2D wind queries must return two finite components.")
        return wind[:2]

    def edge_components(self, p1, p2, map_) -> dict[str, float]:
        start = np.asarray(p1[:2], dtype=float)
        end = np.asarray(p2[:2], dtype=float)
        delta = end - start
        grid_length = float(np.linalg.norm(delta))
        if grid_length < 1e-12:
            return {
                "energy": 0.0,
                "flight_time": 0.0,
                "length": 0.0,
                "along_wind": 0.0,
                "crosswind": 0.0,
                "ground_speed": self.cruise_speed_m_s,
                "equivalent_airspeed": self.cruise_speed_m_s,
            }

        direction = delta / grid_length
        length = grid_length * float(getattr(map_, "resolution", 1.0))
        wind = self._mean_wind(start, end, map_)
        along = float(np.dot(wind, direction))
        crosswind = float(np.linalg.norm(wind - along * direction))
        ground_speed = max(
            self.min_ground_speed_m_s, self.cruise_speed_m_s + along
        )
        equivalent_airspeed = math.sqrt(self.cruise_speed_m_s**2 + crosswind**2)
        flight_time = length / ground_speed
        energy = self.drag_factor * equivalent_airspeed**3 * flight_time
        return {
            "energy": float(energy),
            "flight_time": float(flight_time),
            "length": length,
            "along_wind": along,
            "crosswind": crosswind,
            "ground_speed": float(ground_speed),
            "equivalent_airspeed": float(equivalent_airspeed),
        }

    def edge_energy(self, p1, p2, map_) -> float:
        return self.edge_components(p1, p2, map_)["energy"]

    def path_energy(self, path: Iterable, map_) -> float:
        points = list(path)
        return float(
            sum(
                self.edge_energy(points[index], points[index + 1], map_)
                for index in range(len(points) - 1)
            )
        )


DEFAULT_UAV_ENERGY_MODEL_2D = UAV2DEnergyModel()

__all__ = ["UAV2DEnergyModel", "DEFAULT_UAV_ENERGY_MODEL_2D"]

"""Energy-cost RRT* for a three-dimensional wind field."""

from python_motion_planning.common.wind.uav_energy_3d import (
    DEFAULT_UAV_ENERGY_MODEL_3D,
    UAV3DEnergyModel,
)
from python_motion_planning.path_planner.sample_search.rrt_star import RRTStar


class EnergyRRTStar3D(RRTStar):
    """RRT* whose tree cost is UAV energy while geometry remains Euclidean."""

    def __init__(self, *args, energy_model: UAV3DEnergyModel = None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.map_.dim != 3:
            raise ValueError("EnergyRRTStar3D requires a 3D Grid map.")
        self.energy_model = energy_model or DEFAULT_UAV_ENERGY_MODEL_3D

    def __str__(self) -> str:
        return "Energy-aware RRT* 3D"

    def _edge_cost(self, p1, p2) -> float:
        return self.energy_model.edge_energy(p1, p2, self.map_)


__all__ = ["EnergyRRTStar3D"]

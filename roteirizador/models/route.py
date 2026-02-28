from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .vehicle import Vehicle

if TYPE_CHECKING:
    from .farm import Farm
    from .instance import Instance


@dataclass(slots=True)
class RouteStop:
    node_index: int
    arrival_time: float
    departure_time: float
    load_after: float


@dataclass(slots=True)
class Route:
    vehicle: Vehicle
    depot_index: int
    stops: list[RouteStop] = field(default_factory=list)
    total_distance: float = 0.0
    total_time: float = 0.0
    total_load: float = 0.0
    total_cost: float = 0.0


@dataclass(slots=True)
class Solution:
    instance: "Instance"
    routes: list[Route] = field(default_factory=list)
    objective_value: float = float("inf")
    is_feasible: bool = False
    convergence_log: list[tuple[float, float]] = field(default_factory=list)

    @property
    def total_distance(self) -> float:
        return float(sum(route.total_distance for route in self.routes))

    @property
    def num_vehicles_used(self) -> int:
        return len(self.routes)

    def unserved_farms(self) -> list["Farm"]:
        served_indices: set[int] = set()
        for route in self.routes:
            for stop in route.stops:
                if stop.node_index >= self.instance.num_depots:
                    served_indices.add(stop.node_index - self.instance.num_depots)
        return [
            farm
            for idx, farm in enumerate(self.instance.farms)
            if idx not in served_indices
        ]


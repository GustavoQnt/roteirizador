from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .depot import Depot
from .farm import Farm
from .enums import Season
from .vehicle import Vehicle

DistanceFn = Callable[[Sequence[object]], np.ndarray]


@dataclass(slots=True)
class Instance:
    farms: list[Farm]
    vehicles: list[Vehicle]
    depots: list[Depot]
    season: Season = Season.DRY
    distance_matrix: np.ndarray | None = None
    time_matrix: np.ndarray | None = None

    @property
    def num_depots(self) -> int:
        return len(self.depots)

    @property
    def num_farms(self) -> int:
        return len(self.farms)

    @property
    def total_nodes(self) -> int:
        return self.num_depots + self.num_farms

    def node_coordinates(self) -> list[tuple[float, float]]:
        depot_coords = [(depot.latitude, depot.longitude) for depot in self.depots]
        farm_coords = [(farm.latitude, farm.longitude) for farm in self.farms]
        return depot_coords + farm_coords

    def farm_node_index(self, farm_position: int) -> int:
        return self.num_depots + farm_position

    def farm_by_node_index(self, node_index: int) -> Farm:
        if node_index < self.num_depots:
            raise ValueError("Node index points to a depot, not a farm.")
        farm_position = node_index - self.num_depots
        return self.farms[farm_position]

    def build_matrices(self, distance_fn: DistanceFn) -> None:
        coordinates = self.node_coordinates()
        matrix = np.asarray(distance_fn(coordinates), dtype=float)
        if matrix.shape != (self.total_nodes, self.total_nodes):
            raise ValueError(
                "Distance matrix shape mismatch. "
                f"Expected {(self.total_nodes, self.total_nodes)}, got {matrix.shape}."
            )

        speed_values = [vehicle.speed_kmh for vehicle in self.vehicles if vehicle.speed_kmh > 0]
        avg_speed_kmh = float(np.mean(speed_values)) if speed_values else 60.0
        self.distance_matrix = matrix
        self.time_matrix = (matrix / avg_speed_kmh) * 60.0


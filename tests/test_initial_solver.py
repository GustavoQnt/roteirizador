import numpy as np

from roteirizador.distances import euclidean_matrix
from roteirizador.solvers import greedy_construction
from roteirizador.models import (
    Depot,
    Farm,
    GrainType,
    Instance,
    Priority,
    RoadCondition,
    Season,
    Vehicle,
)


def test_greedy_construction_serves_all_simple_farms() -> None:
    instance = Instance(
        farms=[
            Farm(
                id=1,
                name="F1",
                latitude=1.0,
                longitude=0.0,
                demand_tons=5.0,
                grain_type=GrainType.SOYBEAN,
                time_window_start=0.0,
                time_window_end=300.0,
                service_time=10.0,
                road_condition=RoadCondition.PAVED,
                priority=Priority.CRITICAL,
                is_geo=False,
            ),
            Farm(
                id=2,
                name="F2",
                latitude=2.0,
                longitude=0.0,
                demand_tons=5.0,
                grain_type=GrainType.CORN,
                time_window_start=0.0,
                time_window_end=300.0,
                service_time=10.0,
                road_condition=RoadCondition.PAVED,
                priority=Priority.NORMAL,
                is_geo=False,
            ),
        ],
        vehicles=[
            Vehicle(
                id="V1",
                capacity_tons=20.0,
                cost_per_km=1.0,
                cost_fixed=10.0,
                speed_kmh=60.0,
                max_distance_km=1000.0,
                can_use_dirt_roads=True,
            )
        ],
        depots=[
            Depot(
                id=0,
                name="D0",
                latitude=0.0,
                longitude=0.0,
                capacity_tons_per_day=1000.0,
                is_geo=False,
            )
        ],
        season=Season.DRY,
    )
    instance.build_matrices(euclidean_matrix)

    solution = greedy_construction(instance, rng=np.random.default_rng(42))

    assert solution.is_feasible
    assert len(solution.unserved_farms()) == 0
    assert solution.num_vehicles_used == 1
    assert solution.objective_value > 0.0


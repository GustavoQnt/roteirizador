from roteirizador.distances import euclidean_matrix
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


def test_instance_build_matrices_shape() -> None:
    instance = Instance(
        farms=[
            Farm(
                id=1,
                name="F1",
                latitude=1.0,
                longitude=1.0,
                demand_tons=10.0,
                grain_type=GrainType.SOYBEAN,
                time_window_start=0.0,
                time_window_end=100.0,
                service_time=10.0,
                road_condition=RoadCondition.PAVED,
                priority=Priority.NORMAL,
                is_geo=False,
            )
        ],
        vehicles=[
            Vehicle(
                id="V1",
                capacity_tons=20.0,
                cost_per_km=1.0,
                cost_fixed=10.0,
                speed_kmh=60.0,
                max_distance_km=500.0,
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

    assert instance.distance_matrix is not None
    assert instance.time_matrix is not None
    assert instance.distance_matrix.shape == (2, 2)
    assert instance.time_matrix.shape == (2, 2)


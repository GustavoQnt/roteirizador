from roteirizador.constraints import (
    CapacityConstraint,
    ConstraintEvaluator,
    RoadAccessConstraint,
    TimeWindowConstraint,
)
from roteirizador.distances import euclidean_matrix
from roteirizador.models import (
    Depot,
    Farm,
    GrainType,
    Instance,
    Priority,
    RoadCondition,
    Route,
    RouteStop,
    Season,
    Solution,
    Vehicle,
)


def _sample_instance() -> Instance:
    instance = Instance(
        farms=[
            Farm(
                id=1,
                name="F1",
                latitude=1.0,
                longitude=0.0,
                demand_tons=12.0,
                grain_type=GrainType.SOYBEAN,
                time_window_start=0.0,
                time_window_end=20.0,
                service_time=2.0,
                road_condition=RoadCondition.DIRT_WET,
                priority=Priority.CRITICAL,
                is_geo=False,
            )
        ],
        vehicles=[
            Vehicle(
                id="V1",
                capacity_tons=10.0,
                cost_per_km=1.0,
                cost_fixed=0.0,
                speed_kmh=60.0,
                max_distance_km=100.0,
                can_use_dirt_roads=False,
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
        season=Season.RAINY,
    )
    instance.build_matrices(euclidean_matrix)
    return instance


def test_constraints_detect_violations() -> None:
    instance = _sample_instance()
    route = Route(
        vehicle=instance.vehicles[0],
        depot_index=0,
        stops=[RouteStop(node_index=1, arrival_time=40.0, departure_time=42.0, load_after=12.0)],
        total_distance=2.0,
        total_time=42.0,
        total_load=12.0,
        total_cost=2.0,
    )
    solution = Solution(instance=instance, routes=[route])

    assert CapacityConstraint().violation(solution, instance) > 0.0
    assert TimeWindowConstraint().violation(solution, instance) > 0.0
    assert RoadAccessConstraint().violation(solution, instance) > 0.0
    assert ConstraintEvaluator().objective(solution, instance) > route.total_cost


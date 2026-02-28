from __future__ import annotations

from roteirizador.models import Instance, RoadCondition, Season, Solution

from .base import Constraint


class RoadAccessConstraint(Constraint):
    def violation(self, solution: Solution, instance: Instance) -> float:
        total_violations = 0.0
        for route in solution.routes:
            for stop in route.stops:
                if stop.node_index < instance.num_depots:
                    continue
                farm = instance.farm_by_node_index(stop.node_index)
                if (
                    farm.road_condition == RoadCondition.DIRT_WET
                    and not route.vehicle.can_use_dirt_roads
                ):
                    total_violations += 1.0
                    continue
                if (
                    instance.season == Season.RAINY
                    and farm.road_condition in {RoadCondition.DIRT_DRY, RoadCondition.DIRT_WET}
                    and not route.vehicle.can_use_dirt_roads
                ):
                    total_violations += 1.0
        return total_violations


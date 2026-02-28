from __future__ import annotations

from roteirizador.models import Instance, Solution

from .base import Constraint


class CapacityConstraint(Constraint):
    def violation(self, solution: Solution, instance: Instance) -> float:
        total_violation = 0.0
        for route in solution.routes:
            cumulative_load = 0.0
            max_load = 0.0
            for stop in route.stops:
                if stop.node_index < instance.num_depots:
                    continue
                farm = instance.farm_by_node_index(stop.node_index)
                cumulative_load += farm.demand_tons
                max_load = max(max_load, cumulative_load)
            total_violation += max(0.0, max_load - route.vehicle.capacity_tons)
        return total_violation


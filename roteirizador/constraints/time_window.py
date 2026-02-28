from __future__ import annotations

from roteirizador.models import Instance, Solution

from .base import Constraint


class TimeWindowConstraint(Constraint):
    def violation(self, solution: Solution, instance: Instance) -> float:
        total_violation = 0.0
        for route in solution.routes:
            for stop in route.stops:
                if stop.node_index < instance.num_depots:
                    continue
                farm = instance.farm_by_node_index(stop.node_index)
                service_start = max(stop.arrival_time, farm.time_window_start)
                total_violation += max(0.0, service_start - farm.time_window_end)
        return total_violation


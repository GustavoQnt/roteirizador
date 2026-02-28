from __future__ import annotations

from dataclasses import dataclass, field

from roteirizador.models import Instance, Priority, Solution

from .base import Constraint
from .capacity import CapacityConstraint
from .road_access import RoadAccessConstraint
from .time_window import TimeWindowConstraint


@dataclass(slots=True)
class ConstraintEvaluator:
    constraints: list[Constraint] = field(
        default_factory=lambda: [
            CapacityConstraint(),
            TimeWindowConstraint(),
            RoadAccessConstraint(),
        ]
    )
    violation_weight: float = 1000.0
    critical_priority_weight: float = 100.0

    def total_violation(self, solution: Solution, instance: Instance) -> float:
        return float(sum(constraint.violation(solution, instance) for constraint in self.constraints))

    def is_feasible(self, solution: Solution, instance: Instance) -> bool:
        return all(constraint.is_feasible(solution, instance) for constraint in self.constraints)

    def priority_penalty(self, solution: Solution, instance: Instance) -> float:
        penalty = 0.0
        for route in solution.routes:
            for stop in route.stops:
                if stop.node_index < instance.num_depots:
                    continue
                farm = instance.farm_by_node_index(stop.node_index)
                if farm.priority == Priority.CRITICAL:
                    service_start = max(stop.arrival_time, farm.time_window_start)
                    penalty += self.critical_priority_weight * max(0.0, service_start - farm.time_window_end)
        return penalty

    def objective(self, solution: Solution, instance: Instance) -> float:
        total_cost = 0.0
        for route in solution.routes:
            if route.total_cost > 0.0:
                total_cost += route.total_cost
                continue
            if route.total_distance <= 0.0:
                total_cost += route.vehicle.cost_fixed if route.stops else 0.0
                continue
            total_cost += route.total_distance * route.vehicle.cost_per_km
            if route.stops:
                total_cost += route.vehicle.cost_fixed

        total_violation = self.total_violation(solution, instance)
        priority_penalty = self.priority_penalty(solution, instance)
        return total_cost + self.violation_weight * total_violation + priority_penalty

    def evaluate(self, solution: Solution, instance: Instance | None = None) -> Solution:
        used_instance = instance or solution.instance
        solution.objective_value = self.objective(solution, used_instance)
        solution.is_feasible = self.is_feasible(solution, used_instance)
        return solution


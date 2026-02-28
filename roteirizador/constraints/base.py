from __future__ import annotations

from abc import ABC, abstractmethod

from roteirizador.models import Instance, Solution


class Constraint(ABC):
    @abstractmethod
    def violation(self, solution: Solution, instance: Instance) -> float:
        raise NotImplementedError

    def is_feasible(self, solution: Solution, instance: Instance) -> bool:
        return self.violation(solution, instance) <= 1e-9


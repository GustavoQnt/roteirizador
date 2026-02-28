from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from roteirizador.constraints import ConstraintEvaluator
from roteirizador.models import Instance, Solution

from .initial import greedy_construction


@dataclass(slots=True)
class SolverConfig:
    max_iterations: int = 10_000
    max_time_seconds: float = 60.0
    seed: int = 42
    log_interval: int = 100
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SolverResult:
    best_solution: Solution
    convergence_log: list[tuple[float, float]]
    total_time: float
    iterations: int
    solver_name: str


class Solver(ABC):

    def __init__(self, instance: Instance, config: SolverConfig | None = None) -> None:
        self.instance = instance
        self.config = config or SolverConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.evaluator = ConstraintEvaluator()

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def solve(self) -> SolverResult: ...

    def _build_initial_solution(self) -> Solution:
        return greedy_construction(self.instance, rng=self.rng)

    def _evaluate(self, solution: Solution) -> Solution:
        return self.evaluator.evaluate(solution, self.instance)

    def _elapsed(self, start: float) -> float:
        return time.perf_counter() - start

    def _time_exceeded(self, start: float) -> bool:
        return self._elapsed(start) >= self.config.max_time_seconds

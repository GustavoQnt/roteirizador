"""Simulated Annealing solver for VRPTW."""

from __future__ import annotations

import math
import time

from roteirizador.models import Instance, Solution

from .base import Solver, SolverConfig, SolverResult
from .operators.local_search import ALL_OPERATORS


class SimulatedAnnealing(Solver):

    @property
    def name(self) -> str:
        return "SA"

    def solve(self) -> SolverResult:
        params = self.config.params
        initial_temp: float = params.get("initial_temp", 100.0)
        alpha: float = params.get("alpha", 0.9995)
        reheat_interval: int = params.get("reheat_interval", 2000)
        reheat_factor: float = params.get("reheat_factor", 1.5)

        # Build initial solution
        current = self._build_initial_solution()
        current = self._evaluate(current)

        best = current
        best_obj = current.objective_value
        current_obj = best_obj

        temperature = initial_temp
        convergence_log: list[tuple[float, float]] = [(0.0, best_obj)]
        start = time.perf_counter()

        iteration = 0
        while iteration < self.config.max_iterations and not self._time_exceeded(start):
            # Pick random neighbor operator
            op = ALL_OPERATORS[int(self.rng.integers(0, len(ALL_OPERATORS)))]
            neighbor = op(current, self.rng)
            if neighbor is None:
                iteration += 1
                continue

            neighbor = self._evaluate(neighbor)
            neighbor_obj = neighbor.objective_value
            delta = neighbor_obj - current_obj

            # Metropolis acceptance
            if delta < 0 or (temperature > 1e-12 and self.rng.random() < math.exp(-delta / temperature)):
                current = neighbor
                current_obj = neighbor_obj

                if current_obj < best_obj:
                    best = current
                    best_obj = current_obj

            # Cooling
            temperature *= alpha

            # Reheat
            if reheat_interval > 0 and iteration > 0 and iteration % reheat_interval == 0:
                temperature = min(temperature * reheat_factor, initial_temp)

            iteration += 1

            # Log
            if iteration % self.config.log_interval == 0:
                convergence_log.append((self._elapsed(start), best_obj))

        # Final log entry
        convergence_log.append((self._elapsed(start), best_obj))

        best.convergence_log = convergence_log
        return SolverResult(
            best_solution=best,
            convergence_log=convergence_log,
            total_time=self._elapsed(start),
            iterations=iteration,
            solver_name=self.name,
        )

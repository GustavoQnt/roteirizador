"""Adaptive Large Neighborhood Search (ALNS) solver for VRPTW."""

from __future__ import annotations

import math
import time

import numpy as np

from roteirizador.models import Solution

from .base import Solver, SolverResult
from .operators.destroy import ALL_DESTROY_OPERATORS
from .operators.local_search import _copy_solution
from .operators.repair import ALL_REPAIR_OPERATORS


class ALNS(Solver):

    @property
    def name(self) -> str:
        return "ALNS"

    def solve(self) -> SolverResult:
        params = self.config.params
        destroy_fraction_min: float = params.get("destroy_fraction_min", 0.1)
        destroy_fraction_max: float = params.get("destroy_fraction_max", 0.4)
        segment_length: int = params.get("segment_length", 100)
        reaction_factor: float = params.get("reaction_factor", 0.1)
        initial_temp: float = params.get("initial_temp", 50.0)
        cooling_rate: float = params.get("cooling_rate", 0.9998)

        # Score rewards
        sigma1 = 33.0  # new best
        sigma2 = 9.0   # improved current
        sigma3 = 3.0   # accepted worse

        num_destroy = len(ALL_DESTROY_OPERATORS)
        num_repair = len(ALL_REPAIR_OPERATORS)

        # Adaptive weights
        destroy_weights = np.ones(num_destroy)
        repair_weights = np.ones(num_repair)
        destroy_scores = np.zeros(num_destroy)
        repair_scores = np.zeros(num_repair)
        destroy_counts = np.zeros(num_destroy)
        repair_counts = np.zeros(num_repair)

        # Build initial solution
        current = self._build_initial_solution()
        current = self._evaluate(current)
        best = current
        best_obj = current.objective_value
        current_obj = best_obj

        temperature = initial_temp
        convergence_log: list[tuple[float, float]] = [(0.0, best_obj)]
        start = time.perf_counter()

        num_farms = self.instance.num_farms

        iteration = 0
        while iteration < self.config.max_iterations and not self._time_exceeded(start):
            # Select operators via roulette wheel
            d_probs = destroy_weights / destroy_weights.sum()
            r_probs = repair_weights / repair_weights.sum()
            d_idx = int(self.rng.choice(num_destroy, p=d_probs))
            r_idx = int(self.rng.choice(num_repair, p=r_probs))

            # Determine number of nodes to remove
            fraction = self.rng.uniform(destroy_fraction_min, destroy_fraction_max)
            num_remove = max(1, int(num_farms * fraction))

            # Destroy
            destroy_op = ALL_DESTROY_OPERATORS[d_idx]
            destroyed, removed_nodes = destroy_op(current, num_remove, self.rng)

            # Repair
            repair_op = ALL_REPAIR_OPERATORS[r_idx]
            candidate = repair_op(destroyed, removed_nodes, self.rng)
            candidate = self._evaluate(candidate)
            candidate_obj = candidate.objective_value

            # Update counts
            destroy_counts[d_idx] += 1
            repair_counts[r_idx] += 1

            # Acceptance
            delta = candidate_obj - current_obj
            accepted = False

            if candidate_obj < best_obj:
                # New global best
                best = candidate
                best_obj = candidate_obj
                current = candidate
                current_obj = candidate_obj
                accepted = True
                destroy_scores[d_idx] += sigma1
                repair_scores[r_idx] += sigma1
            elif delta < 0:
                # Improved current
                current = candidate
                current_obj = candidate_obj
                accepted = True
                destroy_scores[d_idx] += sigma2
                repair_scores[r_idx] += sigma2
            elif temperature > 1e-12 and self.rng.random() < math.exp(-delta / temperature):
                # Accepted worse (SA-like)
                current = candidate
                current_obj = candidate_obj
                accepted = True
                destroy_scores[d_idx] += sigma3
                repair_scores[r_idx] += sigma3

            temperature *= cooling_rate
            iteration += 1

            # Update weights at end of segment
            if iteration % segment_length == 0:
                for i in range(num_destroy):
                    if destroy_counts[i] > 0:
                        destroy_weights[i] = (
                            destroy_weights[i] * (1 - reaction_factor)
                            + reaction_factor * destroy_scores[i] / destroy_counts[i]
                        )
                for i in range(num_repair):
                    if repair_counts[i] > 0:
                        repair_weights[i] = (
                            repair_weights[i] * (1 - reaction_factor)
                            + reaction_factor * repair_scores[i] / repair_counts[i]
                        )

                # Ensure minimum weights
                destroy_weights = np.maximum(destroy_weights, 0.1)
                repair_weights = np.maximum(repair_weights, 0.1)

                # Reset segment counters
                destroy_scores[:] = 0
                repair_scores[:] = 0
                destroy_counts[:] = 0
                repair_counts[:] = 0

            if iteration % self.config.log_interval == 0:
                convergence_log.append((self._elapsed(start), best_obj))

        convergence_log.append((self._elapsed(start), best_obj))
        best.convergence_log = convergence_log

        return SolverResult(
            best_solution=best,
            convergence_log=convergence_log,
            total_time=self._elapsed(start),
            iterations=iteration,
            solver_name=self.name,
        )

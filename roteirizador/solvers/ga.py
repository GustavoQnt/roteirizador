"""Genetic Algorithm solver for VRPTW.

Chromosome = permutation of farm node indices.
Decoded into routes via a split procedure that respects capacity and time windows.
"""

from __future__ import annotations

import time

import numpy as np

from roteirizador.models import Instance, Route, RouteStop, Solution

from .base import Solver, SolverConfig, SolverResult
from .operators.local_search import ALL_OPERATORS, _rebuild_route


class GeneticAlgorithm(Solver):

    @property
    def name(self) -> str:
        return "GA"

    # ------------------------------------------------------------------
    # Decode: permutation → Solution
    # ------------------------------------------------------------------

    def _decode(self, chromosome: np.ndarray) -> Solution:
        """Split a permutation of farm node indices into feasible routes."""
        instance = self.instance
        if instance.distance_matrix is None or instance.time_matrix is None:
            raise ValueError("Instance matrices must be built.")

        routes: list[Route] = []
        vehicle_idx = 0
        i = 0
        n = len(chromosome)

        while i < n and vehicle_idx < len(instance.vehicles):
            vehicle = instance.vehicles[vehicle_idx]
            depot_idx = 0  # use first depot, _nearest could be used but adds cost
            route = Route(vehicle=vehicle, depot_index=depot_idx)

            load = 0.0
            current_time = 0.0
            previous = depot_idx

            while i < n:
                node = int(chromosome[i])
                farm = instance.farm_by_node_index(node)

                # Check capacity
                if load + farm.demand_tons > vehicle.capacity_tons + 1e-9:
                    break

                # Check time window feasibility
                travel_time = float(instance.time_matrix[previous, node])
                arrival = current_time + travel_time
                service_start = max(arrival, farm.time_window_start)
                if service_start > farm.time_window_end + 1e-9:
                    break

                load += farm.demand_tons
                departure = service_start + farm.service_time
                travel_dist = float(instance.distance_matrix[previous, node])

                route.stops.append(
                    RouteStop(
                        node_index=node,
                        arrival_time=service_start,
                        departure_time=departure,
                        load_after=load,
                    )
                )
                current_time = departure
                previous = node
                i += 1

            if route.stops:
                _rebuild_route(route, instance)
                routes.append(route)
            vehicle_idx += 1

        # Remaining unserved farms — create extra routes with reused vehicles
        while i < n:
            vehicle = instance.vehicles[min(vehicle_idx, len(instance.vehicles) - 1)]
            route = Route(vehicle=vehicle, depot_index=0)
            node = int(chromosome[i])
            farm = instance.farm_by_node_index(node)
            route.stops.append(
                RouteStop(node_index=node, arrival_time=0.0, departure_time=0.0, load_after=farm.demand_tons)
            )
            _rebuild_route(route, instance)
            routes.append(route)
            i += 1

        solution = Solution(instance=instance, routes=routes)
        return self._evaluate(solution)

    # ------------------------------------------------------------------
    # Encode: Solution → chromosome
    # ------------------------------------------------------------------

    def _encode(self, solution: Solution) -> np.ndarray:
        """Extract farm node indices in route-visit order."""
        nodes = []
        for route in solution.routes:
            for stop in route.stops:
                if stop.node_index >= self.instance.num_depots:
                    nodes.append(stop.node_index)
        return np.array(nodes, dtype=int)

    # ------------------------------------------------------------------
    # Genetic operators
    # ------------------------------------------------------------------

    def _order_crossover(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        """Order Crossover (OX)."""
        n = len(p1)
        if n < 2:
            return p1.copy()
        i, j = sorted(self.rng.choice(n, size=2, replace=False))
        child = np.full(n, -1, dtype=int)
        child[i : j + 1] = p1[i : j + 1]

        segment = set(child[i : j + 1])
        fill = [g for g in p2 if g not in segment]
        pos = 0
        for k in range(n):
            if child[k] == -1:
                child[k] = fill[pos]
                pos += 1
        return child

    def _mutate(self, solution: Solution) -> Solution:
        """Apply a random local search operator as mutation."""
        op = ALL_OPERATORS[int(self.rng.integers(0, len(ALL_OPERATORS)))]
        result = op(solution, self.rng)
        if result is None:
            return solution
        return self._evaluate(result)

    def _tournament_select(self, population: list[Solution], k: int = 3) -> Solution:
        indices = self.rng.choice(len(population), size=min(k, len(population)), replace=False)
        return min((population[i] for i in indices), key=lambda s: s.objective_value)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def solve(self) -> SolverResult:
        params = self.config.params
        pop_size: int = params.get("population_size", 50)
        crossover_rate: float = params.get("crossover_rate", 0.8)
        mutation_rate: float = params.get("mutation_rate", 0.3)
        elite_count: int = params.get("elite_count", 5)
        tournament_k: int = params.get("tournament_k", 3)

        # Initialize population
        initial = self._build_initial_solution()
        initial = self._evaluate(initial)
        base_chrom = self._encode(initial)

        population: list[Solution] = [initial]
        for _ in range(pop_size - 1):
            perm = self.rng.permutation(base_chrom)
            population.append(self._decode(perm))

        best = min(population, key=lambda s: s.objective_value)
        best_obj = best.objective_value

        convergence_log: list[tuple[float, float]] = [(0.0, best_obj)]
        start = time.perf_counter()

        iteration = 0
        while iteration < self.config.max_iterations and not self._time_exceeded(start):
            # Sort for elitism
            population.sort(key=lambda s: s.objective_value)
            new_pop: list[Solution] = population[:elite_count]

            while len(new_pop) < pop_size:
                parent1 = self._tournament_select(population, tournament_k)
                parent2 = self._tournament_select(population, tournament_k)

                c1 = self._encode(parent1)
                c2 = self._encode(parent2)

                if self.rng.random() < crossover_rate:
                    child_chrom = self._order_crossover(c1, c2)
                else:
                    child_chrom = c1.copy()

                child_sol = self._decode(child_chrom)

                if self.rng.random() < mutation_rate:
                    child_sol = self._mutate(child_sol)

                new_pop.append(child_sol)

            population = new_pop
            gen_best = min(population, key=lambda s: s.objective_value)
            if gen_best.objective_value < best_obj:
                best = gen_best
                best_obj = gen_best.objective_value

            iteration += 1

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

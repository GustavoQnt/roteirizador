"""Tests for SA, GA, and ALNS solvers."""

import numpy as np
import pytest

from roteirizador.distances import euclidean_matrix
from roteirizador.models import (
    Depot,
    Farm,
    GrainType,
    Instance,
    Priority,
    RoadCondition,
    Season,
    Vehicle,
)
from roteirizador.solvers import (
    ALNS,
    GeneticAlgorithm,
    SimulatedAnnealing,
    SolverConfig,
)


def _make_instance(num_farms: int = 5) -> Instance:
    """Create a small test instance with num_farms farms in a line."""
    farms = [
        Farm(
            id=i,
            name=f"F{i}",
            latitude=float(i + 1),
            longitude=0.0,
            demand_tons=3.0,
            grain_type=GrainType.SOYBEAN,
            time_window_start=0.0,
            time_window_end=500.0,
            service_time=5.0,
            road_condition=RoadCondition.PAVED,
            priority=Priority.NORMAL,
            is_geo=False,
        )
        for i in range(num_farms)
    ]
    vehicles = [
        Vehicle(
            id=f"V{j}",
            capacity_tons=20.0,
            cost_per_km=1.0,
            cost_fixed=10.0,
            speed_kmh=60.0,
            max_distance_km=1000.0,
            can_use_dirt_roads=True,
        )
        for j in range(3)
    ]
    depots = [
        Depot(
            id=0,
            name="D0",
            latitude=0.0,
            longitude=0.0,
            capacity_tons_per_day=1000.0,
            is_geo=False,
        )
    ]
    instance = Instance(farms=farms, vehicles=vehicles, depots=depots, season=Season.DRY)
    instance.build_matrices(euclidean_matrix)
    return instance


class TestSimulatedAnnealing:
    def test_sa_produces_feasible_solution(self) -> None:
        instance = _make_instance(5)
        config = SolverConfig(max_iterations=500, max_time_seconds=5.0, seed=42)
        solver = SimulatedAnnealing(instance, config)
        result = solver.solve()

        assert result.solver_name == "SA"
        assert result.best_solution.objective_value < float("inf")
        assert result.iterations > 0
        assert result.total_time > 0
        assert len(result.convergence_log) >= 2  # at least start and end

    def test_sa_improves_over_initial(self) -> None:
        instance = _make_instance(8)
        config = SolverConfig(max_iterations=2000, max_time_seconds=10.0, seed=42)
        solver = SimulatedAnnealing(instance, config)
        result = solver.solve()

        # SA should produce a result at least as good as greedy
        initial = solver._build_initial_solution()
        assert result.best_solution.objective_value <= initial.objective_value + 1e-9


class TestGeneticAlgorithm:
    def test_ga_produces_feasible_solution(self) -> None:
        instance = _make_instance(5)
        config = SolverConfig(
            max_iterations=50,
            max_time_seconds=10.0,
            seed=42,
            params={"population_size": 10, "elite_count": 2},
        )
        solver = GeneticAlgorithm(instance, config)
        result = solver.solve()

        assert result.solver_name == "GA"
        assert result.best_solution.objective_value < float("inf")
        assert result.iterations > 0
        assert len(result.convergence_log) >= 2

    def test_ga_serves_all_farms(self) -> None:
        instance = _make_instance(5)
        config = SolverConfig(
            max_iterations=30,
            max_time_seconds=10.0,
            seed=42,
            params={"population_size": 10},
        )
        solver = GeneticAlgorithm(instance, config)
        result = solver.solve()
        assert len(result.best_solution.unserved_farms()) == 0


class TestALNS:
    def test_alns_produces_feasible_solution(self) -> None:
        instance = _make_instance(5)
        config = SolverConfig(max_iterations=200, max_time_seconds=5.0, seed=42)
        solver = ALNS(instance, config)
        result = solver.solve()

        assert result.solver_name == "ALNS"
        assert result.best_solution.objective_value < float("inf")
        assert result.iterations > 0
        assert len(result.convergence_log) >= 2

    def test_alns_improves_over_initial(self) -> None:
        instance = _make_instance(8)
        config = SolverConfig(max_iterations=500, max_time_seconds=10.0, seed=42)
        solver = ALNS(instance, config)
        result = solver.solve()

        initial = solver._build_initial_solution()
        assert result.best_solution.objective_value <= initial.objective_value + 1e-9

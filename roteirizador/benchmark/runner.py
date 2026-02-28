"""Benchmark runner: executes multiple solvers × instances × seeds."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from roteirizador.models import Instance
from roteirizador.solvers import ALNS, GeneticAlgorithm, SimulatedAnnealing, Solver, SolverConfig, SolverResult


SOLVER_CLASSES: dict[str, type[Solver]] = {
    "SA": SimulatedAnnealing,
    "GA": GeneticAlgorithm,
    "ALNS": ALNS,
}


@dataclass(slots=True)
class BenchmarkRun:
    solver_name: str
    instance_name: str
    seed: int
    objective: float
    is_feasible: bool
    num_vehicles: int
    total_distance: float
    total_time: float
    iterations: int
    convergence_log: list[tuple[float, float]]


@dataclass(slots=True)
class BenchmarkResult:
    runs: list[BenchmarkRun] = field(default_factory=list)

    def to_json(self) -> list[dict[str, Any]]:
        results = []
        for run in self.runs:
            results.append({
                "solver": run.solver_name,
                "instance": run.instance_name,
                "seed": run.seed,
                "objective": run.objective,
                "is_feasible": run.is_feasible,
                "num_vehicles": run.num_vehicles,
                "total_distance": run.total_distance,
                "total_time_seconds": run.total_time,
                "iterations": run.iterations,
                "convergence_log": run.convergence_log,
            })
        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=2, ensure_ascii=False)


def run_benchmark(
    instances: dict[str, Instance],
    solver_names: list[str] | None = None,
    seeds: list[int] | None = None,
    solver_config: SolverConfig | None = None,
    verbose: bool = True,
) -> BenchmarkResult:
    """Run all combinations of solvers × instances × seeds.

    Args:
        instances: Dict mapping instance name to Instance object.
        solver_names: Which solvers to run. Default: all three.
        seeds: List of random seeds. Default: [1, 2, 3, 4, 5].
        solver_config: Base config (seed will be overridden per run).
        verbose: Print progress.

    Returns:
        BenchmarkResult with all runs.
    """
    if solver_names is None:
        solver_names = list(SOLVER_CLASSES.keys())
    if seeds is None:
        seeds = [1, 2, 3, 4, 5]

    base_config = solver_config or SolverConfig()
    result = BenchmarkResult()

    total = len(solver_names) * len(instances) * len(seeds)
    count = 0

    for inst_name, instance in instances.items():
        for solver_name in solver_names:
            solver_cls = SOLVER_CLASSES.get(solver_name)
            if solver_cls is None:
                if verbose:
                    print(f"  [SKIP] Unknown solver: {solver_name}")
                continue

            for seed in seeds:
                count += 1
                if verbose:
                    print(f"  [{count}/{total}] {solver_name} × {inst_name} × seed={seed} ...", end=" ", flush=True)

                config = SolverConfig(
                    max_iterations=base_config.max_iterations,
                    max_time_seconds=base_config.max_time_seconds,
                    seed=seed,
                    log_interval=base_config.log_interval,
                    params=dict(base_config.params),
                )

                solver = solver_cls(instance, config)
                solver_result = solver.solve()
                sol = solver_result.best_solution

                run = BenchmarkRun(
                    solver_name=solver_name,
                    instance_name=inst_name,
                    seed=seed,
                    objective=sol.objective_value,
                    is_feasible=sol.is_feasible,
                    num_vehicles=sol.num_vehicles_used,
                    total_distance=sol.total_distance,
                    total_time=solver_result.total_time,
                    iterations=solver_result.iterations,
                    convergence_log=solver_result.convergence_log,
                )
                result.runs.append(run)

                if verbose:
                    status = "OK" if sol.is_feasible else "INFEASIBLE"
                    print(f"obj={sol.objective_value:.1f} [{status}] {solver_result.total_time:.1f}s")

    return result

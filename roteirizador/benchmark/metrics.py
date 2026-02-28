"""Comparative metrics for benchmark results."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .runner import BenchmarkResult, BenchmarkRun


@dataclass(slots=True)
class SolverInstanceMetrics:
    solver: str
    instance: str
    best_objective: float
    mean_objective: float
    std_objective: float
    best_distance: float
    mean_vehicles: float
    mean_time: float
    feasibility_rate: float
    gap_to_bks: float | None = None  # gap to best known solution


@dataclass(slots=True)
class ComparativeReport:
    metrics: list[SolverInstanceMetrics] = field(default_factory=list)

    def summary_table(self) -> list[dict[str, Any]]:
        """Return list of dicts suitable for tabular display."""
        rows = []
        for m in self.metrics:
            row = {
                "Solver": m.solver,
                "Instance": m.instance,
                "Best Obj": f"{m.best_objective:.1f}",
                "Mean Obj": f"{m.mean_objective:.1f}",
                "Std Obj": f"{m.std_objective:.1f}",
                "Best Dist": f"{m.best_distance:.1f}",
                "Avg Vehicles": f"{m.mean_vehicles:.1f}",
                "Avg Time (s)": f"{m.mean_time:.1f}",
                "Feasibility %": f"{m.feasibility_rate * 100:.0f}",
            }
            if m.gap_to_bks is not None:
                row["Gap to BKS %"] = f"{m.gap_to_bks:.1f}"
            rows.append(row)
        return rows

    def print_summary(self) -> None:
        rows = self.summary_table()
        if not rows:
            print("No results to display.")
            return

        headers = list(rows[0].keys())
        col_widths = {h: max(len(h), max(len(str(r.get(h, ""))) for r in rows)) for h in headers}

        header_line = " | ".join(h.ljust(col_widths[h]) for h in headers)
        sep_line = "-+-".join("-" * col_widths[h] for h in headers)
        print(header_line)
        print(sep_line)
        for row in rows:
            line = " | ".join(str(row.get(h, "")).ljust(col_widths[h]) for h in headers)
            print(line)


def compute_metrics(
    result: BenchmarkResult,
    bks: dict[str, float] | None = None,
) -> ComparativeReport:
    """Compute comparative statistics from benchmark runs.

    Args:
        result: BenchmarkResult from runner.
        bks: Optional dict mapping instance_name to best known solution value.

    Returns:
        ComparativeReport with per-solver per-instance metrics.
    """
    # Group runs by (solver, instance)
    groups: dict[tuple[str, str], list[BenchmarkRun]] = defaultdict(list)
    for run in result.runs:
        groups[(run.solver_name, run.instance_name)].append(run)

    report = ComparativeReport()

    for (solver, instance), runs in sorted(groups.items()):
        objectives = np.array([r.objective for r in runs])
        distances = np.array([r.total_distance for r in runs])
        vehicles = np.array([r.num_vehicles for r in runs])
        times = np.array([r.total_time for r in runs])
        feasible_count = sum(1 for r in runs if r.is_feasible)

        best_obj = float(objectives.min())
        gap = None
        if bks and instance in bks and bks[instance] > 0:
            gap = ((best_obj - bks[instance]) / bks[instance]) * 100.0

        report.metrics.append(SolverInstanceMetrics(
            solver=solver,
            instance=instance,
            best_objective=best_obj,
            mean_objective=float(objectives.mean()),
            std_objective=float(objectives.std()),
            best_distance=float(distances.min()),
            mean_vehicles=float(vehicles.mean()),
            mean_time=float(times.mean()),
            feasibility_rate=feasible_count / len(runs) if runs else 0.0,
            gap_to_bks=gap,
        ))

    return report

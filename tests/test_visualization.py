from pathlib import Path

import pytest

from roteirizador.distances import euclidean_matrix
from roteirizador.models import (
    Depot,
    Farm,
    GrainType,
    Instance,
    Priority,
    RoadCondition,
    Route,
    RouteStop,
    Season,
    Solution,
    Vehicle,
)
from roteirizador.visualization import generate_html_report


def _build_solution_non_geo() -> Solution:
    instance = Instance(
        farms=[
            Farm(
                id=1,
                name="F1",
                latitude=1.0,
                longitude=1.0,
                demand_tons=10.0,
                grain_type=GrainType.SOYBEAN,
                time_window_start=0.0,
                time_window_end=200.0,
                service_time=10.0,
                road_condition=RoadCondition.PAVED,
                priority=Priority.NORMAL,
                is_geo=False,
            )
        ],
        vehicles=[
            Vehicle(
                id="V1",
                capacity_tons=20.0,
                cost_per_km=1.0,
                cost_fixed=0.0,
                speed_kmh=60.0,
                max_distance_km=500.0,
                can_use_dirt_roads=True,
            )
        ],
        depots=[
            Depot(
                id=0,
                name="D0",
                latitude=0.0,
                longitude=0.0,
                capacity_tons_per_day=1000.0,
                is_geo=False,
            )
        ],
        season=Season.DRY,
    )
    instance.build_matrices(euclidean_matrix)
    route = Route(
        vehicle=instance.vehicles[0],
        depot_index=0,
        stops=[RouteStop(node_index=1, arrival_time=1.5, departure_time=11.5, load_after=10.0)],
        total_distance=3.0,
        total_time=12.0,
        total_load=10.0,
        total_cost=3.0,
    )
    return Solution(instance=instance, routes=[route], objective_value=3.0, is_feasible=True)


def test_generate_html_report(tmp_path: Path) -> None:
    report_file = tmp_path / "report.html"
    result = generate_html_report(
        output_path=report_file,
        summaries=[
            {
                "solver_name": "SA",
                "best_objective": 100.0,
                "mean_objective": 110.0,
                "std_objective": 5.0,
                "mean_time_seconds": 60.0,
                "feasible_rate": 1.0,
            }
        ],
    )

    assert result.exists()
    text = result.read_text(encoding="utf-8")
    assert "VRPTW Benchmark Report" in text
    assert "SA" in text


def test_plot_convergence_writes_html(tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    from roteirizador.visualization import plot_convergence

    output_file = tmp_path / "conv.html"
    result = plot_convergence(
        {"SA": [[(0.0, 120.0), (1.0, 100.0)], [(0.0, 130.0), (1.0, 110.0)]]},
        output_file,
    )
    assert result.exists()
    assert result.suffix == ".html"


def test_render_routes_map_solomon_writes_png(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from roteirizador.visualization import render_routes_map

    solution = _build_solution_non_geo()
    output = render_routes_map(solution, tmp_path / "solomon_routes.png")
    assert output.exists()
    assert output.suffix.lower() == ".png"


from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


ConvergencePoint = tuple[float, float]
ConvergenceRun = Sequence[ConvergencePoint]
ConvergenceInput = Mapping[str, Sequence[ConvergenceRun] | ConvergenceRun]


def _as_runs(data: Sequence[ConvergenceRun] | ConvergenceRun) -> list[list[ConvergencePoint]]:
    if not data:
        return []
    first = data[0]  # type: ignore[index]
    if isinstance(first, tuple) and len(first) == 2:
        return [list(data)]  # type: ignore[arg-type]
    return [list(run) for run in data]  # type: ignore[arg-type]


def _interpolate_runs(runs: list[list[ConvergencePoint]], grid: np.ndarray) -> np.ndarray:
    interpolated = []
    for run in runs:
        run_sorted = sorted(run, key=lambda point: point[0])
        run_times = np.asarray([point[0] for point in run_sorted], dtype=float)
        run_values = np.asarray([point[1] for point in run_sorted], dtype=float)
        interpolated.append(np.interp(grid, run_times, run_values))
    return np.asarray(interpolated, dtype=float)


def plot_convergence(
    convergence_logs: ConvergenceInput,
    output_path: str | Path,
    title: str = "Solver Convergence",
) -> Path:
    import plotly.graph_objects as go

    fig = go.Figure()
    for solver_name, payload in convergence_logs.items():
        runs = _as_runs(payload)
        if not runs:
            continue

        max_time = max((max(point[0] for point in run) for run in runs), default=0.0)
        if max_time <= 0.0:
            max_time = 1.0
        grid = np.linspace(0.0, max_time, 160)

        samples = _interpolate_runs(runs, grid)
        mean_curve = samples.mean(axis=0)

        fig.add_trace(
            go.Scatter(
                x=grid,
                y=mean_curve,
                mode="lines",
                name=solver_name,
                line={"width": 2.5},
            )
        )

        if len(runs) > 1:
            std_curve = samples.std(axis=0)
            upper = mean_curve + std_curve
            lower = mean_curve - std_curve
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([grid, grid[::-1]]),
                    y=np.concatenate([upper, lower[::-1]]),
                    fill="toself",
                    mode="lines",
                    line={"width": 0},
                    opacity=0.2,
                    name=f"{solver_name} std",
                    showlegend=False,
                )
            )

    fig.update_layout(
        title=title,
        xaxis_title="Time (seconds)",
        yaxis_title="Best objective",
        template="plotly_white",
        legend={"orientation": "h", "y": -0.2},
    )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() != ".html":
        path = path.with_suffix(".html")
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


from __future__ import annotations

from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SolverSummary:
    solver_name: str
    best_objective: float
    mean_objective: float
    std_objective: float
    mean_time_seconds: float
    feasible_rate: float
    vehicles_used_mean: float | None = None
    gap_to_bks: float | None = None


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def generate_html_report(
    output_path: str | Path,
    summaries: list[SolverSummary | dict[str, Any]],
    convergence_chart: str | Path | None = None,
    route_maps: list[str | Path] | None = None,
    title: str = "VRPTW Benchmark Report",
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    normalized_rows: list[dict[str, Any]] = []
    for item in summaries:
        if isinstance(item, SolverSummary):
            normalized_rows.append(asdict(item))
        else:
            normalized_rows.append(item)

    columns = [
        "solver_name",
        "best_objective",
        "mean_objective",
        "std_objective",
        "mean_time_seconds",
        "feasible_rate",
        "vehicles_used_mean",
        "gap_to_bks",
    ]

    table_rows = []
    for row in normalized_rows:
        cells = "".join(f"<td>{escape(_fmt(row.get(column)))}</td>" for column in columns)
        table_rows.append(f"<tr>{cells}</tr>")

    convergence_html = ""
    if convergence_chart:
        conv_path = Path(convergence_chart)
        convergence_html = (
            "<section><h2>Convergence</h2>"
            f"<p><a href=\"{escape(conv_path.as_posix())}\">Open convergence chart</a></p></section>"
        )

    maps_html = ""
    if route_maps:
        map_links = "".join(
            f"<li><a href=\"{escape(Path(item).as_posix())}\">{escape(Path(item).name)}</a></li>"
            for item in route_maps
        )
        maps_html = f"<section><h2>Route Maps</h2><ul>{map_links}</ul></section>"

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{escape(title)}</title>
  <style>
    body {{
      font-family: "Segoe UI", Tahoma, sans-serif;
      margin: 2rem;
      color: #1a1a1a;
      background: linear-gradient(170deg, #ffffff 0%, #f3f6f9 100%);
    }}
    h1 {{
      margin-top: 0;
      letter-spacing: 0.02em;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: #ffffff;
      border: 1px solid #d7dde3;
    }}
    th, td {{
      border: 1px solid #d7dde3;
      padding: 0.6rem 0.7rem;
      text-align: right;
      font-size: 0.95rem;
    }}
    th {{
      text-transform: uppercase;
      letter-spacing: 0.03em;
      background: #ecf2f8;
    }}
    td:first-child, th:first-child {{
      text-align: left;
    }}
    section {{
      margin-top: 1.6rem;
    }}
  </style>
</head>
<body>
  <h1>{escape(title)}</h1>
  <section>
    <h2>Solver Summary</h2>
    <table>
      <thead>
        <tr>{"".join(f"<th>{escape(column)}</th>" for column in columns)}</tr>
      </thead>
      <tbody>
        {"".join(table_rows) if table_rows else "<tr><td colspan='8'>No data</td></tr>"}
      </tbody>
    </table>
  </section>
  {convergence_html}
  {maps_html}
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
    return path


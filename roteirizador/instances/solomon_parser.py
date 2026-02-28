from __future__ import annotations

from pathlib import Path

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


def _is_numeric_token(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def _extract_vehicle_spec(lines: list[str]) -> tuple[int, float]:
    for index, line in enumerate(lines):
        upper = line.upper()
        if "NUMBER" in upper and "CAPACITY" in upper:
            for next_index in range(index + 1, len(lines)):
                candidate = lines[next_index].strip()
                if not candidate:
                    continue
                parts = candidate.split()
                if len(parts) >= 2 and _is_numeric_token(parts[0]) and _is_numeric_token(parts[1]):
                    return int(float(parts[0])), float(parts[1])
    raise ValueError("Could not parse vehicle NUMBER and CAPACITY from Solomon file.")


def _extract_customer_rows(lines: list[str]) -> list[tuple[int, float, float, float, float, float, float]]:
    rows: list[tuple[int, float, float, float, float, float, float]] = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        if not all(_is_numeric_token(token) for token in parts[:7]):
            continue
        cust_no, x, y, demand, ready, due, service = parts[:7]
        rows.append(
            (
                int(float(cust_no)),
                float(x),
                float(y),
                float(demand),
                float(ready),
                float(due),
                float(service),
            )
        )
    if not rows:
        raise ValueError("No customer rows found in Solomon file.")
    return rows


def parse_solomon(filepath: str | Path) -> Instance:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Solomon instance not found: {path}")

    lines = path.read_text(encoding="utf-8").splitlines()
    vehicle_count, vehicle_capacity = _extract_vehicle_spec(lines)
    rows = _extract_customer_rows(lines)

    depot_row = rows[0]
    _, depot_x, depot_y, _, _, _, _ = depot_row
    depots = [
        Depot(
            id=0,
            name="Depot 0",
            latitude=depot_x,
            longitude=depot_y,
            capacity_tons_per_day=float("inf"),
            is_geo=False,
        )
    ]

    farms: list[Farm] = []
    for cust_no, x, y, demand, ready, due, service in rows[1:]:
        farms.append(
            Farm(
                id=cust_no,
                name=f"Farm {cust_no}",
                latitude=x,
                longitude=y,
                demand_tons=demand,
                grain_type=GrainType.SOYBEAN,
                time_window_start=ready,
                time_window_end=due,
                service_time=service,
                road_condition=RoadCondition.PAVED,
                priority=Priority.NORMAL,
                is_geo=False,
            )
        )

    vehicles = [
        Vehicle(
            id=f"V{i + 1}",
            capacity_tons=vehicle_capacity,
            cost_per_km=1.0,
            cost_fixed=0.0,
            speed_kmh=60.0,
            max_distance_km=float("inf"),
            can_use_dirt_roads=True,
        )
        for i in range(vehicle_count)
    ]

    instance = Instance(farms=farms, vehicles=vehicles, depots=depots, season=Season.DRY)
    instance.build_matrices(euclidean_matrix)
    return instance


from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Depot:
    id: str | int
    name: str
    latitude: float
    longitude: float
    capacity_tons_per_day: float
    is_geo: bool = True


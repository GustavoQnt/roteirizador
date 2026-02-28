from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Vehicle:
    id: str | int
    capacity_tons: float
    cost_per_km: float
    cost_fixed: float
    speed_kmh: float
    max_distance_km: float
    can_use_dirt_roads: bool


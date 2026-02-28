from __future__ import annotations

from dataclasses import dataclass

from .enums import GrainType, Priority, RoadCondition


@dataclass(frozen=True, slots=True)
class Farm:
    id: str | int
    name: str
    latitude: float
    longitude: float
    demand_tons: float
    grain_type: GrainType
    time_window_start: float
    time_window_end: float
    service_time: float
    road_condition: RoadCondition
    priority: Priority
    is_geo: bool = True


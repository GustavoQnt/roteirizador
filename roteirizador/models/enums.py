from __future__ import annotations

from enum import Enum, IntEnum


class GrainType(str, Enum):
    SOYBEAN = "soybean"
    CORN = "corn"
    COTTON = "cotton"
    WHEAT = "wheat"


class RoadCondition(str, Enum):
    PAVED = "paved"
    DIRT_DRY = "dirt_dry"
    DIRT_WET = "dirt_wet"


class Season(str, Enum):
    DRY = "dry"
    RAINY = "rainy"


class Priority(IntEnum):
    CRITICAL = 1
    HIGH = 2
    NORMAL = 3
    LOW = 4


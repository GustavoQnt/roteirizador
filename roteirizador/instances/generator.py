"""Synthetic Brazilian grain collection instance generator.

Generates realistic VRPTW instances with farms distributed in agricultural
clusters, heterogeneous vehicle fleet, and seasonal road conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from roteirizador.distances.haversine import build_distance_matrix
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


# ---------------------------------------------------------------------------
# Predefined Brazilian agricultural regions (lat/lon bounding boxes)
# ---------------------------------------------------------------------------

REGIONS: dict[str, tuple[float, float, float, float]] = {
    # (lat_min, lat_max, lon_min, lon_max)
    "mato_grosso": (-15.0, -9.5, -59.0, -51.0),
    "parana": (-26.5, -22.5, -54.5, -49.0),
    "goias": (-19.5, -13.0, -51.5, -46.0),
    "mato_grosso_do_sul": (-24.5, -18.0, -58.0, -53.0),
    "bahia_oeste": (-15.0, -10.5, -46.5, -42.5),
}

# ---------------------------------------------------------------------------
# Predefined vehicle types (Brazilian agro fleet)
# ---------------------------------------------------------------------------

VEHICLE_TYPES: list[dict[str, Any]] = [
    {
        "name": "Toco",
        "capacity_tons": 15.0,
        "cost_per_km": 3.50,
        "cost_fixed": 250.0,
        "speed_kmh": 50.0,
        "max_distance_km": 400.0,
        "can_use_dirt_roads": True,
    },
    {
        "name": "Truck",
        "capacity_tons": 27.0,
        "cost_per_km": 5.00,
        "cost_fixed": 400.0,
        "speed_kmh": 45.0,
        "max_distance_km": 500.0,
        "can_use_dirt_roads": True,
    },
    {
        "name": "Bitrem",
        "capacity_tons": 40.0,
        "cost_per_km": 7.50,
        "cost_fixed": 600.0,
        "speed_kmh": 40.0,
        "max_distance_km": 600.0,
        "can_use_dirt_roads": False,
    },
]


@dataclass(slots=True)
class GeneratorConfig:
    num_farms: int = 50
    num_depots: int = 2
    num_vehicle_types: int = 3
    vehicles_per_type: int = 5
    region: str = "mato_grosso"
    season: Season = Season.DRY
    grain_mix: dict[str, float] = field(
        default_factory=lambda: {"soybean": 0.6, "corn": 0.4}
    )
    dirt_road_fraction: float = 0.3
    critical_fraction: float = 0.1
    num_clusters: int = 4
    seed: int = 42
    planning_horizon_hours: float = 720.0  # 30 days


def generate_instance(config: GeneratorConfig | None = None) -> Instance:
    """Generate a synthetic Brazilian grain collection instance."""
    cfg = config or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)

    if cfg.region not in REGIONS:
        raise ValueError(f"Unknown region: {cfg.region}. Choose from {list(REGIONS.keys())}")

    lat_min, lat_max, lon_min, lon_max = REGIONS[cfg.region]

    # ------------------------------------------------------------------
    # Generate farm clusters (Mixture of Gaussians)
    # ------------------------------------------------------------------
    cluster_centers_lat = rng.uniform(lat_min + 0.5, lat_max - 0.5, size=cfg.num_clusters)
    cluster_centers_lon = rng.uniform(lon_min + 0.5, lon_max - 0.5, size=cfg.num_clusters)
    cluster_std = min(lat_max - lat_min, lon_max - lon_min) * 0.05

    farms: list[Farm] = []
    grain_types = _build_grain_distribution(cfg.grain_mix)

    for i in range(cfg.num_farms):
        cluster_idx = rng.integers(0, cfg.num_clusters)
        lat = float(np.clip(
            rng.normal(cluster_centers_lat[cluster_idx], cluster_std),
            lat_min, lat_max,
        ))
        lon = float(np.clip(
            rng.normal(cluster_centers_lon[cluster_idx], cluster_std),
            lon_min, lon_max,
        ))

        grain = grain_types[int(rng.integers(len(grain_types)))]
        if grain == GrainType.SOYBEAN:
            demand = float(rng.uniform(50, 300))
        else:
            demand = float(rng.uniform(30, 200))

        # Time windows: spread across planning horizon
        tw_start = float(rng.uniform(0, cfg.planning_horizon_hours * 0.7))
        tw_duration = float(rng.uniform(24, 72))  # 1-3 day window
        tw_end = tw_start + tw_duration

        service_time = float(rng.uniform(1.0, 4.0))  # hours to load

        # Road condition
        if rng.random() < cfg.dirt_road_fraction:
            road = RoadCondition.DIRT_WET if cfg.season == Season.RAINY else RoadCondition.DIRT_DRY
        else:
            road = RoadCondition.PAVED

        # Priority
        r = rng.random()
        if r < cfg.critical_fraction:
            priority = Priority.CRITICAL
        elif r < cfg.critical_fraction + 0.2:
            priority = Priority.HIGH
        elif r < cfg.critical_fraction + 0.5:
            priority = Priority.NORMAL
        else:
            priority = Priority.LOW

        farms.append(Farm(
            id=f"F{i:03d}",
            name=f"Fazenda {i + 1}",
            latitude=lat,
            longitude=lon,
            demand_tons=round(demand, 1),
            grain_type=grain,
            time_window_start=round(tw_start, 1),
            time_window_end=round(tw_end, 1),
            service_time=round(service_time, 1),
            road_condition=road,
            priority=priority,
            is_geo=True,
        ))

    # ------------------------------------------------------------------
    # Generate depots near cluster centroids
    # ------------------------------------------------------------------
    depots: list[Depot] = []
    depot_count = min(cfg.num_depots, cfg.num_clusters)

    # Pick cluster centers closest to "cities" (centroids + small offset)
    depot_cluster_indices = rng.choice(cfg.num_clusters, size=depot_count, replace=False)
    for j, ci in enumerate(depot_cluster_indices):
        lat = float(cluster_centers_lat[ci] + rng.uniform(-0.1, 0.1))
        lon = float(cluster_centers_lon[ci] + rng.uniform(-0.1, 0.1))
        depots.append(Depot(
            id=f"D{j:02d}",
            name=f"Silo {j + 1}",
            latitude=lat,
            longitude=lon,
            capacity_tons_per_day=5000.0,
            is_geo=True,
        ))

    # ------------------------------------------------------------------
    # Generate heterogeneous vehicle fleet
    # ------------------------------------------------------------------
    vehicles: list[Vehicle] = []
    types_to_use = VEHICLE_TYPES[:cfg.num_vehicle_types]
    vid = 0
    for vtype in types_to_use:
        for k in range(cfg.vehicles_per_type):
            vehicles.append(Vehicle(
                id=f"V{vid:03d}",
                capacity_tons=vtype["capacity_tons"],
                cost_per_km=vtype["cost_per_km"],
                cost_fixed=vtype["cost_fixed"],
                speed_kmh=vtype["speed_kmh"],
                max_distance_km=vtype["max_distance_km"],
                can_use_dirt_roads=vtype["can_use_dirt_roads"],
            ))
            vid += 1

    # ------------------------------------------------------------------
    # Build instance
    # ------------------------------------------------------------------
    instance = Instance(
        farms=farms,
        vehicles=vehicles,
        depots=depots,
        season=cfg.season,
    )
    instance.build_matrices(build_distance_matrix)
    return instance


def _build_grain_distribution(grain_mix: dict[str, float]) -> list[GrainType]:
    """Convert grain_mix dict to weighted list of GrainType for sampling."""
    mapping = {
        "soybean": GrainType.SOYBEAN,
        "corn": GrainType.CORN,
        "cotton": GrainType.COTTON,
        "wheat": GrainType.WHEAT,
    }
    result: list[GrainType] = []
    for name, weight in grain_mix.items():
        gt = mapping.get(name)
        if gt is None:
            raise ValueError(f"Unknown grain type: {name}")
        count = max(1, int(weight * 100))
        result.extend([gt] * count)
    return result

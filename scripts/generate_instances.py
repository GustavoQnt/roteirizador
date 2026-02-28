"""Generate synthetic Brazilian grain collection instances.

Usage:
    python scripts/generate_instances.py
    python scripts/generate_instances.py --sizes 25 50 100 200 --region parana --season rainy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roteirizador.instances import GeneratorConfig, generate_instance
from roteirizador.models import Season


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic VRPTW instances")
    parser.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--region", type=str, default="mato_grosso")
    parser.add_argument("--season", choices=["dry", "rainy"], default="dry")
    parser.add_argument("--dirt-fraction", type=float, default=0.3)
    parser.add_argument("--critical-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="data/generated")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    season = Season.RAINY if args.season == "rainy" else Season.DRY

    for size in args.sizes:
        cfg = GeneratorConfig(
            num_farms=size,
            region=args.region,
            season=season,
            dirt_road_fraction=args.dirt_fraction,
            critical_fraction=args.critical_fraction,
            seed=args.seed,
        )
        instance = generate_instance(cfg)

        # Save instance metadata as JSON
        data = {
            "name": f"{args.region}_{size}",
            "region": args.region,
            "season": args.season,
            "num_farms": instance.num_farms,
            "num_depots": instance.num_depots,
            "num_vehicles": len(instance.vehicles),
            "farms": [
                {
                    "id": f.id,
                    "name": f.name,
                    "lat": f.latitude,
                    "lon": f.longitude,
                    "demand": f.demand_tons,
                    "grain": f.grain_type.value,
                    "tw_start": f.time_window_start,
                    "tw_end": f.time_window_end,
                    "service_time": f.service_time,
                    "road": f.road_condition.value,
                    "priority": f.priority.name,
                }
                for f in instance.farms
            ],
            "depots": [
                {
                    "id": d.id,
                    "name": d.name,
                    "lat": d.latitude,
                    "lon": d.longitude,
                    "capacity": d.capacity_tons_per_day,
                }
                for d in instance.depots
            ],
            "vehicles": [
                {
                    "id": v.id,
                    "capacity": v.capacity_tons,
                    "cost_km": v.cost_per_km,
                    "cost_fixed": v.cost_fixed,
                    "speed": v.speed_kmh,
                    "max_dist": v.max_distance_km,
                    "dirt_roads": v.can_use_dirt_roads,
                }
                for v in instance.vehicles
            ],
        }

        filename = f"{args.region}_{size}.json"
        filepath = output_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Generated: {filepath} ({instance.num_farms} farms, {instance.num_depots} depots, {len(instance.vehicles)} vehicles)")

    print(f"\nAll instances saved to {output_dir}/")


if __name__ == "__main__":
    main()

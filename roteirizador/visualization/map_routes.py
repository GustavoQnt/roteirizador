from __future__ import annotations

from pathlib import Path

from roteirizador.models import Priority, Solution

ROUTE_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def _priority_color(priority: Priority) -> str:
    color_map = {
        Priority.CRITICAL: "#b30000",
        Priority.HIGH: "#e34a33",
        Priority.NORMAL: "#2b8cbe",
        Priority.LOW: "#31a354",
    }
    return color_map[priority]


def _route_color(index: int) -> str:
    return ROUTE_COLORS[index % len(ROUTE_COLORS)]


def _build_popup_html(farm_name: str, arrival: float, departure: float, load: float) -> str:
    return (
        f"<b>{farm_name}</b><br>"
        f"Arrival: {arrival:.2f}<br>"
        f"Departure: {departure:.2f}<br>"
        f"Load after stop: {load:.2f} t"
    )


def _render_geo_map(solution: Solution, output_path: Path) -> Path:
    import folium

    instance = solution.instance
    all_points = instance.node_coordinates()
    center_lat = sum(point[0] for point in all_points) / len(all_points)
    center_lon = sum(point[1] for point in all_points) / len(all_points)
    route_map = folium.Map(location=[center_lat, center_lon], zoom_start=7, control_scale=True)

    for depot in instance.depots:
        folium.Marker(
            location=[depot.latitude, depot.longitude],
            popup=f"Depot: {depot.name}",
            tooltip=depot.name,
            icon=folium.Icon(color="black", icon="warehouse", prefix="fa"),
        ).add_to(route_map)

    farm_layer = folium.FeatureGroup(name="Farms", show=True)
    max_demand = max((farm.demand_tons for farm in instance.farms), default=1.0)
    for farm in instance.farms:
        radius = 4.0 + (8.0 * (farm.demand_tons / max_demand if max_demand > 0 else 0.0))
        folium.CircleMarker(
            location=[farm.latitude, farm.longitude],
            radius=radius,
            color=_priority_color(farm.priority),
            fill=True,
            fill_opacity=0.8,
            popup=(
                f"{farm.name}<br>"
                f"Demand: {farm.demand_tons:.1f} t<br>"
                f"Priority: {farm.priority.name}"
            ),
        ).add_to(farm_layer)
    farm_layer.add_to(route_map)

    for route_index, route in enumerate(solution.routes, start=1):
        route_layer = folium.FeatureGroup(name=f"Route {route_index} ({route.vehicle.id})", show=True)
        route_color = _route_color(route_index - 1)
        path_coords: list[tuple[float, float]] = []

        depot = instance.depots[route.depot_index]
        depot_coord = (depot.latitude, depot.longitude)
        path_coords.append(depot_coord)

        for stop in route.stops:
            if stop.node_index < instance.num_depots:
                continue
            farm = instance.farm_by_node_index(stop.node_index)
            farm_coord = (farm.latitude, farm.longitude)
            path_coords.append(farm_coord)

            folium.Marker(
                location=[farm.latitude, farm.longitude],
                tooltip=f"{farm.name} ({route.vehicle.id})",
                popup=_build_popup_html(
                    farm_name=farm.name,
                    arrival=stop.arrival_time,
                    departure=stop.departure_time,
                    load=stop.load_after,
                ),
                icon=folium.Icon(color="blue", icon="truck", prefix="fa"),
            ).add_to(route_layer)

        path_coords.append(depot_coord)
        folium.PolyLine(
            locations=path_coords,
            color=route_color,
            weight=4,
            opacity=0.9,
        ).add_to(route_layer)
        route_layer.add_to(route_map)

    folium.LayerControl(collapsed=False).add_to(route_map)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    route_map.save(str(output_path))
    return output_path


def _render_solomon_plot(solution: Solution, output_path: Path) -> Path:
    import matplotlib.pyplot as plt

    instance = solution.instance
    output_image = output_path if output_path.suffix.lower() in {".png", ".jpg", ".jpeg"} else output_path.with_suffix(".png")
    output_image.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))

    depot_x = [depot.latitude for depot in instance.depots]
    depot_y = [depot.longitude for depot in instance.depots]
    ax.scatter(depot_x, depot_y, c="#111111", s=180, marker="s", label="Depots")

    for route_index, route in enumerate(solution.routes, start=1):
        route_color = _route_color(route_index - 1)
        x_coords: list[float] = []
        y_coords: list[float] = []

        depot = instance.depots[route.depot_index]
        x_coords.append(depot.latitude)
        y_coords.append(depot.longitude)

        for stop in route.stops:
            if stop.node_index < instance.num_depots:
                continue
            farm = instance.farm_by_node_index(stop.node_index)
            x_coords.append(farm.latitude)
            y_coords.append(farm.longitude)
            ax.scatter(
                [farm.latitude],
                [farm.longitude],
                c=_priority_color(farm.priority),
                s=40 + farm.demand_tons,
                alpha=0.85,
            )

        x_coords.append(depot.latitude)
        y_coords.append(depot.longitude)
        ax.plot(x_coords, y_coords, color=route_color, linewidth=2.0, label=f"Route {route_index} ({route.vehicle.id})")

    ax.set_title("Solomon Routes (Euclidean)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_image, dpi=180)
    plt.close(fig)
    return output_image


def render_routes_map(solution: Solution, output_path: str | Path) -> Path:
    path = Path(output_path)
    uses_geo = any(depot.is_geo for depot in solution.instance.depots) or any(
        farm.is_geo for farm in solution.instance.farms
    )
    if uses_geo:
        if path.suffix.lower() != ".html":
            path = path.with_suffix(".html")
        return _render_geo_map(solution, path)
    return _render_solomon_plot(solution, path)


from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from roteirizador.constraints import ConstraintEvaluator
from roteirizador.models import Instance, Priority, Route, RouteStop, Solution


def _ordered_farm_positions(instance: Instance) -> list[int]:
    return sorted(
        range(instance.num_farms),
        key=lambda index: (
            int(instance.farms[index].priority),
            instance.farms[index].time_window_start,
        ),
    )


def _route_node_indices(route: Route) -> list[int]:
    return [stop.node_index for stop in route.stops]


def _evaluate_sequence(
    instance: Instance,
    vehicle_index: int,
    depot_index: int,
    node_indices: Iterable[int],
) -> tuple[bool, list[RouteStop], float, float, float, float]:
    if instance.distance_matrix is None or instance.time_matrix is None:
        raise ValueError("Instance matrices must be built before running greedy_construction.")

    vehicle = instance.vehicles[vehicle_index]
    distance = 0.0
    current_time = 0.0
    load = 0.0
    previous = depot_index
    stops: list[RouteStop] = []

    for node_index in node_indices:
        if node_index < instance.num_depots:
            return False, [], 0.0, 0.0, 0.0, 0.0

        farm = instance.farm_by_node_index(node_index)
        travel_distance = float(instance.distance_matrix[previous, node_index])
        travel_time = float(instance.time_matrix[previous, node_index])
        distance += travel_distance
        arrival = current_time + travel_time
        service_start = max(arrival, farm.time_window_start)
        if service_start > farm.time_window_end + 1e-9:
            return False, [], 0.0, 0.0, 0.0, 0.0

        load += farm.demand_tons
        if load > vehicle.capacity_tons + 1e-9:
            return False, [], 0.0, 0.0, 0.0, 0.0

        departure = service_start + farm.service_time
        stops.append(
            RouteStop(
                node_index=node_index,
                arrival_time=service_start,
                departure_time=departure,
                load_after=load,
            )
        )
        current_time = departure
        previous = node_index

    return_to_depot_distance = float(instance.distance_matrix[previous, depot_index])
    return_to_depot_time = float(instance.time_matrix[previous, depot_index])
    distance += return_to_depot_distance
    current_time += return_to_depot_time

    if distance > vehicle.max_distance_km + 1e-9:
        return False, [], 0.0, 0.0, 0.0, 0.0

    cost = (distance * vehicle.cost_per_km) + (vehicle.cost_fixed if stops else 0.0)
    return True, stops, distance, current_time, load, cost


def _apply_route_metrics(
    route: Route,
    stops: list[RouteStop],
    distance: float,
    total_time: float,
    load: float,
    cost: float,
) -> None:
    route.stops = stops
    route.total_distance = distance
    route.total_time = total_time
    route.total_load = load
    route.total_cost = cost


def _best_insertion_for_route(
    instance: Instance,
    route: Route,
    vehicle_index: int,
    farm_node_index: int,
) -> tuple[float, list[RouteStop], float, float, float, float] | None:
    current_nodes = _route_node_indices(route)
    base_ok, _, base_distance, _, _, _ = _evaluate_sequence(
        instance=instance,
        vehicle_index=vehicle_index,
        depot_index=route.depot_index,
        node_indices=current_nodes,
    )
    if not base_ok:
        return None

    best: tuple[float, list[RouteStop], float, float, float, float] | None = None
    for position in range(len(current_nodes) + 1):
        candidate_nodes = list(current_nodes)
        candidate_nodes.insert(position, farm_node_index)
        ok, stops, distance, total_time, load, cost = _evaluate_sequence(
            instance=instance,
            vehicle_index=vehicle_index,
            depot_index=route.depot_index,
            node_indices=candidate_nodes,
        )
        if not ok:
            continue
        delta = distance - base_distance
        if best is None or delta < best[0]:
            best = (delta, stops, distance, total_time, load, cost)
    return best


def _vehicle_sort_key(instance: Instance, vehicle_index: int) -> tuple[float, float]:
    vehicle = instance.vehicles[vehicle_index]
    return (vehicle.cost_fixed, vehicle.cost_per_km)


def _nearest_depot_for_farm(instance: Instance, farm_node_index: int) -> int:
    if instance.distance_matrix is None:
        raise ValueError("Instance distance_matrix is not initialized.")
    best_depot = 0
    best_distance = float("inf")
    for depot_index in range(instance.num_depots):
        distance = float(instance.distance_matrix[depot_index, farm_node_index])
        if distance < best_distance:
            best_distance = distance
            best_depot = depot_index
    return best_depot


def greedy_construction(
    instance: Instance,
    rng: np.random.Generator | None = None,
) -> Solution:
    _ = rng or np.random.default_rng()
    if instance.distance_matrix is None or instance.time_matrix is None:
        raise ValueError("Instance matrices must be built before running greedy_construction.")

    ordered_farm_positions = _ordered_farm_positions(instance)
    ordered_farm_nodes = [instance.farm_node_index(position) for position in ordered_farm_positions]
    unserved: set[int] = set(ordered_farm_nodes)

    routes: list[Route] = []
    used_vehicle_indices: set[int] = set()

    for farm_node_index in ordered_farm_nodes:
        if farm_node_index not in unserved:
            continue

        best_route_choice: tuple[int, float, list[RouteStop], float, float, float, float] | None = None
        for route_index, route in enumerate(routes):
            vehicle_index = next(
                index for index, vehicle in enumerate(instance.vehicles) if vehicle.id == route.vehicle.id
            )
            insertion = _best_insertion_for_route(
                instance=instance,
                route=route,
                vehicle_index=vehicle_index,
                farm_node_index=farm_node_index,
            )
            if insertion is None:
                continue
            delta, stops, distance, total_time, load, cost = insertion
            if best_route_choice is None or delta < best_route_choice[1]:
                best_route_choice = (
                    route_index,
                    delta,
                    stops,
                    distance,
                    total_time,
                    load,
                    cost,
                )

        if best_route_choice is not None:
            route_index, _, stops, distance, total_time, load, cost = best_route_choice
            _apply_route_metrics(routes[route_index], stops, distance, total_time, load, cost)
            unserved.remove(farm_node_index)
            continue

        nearest_depot = _nearest_depot_for_farm(instance, farm_node_index)
        available_vehicle_indices = sorted(
            [index for index in range(len(instance.vehicles)) if index not in used_vehicle_indices],
            key=lambda idx: _vehicle_sort_key(instance, idx),
        )
        best_new_route: tuple[int, list[RouteStop], float, float, float, float] | None = None
        for vehicle_index in available_vehicle_indices:
            ok, stops, distance, total_time, load, cost = _evaluate_sequence(
                instance=instance,
                vehicle_index=vehicle_index,
                depot_index=nearest_depot,
                node_indices=[farm_node_index],
            )
            if not ok:
                continue
            if best_new_route is None or cost < best_new_route[5]:
                best_new_route = (vehicle_index, stops, distance, total_time, load, cost)

        if best_new_route is None:
            continue

        vehicle_index, stops, distance, total_time, load, cost = best_new_route
        route = Route(vehicle=instance.vehicles[vehicle_index], depot_index=nearest_depot)
        _apply_route_metrics(route, stops, distance, total_time, load, cost)
        routes.append(route)
        used_vehicle_indices.add(vehicle_index)
        unserved.remove(farm_node_index)

    solution = Solution(instance=instance, routes=routes)
    evaluator = ConstraintEvaluator()
    evaluator.evaluate(solution, instance)
    solution.convergence_log.append((0.0, solution.objective_value))
    return solution


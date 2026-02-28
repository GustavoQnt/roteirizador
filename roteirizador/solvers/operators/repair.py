"""Repair operators for ALNS.

Each operator inserts removed farm nodes back into the solution.
"""

from __future__ import annotations

import numpy as np

from roteirizador.models import Instance, Route, RouteStop, Solution

from .local_search import _rebuild_route


def _try_insert(
    route: Route, node: int, position: int, instance: Instance
) -> float | None:
    """Try inserting node at position in route, return cost delta or None if infeasible."""
    if instance.distance_matrix is None or instance.time_matrix is None:
        return None

    vehicle = route.vehicle
    farm = instance.farm_by_node_index(node)

    # Quick capacity check
    current_load = sum(
        instance.farm_by_node_index(s.node_index).demand_tons
        for s in route.stops
    )
    if current_load + farm.demand_tons > vehicle.capacity_tons + 1e-9:
        return None

    # Compute distance delta
    prev_node = route.depot_index if position == 0 else route.stops[position - 1].node_index
    next_node = route.depot_index if position >= len(route.stops) else route.stops[position].node_index

    d_prev_new = float(instance.distance_matrix[prev_node, node])
    d_new_next = float(instance.distance_matrix[node, next_node])
    d_prev_next = float(instance.distance_matrix[prev_node, next_node])
    delta = d_prev_new + d_new_next - d_prev_next

    # Verify time feasibility by simulating the route with insertion
    test_stops = list(route.stops)
    test_stops.insert(position, RouteStop(node_index=node, arrival_time=0, departure_time=0, load_after=0))

    current_time = 0.0
    prev = route.depot_index
    for stop in test_stops:
        f = instance.farm_by_node_index(stop.node_index)
        travel_time = float(instance.time_matrix[prev, stop.node_index])
        arrival = current_time + travel_time
        service_start = max(arrival, f.time_window_start)
        if service_start > f.time_window_end + 1e-9:
            return None
        current_time = service_start + f.service_time
        prev = stop.node_index

    return delta


def greedy_insertion(
    solution: Solution, removed_nodes: list[int], rng: np.random.Generator
) -> Solution:
    """Insert each removed node at its cheapest feasible position."""
    instance = solution.instance

    # Shuffle to avoid bias
    nodes = list(removed_nodes)
    rng.shuffle(nodes)

    for node in nodes:
        best_cost: float = float("inf")
        best_route_idx: int = -1
        best_pos: int = -1

        for ri, route in enumerate(solution.routes):
            for pos in range(len(route.stops) + 1):
                delta = _try_insert(route, node, pos, instance)
                if delta is not None and delta < best_cost:
                    best_cost = delta
                    best_route_idx = ri
                    best_pos = pos

        if best_route_idx >= 0:
            farm = instance.farm_by_node_index(node)
            solution.routes[best_route_idx].stops.insert(
                best_pos,
                RouteStop(node_index=node, arrival_time=0, departure_time=0, load_after=0),
            )
            _rebuild_route(solution.routes[best_route_idx], instance)
        else:
            # Create new route with first available vehicle type
            vehicle = instance.vehicles[0]
            route = Route(vehicle=vehicle, depot_index=0)
            farm = instance.farm_by_node_index(node)
            route.stops.append(
                RouteStop(node_index=node, arrival_time=0, departure_time=0, load_after=farm.demand_tons)
            )
            _rebuild_route(route, instance)
            solution.routes.append(route)

    return solution


def regret_insertion(
    solution: Solution, removed_nodes: list[int], rng: np.random.Generator
) -> Solution:
    """Insert nodes prioritizing those with highest regret-2 value.

    Regret-2 = cost of second-best insertion - cost of best insertion.
    Nodes with high regret are inserted first (they lose more if postponed).
    """
    instance = solution.instance
    remaining = list(removed_nodes)

    while remaining:
        best_regret = -float("inf")
        best_node = -1
        best_route_idx = -1
        best_pos = -1
        best_delta = float("inf")

        for node in remaining:
            # Find top-2 insertion costs
            insertions: list[tuple[float, int, int]] = []

            for ri, route in enumerate(solution.routes):
                for pos in range(len(route.stops) + 1):
                    delta = _try_insert(route, node, pos, instance)
                    if delta is not None:
                        insertions.append((delta, ri, pos))

            if not insertions:
                # Will need a new route — assign high regret to process early
                regret = 1e6
                if regret > best_regret:
                    best_regret = regret
                    best_node = node
                    best_route_idx = -1
                    best_pos = -1
                continue

            insertions.sort(key=lambda x: x[0])
            c1 = insertions[0][0]
            c2 = insertions[1][0] if len(insertions) > 1 else c1 + 100.0
            regret = c2 - c1

            if regret > best_regret or (regret == best_regret and c1 < best_delta):
                best_regret = regret
                best_node = node
                best_route_idx = insertions[0][1]
                best_pos = insertions[0][2]
                best_delta = c1

        if best_node < 0:
            break

        remaining.remove(best_node)

        if best_route_idx >= 0:
            solution.routes[best_route_idx].stops.insert(
                best_pos,
                RouteStop(node_index=best_node, arrival_time=0, departure_time=0, load_after=0),
            )
            _rebuild_route(solution.routes[best_route_idx], instance)
        else:
            vehicle = instance.vehicles[0]
            route = Route(vehicle=vehicle, depot_index=0)
            farm = instance.farm_by_node_index(best_node)
            route.stops.append(
                RouteStop(node_index=best_node, arrival_time=0, departure_time=0, load_after=farm.demand_tons)
            )
            _rebuild_route(route, instance)
            solution.routes.append(route)

    return solution


ALL_REPAIR_OPERATORS = [greedy_insertion, regret_insertion]

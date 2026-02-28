"""Local search operators shared by SA, GA, and ALNS.

Each operator takes a Solution and an rng, returns a *new* Solution
with the move applied (stops reordered) but **not** re-evaluated.
The caller is responsible for calling evaluator.evaluate() on the result.

Route metrics (total_distance, total_time, total_load, total_cost) are
recalculated for affected routes via ``_rebuild_route``.
"""

from __future__ import annotations

import copy

import numpy as np

from roteirizador.models import Instance, Route, RouteStop, Solution


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _copy_solution(solution: Solution) -> Solution:
    """Shallow-copy solution with deep-copied routes list."""
    new_routes = [
        Route(
            vehicle=r.vehicle,
            depot_index=r.depot_index,
            stops=[RouteStop(s.node_index, s.arrival_time, s.departure_time, s.load_after) for s in r.stops],
            total_distance=r.total_distance,
            total_time=r.total_time,
            total_load=r.total_load,
            total_cost=r.total_cost,
        )
        for r in solution.routes
    ]
    return Solution(
        instance=solution.instance,
        routes=new_routes,
        objective_value=solution.objective_value,
        is_feasible=solution.is_feasible,
    )


def _rebuild_route(route: Route, instance: Instance) -> None:
    """Recompute arrival/departure times, loads, distance, cost for a route."""
    if instance.distance_matrix is None or instance.time_matrix is None:
        return

    distance = 0.0
    current_time = 0.0
    load = 0.0
    previous = route.depot_index

    for stop in route.stops:
        farm = instance.farm_by_node_index(stop.node_index)
        travel_dist = float(instance.distance_matrix[previous, stop.node_index])
        travel_time = float(instance.time_matrix[previous, stop.node_index])
        distance += travel_dist
        arrival = current_time + travel_time
        service_start = max(arrival, farm.time_window_start)

        load += farm.demand_tons
        departure = service_start + farm.service_time

        stop.arrival_time = service_start
        stop.departure_time = departure
        stop.load_after = load

        current_time = departure
        previous = stop.node_index

    # Return to depot
    if route.stops:
        distance += float(instance.distance_matrix[previous, route.depot_index])
        current_time += float(instance.time_matrix[previous, route.depot_index])

    route.total_distance = distance
    route.total_time = current_time
    route.total_load = load
    route.total_cost = (
        distance * route.vehicle.cost_per_km
        + (route.vehicle.cost_fixed if route.stops else 0.0)
    )


def _non_empty_routes(solution: Solution) -> list[int]:
    return [i for i, r in enumerate(solution.routes) if r.stops]


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

def relocate(solution: Solution, rng: np.random.Generator) -> Solution | None:
    """Move one farm stop from one route to another (or different position in same route)."""
    new = _copy_solution(solution)
    non_empty = _non_empty_routes(new)
    if not non_empty:
        return None

    # Pick source route and stop
    src_idx = rng.choice(non_empty)
    src_route = new.routes[src_idx]
    stop_pos = rng.integers(0, len(src_route.stops))
    stop = src_route.stops.pop(int(stop_pos))

    # Pick destination route (can be same or different, including empty routes)
    if len(new.routes) < 2:
        dst_idx = src_idx
    else:
        dst_idx = rng.integers(0, len(new.routes))

    dst_route = new.routes[int(dst_idx)]
    insert_pos = rng.integers(0, len(dst_route.stops) + 1)
    dst_route.stops.insert(int(insert_pos), stop)

    # Remove empty routes
    if not src_route.stops and src_idx != dst_idx:
        new.routes.pop(src_idx)

    # Rebuild affected routes
    instance = solution.instance
    for route in new.routes:
        _rebuild_route(route, instance)

    return new


def swap_inter(solution: Solution, rng: np.random.Generator) -> Solution | None:
    """Swap two farm stops between two different routes."""
    new = _copy_solution(solution)
    non_empty = _non_empty_routes(new)
    if len(non_empty) < 2:
        return None

    indices = rng.choice(non_empty, size=2, replace=False)
    r1, r2 = new.routes[indices[0]], new.routes[indices[1]]

    pos1 = int(rng.integers(0, len(r1.stops)))
    pos2 = int(rng.integers(0, len(r2.stops)))
    r1.stops[pos1], r2.stops[pos2] = r2.stops[pos2], r1.stops[pos1]

    instance = solution.instance
    _rebuild_route(r1, instance)
    _rebuild_route(r2, instance)

    return new


def two_opt_intra(solution: Solution, rng: np.random.Generator) -> Solution | None:
    """Reverse a segment within a single route (2-opt)."""
    new = _copy_solution(solution)
    non_empty = _non_empty_routes(new)
    if not non_empty:
        return None

    route_idx = rng.choice(non_empty)
    route = new.routes[route_idx]
    n = len(route.stops)
    if n < 2:
        return None

    i, j = sorted(rng.choice(n, size=2, replace=False))
    route.stops[i : j + 1] = route.stops[i : j + 1][::-1]

    _rebuild_route(route, solution.instance)
    return new


def or_opt(solution: Solution, rng: np.random.Generator) -> Solution | None:
    """Move a chain of 1-3 consecutive stops to another position (same or different route)."""
    new = _copy_solution(solution)
    non_empty = _non_empty_routes(new)
    if not non_empty:
        return None

    src_idx = rng.choice(non_empty)
    src_route = new.routes[src_idx]
    n = len(src_route.stops)
    if n < 1:
        return None

    chain_len = int(rng.integers(1, min(4, n + 1)))
    start = int(rng.integers(0, n - chain_len + 1))
    chain = src_route.stops[start : start + chain_len]
    del src_route.stops[start : start + chain_len]

    # Pick destination
    if len(new.routes) < 2 or rng.random() < 0.5:
        dst_idx = src_idx
    else:
        dst_idx = int(rng.integers(0, len(new.routes)))

    dst_route = new.routes[dst_idx]
    insert_pos = int(rng.integers(0, len(dst_route.stops) + 1))
    for offset, stop in enumerate(chain):
        dst_route.stops.insert(insert_pos + offset, stop)

    # Remove empty routes
    if not src_route.stops and src_idx != dst_idx:
        actual_src = src_idx if src_idx < dst_idx else src_idx
        new.routes.pop(actual_src)

    instance = solution.instance
    for route in new.routes:
        _rebuild_route(route, instance)

    return new


# Convenience list of all operators
ALL_OPERATORS = [relocate, swap_inter, two_opt_intra, or_opt]

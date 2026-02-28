"""Destroy operators for ALNS.

Each operator removes a set of farm stops from the solution and returns
(new_solution, removed_nodes).
"""

from __future__ import annotations

import numpy as np

from roteirizador.models import Instance, Solution

from .local_search import _copy_solution, _rebuild_route


def _collect_all_farm_nodes(solution: Solution) -> list[tuple[int, int, int]]:
    """Return list of (route_idx, stop_idx, node_index) for all farm stops."""
    num_depots = solution.instance.num_depots
    result = []
    for ri, route in enumerate(solution.routes):
        for si, stop in enumerate(route.stops):
            if stop.node_index >= num_depots:
                result.append((ri, si, stop.node_index))
    return result


def _remove_nodes(solution: Solution, nodes_to_remove: set[int]) -> Solution:
    """Remove specified nodes from solution, rebuild routes, drop empties."""
    new = _copy_solution(solution)
    instance = solution.instance
    for route in new.routes:
        route.stops = [s for s in route.stops if s.node_index not in nodes_to_remove]
        _rebuild_route(route, instance)
    new.routes = [r for r in new.routes if r.stops]
    return new


def random_removal(
    solution: Solution, num_remove: int, rng: np.random.Generator
) -> tuple[Solution, list[int]]:
    """Remove N random farm stops."""
    all_farms = _collect_all_farm_nodes(solution)
    if not all_farms:
        return _copy_solution(solution), []

    num_remove = min(num_remove, len(all_farms))
    chosen = rng.choice(len(all_farms), size=num_remove, replace=False)
    removed = [all_farms[i][2] for i in chosen]
    new_sol = _remove_nodes(solution, set(removed))
    return new_sol, removed


def worst_removal(
    solution: Solution, num_remove: int, rng: np.random.Generator
) -> tuple[Solution, list[int]]:
    """Remove farms with highest cost contribution (distance increase)."""
    instance = solution.instance
    if instance.distance_matrix is None:
        return _copy_solution(solution), []

    all_farms = _collect_all_farm_nodes(solution)
    if not all_farms:
        return _copy_solution(solution), []

    # Compute cost contribution of each farm stop
    costs: list[tuple[float, int]] = []
    for ri, si, node in all_farms:
        route = solution.routes[ri]
        stops = route.stops
        prev_node = route.depot_index if si == 0 else stops[si - 1].node_index
        next_node = route.depot_index if si == len(stops) - 1 else stops[si + 1].node_index

        d_prev_node = float(instance.distance_matrix[prev_node, node])
        d_node_next = float(instance.distance_matrix[node, next_node])
        d_prev_next = float(instance.distance_matrix[prev_node, next_node])
        saving = d_prev_node + d_node_next - d_prev_next
        costs.append((saving, node))

    # Sort descending by cost, add randomization
    costs.sort(key=lambda x: -x[0])
    p_worst = 3.0  # determinism parameter
    num_remove = min(num_remove, len(costs))

    removed: list[int] = []
    remaining = list(costs)
    for _ in range(num_remove):
        if not remaining:
            break
        idx = int(len(remaining) * (rng.random() ** p_worst))
        idx = min(idx, len(remaining) - 1)
        removed.append(remaining[idx][1])
        remaining.pop(idx)

    new_sol = _remove_nodes(solution, set(removed))
    return new_sol, removed


def shaw_removal(
    solution: Solution, num_remove: int, rng: np.random.Generator
) -> tuple[Solution, list[int]]:
    """Remove similar farms (proximity + demand + time window similarity)."""
    instance = solution.instance
    if instance.distance_matrix is None:
        return _copy_solution(solution), []

    all_farms = _collect_all_farm_nodes(solution)
    if not all_farms:
        return _copy_solution(solution), []

    num_remove = min(num_remove, len(all_farms))

    # Start with a random farm
    seed_idx = int(rng.integers(0, len(all_farms)))
    seed_node = all_farms[seed_idx][2]
    seed_farm = instance.farm_by_node_index(seed_node)

    # Compute relatedness for all other farms
    relatedness: list[tuple[float, int]] = []
    for _, _, node in all_farms:
        if node == seed_node:
            continue
        farm = instance.farm_by_node_index(node)
        dist = float(instance.distance_matrix[seed_node, node])
        demand_diff = abs(seed_farm.demand_tons - farm.demand_tons)
        tw_diff = abs(seed_farm.time_window_start - farm.time_window_start)

        # Normalize roughly
        score = dist + 10.0 * demand_diff + tw_diff
        relatedness.append((score, node))

    relatedness.sort(key=lambda x: x[0])
    p_shaw = 6.0  # determinism: prefer more similar
    removed = [seed_node]

    for _ in range(num_remove - 1):
        if not relatedness:
            break
        idx = int(len(relatedness) * (rng.random() ** p_shaw))
        idx = min(idx, len(relatedness) - 1)
        removed.append(relatedness[idx][1])
        relatedness.pop(idx)

    new_sol = _remove_nodes(solution, set(removed))
    return new_sol, removed


def cluster_removal(
    solution: Solution, num_remove: int, rng: np.random.Generator
) -> tuple[Solution, list[int]]:
    """Remove a geographic cluster of farms."""
    instance = solution.instance
    if instance.distance_matrix is None:
        return _copy_solution(solution), []

    all_farms = _collect_all_farm_nodes(solution)
    if not all_farms:
        return _copy_solution(solution), []

    num_remove = min(num_remove, len(all_farms))

    # Pick a random center farm
    center_idx = int(rng.integers(0, len(all_farms)))
    center_node = all_farms[center_idx][2]

    # Find nearest farms by distance
    distances: list[tuple[float, int]] = []
    for _, _, node in all_farms:
        d = float(instance.distance_matrix[center_node, node])
        distances.append((d, node))

    distances.sort(key=lambda x: x[0])
    removed = [d[1] for d in distances[:num_remove]]

    new_sol = _remove_nodes(solution, set(removed))
    return new_sol, removed


ALL_DESTROY_OPERATORS = [random_removal, worst_removal, shaw_removal, cluster_removal]

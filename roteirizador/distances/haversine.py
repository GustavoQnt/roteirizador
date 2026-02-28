from __future__ import annotations

from typing import Sequence

import numpy as np

EARTH_RADIUS_KM = 6371.0


def _coords_array(nodes: Sequence[object]) -> np.ndarray:
    if not nodes:
        return np.empty((0, 2), dtype=float)

    coords: list[tuple[float, float]] = []
    for node in nodes:
        if hasattr(node, "latitude") and hasattr(node, "longitude"):
            coords.append((float(node.latitude), float(node.longitude)))
            continue
        if isinstance(node, (tuple, list)) and len(node) >= 2:
            coords.append((float(node[0]), float(node[1])))
            continue
        raise TypeError("Each node must expose latitude/longitude or be a (lat, lon) pair.")
    return np.asarray(coords, dtype=float)


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1_rad, lon1_rad = np.radians([lat1, lon1])
    lat2_rad, lon2_rad = np.radians([lat2, lon2])
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return float(EARTH_RADIUS_KM * c)


def build_distance_matrix(nodes: Sequence[object]) -> np.ndarray:
    coords = _coords_array(nodes)
    if coords.size == 0:
        return np.zeros((0, 0), dtype=float)

    lat = np.radians(coords[:, 0])[:, np.newaxis]
    lon = np.radians(coords[:, 1])[:, np.newaxis]
    dlat = lat - lat.T
    dlon = lon - lon.T

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return EARTH_RADIUS_KM * c


def euclidean_matrix(nodes: Sequence[object]) -> np.ndarray:
    coords = _coords_array(nodes)
    if coords.size == 0:
        return np.zeros((0, 0), dtype=float)

    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


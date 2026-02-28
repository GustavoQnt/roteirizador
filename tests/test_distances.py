import numpy as np

from roteirizador.distances import build_distance_matrix, euclidean_matrix, haversine


def test_haversine_zero_distance() -> None:
    assert haversine(0.0, 0.0, 0.0, 0.0) == 0.0


def test_distance_matrices_are_symmetric() -> None:
    nodes = [(0.0, 0.0), (3.0, 4.0), (6.0, 8.0)]
    euc = euclidean_matrix(nodes)
    geo = build_distance_matrix(nodes)

    assert euc.shape == (3, 3)
    assert geo.shape == (3, 3)
    assert np.allclose(euc, euc.T)
    assert np.allclose(geo, geo.T)
    assert np.isclose(euc[0, 1], 5.0)


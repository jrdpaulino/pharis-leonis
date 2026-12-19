import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from leosim.constants import R_EARTH_KM
from leosim.ingest import WalkerShell
from leosim.reference.topology import (
    ground_visibility,
    isl_candidates,
    isl_candidates_plus_grid,
    isl_candidates_three_laser,
    segment_clears_sphere,
)


def degree(edges, n):
    return np.bincount(edges.ravel(), minlength=n)


def test_plus_grid_degree_four(shell1):
    e = isl_candidates_plus_grid(shell1)
    assert np.all(degree(e, shell1.num_sats) == 4)


def test_three_laser_degree_three_even_planes(shell1):
    e = isl_candidates_three_laser(shell1)
    assert np.all(degree(e, shell1.num_sats) == 3)


def test_three_laser_odd_planes_seam_drops_links():
    sh = WalkerShell("odd", 550, 53, 5, 6, 1)
    deg = degree(isl_candidates_three_laser(sh), sh.num_sats)
    assert set(np.unique(deg)) <= {2, 3}
    assert np.sum(deg == 2) == 6  # half of plane 0 + half of the last plane


@pytest.mark.parametrize("kind", ["plus_grid", "three_laser"])
@pytest.mark.parametrize("planes", [72, 5])
def test_candidate_graph_is_connected(kind, planes):
    sh = WalkerShell("c", 550, 53, planes, 22, 1)
    e = isl_candidates(sh, kind)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(sh.num_sats,) * 2)
    n_comp, _ = connected_components(g, directed=False)
    assert n_comp == 1


def test_segment_through_earth_blocked():
    r = R_EARTH_KM + 550
    a = np.array([[r, 0, 0]])
    b = np.array([[-r, 0, 0]])
    assert not segment_clears_sphere(a, b, R_EARTH_KM)[0]
    c = np.array([[r, 100.0, 0]])
    assert segment_clears_sphere(a, c, R_EARTH_KM)[0]


def test_overhead_satellite_visible_and_horizon_not():
    gs = np.array([[R_EARTH_KM, 0, 0]])
    sats = np.array([[R_EARTH_KM + 550, 0, 0], [0, R_EARTH_KM + 550, 0]])
    vis, rng = ground_visibility(sats, gs, 25.0)
    assert vis[0, 0] and not vis[0, 1]
    assert np.isclose(rng[0, 0], 550)

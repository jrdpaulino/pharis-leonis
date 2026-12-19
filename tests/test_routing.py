"""Reference routing vs an independent NetworkX implementation."""

import numpy as np
import pytest

from leosim.frames import eci_to_ecef, geodetic_to_ecef, gmst_rad
from leosim.reference.propagate import propagate_walker
from leosim.reference.routing import build_graph, hop_count, path_nodes, route_ground_pairs
from leosim.reference.topology import feasible_isls, ground_visibility, isl_candidates_plus_grid

nx = pytest.importorskip("networkx")


def networkx_distance(N, edges, ok, length, vis, rng, g_src, g_dst):
    G = nx.DiGraph()
    for (a, b), good, w in zip(edges, ok, length):
        if good:
            G.add_edge(int(a), int(b), weight=float(w))
            G.add_edge(int(b), int(a), weight=float(w))
    G.add_node("src")
    G.add_node("dst")
    for j in np.nonzero(vis[g_src])[0]:
        G.add_edge("src", int(j), weight=float(rng[g_src, j]))
    for j in np.nonzero(vis[g_dst])[0]:
        G.add_edge(int(j), "dst", weight=float(rng[g_dst, j]))
    try:
        return nx.shortest_path_length(G, "src", "dst", weight="weight")
    except nx.NetworkXNoPath:
        return np.inf


@pytest.mark.parametrize("t", [0.0, 600.0, 1900.0])
def test_matches_networkx(tiny, cities, t):
    by = {c.name: c for c in cities}
    names = ["New York", "London", "Tokyo", "Sydney"]
    gs = geodetic_to_ecef([by[n].lat_deg for n in names], [by[n].lon_deg for n in names])
    pos = eci_to_ecef(propagate_walker(tiny, np.array([t])), gmst_rad(np.array([2451545.0 + t / 86400])))[0]
    edges = isl_candidates_plus_grid(tiny)
    ok, length = feasible_isls(pos, edges, 5000.0, 80.0)
    vis, rng = ground_visibility(pos, gs, 10.0)
    graph = build_graph(tiny.num_sats, edges, ok, length, vis, rng)
    src, dst = np.array([0, 1]), np.array([2, 3])
    res = route_ground_pairs(graph, tiny.num_sats, vis, rng, src, dst)
    for si, gs_s in enumerate(src):
        for di, gs_d in enumerate(dst):
            ref = networkx_distance(tiny.num_sats, edges, ok, length, vis, rng, gs_s, gs_d)
            assert np.isclose(res.dist_km[si, di], ref) or (np.isinf(ref) and np.isinf(res.dist_km[si, di]))
            if np.isfinite(ref):
                nodes = path_nodes(res, si, di)
                assert nodes[0] == tiny.num_sats + gs_s     # starts at source ground point
                assert all(n < tiny.num_sats for n in nodes[1:])  # never relays via ground
                assert hop_count(res, si, di) == len(nodes)

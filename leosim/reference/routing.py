"""Shortest-path routing (reference).

Graph per timestep:
  - satellites 0..N-1, ISLs as undirected edges weighted by length (km);
  - ground points N..N+G-1 with OUTGOING uplink edges only.

Because ground nodes have no incoming edges, Dijkstra from a source ground
point can never relay through another ground point (no "bent-pipe hops via
someone else's dish"). The last hop to the destination is added afterwards as
min over visible satellites of (dist to satellite + downlink length).

The GPU version (M4) solves many timesteps at once; this one does one
timestep at a time with SciPy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

NO_PRED = -9999  # SciPy's "no predecessor" marker


@dataclass
class RouteResult:
    dist_km: np.ndarray    # (S, D) one-way path length; inf if unreachable
    exit_sat: np.ndarray   # (S, D) last satellite before the destination; -1 if unreachable
    pred: np.ndarray       # (S, N+G) Dijkstra predecessors from each source node
    src_nodes: np.ndarray  # (S,) graph node index of each source ground point
    num_sats: int


def build_graph(
    num_sats: int,
    edges: np.ndarray,
    edge_ok: np.ndarray,
    edge_len: np.ndarray,
    vis: np.ndarray,
    rng: np.ndarray,
) -> csr_matrix:
    """Directed sparse graph with N satellites + G ground points."""
    G = vis.shape[0]
    e = edges[edge_ok]
    w = edge_len[edge_ok]
    g_idx, s_idx = np.nonzero(vis)
    rows = np.concatenate([e[:, 0], e[:, 1], num_sats + g_idx])
    cols = np.concatenate([e[:, 1], e[:, 0], s_idx])
    data = np.concatenate([w, w, rng[g_idx, s_idx]])
    n = num_sats + G
    return csr_matrix((data, (rows, cols)), shape=(n, n))


def route_ground_pairs(
    graph: csr_matrix,
    num_sats: int,
    vis: np.ndarray,
    rng: np.ndarray,
    src_gs: np.ndarray,
    dst_gs: np.ndarray,
) -> RouteResult:
    """Shortest one-way paths from each ground point in src_gs to each in dst_gs."""
    src_nodes = num_sats + np.asarray(src_gs)
    dist, pred = dijkstra(graph, directed=True, indices=src_nodes, return_predecessors=True)
    dist_sat = dist[:, :num_sats]                                       # (S, N)
    down = np.where(vis[dst_gs], rng[dst_gs], np.inf)                   # (D, N)
    total = dist_sat[:, None, :] + down[None, :, :]                     # (S, D, N)
    exit_sat = np.argmin(total, axis=2)
    best = np.take_along_axis(total, exit_sat[..., None], axis=2)[..., 0]
    exit_sat = np.where(np.isfinite(best), exit_sat, -1)
    return RouteResult(best, exit_sat, pred, src_nodes, num_sats)


def path_nodes(res: RouteResult, si: int, di: int) -> list[int]:
    """Node sequence source ground point -> ... -> exit satellite (excludes destination)."""
    node = int(res.exit_sat[si, di])
    if node < 0:
        return []
    src = int(res.src_nodes[si])
    path = [node]
    while node != src:
        node = int(res.pred[si, node])
        if node == NO_PRED:
            return []
        path.append(node)
    return path[::-1]


def hop_count(res: RouteResult, si: int, di: int) -> int:
    """Links traversed: uplink + ISLs + downlink. 0 if unreachable."""
    nodes = path_nodes(res, si, di)
    return len(nodes) if nodes else 0

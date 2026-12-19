"""Link topology (reference).

ISLs are candidate edges fixed by the constellation's grid (who *may* link),
then filtered per timestep by geometry (who *can* link right now).
Ground links connect each ground point to every satellite above a minimum
elevation angle.
"""

from __future__ import annotations

import numpy as np

from ..constants import R_EARTH_KM
from ..ingest import WalkerShell


# --- candidate ISL edges -------------------------------------------------

def isl_candidates_plus_grid(shell: WalkerShell) -> np.ndarray:
    """+Grid: 2 intra-plane neighbours + 2 cross-plane neighbours (same slot).

    Returns unique undirected edges, shape (E, 2), with E = 2 * N.
    """
    P, S = shell.num_planes, shell.sats_per_plane
    p = np.repeat(np.arange(P), S)
    s = np.tile(np.arange(S), P)
    me = p * S + s
    intra = np.stack([me, p * S + (s + 1) % S], axis=1)
    inter = np.stack([me, ((p + 1) % P) * S + s], axis=1)
    return np.concatenate([intra, inter])


def isl_candidates_three_laser(shell: WalkerShell) -> np.ndarray:
    """Starlink-style 3 lasers: ahead, behind, and ONE neighbouring plane.

    Checkerboard pairing: satellite (p, s) links to plane p+1 when p+s is even,
    and is linked from plane p-1 when p+s is odd. Every satellite gets exactly
    one cross-plane link, and all planes stay connected. (Pairing whole planes
    0-1, 2-3, ... would split the constellation into disconnected islands.)

    With an odd number of planes the parity breaks at the wrap-around seam, so
    the seam link is dropped there and a few satellites keep only 2 links.
    """
    P, S = shell.num_planes, shell.sats_per_plane
    p = np.repeat(np.arange(P), S)
    s = np.tile(np.arange(S), P)
    me = p * S + s
    intra = np.stack([me, p * S + (s + 1) % S], axis=1)
    up = ((p + s) % 2 == 0) & ((p + 1 < P) | (P % 2 == 0))
    inter = np.stack([me[up], ((p[up] + 1) % P) * S + s[up]], axis=1)
    return np.concatenate([intra, inter])


def isl_candidates(shell: WalkerShell, kind: str) -> np.ndarray:
    if kind == "plus_grid":
        return isl_candidates_plus_grid(shell)
    if kind == "three_laser":
        return isl_candidates_three_laser(shell)
    raise ValueError(f"unknown topology {kind!r}")


# --- per-timestep feasibility -------------------------------------------

def segment_clears_sphere(a: np.ndarray, b: np.ndarray, radius_km: float) -> np.ndarray:
    """True where the segment a->b stays farther than radius_km from the origin.

    a, b: (..., 3). Closest point on the segment to the origin, clamped.
    """
    d = b - a
    dd = np.einsum("...i,...i->...", d, d)
    t = np.clip(-np.einsum("...i,...i->...", a, d) / np.where(dd > 0, dd, 1.0), 0.0, 1.0)
    closest = a + t[..., None] * d
    return np.einsum("...i,...i->...", closest, closest) > radius_km**2


def feasible_isls(
    pos: np.ndarray,
    edges: np.ndarray,
    max_range_km: float,
    grazing_alt_km: float,
    alive: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter candidate edges at one timestep.

    pos: (N, 3) satellite positions (any Earth-centred frame).
    Returns (mask (E,), length_km (E,)).
    """
    a, b = pos[edges[:, 0]], pos[edges[:, 1]]
    length = np.linalg.norm(b - a, axis=1)
    ok = (length <= max_range_km) & segment_clears_sphere(a, b, R_EARTH_KM + grazing_alt_km)
    if alive is not None:
        ok &= alive[edges[:, 0]] & alive[edges[:, 1]]
    return ok, length


def ground_visibility(
    pos_ecef: np.ndarray,
    gs_ecef: np.ndarray,
    min_elevation_deg: float,
    alive: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Which satellites each ground point sees above min elevation.

    pos_ecef: (N, 3); gs_ecef: (G, 3). Returns (visible (G, N), range_km (G, N)).
    """
    rel = pos_ecef[None, :, :] - gs_ecef[:, None, :]            # (G, N, 3)
    rng = np.linalg.norm(rel, axis=2)
    up = gs_ecef / np.linalg.norm(gs_ecef, axis=1, keepdims=True)
    sin_el = np.einsum("gnk,gk->gn", rel, up) / rng
    vis = sin_el >= np.sin(np.radians(min_elevation_deg))
    if alive is not None:
        vis &= alive[None, :]
    return vis, rng

"""Orbit propagation (reference).

- Walker shells: ideal circular Keplerian orbits. Fast, exact for what they
  model, and the target of the first CUDA kernel (kernels/walker.cu).
- Real TLEs: SGP4 via the `sgp4` package (pip install -e .[tle]). This is the
  oracle for the GPU SGP4 kernel in milestone M2.

All functions return ECI (TEME for SGP4) positions in km, shape (T, N, 3).
"""

from __future__ import annotations

import numpy as np

from ..constants import MU_EARTH_KM3_S2, R_EARTH_KM
from ..ingest import WalkerShell


def walker_elements(shell: WalkerShell) -> tuple[np.ndarray, np.ndarray]:
    """RAAN and argument of latitude at t=0 for each satellite (plane-major).

    Walker delta i:T/P/F: planes evenly spaced in RAAN over 360 deg; satellites
    evenly spaced in each plane; adjacent planes offset by F * 360/T deg.
    """
    P, S, F = shell.num_planes, shell.sats_per_plane, shell.phasing
    T = P * S
    p = np.repeat(np.arange(P), S)
    s = np.tile(np.arange(S), P)
    raan = 2.0 * np.pi * p / P
    u0 = 2.0 * np.pi * s / S + 2.0 * np.pi * F * p / T
    return raan, u0


def mean_motion_rad_s(altitude_km: float) -> float:
    r = R_EARTH_KM + altitude_km
    return float(np.sqrt(MU_EARTH_KM3_S2 / r**3))


def propagate_walker(shell: WalkerShell, times_s: np.ndarray) -> np.ndarray:
    """Circular-orbit positions for every satellite at every time. (T, N, 3)."""
    times_s = np.asarray(times_s, dtype=np.float64)
    raan, u0 = walker_elements(shell)
    r = R_EARTH_KM + shell.altitude_km
    n = mean_motion_rad_s(shell.altitude_km)
    inc = np.radians(shell.inclination_deg)

    u = u0[None, :] + n * times_s[:, None]          # (T, N)
    cu, su = np.cos(u), np.sin(u)
    cO, sO = np.cos(raan)[None, :], np.sin(raan)[None, :]
    ci, si = np.cos(inc), np.sin(inc)

    x = r * (cO * cu - sO * su * ci)
    y = r * (sO * cu + cO * su * ci)
    z = r * (su * si)
    return np.stack([x, y, z], axis=-1)


def propagate_tles(tles: list[tuple[str, str, str]], start_jd: float, times_s: np.ndarray) -> np.ndarray:
    """SGP4 positions (TEME, km) for each TLE at start_jd + times_s. (T, N, 3).

    Satellites that fail to propagate (decayed, bad elements) come back as NaN.
    """
    try:
        from sgp4.api import SatrecArray, Satrec
    except ImportError as e:  # pragma: no cover
        raise ImportError("TLE propagation needs the sgp4 package: pip install -e .[tle]") from e

    sats = SatrecArray([Satrec.twoline2rv(l1, l2) for _, l1, l2 in tles])
    days = np.asarray(times_s, dtype=np.float64) / 86400.0
    jd_whole = np.full(days.shape, np.floor(start_jd))
    fr = (start_jd - np.floor(start_jd)) + days
    err, r, _v = sats.sgp4(jd_whole, fr)          # r: (N, T, 3)
    r = np.where(err[..., None] == 0, r, np.nan)
    return np.transpose(r, (1, 0, 2))

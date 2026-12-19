"""Reference frames and time.

Satellites are propagated in an Earth-centred inertial frame (ECI; TEME for
SGP4). Ground points are fixed in the Earth-centred, Earth-fixed frame (ECEF).
We rotate satellites into ECEF with Greenwich mean sidereal time (GMST),
ignoring polar motion and nutation: errors of a few tens of metres, far below
what matters for latency.

Ground points use a spherical Earth of radius R_EARTH_KM. Swap in WGS-84 here
if you need sub-kilometre ground accuracy.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from .constants import R_EARTH_KM


def datetime_to_jd(t: dt.datetime) -> float:
    """Julian date of a UTC datetime."""
    if t.tzinfo is not None:
        t = t.astimezone(dt.timezone.utc).replace(tzinfo=None)
    j2000 = dt.datetime(2000, 1, 1, 12, 0, 0)
    return 2451545.0 + (t - j2000).total_seconds() / 86400.0


def gmst_rad(jd: np.ndarray | float) -> np.ndarray:
    """Greenwich mean sidereal time (IAU 1982 model), radians in [0, 2pi)."""
    jd = np.asarray(jd, dtype=np.float64)
    T = (jd - 2451545.0) / 36525.0
    gmst_s = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * T
        + 0.093104 * T**2
        - 6.2e-6 * T**3
    )
    return np.mod(gmst_s, 86400.0) / 86400.0 * 2.0 * np.pi


def eci_to_ecef(pos_eci: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Rotate positions about z by -theta.

    pos_eci: (T, N, 3); theta: (T,) GMST per timestep. Returns (T, N, 3).
    """
    c = np.cos(theta)[:, None]
    s = np.sin(theta)[:, None]
    x, y, z = pos_eci[..., 0], pos_eci[..., 1], pos_eci[..., 2]
    return np.stack([c * x + s * y, -s * x + c * y, z], axis=-1)


def geodetic_to_ecef(lat_deg, lon_deg, alt_km=0.0) -> np.ndarray:
    """Spherical-Earth lat/lon/alt to ECEF km. Returns (..., 3)."""
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    r = R_EARTH_KM + np.asarray(alt_km, dtype=np.float64)
    return np.stack(
        [r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * np.sin(lat)],
        axis=-1,
    )

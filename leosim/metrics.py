"""Latency and path metrics."""

from __future__ import annotations

import numpy as np

from .constants import C_KM_S, FIBER_INDEX, GREAT_CIRCLE_R_KM


def rtt_ms(one_way_km) -> np.ndarray:
    """Round-trip time in ms for a symmetric path (propagation delay only)."""
    return 2.0 * np.asarray(one_way_km) / C_KM_S * 1000.0


def great_circle_km(lat1, lon1, lat2, lon2) -> float:
    """Haversine distance on a sphere of radius GREAT_CIRCLE_R_KM."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * GREAT_CIRCLE_R_KM * np.arcsin(np.sqrt(a)))


def fiber_rtt_ms(great_circle: float, stretch: float = 1.0) -> float:
    """Idealized fiber RTT: great-circle distance x stretch, light at c / 1.47."""
    return float(2.0 * great_circle * stretch * FIBER_INDEX / C_KM_S * 1000.0)


def vacuum_bound_rtt_ms(great_circle: float) -> float:
    """Physical lower bound: straight line along the surface at c. No path beats this."""
    return float(2.0 * great_circle / C_KM_S * 1000.0)


def path_changes(paths: list[tuple[int, ...]]) -> int:
    """Number of timesteps where the path differs from the previous one."""
    return sum(1 for a, b in zip(paths, paths[1:]) if a != b)


def summarize(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return {"min": np.nan, "p50": np.nan, "p95": np.nan, "max": np.nan, "reachable_frac": 0.0}
    return {
        "min": float(finite.min()),
        "p50": float(np.percentile(finite, 50)),
        "p95": float(np.percentile(finite, 95)),
        "max": float(finite.max()),
        "reachable_frac": float(finite.size / x.size),
    }

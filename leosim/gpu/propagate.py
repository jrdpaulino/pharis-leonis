"""GPU propagation via CuPy RawModule kernels."""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import numpy as np

from ..ingest import WalkerShell
from ..constants import R_EARTH_KM
from ..reference.propagate import mean_motion_rad_s, walker_elements


@lru_cache(maxsize=1)
def _module():
    import cupy as cp

    src = resources.files("leosim.kernels").joinpath("walker.cu").read_text(encoding="utf-8")
    return cp.RawModule(code=src)


def propagate_walker_gpu(shell: WalkerShell, times_s: np.ndarray, block: int = 256):
    """Circular-orbit positions on the GPU. Returns a CuPy array (T, N, 3), float32."""
    import cupy as cp

    raan, u0 = walker_elements(shell)
    n_sats, n_times = raan.size, len(times_s)
    d_raan = cp.asarray(raan, dtype=cp.float32)
    # Reduce u0 into [0, 2pi) on the host so the FP32 kernel starts small.
    d_u0 = cp.asarray(np.mod(u0, 2 * np.pi), dtype=cp.float32)
    # Times relative to the chunk start keep n*t small in FP32; add the chunk
    # offset back via the phase, computed in FP64 on the host.
    t = np.asarray(times_s, dtype=np.float64)
    n = mean_motion_rad_s(shell.altitude_km)
    t0 = t[0] if t.size else 0.0
    phase0 = np.float32(np.mod(n * t0, 2 * np.pi))
    d_t = cp.asarray(t - t0, dtype=cp.float32)
    out = cp.empty((n_times, n_sats, 3), dtype=cp.float32)

    inc = np.radians(shell.inclination_deg)
    kernel = _module().get_function("walker_circular")
    total = n_sats * n_times
    grid = (total + block - 1) // block
    kernel(
        (grid,), (block,),
        (d_raan, d_u0, d_t, np.int32(n_sats), np.int32(n_times),
         np.float32(R_EARTH_KM + shell.altitude_km), np.float32(n), phase0,
         np.float32(np.cos(inc)), np.float32(np.sin(inc)), out),
    )
    return out

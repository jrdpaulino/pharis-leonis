"""GPU kernels vs the NumPy reference. Skipped without CuPy + an NVIDIA GPU."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from leosim.gpu import propagate_walker_gpu  # noqa: E402
from leosim.reference.propagate import propagate_walker  # noqa: E402


@pytest.mark.parametrize("t0", [0.0, 3600.0 * 23])  # chunk at start and near end of a day
def test_walker_kernel_matches_reference(shell1, t0):
    times = t0 + np.arange(0.0, 600.0, 1.0)
    ref = propagate_walker(shell1, times)
    gpu = propagate_walker_gpu(shell1, times).get()
    err_m = np.linalg.norm(gpu - ref, axis=-1).max() * 1000
    # FP32 positions at ~6,900 km carry ~1 m of rounding; allow a few metres.
    assert err_m < 5.0, f"max position error {err_m:.2f} m"

# CUDA kernels

Kernels are plain `.cu` files compiled at runtime by CuPy (`cupy.RawModule`),
so there is no separate build step: install the GPU extra and import.

```
pip install -e .[gpu]      # cupy-cuda12x; pick the wheel for your CUDA version
pytest tests/test_gpu.py   # compares GPU output to the NumPy reference
```

| File | Milestone | Status |
| --- | --- | --- |
| `walker.cu` | starter | Implemented: circular-orbit propagation, tested vs reference |
| `sgp4.cu` | M2 | Plan only |
| `topology.cu` | M3 | Plan only |
| `routing.cu` | M4 | Plan only |

Rule: every kernel ships with a test that compares it to `leosim/reference/`.

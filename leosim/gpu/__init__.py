"""CUDA backend (CuPy). Requires an NVIDIA GPU and `pip install -e .[gpu]`.

Status:
  - propagate_walker_gpu: starter kernel (circular orbits), tested vs reference.
  - SGP4 kernel (M2), topology (M3), routing (M4): not yet implemented.
"""

from .propagate import propagate_walker_gpu

__all__ = ["propagate_walker_gpu"]

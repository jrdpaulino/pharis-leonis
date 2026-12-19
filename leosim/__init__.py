"""Phari LEO: GPU-accelerated LEO constellation network simulator.

The NumPy implementation in ``leosim.reference`` is the correctness oracle.
CUDA kernels in ``leosim.kernels`` (driven from ``leosim.gpu``) must match it.
"""

__version__ = "0.1.0"

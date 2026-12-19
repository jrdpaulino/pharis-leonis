# Phari LEO

Low Earth Orbit satellite constellation simulator and tracker.

A GPU-accelerated simulator for LEO mega-constellation networks: satellite
positions, inter-satellite links (ISLs), ground links and shortest-path routes,
computed over time at 1-second resolution for ~10k satellites on a consumer
GPU (GTX 1660 SUPER, 6 GB).

The NumPy reference in `leosim/reference/` is the correctness oracle. Every
CUDA kernel in `leosim/kernels/` is tested against it.

## Status

| Milestone | Scope | Status |
| --- | --- | --- |
| M1 | CPU reference: propagate, topology, routing, metrics | **Done (scaffold)** |
| M2 | GPU SGP4 + FP32/FP64 error budget | Starter Walker kernel only |
| M3 | GPU topology (ISL feasibility, ground visibility) | Plan in `kernels/topology.cu` |
| M4 | GPU time-batched routing | Plan in `kernels/routing.cu` |
| M5 | Real Starlink TLEs, chunked 24 h run in 6 GB | Not started |
| M6 | E1 latency vs fiber, E4 resilience | Scripts run on CPU at small scale |
| M7 | E5 scaling, E6 load-aware routing | E5 runs on CPU; E6 stub |
| M8 | Globe GIF, write-up | Not started |

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
python experiments/e1_latency.py      # ~1 min on CPU; writes results/e1/
```

On the GPU machine, also:

```bash
pip install -e ".[gpu]"               # CuPy; pick the cupy-cuda1xx wheel for your CUDA
pytest tests/test_gpu.py
```

## Layout

```
configs/        shells (Walker), cities, default sim parameters
data/           TLE snapshots (gitignored)
leosim/
  ingest.py     shells, cities, TLE files
  frames.py     ECI -> ECEF, GMST, ground coordinates
  reference/    NumPy/SciPy oracle: propagate, topology, routing
  gpu/          CuPy wrappers for the CUDA kernels
  kernels/      .cu sources (compiled at runtime by CuPy)
  pipeline.py   chunked propagate -> topology -> route -> metrics
  metrics.py    RTT, fiber baseline, path churn
experiments/    e1_latency, e4_resilience, e5_scaling, e6_loadaware
tests/          reference correctness + GPU-vs-reference
viz/            globe animation (M8)
```

## Model assumptions

- Spherical Earth for ground points; satellites rotated into ECEF with GMST
  (no polar motion or nutation).
- Links are geometric: an ISL exists if it is a grid candidate, within
  `max_isl_range_km`, and its line of sight stays above `grazing_alt_km`.
  Ground links need `min_elevation_deg`.
- Ground points never relay traffic (no hopping through someone else's dish).
- Latency is propagation delay only (no queueing or processing).
- Walker shells are ideal circular orbits. Real TLEs (SGP4) need plane/slot
  assignment before grid topologies apply (M5).

## Experiments

| ID | Question | Script |
| --- | --- | --- |
| E1 | Does an ISL path beat fiber between distant cities? | `experiments/e1_latency.py` |
| E4 | How does the network degrade under failures? | `experiments/e4_resilience.py` |
| E5 | How much faster is the GPU engine, and how does it scale? | `experiments/e5_scaling.py` |
| E6 | Does load-aware routing reduce hotspots? | `experiments/e6_loadaware.py` (stub) |

## References

- Hypatia LEO network simulator (Kassing et al., IMC 2020): https://github.com/snkas/hypatia
- python-sgp4: https://pypi.org/project/sgp4/
- CelesTrak TLEs: https://celestrak.org

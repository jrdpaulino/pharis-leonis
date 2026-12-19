"""Chunked simulation pipeline: propagate -> topology -> route -> metrics.

Time is processed in chunks (cfg.chunk_s) so that a full day at 1 s steps for
~10k satellites never needs more than one chunk of positions in memory. On the
GPU (M5) that is what keeps the run inside 6 GB.

Only the propagation stage has a backend switch so far; topology and routing
move to CUDA in M3 and M4.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from .frames import eci_to_ecef, geodetic_to_ecef, gmst_rad
from .ingest import City, WalkerShell
from .metrics import rtt_ms
from .reference import propagate as ref_prop
from .reference import routing as ref_route
from .reference import topology as ref_topo


@dataclass
class SimConfig:
    step_s: float = 1.0
    chunk_s: float = 3600.0
    topology: str = "plus_grid"
    max_isl_range_km: float = 5000.0
    grazing_alt_km: float = 80.0
    min_elevation_deg: float = 25.0
    fiber_stretch: float = 1.0
    backend: str = "numpy"

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> "SimConfig":
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
        d.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


def time_chunks(duration_s: float, step_s: float, chunk_s: float):
    """Yield arrays of timestep times, one chunk at a time."""
    t = np.arange(0.0, duration_s, step_s)
    per_chunk = max(1, int(round(chunk_s / step_s)))
    for i in range(0, t.size, per_chunk):
        yield t[i : i + per_chunk]


def _propagate(shell: WalkerShell, times: np.ndarray, backend: str) -> np.ndarray:
    if backend == "numpy":
        return ref_prop.propagate_walker(shell, times)
    if backend == "cuda":
        from .gpu import propagate_walker_gpu  # needs CuPy + an NVIDIA GPU

        return propagate_walker_gpu(shell, times).get()
    raise ValueError(f"unknown backend {backend!r}")


@dataclass
class PairResults:
    pairs: list[tuple[str, str]]
    t: np.ndarray            # (T,)
    rtt_ms: np.ndarray       # (T, P) inf where unreachable
    hops: np.ndarray         # (T, P) 0 where unreachable
    paths: list[list[tuple[int, ...]]] | None  # [pair][t] satellite path, if recorded
    stage_s: dict[str, float]  # wall-clock seconds per stage


def run_ground_pairs(
    shell: WalkerShell,
    cities: list[City],
    pairs: list[tuple[str, str]],
    cfg: SimConfig,
    duration_s: float,
    start_jd: float = 2451545.0,
    alive: np.ndarray | None = None,
    record_paths: bool = False,
) -> PairResults:
    """Simulate RTT and hop count between city pairs over time."""
    by_name = {c.name: c for c in cities}
    names = sorted({n for p in pairs for n in p})
    gs_index = {n: i for i, n in enumerate(names)}
    gs_ecef = geodetic_to_ecef(
        [by_name[n].lat_deg for n in names], [by_name[n].lon_deg for n in names]
    )
    srcs = np.array(sorted({gs_index[a] for a, _ in pairs}))
    dsts = np.array(sorted({gs_index[b] for _, b in pairs}))
    s_pos = {g: i for i, g in enumerate(srcs)}
    d_pos = {g: i for i, g in enumerate(dsts)}
    pair_sd = [(s_pos[gs_index[a]], d_pos[gs_index[b]]) for a, b in pairs]

    edges = ref_topo.isl_candidates(shell, cfg.topology)
    N = shell.num_sats
    stage = defaultdict(float)
    out_t, out_rtt, out_hops = [], [], []
    out_paths: list[list[tuple[int, ...]]] = [[] for _ in pairs]

    for times in time_chunks(duration_s, cfg.step_s, cfg.chunk_s):
        t0 = time.perf_counter()
        pos_eci = _propagate(shell, times, cfg.backend)
        theta = gmst_rad(start_jd + times / 86400.0)
        pos_ecef = eci_to_ecef(pos_eci, theta)
        stage["propagate"] += time.perf_counter() - t0

        for k in range(times.size):
            t0 = time.perf_counter()
            ok, length = ref_topo.feasible_isls(
                pos_ecef[k], edges, cfg.max_isl_range_km, cfg.grazing_alt_km, alive
            )
            vis, rng = ref_topo.ground_visibility(pos_ecef[k], gs_ecef, cfg.min_elevation_deg, alive)
            stage["topology"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            graph = ref_route.build_graph(N, edges, ok, length, vis, rng)
            res = ref_route.route_ground_pairs(graph, N, vis, rng, srcs, dsts)
            stage["routing"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            row_rtt, row_hops = [], []
            for pi, (si, di) in enumerate(pair_sd):
                row_rtt.append(rtt_ms(res.dist_km[si, di]))
                row_hops.append(ref_route.hop_count(res, si, di))
                if record_paths:
                    out_paths[pi].append(tuple(ref_route.path_nodes(res, si, di)[1:]))
            out_rtt.append(row_rtt)
            out_hops.append(row_hops)
            stage["metrics"] += time.perf_counter() - t0
        out_t.append(times)

    return PairResults(
        pairs=list(pairs),
        t=np.concatenate(out_t),
        rtt_ms=np.asarray(out_rtt, dtype=float),
        hops=np.asarray(out_hops, dtype=int),
        paths=out_paths if record_paths else None,
        stage_s=dict(stage),
    )

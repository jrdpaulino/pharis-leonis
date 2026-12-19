import numpy as np

from leosim.metrics import great_circle_km, vacuum_bound_rtt_ms
from leosim.pipeline import SimConfig, run_ground_pairs, time_chunks


def test_time_chunks_cover_duration():
    chunks = list(time_chunks(100.0, 1.0, 30.0))
    assert [c.size for c in chunks] == [30, 30, 30, 10]
    assert np.array_equal(np.concatenate(chunks), np.arange(100.0))


def test_rtt_never_beats_vacuum_bound(shell1, cities):
    pairs = [("New York", "London")]
    cfg = SimConfig(step_s=60.0, chunk_s=120.0)
    res = run_ground_pairs(shell1, cities, pairs, cfg, duration_s=300.0, record_paths=True)
    by = {c.name: c for c in cities}
    gc = great_circle_km(by["New York"].lat_deg, by["New York"].lon_deg, by["London"].lat_deg, by["London"].lon_deg)
    finite = res.rtt_ms[np.isfinite(res.rtt_ms)]
    assert finite.size > 0
    assert np.all(finite >= vacuum_bound_rtt_ms(gc))
    assert res.t.size == 5 and len(res.paths[0]) == 5


def test_failures_never_improve_latency(shell1, cities):
    pairs = [("New York", "London")]
    cfg = SimConfig(step_s=60.0)
    base = run_ground_pairs(shell1, cities, pairs, cfg, duration_s=180.0)
    alive = np.ones(shell1.num_sats, dtype=bool)
    alive[np.random.default_rng(0).choice(shell1.num_sats, 150, replace=False)] = False
    hurt = run_ground_pairs(shell1, cities, pairs, cfg, duration_s=180.0, alive=alive)
    assert np.all(hurt.rtt_ms >= base.rtt_ms - 1e-9)

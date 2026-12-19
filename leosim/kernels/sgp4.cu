// M2: batched SGP4 propagation. NOT YET IMPLEMENTED.
//
// Plan
//  - One thread per (satellite, timestep). Satellite elements live in a
//    struct-of-arrays laid out for coalesced reads (one array per element).
//  - Port the near-Earth SGP4 branch first (all Starlink sats are near-Earth;
//    period < 225 min, so the deep-space SDP4 branch can be skipped and flagged).
//  - Precision: compute time-since-epoch in FP64 on the host per chunk, pass a
//    small FP32 offset; keep secular-drift terms that multiply large times in
//    FP64, everything periodic in FP32. Measure the error vs python-sgp4 and
//    record the budget in docs (open question in the outline).
//  - Output TEME km, same layout as walker.cu: (n_times, n_sats, 3).
//
// Signature sketch:
// extern "C" __global__ void sgp4_near_earth(
//     const SatElementsSoA elems, int n_sats,
//     const double* t_since_epoch_min_chunk0,  // per-satellite chunk start, FP64
//     const float* dt_min, int n_times,         // offsets within the chunk
//     float* out, int* err);

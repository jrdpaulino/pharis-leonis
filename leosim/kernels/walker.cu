// Starter kernel: circular Walker-shell propagation.
// One thread per (timestep, satellite). Output layout: out[(ti * n_sats + si) * 3 + k].
//
// Precision note (GTX 1660: FP64 ~1/32 of FP32 rate): the host passes times
// relative to the chunk start plus a phase offset reduced mod 2pi in FP64, so
// the FP32 argument of latitude stays small and accurate. Same trick the SGP4
// kernel (M2) will need, applied to its time-since-epoch term.

extern "C" __global__ void walker_circular(
    const float* __restrict__ raan,   // (n_sats,)
    const float* __restrict__ u0,     // (n_sats,) argument of latitude at t=0, in [0, 2pi)
    const float* __restrict__ t,      // (n_times,) seconds since chunk start
    int n_sats,
    int n_times,
    float radius_km,
    float mean_motion,                // rad/s
    float phase0,                     // mean_motion * chunk_start, reduced mod 2pi
    float cos_i,
    float sin_i,
    float* __restrict__ out)          // (n_times, n_sats, 3)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_sats * n_times) return;
    int ti = idx / n_sats;
    int si = idx - ti * n_sats;

    float u = u0[si] + phase0 + mean_motion * t[ti];
    float su, cu, sO, cO;
    sincosf(u, &su, &cu);
    sincosf(raan[si], &sO, &cO);

    float* o = out + (size_t)idx * 3;
    o[0] = radius_km * (cO * cu - sO * su * cos_i);
    o[1] = radius_km * (sO * cu + cO * su * cos_i);
    o[2] = radius_km * (su * sin_i);
}

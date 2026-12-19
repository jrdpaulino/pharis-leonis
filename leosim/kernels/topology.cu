// M3: ISL feasibility + ground visibility. NOT YET IMPLEMENTED.
//
// isl_feasible: one thread per (timestep, candidate edge).
//   Inputs: positions (n_times, n_sats, 3), candidate edges (n_edges, 2).
//   Checks: length <= max_range, segment's closest point to Earth's centre
//   > R_earth + grazing_alt (see reference/topology.py: segment_clears_sphere).
//   Output: length_km or +inf if infeasible, (n_times, n_edges).
//
// ground_visible: one thread per (timestep, ground point, satellite).
//   ~100 ground points x 10k sats = 1M threads per timestep: fine, but most
//   satellites are below the horizon. Optimization to try and measure: a
//   coarse pre-filter by angular distance before the exact elevation test.
//   Output: compact per-(t, g) lists of visible satellites + ranges
//   (CSR-style offsets via a prefix sum), not a dense (G, N) matrix.

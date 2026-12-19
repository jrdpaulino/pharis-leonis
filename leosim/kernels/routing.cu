// M4: time-batched shortest paths. NOT YET IMPLEMENTED.
//
// Key design choice (see outline): one graph (~10k nodes, ~20-40k edges) is
// too small to fill the GPU, so parallelize ACROSS TIMESTEPS: one thread
// block per (timestep, source ground point), the block relaxing that graph.
//
// Algorithm candidates (decide after profiling; open question in the outline):
//  - Bellman-Ford with early exit: simple, regular memory access; iterations
//    ~ path hop count (~10-30 for LEO), each a pass over ~40k edges.
//  - Delta-stepping: fewer wasted relaxations, more bookkeeping.
//
// Inputs per timestep: edge list (src, dst, length; +inf = down) from
// topology.cu, uplink lists for each source ground point.
// Outputs: dist (n_times, n_sources, n_sats) + predecessor array for paths.
// The final downlink min to each destination is a small reduction kernel.

"""E6: does load-aware routing reduce hotspots vs shortest path? (M7, stub)

Plan
  1. Demand: gravity model over configs/cities.csv (implemented below).
  2. Baseline: route every city pair on its shortest path; accumulate demand
     per ISL; report max / p99 link utilization for a given link capacity.
  3. Load-aware: k-shortest paths per pair (k ~ 3-5, e.g. Yen's algorithm on
     the satellite graph), assign demand greedily or by iterative
     re-weighting (edge weight += alpha * utilization), recompute.
  4. Compare: utilization CDF, demand served, latency cost of rerouting.
  Stretch: a small GNN routing policy trained on the simulator.

Open question from the outline: single link capacity vs a sweep.
"""

from __future__ import annotations

import argparse

import numpy as np

from _common import CONFIGS
from leosim.ingest import load_cities
from leosim.metrics import great_circle_km


def gravity_demand(cities, exponent: float = 1.0) -> np.ndarray:
    """Relative demand between every city pair: pop_a * pop_b / distance^exponent.

    Normalized to sum to 1. Diagonal is 0.
    """
    n = len(cities)
    d = np.zeros((n, n))
    for i, a in enumerate(cities):
        for j, b in enumerate(cities):
            if i != j:
                dist = great_circle_km(a.lat_deg, a.lon_deg, b.lat_deg, b.lon_deg)
                d[i, j] = a.population_m * b.population_m / max(dist, 1.0) ** exponent
    return d / d.sum()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    cities = load_cities(CONFIGS / "cities.csv")
    demand = gravity_demand(cities)
    top = np.dstack(np.unravel_index(np.argsort(demand, axis=None)[::-1][:5], demand.shape))[0]
    print("Top demand pairs (gravity model):")
    for i, j in top:
        print(f"  {cities[i].name} -> {cities[j].name}: {demand[i, j]:.3f}")
    raise SystemExit("E6 routing comparison not implemented yet (milestone M7). See module docstring.")


if __name__ == "__main__":
    main()

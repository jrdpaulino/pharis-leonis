"""E1: does an ISL path beat terrestrial fiber between distant cities?

Runs the pipeline for each topology and city pair, writes RTT over time,
a summary, and a plot with fiber and vacuum baselines.

Quick CPU run (default, ~1 min):
    python experiments/e1_latency.py
Full run (M6, GPU):
    python experiments/e1_latency.py --duration 86400 --step 1 --backend cuda
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from _common import CONFIGS, out_dir, parse_pairs, plt, write_json
from leosim.ingest import load_cities, load_shell
from leosim.metrics import fiber_rtt_ms, great_circle_km, path_changes, summarize, vacuum_bound_rtt_ms
from leosim.pipeline import SimConfig, run_ground_pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shell", default=str(CONFIGS / "shells" / "starlink_shell1.yaml"))
    ap.add_argument("--pairs", default="New York:London,Chicago:Tokyo")
    ap.add_argument("--topologies", default="plus_grid,three_laser")
    ap.add_argument("--duration", type=float, default=600.0, help="seconds")
    ap.add_argument("--step", type=float, default=10.0, help="seconds")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    shell = load_shell(args.shell)
    cities = load_cities(CONFIGS / "cities.csv")
    by_name = {c.name: c for c in cities}
    pairs = parse_pairs(args.pairs)
    out = out_dir("e1", args.out)
    summary: dict = {"shell": shell.name, "duration_s": args.duration, "step_s": args.step, "pairs": {}}

    results = {}
    for topo in args.topologies.split(","):
        cfg = SimConfig.from_yaml(CONFIGS / "sim_default.yaml", step_s=args.step, topology=topo, backend=args.backend)
        res = run_ground_pairs(shell, cities, pairs, cfg, args.duration, record_paths=True)
        results[topo] = res
        print(f"[{topo}] stage seconds: " + ", ".join(f"{k}={v:.2f}" for k, v in res.stage_s.items()))

        with open(out / f"rtt_{topo}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t_s"] + [f"{a}->{b} rtt_ms" for a, b in pairs] + [f"{a}->{b} hops" for a, b in pairs])
            for i, t in enumerate(res.t):
                w.writerow([t, *res.rtt_ms[i], *res.hops[i]])

        for pi, (a, b) in enumerate(pairs):
            gc = great_circle_km(by_name[a].lat_deg, by_name[a].lon_deg, by_name[b].lat_deg, by_name[b].lon_deg)
            entry = summary["pairs"].setdefault(f"{a}->{b}", {
                "great_circle_km": gc,
                "fiber_rtt_ms": fiber_rtt_ms(gc, cfg.fiber_stretch),
                "vacuum_bound_rtt_ms": vacuum_bound_rtt_ms(gc),
            })
            entry[topo] = {
                "rtt_ms": summarize(res.rtt_ms[:, pi]),
                "median_hops": float(np.median(res.hops[:, pi])),
                "path_changes": path_changes(res.paths[pi]),
            }

    write_json(out / "summary.json", summary)

    pyplot = plt()
    fig, axes = pyplot.subplots(len(pairs), 1, figsize=(9, 3.2 * len(pairs)), squeeze=False)
    for pi, (a, b) in enumerate(pairs):
        ax = axes[pi, 0]
        s = summary["pairs"][f"{a}->{b}"]
        for topo, res in results.items():
            ax.plot(res.t / 60.0, res.rtt_ms[:, pi], label=f"LEO ISL ({topo})")
        ax.axhline(s["fiber_rtt_ms"], ls="--", color="gray", label="fiber (great circle, c/1.47)")
        ax.axhline(s["vacuum_bound_rtt_ms"], ls=":", color="gray", label="vacuum bound")
        ax.set_title(f"{a} → {b}  ({s['great_circle_km']:.0f} km)")
        ax.set_xlabel("time (min)")
        ax.set_ylabel("RTT (ms)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "e1_rtt.png", dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

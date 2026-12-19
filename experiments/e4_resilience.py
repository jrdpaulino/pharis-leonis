"""E4: how gracefully does the network degrade under failures?

Scenarios:
  - random: fail a fraction of satellites (several seeded trials each)
  - plane:  fail one whole orbital plane (--plane)
Metrics vs the no-failure baseline: reachable fraction and RTT inflation.

    python experiments/e4_resilience.py
    python experiments/e4_resilience.py --fractions 0,0.05,0.1,0.2 --trials 5

TODO (M6): ground-region outage scenario (drop every ground point in a
bounding box); full 24 h runs reusing stored positions instead of re-propagating.
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from _common import CONFIGS, out_dir, parse_pairs, plt, write_json
from leosim.ingest import load_cities, load_shell
from leosim.pipeline import SimConfig, run_ground_pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shell", default=str(CONFIGS / "shells" / "starlink_shell1.yaml"))
    ap.add_argument("--pairs", default="New York:London,Chicago:Tokyo")
    ap.add_argument("--topology", default="plus_grid")
    ap.add_argument("--fractions", default="0,0.01,0.05,0.1,0.2")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--plane", type=int, default=None, help="also fail this whole plane")
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--step", type=float, default=30.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    shell = load_shell(args.shell)
    cities = load_cities(CONFIGS / "cities.csv")
    pairs = parse_pairs(args.pairs)
    cfg = SimConfig.from_yaml(CONFIGS / "sim_default.yaml", step_s=args.step, topology=args.topology)
    out = out_dir("e4", args.out)

    base = run_ground_pairs(shell, cities, pairs, cfg, args.duration)
    base_rtt = base.rtt_ms

    def score(rtt: np.ndarray) -> tuple[float, float]:
        reach = float(np.isfinite(rtt).mean())
        both = np.isfinite(rtt) & np.isfinite(base_rtt)
        infl = float(np.median(rtt[both] / base_rtt[both])) if both.any() else float("nan")
        return reach, infl

    rows = []
    for frac in [float(x) for x in args.fractions.split(",")]:
        for trial in range(args.trials if frac > 0 else 1):
            rng = np.random.default_rng(1000 + trial)
            alive = np.ones(shell.num_sats, dtype=bool)
            alive[rng.choice(shell.num_sats, int(round(frac * shell.num_sats)), replace=False)] = False
            res = run_ground_pairs(shell, cities, pairs, cfg, args.duration, alive=alive)
            reach, infl = score(res.rtt_ms)
            rows.append({"scenario": "random", "fraction": frac, "trial": trial, "reachable": reach, "rtt_inflation_p50": infl})
            print(rows[-1])

    if args.plane is not None:
        alive = np.ones(shell.num_sats, dtype=bool)
        alive[args.plane * shell.sats_per_plane : (args.plane + 1) * shell.sats_per_plane] = False
        res = run_ground_pairs(shell, cities, pairs, cfg, args.duration, alive=alive)
        reach, infl = score(res.rtt_ms)
        rows.append({"scenario": f"plane {args.plane}", "fraction": shell.sats_per_plane / shell.num_sats,
                     "trial": 0, "reachable": reach, "rtt_inflation_p50": infl})
        print(rows[-1])

    with open(out / "e4_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_json(out / "e4_config.json", vars(args))

    rand = [r for r in rows if r["scenario"] == "random"]
    fr = sorted({r["fraction"] for r in rand})
    reach = [np.mean([r["reachable"] for r in rand if r["fraction"] == x]) for x in fr]
    infl = [np.nanmean([r["rtt_inflation_p50"] for r in rand if r["fraction"] == x]) for x in fr]
    pyplot = plt()
    fig, ax1 = pyplot.subplots(figsize=(7, 4))
    ax1.plot([100 * x for x in fr], reach, "o-", label="reachable fraction")
    ax1.set_xlabel("satellites failed (%)")
    ax1.set_ylabel("reachable fraction")
    ax2 = ax1.twinx()
    ax2.plot([100 * x for x in fr], infl, "s--", color="tab:orange", label="median RTT inflation")
    ax2.set_ylabel("RTT / baseline")
    fig.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "e4_resilience.png", dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

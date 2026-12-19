"""E5: how much faster is the GPU engine, and how does it scale?

Times each pipeline stage per simulated timestep across constellation sizes.
Today only the NumPy reference exists; add the CUDA backend as stages land
(M2-M4) and Hypatia's state generator as an external baseline (M7).

    python experiments/e5_scaling.py
    python experiments/e5_scaling.py --sizes 12x12,24x22,72x22,72x44 --backends numpy,cuda
"""

from __future__ import annotations

import argparse
import csv

from _common import CONFIGS, out_dir, parse_pairs, plt, write_json
from leosim.ingest import WalkerShell, load_cities
from leosim.pipeline import SimConfig, run_ground_pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="12x12,24x22,48x22,72x22", help="planes x sats_per_plane")
    ap.add_argument("--backends", default="numpy")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--pairs", default="New York:London,Chicago:Tokyo")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cities = load_cities(CONFIGS / "cities.csv")
    pairs = parse_pairs(args.pairs)
    out = out_dir("e5", args.out)
    rows = []
    for backend in args.backends.split(","):
        for size in args.sizes.split(","):
            P, S = (int(x) for x in size.split("x"))
            shell = WalkerShell(f"walker_{P}x{S}", 550.0, 53.0, P, S, 1)
            cfg = SimConfig.from_yaml(CONFIGS / "sim_default.yaml", step_s=1.0, backend=backend)
            res = run_ground_pairs(shell, cities, pairs, cfg, duration_s=float(args.steps))
            per_step = {k: v / args.steps for k, v in res.stage_s.items()}
            row = {"backend": backend, "num_sats": shell.num_sats, **{f"{k}_s_per_step": v for k, v in per_step.items()}}
            row["total_s_per_step"] = sum(per_step.values())
            rows.append(row)
            print(row)

    with open(out / "e5_scaling.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_json(out / "e5_config.json", vars(args))

    pyplot = plt()
    fig, ax = pyplot.subplots(figsize=(7, 4.5))
    for backend in args.backends.split(","):
        rs = [r for r in rows if r["backend"] == backend]
        n = [r["num_sats"] for r in rs]
        ax.loglog(n, [r["total_s_per_step"] for r in rs], "o-", label=f"{backend}: total")
        for stage in ("propagate", "topology", "routing"):
            ax.loglog(n, [r.get(f"{stage}_s_per_step", float("nan")) for r in rs], ".--", alpha=0.6,
                      label=f"{backend}: {stage}")
    ax.set_xlabel("satellites")
    ax.set_ylabel("wall-clock seconds per simulated timestep")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "e5_scaling.png", dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

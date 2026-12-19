"""Shared helpers for experiment scripts."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"


def parse_pairs(spec: str) -> list[tuple[str, str]]:
    """'New York:London,Chicago:Tokyo' -> [('New York', 'London'), ('Chicago', 'Tokyo')]."""
    out = []
    for item in spec.split(","):
        a, b = item.split(":")
        out.append((a.strip(), b.strip()))
    return out


def out_dir(name: str, override: str | None = None) -> Path:
    d = Path(override) if override else RESULTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot

    return pyplot

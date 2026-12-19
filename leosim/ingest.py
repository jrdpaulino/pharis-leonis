"""Constellation and ground-point inputs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class WalkerShell:
    """A Walker-delta shell: P planes x S satellites, phasing F."""

    name: str
    altitude_km: float
    inclination_deg: float
    num_planes: int
    sats_per_plane: int
    phasing: int = 1

    @property
    def num_sats(self) -> int:
        return self.num_planes * self.sats_per_plane

    def index(self, plane: int, slot: int) -> int:
        """Flat satellite index for (plane, slot). Layout: plane-major."""
        return plane * self.sats_per_plane + slot


@dataclass(frozen=True)
class City:
    name: str
    lat_deg: float
    lon_deg: float
    population_m: float


def load_shell(path: str | Path) -> WalkerShell:
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return WalkerShell(**d)


def load_cities(path: str | Path) -> list[City]:
    with open(path, encoding="utf-8", newline="") as f:
        return [
            City(r["name"], float(r["lat_deg"]), float(r["lon_deg"]), float(r["population_m"]))
            for r in csv.DictReader(f)
        ]


def load_tles(path: str | Path) -> list[tuple[str, str, str]]:
    """Read a 3-line TLE file (name, line 1, line 2), e.g. CelesTrak's
    'starlink' group. Download it into data/tles/ (gitignored)."""
    lines = [ln.rstrip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            out.append(("", lines[i], lines[i + 1]))
            i += 2
        elif i + 2 < len(lines) and lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            out.append((lines[i].strip(), lines[i + 1], lines[i + 2]))
            i += 3
        else:
            i += 1
    return out

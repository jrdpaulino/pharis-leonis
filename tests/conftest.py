from pathlib import Path

import pytest

from leosim.ingest import load_cities, load_shell

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tiny():
    return load_shell(ROOT / "configs" / "shells" / "tiny.yaml")


@pytest.fixture
def shell1():
    return load_shell(ROOT / "configs" / "shells" / "starlink_shell1.yaml")


@pytest.fixture
def cities():
    return load_cities(ROOT / "configs" / "cities.csv")

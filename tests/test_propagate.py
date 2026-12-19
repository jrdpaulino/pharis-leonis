import numpy as np
import pytest

from leosim.constants import R_EARTH_KM
from leosim.reference.propagate import mean_motion_rad_s, propagate_tles, propagate_walker


def test_walker_radius_constant(shell1):
    pos = propagate_walker(shell1, np.array([0.0, 100.0, 5000.0]))
    assert pos.shape == (3, shell1.num_sats, 3)
    assert np.allclose(np.linalg.norm(pos, axis=-1), R_EARTH_KM + shell1.altitude_km)


def test_walker_returns_after_one_period(tiny):
    period = 2 * np.pi / mean_motion_rad_s(tiny.altitude_km)
    pos = propagate_walker(tiny, np.array([0.0, period]))
    assert np.allclose(pos[0], pos[1], atol=1e-6)


def test_walker_max_latitude_matches_inclination(tiny):
    period = 2 * np.pi / mean_motion_rad_s(tiny.altitude_km)
    pos = propagate_walker(tiny, np.linspace(0, period, 400))
    lat = np.degrees(np.arcsin(pos[..., 2] / np.linalg.norm(pos, axis=-1)))
    assert np.isclose(lat.max(), tiny.inclination_deg, atol=0.5)


ISS_TLE = (
    "ISS (ZARYA)",
    "1 25544U 98067A   19343.69339541  .00001764  00000-0  38792-4 0  9991",
    "2 25544  51.6439 211.2001 0007417  17.6667  85.6398 15.50103472202482",
)


def test_tle_propagation_iss_altitude():
    pytest.importorskip("sgp4")
    epoch_jd = 2458827.19339541  # 2019 day 343.69339541
    pos = propagate_tles([ISS_TLE], epoch_jd, np.arange(0, 6000, 600.0))
    alt = np.linalg.norm(pos[:, 0], axis=-1) - R_EARTH_KM
    assert np.all((alt > 380) & (alt < 440))

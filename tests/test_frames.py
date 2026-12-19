import datetime as dt

import numpy as np

from leosim.constants import R_EARTH_KM
from leosim.frames import datetime_to_jd, eci_to_ecef, geodetic_to_ecef, gmst_rad


def test_j2000_epoch():
    assert datetime_to_jd(dt.datetime(2000, 1, 1, 12)) == 2451545.0


def test_gmst_at_j2000():
    # GMST at J2000.0 is ~280.46 deg
    assert np.isclose(np.degrees(gmst_rad(2451545.0)), 280.46, atol=0.01)


def test_rotation_preserves_norm():
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(5, 7, 3)) * 7000
    theta = rng.uniform(0, 2 * np.pi, size=5)
    out = eci_to_ecef(pos, theta)
    assert np.allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(pos, axis=-1))
    assert np.allclose(out[..., 2], pos[..., 2])


def test_geodetic_equator():
    assert np.allclose(geodetic_to_ecef(0.0, 0.0), [R_EARTH_KM, 0, 0])
    assert np.allclose(geodetic_to_ecef(90.0, 0.0), [0, 0, R_EARTH_KM], atol=1e-9)

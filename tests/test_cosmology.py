import numpy as np
import pytest

from snbayes.cosmology import DistanceGrid, deceleration_q, hubble_E

astropy_cosmo = pytest.importorskip("astropy.cosmology")

Z = np.array([0.01, 0.1, 0.5, 1.0, 2.0])


@pytest.mark.parametrize(
    "om, ok, w0, wa",
    [(0.3, 0.0, -1.0, 0.0), (0.3, 0.1, -1.0, 0.0), (0.25, -0.1, -1.0, 0.0),
     (0.3, 0.0, -0.8, 0.0), (0.32, 0.0, -0.7, -1.0)],
)
def test_distance_modulus_matches_astropy(om, ok, w0, wa):
    ref = astropy_cosmo.w0waCDM(H0=70, Om0=om, Ode0=1 - om - ok, w0=w0, wa=wa, Tcmb0=0)
    grid = DistanceGrid(z_max=2.2)
    mu = grid.distance_modulus(Z, Z, om, ok, w0, wa)[0]
    np.testing.assert_allclose(mu, ref.distmod(Z).value, atol=2e-4)


def test_batch_matches_single():
    grid = DistanceGrid()
    oms = np.array([0.2, 0.3, 0.4])
    batch = grid.distance_modulus(Z, Z, oms)
    for i, om in enumerate(oms):
        np.testing.assert_allclose(batch[i], grid.distance_modulus(Z, Z, om)[0])


def test_hubble_E_today_is_one():
    assert hubble_E(0.0, 0.3, 0.05, -0.9, 0.3) == pytest.approx(1.0)


def test_deceleration_matter_only_and_de_sitter():
    # Einstein-de Sitter: q = 1/2 ; pure Lambda: q = -1
    assert deceleration_q(0.5, 1.0) == pytest.approx(0.5, abs=1e-6)
    assert deceleration_q(0.5, 0.0) == pytest.approx(-1.0, abs=1e-6)
    # Flat LCDM today: q0 = 3/2 Om - 1
    assert deceleration_q(0.0, 0.3) == pytest.approx(1.5 * 0.3 - 1.0, abs=1e-4)

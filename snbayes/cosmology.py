"""Background cosmology: expansion rate and distances for (w0, wa) dark energy models.

All distances are computed for an arbitrary batch of parameter vectors at once, by
integrating 1/E(z) on a fixed redshift grid and interpolating. This is accurate to
better than 1e-5 mag over the Pantheon+ redshift range (checked against astropy in
the test suite) and is fast enough to evaluate thousands of models per second.
"""
from __future__ import annotations

import numpy as np

C_KM_S = 299_792.458  # speed of light [km/s]


def hubble_E(z, om, ok=0.0, w0=-1.0, wa=0.0):
    """Dimensionless expansion rate E(z) = H(z)/H0.

    Matter + curvature + dark energy with the CPL equation of state
    w(a) = w0 + wa (1 - a). Radiation is neglected (Omega_r ~ 1e-4 is irrelevant at z < 2.3).

    Parameters may be scalars or arrays that broadcast against ``z``.
    """
    z = np.asarray(z, dtype=float)
    zp1 = 1.0 + z
    ode = 1.0 - om - ok
    f_de = zp1 ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * z / zp1)
    e2 = om * zp1**3 + ok * zp1**2 + ode * f_de
    with np.errstate(invalid="ignore"):
        return np.where(e2 > 0, np.sqrt(np.abs(e2)), np.nan)


def deceleration_q(z, om, ok=0.0, w0=-1.0, wa=0.0):
    """Deceleration parameter q(z) = -aä/ȧ² = (1+z) E'(z)/E(z) - 1 (numerical derivative)."""
    z = np.asarray(z, dtype=float)
    h = 1e-4
    lnE_p = np.log(hubble_E(z + h, om, ok, w0, wa))
    lnE_m = np.log(hubble_E(np.clip(z - h, 0, None), om, ok, w0, wa))
    dz = (z + h) - np.clip(z - h, 0, None)
    return (1.0 + z) * (lnE_p - lnE_m) / dz - 1.0


class DistanceGrid:
    """Comoving / luminosity distances for batches of cosmologies on a fixed z grid."""

    def __init__(self, z_max: float = 2.5, n: int = 3000):
        # Denser sampling at low z, where Pantheon+ has most of its supernovae.
        self.z = np.concatenate([[0.0], np.geomspace(1e-4, z_max, n - 1)])

    def comoving_dimless(self, z_eval, om, ok=0.0, w0=-1.0, wa=0.0):
        """Line-of-sight comoving distance in units of c/H0, shape (n_models, len(z_eval))."""
        om, ok, w0, wa = (np.atleast_1d(np.asarray(p, dtype=float)) for p in (om, ok, w0, wa))
        om, ok, w0, wa = np.broadcast_arrays(om, ok, w0, wa)
        zg = self.z[None, :]
        inv_E = 1.0 / hubble_E(zg, om[:, None], ok[:, None], w0[:, None], wa[:, None])
        dz = np.diff(self.z)
        cum = np.concatenate(
            [np.zeros((len(om), 1)), np.cumsum(0.5 * (inv_E[:, 1:] + inv_E[:, :-1]) * dz, axis=1)],
            axis=1,
        )
        out = np.empty((len(om), np.size(z_eval)))
        for i in range(len(om)):
            out[i] = np.interp(z_eval, self.z, cum[i])
        return out

    def transverse_dimless(self, z_eval, om, ok=0.0, w0=-1.0, wa=0.0):
        """Transverse comoving distance D_M in units of c/H0 (handles open and closed geometry)."""
        dc = self.comoving_dimless(z_eval, om, ok, w0, wa)
        ok = np.broadcast_to(np.atleast_1d(np.asarray(ok, dtype=float)), (dc.shape[0],))[:, None]
        sk = np.sqrt(np.abs(ok))
        with np.errstate(invalid="ignore", divide="ignore"):
            open_ = np.sinh(sk * dc) / np.where(sk > 0, sk, 1.0)
            closed = np.sin(sk * dc) / np.where(sk > 0, sk, 1.0)
        return np.where(ok > 1e-8, open_, np.where(ok < -1e-8, closed, dc))

    def distance_modulus(self, z_cmb, z_hel, om, ok=0.0, w0=-1.0, wa=0.0, h0=70.0):
        """Distance modulus mu = 5 log10(D_L / 10 pc) for each model, shape (n_models, n_sn).

        Following Pantheon+ (Brout et al. 2022), the Hubble-diagram redshift sets the comoving
        distance while the heliocentric redshift supplies the (1+z) luminosity factor.
        """
        dm = self.transverse_dimless(z_cmb, om, ok, w0, wa)
        d_l_mpc = (1.0 + np.asarray(z_hel))[None, :] * (C_KM_S / h0) * dm
        with np.errstate(invalid="ignore", divide="ignore"):
            return 5.0 * np.log10(d_l_mpc) + 25.0

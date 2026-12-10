# Bayesian cosmology with Pantheon+ Type Ia supernovae

![tests](https://github.com/abhinav343/supernova-cosmology/actions/workflows/tests.yml/badge.svg)

Measuring how the Universe expands with **1,590 Type Ia supernovae** from the public Pantheon+
compilation, using the full statistical + systematic covariance matrix. The inference machinery is
**implemented in this repository**, without external sampling libraries:

* an **affine-invariant ensemble MCMC sampler** (Goodman & Weare stretch move, vectorised);
* convergence diagnostics: **integrated autocorrelation time** (Sokal window) and **split-R̂**;
* a **nested sampler** for the Bayesian evidence, used to compare models;
* exact **analytic marginalisation** over the supernova absolute magnitude (which is degenerate with H₀).

Four cosmologies are compared: flat ΛCDM, ΛCDM with free curvature, flat wCDM (constant dark-energy
equation of state) and flat w₀w<sub>a</sub>CDM (evolving dark energy, CPL parameterisation).

![Hubble diagram](figures/hubble_diagram.png)

## Key results

| Model | Parameters (median, 68% interval) | χ²<sub>min</sub>/dof | ΔBIC | ln B vs flat ΛCDM |
|---|---|---|---|---|
| **flat ΛCDM** | Ω<sub>m</sub> = 0.332 ± 0.018 | 1402.9 / 1588 | 0 | 0 |
| ΛCDM + curvature | Ω<sub>m</sub> = 0.295 ± 0.054, Ω<sub>Λ</sub> = 0.611 ± 0.080 | 1402.4 / 1587 | +6.9 | −1.25 ± 0.13 |
| flat wCDM | Ω<sub>m</sub> = 0.292 <sup>+0.065</sup><sub>−0.078</sub>, w = −0.90 <sup>+0.14</sup><sub>−0.17</sub> | 1402.5 / 1587 | +6.9 | −1.88 ± 0.13 |
| flat w₀w<sub>a</sub>CDM | w₀ = −0.91 <sup>+0.15</sup><sub>−0.16</sub>, w<sub>a</sub> = −0.8 <sup>+1.2</sup><sub>−2.6</sub> | 1402.4 / 1586 | +14.2 | −3.01 ± 0.14 |

* The flat-ΛCDM value **Ω<sub>m</sub> = 0.332 ± 0.018** and the wCDM value **w = −0.90 ± 0.15**
  reproduce the Pantheon+ analysis (Brout et al. 2022: 0.334 ± 0.018 and −0.90 ± 0.14), which
  validates the pipeline end to end.
* **The expansion is accelerating.** With free curvature, none of the 17,088 thinned posterior
  samples (about 8,000 effective) has q₀ ≥ 0, and Ω<sub>Λ</sub> > 0 is preferred by more than 7σ. Today q₀ = −0.50 ± 0.03, and
  acceleration began at **z<sub>t</sub> = 0.59 ± 0.04**, about 6 billion years ago.
* **Occam's razor in action.** Extra parameters barely improve χ² (by less than 0.6), so the Bayesian
  evidence penalises them: ln B = −1.3, −1.9 and −3.0 mildly to moderately favour plain flat ΛCDM on
  the Jeffreys scale. The size of the penalty depends on the prior ranges (listed in `models.py`), which
  are wide for w₀ and w<sub>a</sub>. Supernovae alone cannot detect evolving dark energy; w<sub>a</sub> is essentially
  unconstrained.
* **Systematics matter.** Replacing the full covariance with diagonal errors shifts and shrinks the
  Ω<sub>m</sub>–Ω<sub>Λ</sub> contours (figure below), which shows why the off-diagonal calibration terms
  must be kept.

| | |
|---|---|
| ![](figures/omegam_omegalambda.png) | ![](figures/w0_wa.png) |
| ![](figures/deceleration_parameter.png) | ![](figures/corner_flat_wcdm.png) |

## Method

**Likelihood.** For distance moduli μ(z; θ) and standardised magnitudes m, with residuals
r = m − μ(θ) and C the 1590 × 1590 covariance:

χ²<sub>marg</sub> = rᵀC⁻¹r − (1ᵀC⁻¹r)² / (1ᵀC⁻¹1) + ln(1ᵀC⁻¹1 / 2π).

This is the exact integral over the magnitude offset 𝓜 = M<sub>B</sub> + 5 log₁₀(c/H₀) + 25, so H₀
drops out, as it must for supernovae alone. Following Brout et al. (2022), the Hubble-diagram redshift
sets the comoving distance and the heliocentric redshift supplies the (1 + z) luminosity factor.
Curvature enters through the sin/sinh transverse distance. Unphysical "bouncing" models (H² < 0) are
rejected.

**Distances.** 1/E(z) is integrated on a fixed logarithmic grid for whole batches of parameter vectors
at once. This agrees with `astropy` to 2 × 10⁻⁴ mag (tested) and evaluates thousands of models per
second.

**Sampling.** Ensemble MCMC with 32 walkers. Chain lengths were chosen per model (6,000 to 40,000
steps) so that split-R̂ < 1.01 and there are more than 5,000 effective samples. The w₀–w<sub>a</sub>
degeneracy gives autocorrelation times of up to 170 steps, so that model needed the longest chain.
The trace plots are in `figures/traces_flat_lcdm.png`.

**Evidence.** Nested sampling with 400 live points, using constrained random-walk replacements with an
adaptive step size, and a √(H/N) error estimate. It is validated in the tests against a Gaussian with
known evidence.

## Reproduce

```bash
pip install -r requirements-dev.txt
python scripts/fetch_data.py         # Pantheon+ table + 33 MB covariance from the official data release
pytest -q                            # distances vs astropy, sampler on a known Gaussian, AR(1) autocorrelation,
                                     # nested-sampling evidence, analytic vs numerical marginalisation
python scripts/run_analysis.py       # ~25 min on 5 cores
```

## Repository layout

```
snbayes/
  cosmology.py   E(z), distances for batches of models, deceleration parameter q(z)
  data.py        Pantheon+ loader with consistent covariance cuts
  likelihood.py  marginalised Gaussian likelihood
  models.py      the four cosmologies and their priors
  samplers.py    affine-invariant ensemble sampler, autocorrelation time, split-R-hat
  nested.py      nested sampling for the evidence
  plotting.py    corner plots with highest-density contours
scripts/run_analysis.py
tests/
```

## References

Scolnic et al. 2022, ApJ 938, 113 · Brout et al. 2022, ApJ 938, 110 · Goodman & Weare 2010, CAMCoS 5, 65 ·
Foreman-Mackey et al. 2013, PASP 125, 306 · Skilling 2006, Bayesian Analysis 1, 833 · Chevallier &
Polarski 2001, IJMPD 10, 213 · Linder 2003, PRL 90, 091301 · Riess et al. 1998, AJ 116, 1009 ·
Perlmutter et al. 1999, ApJ 517, 565 · Gelman et al. 2013, *Bayesian Data Analysis* · Sokal 1997,
*Monte Carlo Methods in Statistical Mechanics*, NATO ASI Series, 131 · Kass & Raftery 1995, JASA 90, 773

---
Abhinav Gupta · MIT licence

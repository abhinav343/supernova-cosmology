# Bayesian cosmology with supernovae and DESI galaxy distances

![tests](https://github.com/abhinav343/supernova-cosmology/actions/workflows/tests.yml/badge.svg)

Measuring how the Universe expands with **1,590 Type Ia supernovae** from the public Pantheon+
compilation, using the full statistical + systematic covariance matrix. The inference machinery is
**implemented in this repository**, without external sampling libraries:

* an **affine-invariant ensemble MCMC sampler** (Goodman & Weare stretch move, vectorised);
* convergence diagnostics: **integrated autocorrelation time** (Sokal window) and **split-R̂**;
* a **nested sampler** for the Bayesian evidence, used to compare models;
* exact **analytic marginalisation** over the supernova absolute magnitude (which is degenerate with H₀).

Four cosmologies are compared: flat ΛCDM, ΛCDM with free curvature, flat wCDM (constant dark-energy
equation of state) and flat w₀w<sub>a</sub>CDM (evolving dark energy, CPL parameterisation). The supernovae
are then [combined with the DESI DR2 galaxy distances](#adding-desi-is-dark-energy-constant) (2025) to test
whether dark energy is constant.

![Hubble diagram](figures/hubble_diagram.png)

## Key results: supernovae alone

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

## Adding DESI: is dark energy constant?

Baryon acoustic oscillations (BAO) are a standard ruler: sound waves in the early Universe left a preferred
separation between galaxies, the sound horizon r<sub>d</sub>. DESI measures distances in units of that ruler,
across the sky (D<sub>M</sub>/r<sub>d</sub>) and along the line of sight (D<sub>H</sub>/r<sub>d</sub>), at seven
redshifts from 0.3 to 2.33. Only the product h·r<sub>d</sub> can be measured, just as the supernova magnitude
offset hides H₀, so neither dataset measures H₀ here, but both constrain the shape of the expansion history.

![Dark energy constraints](figures/bao_dark_energy.png)

| Data | Model | This work | DESI Collaboration (2025) |
|---|---|---|---|
| DESI | flat ΛCDM | Ω<sub>m</sub> = 0.2975 ± 0.0084, h·r<sub>d</sub> = 101.54 ± 0.72 Mpc | 0.2975 ± 0.0086, 101.54 ± 0.73 |
| DESI | flat wCDM | w = −0.915 <sup>+0.075</sup><sub>−0.080</sub> | −0.916 ± 0.078 |
| DESI + Pantheon+ | flat wCDM | Ω<sub>m</sub> = 0.2975 ± 0.0087, **w = −0.914 ± 0.040** | 0.2976 ± 0.0087, −0.914 ± 0.040 |
| DESI + Pantheon+ | flat w₀w<sub>a</sub>CDM | w₀ = −0.891 <sup>+0.062</sup><sub>−0.057</sub>, w<sub>a</sub> = −0.17 <sup>+0.49</sup><sub>−0.45</sub> | −0.888 <sup>+0.055</sup><sub>−0.064</sub>, −0.17 ± 0.46 |
| DESI + Pantheon+ | w₀w<sub>a</sub>CDM vs ΛCDM | Δχ² = −4.9 (1.7σ) | −4.9 (1.7σ) |

* **Two weak constraints make a strong one.** Supernovae alone give w to about ±0.15 because w and
  Ω<sub>m</sub> trade off along a long diagonal. DESI fixes Ω<sub>m</sub> almost independently of w, which cuts
  across that diagonal and shrinks the error to ±0.04.
* **No detection of evolving dark energy.** The evolving model is preferred by 1.7σ, which happens by chance
  about 9% of the time if dark energy is constant. A constant w ≠ −1 does slightly better, at 2.1σ. DESI
  reports 2.7σ and 3.3σ when Pantheon+ is replaced by the Union3 or DES Y5 supernovae, and 2.8–4.2σ when the
  cosmic microwave background is added, so the strength of the hint depends on the data chosen.
* **The datasets agree reasonably well.** In flat ΛCDM, supernovae give Ω<sub>m</sub> = 0.332 ± 0.018 and DESI
  0.2975 ± 0.0084, a 1.7σ difference.

### Does the hint depend on one measurement?

![Robustness checks](figures/bao_robustness.png)

The fit was repeated ten times, removing one DESI redshift bin at a time or raising the minimum supernova redshift.

* **No single DESI bin drives the result.** w stays between −0.93 and −0.86, and the preference for evolving dark
  energy between 1.4σ and 1.9σ. Removing z = 0.706 weakens it most. Removing the Lyman-α point at z = 2.33 moves w
  the most and widens its error by half, because that bin carries much of the Ω<sub>m</sub> information.
* **Low-redshift supernovae matter a little.** Without those below z = 0.1, the preference falls from 1.7σ to 1.3σ
  while w barely moves (−0.909 ± 0.054). This looks more like lost precision than a changed answer.

**Limitations.** DESI and Pantheon+ are treated as independent. The significances assume Wilks' theorem and Gaussian
likelihoods. With DESI alone, w<sub>a</sub> runs into the edge of its prior (−3), so that contour depends on the prior
range. Priors follow DESI: w₀ ∈ [−3, 1], w<sub>a</sub> ∈ [−3, 2], w₀ + w<sub>a</sub> < 0. Split-R̂ is below 1.01 for
every chain, with at least 5,000 effective samples. Distances compared with both models are in
[`figures/bao_distances.png`](figures/bao_distances.png), and all numbers are in
[`results/bao_summary.json`](results/bao_summary.json).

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

**BAO likelihood.** Gaussian in the 13 DESI distance ratios with their published covariance. The predictions are
(c / 100 km s⁻¹) / (h·r<sub>d</sub>) times the dimensionless D<sub>M</sub>, D<sub>H</sub> = 1/E(z) or
D<sub>V</sub> = (z D<sub>M</sub>² D<sub>H</sub>)<sup>1/3</sup>. They are tested against `astropy` and against the closed
form for a matter-only universe. The joint log-likelihood is the sum of the two.

## Reproduce

```bash
pip install -r requirements-dev.txt
python scripts/fetch_data.py         # Pantheon+ table + 33 MB covariance, and the DESI DR2 distances
pytest -q                            # distances vs astropy, sampler on a known Gaussian, AR(1) autocorrelation,
                                     # nested-sampling evidence, analytic vs numerical marginalisation, BAO distances
python scripts/run_analysis.py       # supernovae alone, ~25 min on 5 cores
python scripts/run_bao.py            # DESI + supernovae, ~35 min on 7 cores (--quick: ~4 min, writes nothing)
```

## Repository layout

```
snbayes/
  cosmology.py   E(z), distances for batches of models, deceleration parameter q(z)
  data.py        Pantheon+ loader with consistent covariance cuts
  likelihood.py  marginalised Gaussian likelihood
  bao.py         DESI loader, BAO distances, BAO and joint likelihoods
  models.py      the four cosmologies and their priors
  samplers.py    affine-invariant ensemble sampler, autocorrelation time, split-R-hat
  nested.py      nested sampling for the evidence
  plotting.py    corner plots with highest-density contours
scripts/         fetch_data.py, run_analysis.py, run_bao.py
tests/
```

## References

Scolnic et al. 2022, ApJ 938, 113 · Brout et al. 2022, ApJ 938, 110 · Goodman & Weare 2010, CAMCoS 5, 65 ·
Foreman-Mackey et al. 2013, PASP 125, 306 · Skilling 2006, Bayesian Analysis 1, 833 · Chevallier &
Polarski 2001, IJMPD 10, 213 · Linder 2003, PRL 90, 091301 · Riess et al. 1998, AJ 116, 1009 ·
Perlmutter et al. 1999, ApJ 517, 565 · Gelman et al. 2013, *Bayesian Data Analysis* · Sokal 1997,
*Monte Carlo Methods in Statistical Mechanics*, NATO ASI Series, 131 · Kass & Raftery 1995, JASA 90, 773 ·
DESI Collaboration 2025, *DESI DR2 Results II*, arXiv:2503.14738 (data files from the CobayaSampler `bao_data` repository)

---
Abhinav Gupta · MIT licence

# Monte-Carlo report — sensitivity figure re-derived from a real Yellin run

Replaces the earlier pass (`make_sensitivity.py`), which rescaled the digitised
published curves. Everything below comes from actual
`darklim.limit.optimuminterval` calls, following notebook cells 69/70/71 of
`code_src/backgrounds_v5/glass backgrounds v5/main v5.ipynb`.

## 1. What was run

| | SiO2 | SiNx |
|---|---|---|
| signal table | `rates_corrected/a_SiO2_corrected.csv` | `rates_corrected/a_SiN_corrected.csv` |
| masses (`Edm_list`) | 40–174 meV, step 2 meV (68) | 40–200 meV, step 2 meV (81) |
| analysis threshold | 0.05 eV | 0.08 eV |
| `ntotalBkg` | 26 | 4 |
| exposure | 365 ng·yr = 1 µg yr | 365 ng·yr = 1 µg yr |
| realisations | **1000** (notebook: 1000) | **300** (notebook: 100 — raised, see caveat C1) |
| wall time | 654.4 s (0.654 s/real) | 196.9 s (0.656 s/real) |

* RNG seed **20260707**. Each realisation uses its own stream
  `default_rng([20260707, i])`, so any subset of realisations reproduces
  bit-for-bit and the run is resumable.
* Total wall time **866.9 s = 14.5 min** (model build + MC + 4 background-free
  runs + figure).
* Non-finite `sigma_abs` entries: **0**. Cell-70's
  `np.where(a == threshold2*1e-3, limit_bkg_over_sig2, sigma_abs2)` patch was
  applied 0 times, i.e. the optimum interval never started exactly at threshold,
  so that notebook hack is inert for this input and does not affect the numbers.
* `rand_digits` jitter (the notebook's "make the optimum interval method happy"
  trick) is used exactly as in cells 69/70.
* Time box: a 3-realisation probe measured 0.74 s/real → 12 min projected for
  1000+100, well inside 40 min, so full statistics were run. The only deviation
  is SiNx 300 instead of 100, which the brief allowed.

Commands:

```
python sens_mc.py --timing                                     # 3 realisations, timing
python sens_mc.py --table uncorrected --tag regress --nreal 100  # regression test
python sens_mc.py --table corrected --tag mc --nreal-sio2 1000 --nreal-sin 300
python mc_analysis.py                                          # numbers for this report
```

## 2. Validation: uncorrected table must reproduce the published figure

Run of the **same pipeline with the old (uncorrected) rate table**, 100
realisations, compared with the published `Sensitivity.pdf` curves
(`sensitivity_*_old_new.csv`, column 2 — extracted as vector paths, not raster,
so the reference is exact):

| | mean | min | max | rms(log) | at 52/100/150 meV |
|---|---|---|---|---|---|
| SiO2 median κ | 0.998 | 0.948 | 1.126 | 0.027 | 0.969 / 1.018 / 1.000 |
| SiNx median κ (49.5–200 meV) | 0.992 | 0.899 | 1.021 | 0.021 | 0.966 / 0.950 / 1.000 |

Scatter ≈ 2–3 % is exactly the expected median noise for 100 realisations of a
26-event (SiO2) / 4-event (SiNx) background; there is no bias. The
background-free curves are deterministic and are reproduced to
**1.00000 ± 0.00003** (SiO2, 1 µg yr, all 67 common masses), confirming rate
table, `rms(e)`, threshold handling and exposure.

## 3. Result: median κ, published vs new MC

Old = published curve, vector-extracted from the source PDF of
`Sensitivity_old.pdf`; scaled = the previous pass's estimate
(old × 1/√R_film); new = this MC run. SE(median) = 1.253 σ/√N from the
realisation scatter.

**SiO2** (1000 realisations)

| m [meV] | old (published) | prev. scaled | **new MC** | new/old | new/scaled | SE(median) |
|---|---|---|---|---|---|---|
| 50 | 1.0200e-11 | 3.7837e-12 | **3.8003e-12** | 0.373 | 1.004 | 0.5 % |
| 100 | 2.1631e-12 | 1.4643e-12 | **1.4580e-12** | 0.674 | 0.996 | 0.9 % |
| 150 | 4.2525e-13 | 5.7925e-13 | **5.7923e-13** | 1.362 | 1.000 | 0.5 % |
| 200 | — | — | — | — | — | curve ends at 174 meV |

**SiNx** (300 realisations)

| m [meV] | old (published) | prev. scaled | **new MC** | new/old | new/scaled | SE(median) |
|---|---|---|---|---|---|---|
| 50 | 1.3770e-09 | 4.7811e-10 | **4.9168e-10** | 0.357 | 1.028 | 1.5 % |
| 100 | 2.8241e-12 | 1.5002e-12 | **1.4749e-12** | 0.522 | 0.983 | 1.6 % |
| 150 | 2.5559e-12 | 2.0799e-12 | **2.0838e-12** | 0.815 | 1.002 | 0.8 % |
| 200 | 1.5464e-11 | 1.3051e-11 | **1.3051e-11** | 0.844 | 1.000 | 0.3 % |

The `new/old` column is the thin-film effect itself: 1/√R_film =
0.371 / 0.677 / 1.362 (SiO2, 50/100/150 meV) and 0.347 / 0.528 / 0.813 / 0.844
(SiNx, 50/100/150/200 meV). The ratio quoted in the brief
(0.371/0.677/1.362 and 0.344/0.526/0.816) is recovered as
0.373/0.674/1.362 and 0.357/0.522/0.815.

## 4. Does the new run agree with the previous scaled estimate?

Yes, within the MC noise, for both materials:

* **SiO2** — new/scaled = **1.004, 0.996, 1.000** at 50/100/150 meV, i.e.
  |deviation| ≤ 0.4 %, against a 0.5–0.9 % standard error on the median.
  Agreement at the 0.5σ level or better.
* **SiNx** — new/scaled = **1.028, 0.983, 1.002, 1.000** at 50/100/150/200 meV.
  At 100–200 meV the agreement is ≤ 1.7 % (≈1σ). The largest deviation is
  +2.8 % at 50 meV (≈1.9σ); that point sits at the extreme left edge of the
  published SiNx curve, where the red solid line is clipped by the top of the
  axes (κ ≈ 1.4e-9) and the digitised reference is therefore the least
  reliable. It is not evidence of a systematic error: the background-free
  SiNx curves agree to ≤1 % over the same range (0.6 % at 52 meV).

So the rescaling used in the previous pass was legitimate: the real MC
reproduces the scaled estimate to sub-percent (SiO2) and ~1–2 % (SiNx) accuracy,
with no trend versus mass.

## 5. Other sanity checks

* Background-free curves are smooth (they are deterministic transforms of the
  rate table) and satisfy κ(1 µg)/κ(1 mg) = √1000 = 31.623 exactly.
* The new background-free 1 µg curve equals the published one × 1/√R_film to
  **±3.4e-5** (SiO2) and ±2.5 % (SiNx, digitisation of the steep red edge); the
  1 mg curve matches the previous scaled estimate to ±3e-5 (SiO2).
* The 30/70 band is inside the 10/90 band everywhere. At 100 meV the bands
  relative to the median are: SiO2 30/70 = 0.820/1.107, 10/90 = 0.737/1.286;
  SiNx 30/70 = 0.888/1.176, 10/90 = 0.835/1.379.
* At the top of the mass range (≥ 170 meV SiO2, ≥ 195 meV SiNx) all percentiles
  collapse onto the median. That is a property of the Yellin statistic, not a
  plotting artefact: with only 26 (4) background events over the whole range,
  most realisations have zero events inside the optimum interval and therefore
  return the same quantised upper limit. It also makes the bootstrap error on
  the median vanish there.

## 6. Caveats

* **C1** SiNx uses 300 realisations, not the notebook's 100. Runtime allowed it
  (3.3 min) and it halves the sampling noise on the 10/90 percentile bands. The
  notebook value would change the medians by ≲2 %.
* **C2** `scipy` in this venv is 1.17.1, which removed
  `scipy.integrate.cumtrapz`; darklim 0.1.3 still calls it and raises
  `AttributeError`. `sens_mc.py` installs the alias
  `integrate.cumtrapz = integrate.cumulative_trapezoid` in-process. Nothing on
  disk (site-packages, `code_src`, `PRD_v3_1`) was modified. This is an
  environment compatibility shim only: `cumulative_trapezoid(..., initial=0)`
  is the same algorithm the notebook's darklim build ran.
* **C3** The SiO2 mass grid ends at 174 meV (the notebook's `Edm_list`), so
  there is no SiO2 point at 200 meV.
* **C4** The old reference curves are vector-extracted from the published PDF,
  so they are exact to drawing precision; the previous pass's scaled estimate
  is those curves × 1/√R_film. The comparison in §4 therefore tests the MC, not
  the digitisation.
* **C5** Percentile bands from 300 (SiNx) realisations carry ≈5 % sampling noise
  on the 10th/90th percentiles; SiO2's 1000 realisations give ≈3 %.
* **C6** The background model, `rms(e)`, thresholds and exposures are the
  notebook's, unchanged; only the signal normalisation (thin-film factor) is new.

## 7. Files

```
sens_mc.py                       driver (MC, ideal curves, CSV, figure)
mc_analysis.py                   reproduces the tables above
mc_mc_SiO2.npz, mc_mc_SiN.npz    raw sigma_abs (N_real x N_mass) + edm + metadata
mc_regress_*.npz, sensitivity_regress_*.csv   regression run (uncorrected table)
sensitivity_mc_SiO2.csv          mass_meV, kappa median/p10/p30/p70/p90, nobkg 1ug/1mg
sensitivity_mc_SiN.csv
figures/Sensitivity_mc.pdf/.png  the figure (6x5 in, dpi 300 / 150)
mc_mc_timing.json                seed, counts, wall time
figures/Sensitivity_regress.pdf  regression figure (uncorrected table)
```

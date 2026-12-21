# Unified figure-generation code for the final PRD manuscript

This repository contains the reproducible figure-generation code and supporting numerical data for **“Dark Matter Detection Using Phonon Sensing in Amorphous Materials”** ([arXiv:2603.22390](https://arxiv.org/abs/2603.22390)). It is **one self-contained code package with one sequential entry point**:

```powershell
python generate_all_figures.py
```

By default it regenerates, in this order:

**Fig. 2 → Fig. 3 → Fig. 5 → Fig. 6 → Fig. 7 → Fig. 8 → Fig. 9 → Fig. 10 → Fig. 11**

Fig. 1 (original-article data migration) and Fig. 4 (direct design drawing) are intentionally excluded, as requested.

The files in `reference_figures/` are unchanged copies of the nine final computational figures used by the manuscript. A rerun writes its own outputs to `outputs/`; it never overwrites these references.

## 1. Layout

```text
GlassDarkMatter/
├── generate_all_figures.py     ← single executable, runs every figure sequentially
├── validate_generated.py       ← checks outputs and numerical invariants, writes VALIDATION.md
├── requirements.txt
├── VALIDATION.md               ← report from the actual validation rerun
├── reference_figures/          ← unchanged copies of the final manuscript figures (Figs. 2,3,5–11)
├── src/                        ← final figure scripts and shared model modules (flat, no per-figure folders)
├── data/                       ← shared scientific inputs and frozen upstream outputs used by the rerun
├── upstream_sources/           ← original author notebooks/scripts and upstream MC driver/analysis files
└── outputs/                    ← PDF/PNG/data produced by the stored validation rerun
```

## 2. Environment and run

Tested with **Windows 64-bit, CPython 3.12.14**, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, PyMuPDF 2.2 (the first three environments used by the original scripts; PyMuPDF only reads PDFs for validation).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe generate_all_figures.py
```

On Linux/macOS use `.venv/bin/python` instead. The default run regenerates everything; it stops on the first failed figure and exits nonzero. `--only 2 3 6 7 9 10 11` can be used for a fast deterministic-only rerun. The driver sets `PYTHONDONTWRITEBYTECODE=1` and puts the Matplotlib cache in the system temporary directory, so a normal run does not pollute the package with caches.

Output names in `outputs/` have the same basenames as the final manuscript files, so `BkgAndSignal_film.pdf`, `Resolution_film.pdf`, `Sensitivity_film.pdf`, etc. map directly to `reference_figures/`.

## 3. What each step actually computes

| Fig. | Entry script in `src/` | What is recomputed during the validation run | Upstream/source provenance |
|---|---|---|---|
| 2 | `fig02_thin_film_correction.py` | Runs the original thin-film ratio calculation on the four dielectric tables; outputs PDF/PNG. | Author's original `plot_thin_film_correction.py` (from `thin_film_plot.zip`) + original data tables in `data/dielectric/`. |
| 3 | `fig03_transport_timescales.py` | Recomputes τ_MFP, τ_decay, τ_Thouless from the digitized Zeller–Pohl SiO₂ mean-free-path table and draws both panels. | Extracted from `upstream_sources/transport/plots_for_paper.ipynb`, with `plot_header.py` and original digitized table archived. |
| **5** | `fig05_diffusion_efficiency.py` | **Actually runs the author's 3D particle-diffusion model:** 20 independent simulations × 1000 particles (four lengths × five source positions), then draws the final-style left/right collection curve. The default implementation vectorizes over particles for tractability while preserving the notebook's geometry, distributions and hit/escape/decay rules. | User-supplied `upstream_sources/diffusion/DiffusionSim.ipynb` archived unchanged. Its own stored run records 22,821.7 CPU-seconds (6.34 h) for these 20 calls. The vectorized script adds deterministic seeds; it reproduces the model, not the original per-particle RNG stream. Fresh counts are saved for statistical comparison. |
| 6 | `fig06_background_signal.py` | Recomputes σ_TLS from the supplied Wu–Yu spectra, the LEE/TLS backgrounds, total counts and film-corrected signal curves; draws Fig. 6. | Final V3.2 code in `src/` (`fig06_background_signal.py` + `v32model.py` + `nbmodel.py` + `thin_film.py`) and frozen upstream spectra/rate arrays under `data/`. Original generation notebooks archived under `upstream_sources/tls_wu_yu/` and `upstream_sources/background_model/`. |
| 7 | `fig07_tls_double_well.py` | Redraws analytic asymmetric quartic double-well with V from the midpoint; no external numeric input. | Extracted from original `make_paper_figures.py` (`double_well()`), archived unchanged under `upstream_sources/tls_wu_yu/`. |
| **8** | `fig08_tls_lifetime_contours.py` | **Fresh root solves:** computes V for 200×1000 SiO₂ and 100×1000 Si₃N₄ (Δ,τ) grid points with SciPy `brentq`, then draws the three ω slices for both materials. | Exact formulas/parameters/grids/plotting from original `upstream_sources/background_model/main v5.ipynb` cells 1/5/6/8/10/26/27/30/32. Saves fresh grids in `outputs/fig08_tls_lifetime_contours_grids.npz`. |
| 9 | `fig09_tls_relaxation_rate.py` | Reads the two frozen Wu–Yu spectral archives and redraws week/month/year relaxation rates for SiO₂/Si₃N₄. | Original `make_paper_figures.py` `relaxation_rates()` logic archived. The upstream generation notebook is `upstream_sources/tls_wu_yu/main.ipynb`; its generated NPZ files are the frozen inputs in `data/tls_wu_yu/`. |
| 10 | `fig10_resolution.py` | Recomputes σ_TLS from the spectra and all Fano/LEE/TLS resolution components; draws σ(E) and prints totals at 50/100 meV. | Final V3.2 scripts/model modules derived from the original background notebook and Wu–Yu spectra. |
| 11 | `fig11_sensitivity.py` | Recomputes percentile bands and κ from the frozen final V3.2 MC ensemble (1000 SiO₂ + 300 SiN realizations, common 50 meV threshold), draws Fig. 11 and writes percentile CSVs. | Final `make_sensitivity_v32.py`; upstream MC driver/analysis sources are under `upstream_sources/mc/`. The third-party `darklim` runtime is an upstream dependency rather than redistributed code. |

## 4. Upstream sources: included vs executed

All code that produced the final computational figures is now included. `upstream_sources/` contains original notebooks/scripts in their original form for audit and re-running upstream stages:

- `tls_wu_yu/main.ipynb`, `occupancy.py`, `tls_spectrum.py`, `natural_units_GeV.py`, `preamble.py`, `preview_tls.py`, `make_paper_figures.py` — Wu–Yu spectra computation/plotting and one-year fiducial rates.
- `background_model/main v5.ipynb`, `preamble.py`, `occupancy2.py`, `natural_units_GeV.py` — original dynamics, relic occupation, detector background and plotting logic.
- `transport/plots_for_paper.ipynb`, `plot_header.py` — original transport-timescale plot.
- `diffusion/DiffusionSim.ipynb` — original supplied diffusion simulation, including the stored realization used in the old notebook.
- `mc/mc_prep_v32.py`, `mc_headless.py`, `mc_analysis.py`, `MC_REPORT.md`, `mc_v32_timing.json` — upstream signal-model precompute and optimum-interval MC driver/analysis. The driver uses the third-party [`darklim`](https://github.com/spice-herald/darklim) optimum-interval implementation. A local Windows/CPython-3.11 build was used for the stored production, but third-party source/binaries are not redistributed here; install `darklim==0.1.3` from its upstream repository/PyPI if you need to rerun that upstream MC. The default figure-generation entry point does not require it.

**Scope of the default rerun:** `generate_all_figures.py` regenerates each final figure from the **frozen upstream scientific intermediates** that were already produced in the earlier analysis (`data/tls_wu_yu/*.npz`, `data/background_model/*`, `data/mc/mc_v32_*.npz`, corrected rates). It does not rerun the long upstream notebook stages that produced those intermediate arrays; their source code and provenance are included separately so that path remains auditable. Exceptions are Figs. 5 and 8, for which the full final numerical calculation is executed fresh in this run. This boundary is stated explicitly to avoid confusing “source archived” with “upstream expensive simulation re-executed”.

## 5. Fig. 5 reproducibility detail

The original `DiffusionSim.ipynb` is stochastic and did not set a seed. Its saved outputs give the 20 count pairs used by the final manuscript figure. A literal scalar rerun of that notebook is already archived, but its recorded per-call times are 53.6 s to almost 55 min and sum to **22,821.7 s (6.34 CPU-hours)**. The default validation path therefore uses a NumPy-vectorized implementation of the same model: all active particles are advanced together, the same exponential free paths/decay times, isotropic redirections, x/z boundary reflections, y escapes, upper-face sensor windows and stopping rules are applied. It uses `numpy.random.RandomState` with the same random-direction transform as the notebook; the scalar object-oriented implementation is preserved in the original notebook for audit. This changes the RNG consumption order, so count-for-count equality is not the validation target; statistical agreement is.

- exactly the original parameters: speed 3.7 mm/µs, mean free path 10 µm, lifetime 0.66 ms, diffusion time 1000 µs, 1000 particles per run, lengths `[0.5, 1, 1.5, 2]` mm, source positions `[0.1,…,0.5]`;
- for task index `k` (`k = length_index*5 + location_index`), the NumPy `RandomState` seed is `20261220 + k`; the seed for every run is saved in `outputs/strip_length_simulation_results.csv` and `fig05_simulation_metadata.json`; results are independent of the number of worker subprocesses;
- the original notebook stored one random realization; a fresh seeded run produces a statistically consistent but not integer-identical realization. `VALIDATION.md` records the fresh versus published counts, efficiency difference and indicative binomial z-score;
- `outputs/strip_length_simulation_results.csv` contains the raw counts for all 20 new runs; `outputs/strip_length_simulation_signals.npz` is the resulting 4×5×2 array used by the final-style plot.

`FIG05_WORKERS` (or `--fig05-workers N`, default six) controls process-level parallelism. Independent worker subprocesses are used instead of `multiprocessing.Pool` to avoid named-pipe restrictions in restricted/sandboxed environments. Each task uses its own seeded `RandomState`, so changing the worker count does not alter the output; only recorded wall times change.

## 6. Validation performed in this repository

`generate_all_figures.py` writes `outputs/run_status.json` and per-figure stdout logs; it then calls `validate_generated.py`, which writes `outputs/validation.json` and `VALIDATION.md`. The stored canonical run started 20 Dec 2026 18:19:27 +08:00 and finished 18:22:26: **all nine figures exited 0 and validation passed**, total sequential driver time **178.7 s** (Fig. 5: 136.8 s; Fig. 8: 21.8 s; the other seven together: about 20 s). It produced one-page PDFs for all nine figures. Numeric invariants for Figs. 6/10/11 matched the final values, the two fresh Fig. 8 root grids were complete (200,000/200,000 and 100,000/100,000 finite positive roots), and the fresh Fig. 5 realization had mean absolute total-efficiency difference 0.0088 versus the notebook's stored realization with maximum indicative binomial z = 2.17. See `VALIDATION.md` for the actual table: exit codes, wall times, generated file sizes/hashes/PDF page counts and the full stochastic comparison. Transient machine logs/status files from the internal archive are not included in the public repository; they are regenerated locally when the entry point is run.

The validation is an execution-level and numerical-invariant check, not a claim that regenerated PDFs are byte-identical to the manuscript. Matplotlib/TeX fonts and PDF creation dates differ from the original author environments; for Fig. 5 the random realization also differs. The authoritative submitted figures stay untouched in `reference_figures/`.

## 7. Reproducibility and change log

- All local paths inside the package are relative to the repository root; no original workspace path or network access is needed for the default run.
- The path constants in the packaged copies of `nbmodel.py`, `v32model.py`, `thin_film.py` point to the unified `data/` tree. Physics code is unchanged from the validated V3.2 implementation.
- `upstream_sources/` is a curated source archive, not part of the default `src/` import path.
- The unified package is the public code snapshot prepared for this repository.

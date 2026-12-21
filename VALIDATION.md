# Fresh regeneration validation

This report is produced by `validate_generated.py` after the unified pipeline has run.
Unchanged final manuscript figures are in `reference_figures/`; generated reruns are in `outputs/`.

| Fig. | Output generated | Size (bytes) | PDF pages | Rerun check |
|---|---|---:|---:|---|
| 2 | `thin_film_correction.pdf` | 21084 | 1 | PASS: regenerated; not byte-identical (styling/metadata or stochastic data) |
| 3 | `SiO2_characteristic_timescales_L1mm.pdf` | 26003 | 1 | PASS: regenerated; not byte-identical (styling/metadata or stochastic data) |
| 5 | `strip_length.pdf` | 13125 | 1 | PASS: regenerated; not byte-identical (styling/metadata or stochastic data) |
| 6 | `BkgAndSignal_film.pdf` | 24217 | 1 | PASS: regenerated; not byte-identical (styling/metadata or stochastic data) |
| 7 | `double_well_annotated_midpoint.pdf` | 7432 | 1 | PASS: regenerated; not byte-identical (styling/metadata or stochastic data) |
| 8 | `V_vs_tau_SiO2_Si3N4.pdf` | 14401 | 1 | PASS: regenerated; not byte-identical (styling/metadata or stochastic data) |
| 9 | `Si3N4_relaxation_rates_wu_yu.pdf` | 25700 | 1 | PASS: regenerated; not byte-identical (styling/metadata or stochastic data) |
| 10 | `Resolution_film.pdf` | 21164 | 1 | PASS: regenerated; not byte-identical (styling/metadata or stochastic data) |
| 11 | `Sensitivity_film.pdf` | 28971 | 1 | PASS: regenerated; not byte-identical (styling/metadata or stochastic data) |

## Fig. 5 stochastic-simulation check

The author notebook contains one stored stochastic realization. The rerun below is a fresh seeded realization (seed rule recorded in `outputs/fig05_simulation_metadata.json`), so matching every integer is not expected.

| Length (mm) | Fresh counts left/right at source positions 0.1…0.5 | Published counts |
|---|---|---|
| 0.5 | [[922, 54], [810, 168], [709, 265], [619, 364], [510, 468]] | [[913, 71], [807, 167], [710, 265], [571, 396], [470, 503]] |
| 1 | [[898, 68], [786, 173], [682, 279], [576, 386], [464, 496]] | [[879, 90], [796, 174], [685, 269], [602, 359], [476, 479]] |
| 1.5 | [[886, 79], [789, 164], [662, 269], [558, 359], [477, 453]] | [[892, 76], [781, 166], [666, 274], [561, 372], [463, 453]] |
| 2 | [[865, 76], [753, 172], [622, 253], [552, 332], [426, 463]] | [[879, 66], [741, 178], [657, 252], [533, 343], [441, 433]] |

Mean absolute total-efficiency difference: **0.0088** (fractions); max absolute indicative binomial z: **2.17** (pass threshold < 4).

## Overall

**PASS** — structural and numerical checks recorded in `outputs/validation.json`.

A successful rerun demonstrates executability and reproducibility in the pinned environment. It does not replace the final figure files in `reference_figures/`.

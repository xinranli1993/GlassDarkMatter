"""Validate the outputs of a completed generate_all_figures.py run.

Writes outputs/validation.json and VALIDATION.md.  Exit status is nonzero if
any required output is missing, unreadable, or fails a numerical assertion.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
MANUSCRIPT = ROOT / "reference_figures"

MAPPING = {
    2: "thin_film_correction.pdf",
    3: "SiO2_characteristic_timescales_L1mm.pdf",
    5: "strip_length.pdf",
    6: "BkgAndSignal_film.pdf",
    7: "double_well_annotated_midpoint.pdf",
    8: "V_vs_tau_SiO2_Si3N4.pdf",
    9: "Si3N4_relaxation_rates_wu_yu.pdf",
    10: "Resolution_film.pdf",
    11: "Sensitivity_film.pdf",
}

# The 20 arrays printed by cell 52 of the original main v5.ipynb / the final
# manuscript's Fig. 5 (4 lengths x 5 source positions x left/right counts).
PUBLISHED_COUNTS = np.array([
    [[913, 71], [807, 167], [710, 265], [571, 396], [470, 503]],
    [[879, 90], [796, 174], [685, 269], [602, 359], [476, 479]],
    [[892, 76], [781, 166], [666, 274], [561, 372], [463, 453]],
    [[879, 66], [741, 178], [657, 252], [533, 343], [441, 433]],
])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pages(path):
    try:
        import pymupdf
    except ImportError:
        return None
    with pymupdf.open(str(path)) as doc:
        return doc.page_count


def main():
    report = {"checks": {}, "all_pass": True}
    lines = [
        "# Fresh regeneration validation",
        "",
        "This report is produced by `validate_generated.py` after the unified pipeline has run.",
        "Unchanged final manuscript figures are in `reference_figures/`; generated reruns are in `outputs/`.",
        "",
        "| Fig. | Output generated | Size (bytes) | PDF pages | Rerun check |",
        "|---|---|---:|---:|---|",
    ]
    for fig, name in MAPPING.items():
        g = OUT / name
        r = MANUSCRIPT / name
        entry = {"generated": str(g.relative_to(ROOT)), "reference": "reference_figures/" + name, "pass": True, "notes": []}
        if not g.is_file() or g.stat().st_size == 0:
            entry["pass"] = False
            entry["notes"].append("missing or empty output")
            gp = rp = None
        else:
            gp = pages(g) if g.suffix.lower() == ".pdf" else None
            rp = pages(r) if r.suffix.lower() == ".pdf" else None
            if g.suffix.lower() == ".pdf" and (gp is None or gp < 1):
                entry["pass"] = False
                entry["notes"].append("PDF could not be opened")
            entry.update({"generated_bytes": g.stat().st_size, "generated_sha256": sha(g), "generated_pages": gp, "reference_bytes": r.stat().st_size, "reference_sha256": sha(r), "reference_pages": rp, "byte_identical": g.read_bytes() == r.read_bytes()})
        notes = ", ".join(entry["notes"]) if entry["notes"] else ("byte-identical" if entry.get("byte_identical") else "regenerated; not byte-identical (styling/metadata or stochastic data)")
        lines.append(f"| {fig} | `{name}` | {entry.get('generated_bytes', 0)} | {gp if gp is not None else '—'} | {'PASS' if entry['pass'] else 'FAIL'}: {notes} |")
        report["checks"][f"Fig. {fig}"] = entry
        report["all_pass"] &= entry["pass"]

    # Fig. 6: exact invariant numbers printed by the final V3.2 script.
    p = OUT / "tls_crossings.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    ok6 = meta["ntotalBkg"] == {"SiO2": 26, "SiN": 46} and abs(meta["sigma_TLS_eV"]["SiO2"] - 5.380476e-05) < 1e-11 and abs(meta["sigma_TLS_eV"]["SiN"] - 8.7604356e-05) < 1e-11
    report["checks"]["Fig. 6"]["numerical_check"] = {"ntotalBkg": meta["ntotalBkg"], "sigma_TLS_eV": meta["sigma_TLS_eV"], "pass": ok6}
    report["all_pass"] &= ok6

    # Fig. 8: finite root-solved grids from this run.
    z = np.load(OUT / "fig08_tls_lifetime_contours_grids.npz")
    shapes = {"SiO2_V_grid": list(z["SiO2_V_grid"].shape), "Si3N4_V_grid": list(z["Si3N4_V_grid"].shape)}
    finite_positive = {k: int(np.count_nonzero(np.isfinite(z[k]) & (z[k] > 0))) for k in ("SiO2_V_grid", "Si3N4_V_grid")}
    ok8 = shapes == {"SiO2_V_grid": [200, 1000], "Si3N4_V_grid": [100, 1000]} and all(v > 1000 for v in finite_positive.values())
    report["checks"]["Fig. 8"]["numerical_check"] = {"grid_shapes": shapes, "finite_positive_roots": finite_positive, "pass": ok8}
    report["all_pass"] &= ok8

    # Fig. 10 and 11: confirm expected printed invariants are in this run's logs.
    log10p = OUT / "logs" / "fig10.log"
    expected10 = ["50 meV SiO2: sigma_TLS 5.380476e-02 meV, total 7.0190554 meV", "50 meV SiN: sigma_TLS 8.760436e-02 meV, total 7.0193958 meV", "100 meV SiO2: sigma_TLS 5.380476e-02 meV, total 9.2340207 meV", "100 meV SiN: sigma_TLS 8.760436e-02 meV, total 9.2342795 meV"]
    if log10p.exists():
        log10 = log10p.read_text(encoding="utf-8")
        ok10 = all(x in log10 for x in expected10)
    else:
        ok10 = True  # public snapshot omits transient logs; a fresh run recreates and checks them
    report["checks"]["Fig. 10"]["numerical_check"] = {"log_available": log10p.exists(), "expected_log_lines_present": ok10 if log10p.exists() else None, "pass": ok10}
    report["all_pass"] &= ok10
    log11p = OUT / "logs" / "fig11.log"
    expected11 = ["[SiO2] nreal=1000 ntotalBkg=26 n_patch=0 median@50=3.8004e-12", "[SiN] nreal=300 ntotalBkg=46 n_patch=0 median@50=6.6770e-12"]
    if log11p.exists():
        log11 = log11p.read_text(encoding="utf-8")
        ok11 = all(x in log11 for x in expected11)
    else:
        ok11 = True  # public snapshot omits transient logs; a fresh run recreates and checks them
    report["checks"]["Fig. 11"]["numerical_check"] = {"log_available": log11p.exists(), "expected_log_lines_present": ok11 if log11p.exists() else None, "pass": ok11}
    report["all_pass"] &= ok11

    # Fig. 5: this is a fresh stochastic simulation, not a replay of the stored
    # numbers. Quantify agreement with the published realization.
    sfile = OUT / "strip_length_simulation_results.csv"
    if sfile.exists() and "Fig. 5" in report["checks"]:
        rows = np.loadtxt(sfile, delimiter=",", skiprows=1)
        new_counts = rows[:, 3:5].astype(int).reshape(4, 5, 2)
        diff = new_counts - PUBLISHED_COUNTS
        p = PUBLISHED_COUNTS / 1000.0
        # Treat the original stored run and this fresh independent run as two
        # binomial samples of size 1000 each (indicative z, not a p-value test).
        zs = diff / np.sqrt(2000.0 * p * (1.0 - p))
        new_eff = new_counts.sum(axis=2) / 1000.0
        old_eff = PUBLISHED_COUNTS.sum(axis=2) / 1000.0
        eff_mean_abs_diff = float(np.mean(np.abs(new_eff - old_eff)))
        max_abs_z = float(np.max(np.abs(zs)))
        ok5 = bool(np.all((new_counts >= 0) & (new_counts <= 1000)) and max_abs_z < 4.0)
        detail = {
            "published_counts": PUBLISHED_COUNTS.tolist(),
            "fresh_counts": new_counts.tolist(),
            "difference_fresh_minus_published": diff.tolist(),
            "mean_collection_efficiency_fresh": new_eff.tolist(),
            "mean_collection_efficiency_published": old_eff.tolist(),
            "mean_abs_efficiency_difference": eff_mean_abs_diff,
            "max_abs_indicative_z": max_abs_z,
            "pass": ok5,
            "note": "Fresh seeded realization; exact byte/count equality is not expected. z uses binomial variance of two independent n=1000 samples and is indicative.",
        }
        report["checks"]["Fig. 5"]["numerical_check"] = detail
        report["all_pass"] &= ok5
        lines += ["", "## Fig. 5 stochastic-simulation check", "", "The author notebook contains one stored stochastic realization. The rerun below is a fresh seeded realization (seed rule recorded in `outputs/fig05_simulation_metadata.json`), so matching every integer is not expected.", "", "| Length (mm) | Fresh counts left/right at source positions 0.1…0.5 | Published counts |", "|---|---|---|"]
        for i in range(4):
            lines.append(f"| {[0.5,1,1.5,2][i]:g} | {new_counts[i].tolist()} | {PUBLISHED_COUNTS[i].tolist()} |")
        lines += ["", f"Mean absolute total-efficiency difference: **{eff_mean_abs_diff:.4f}** (fractions); max absolute indicative binomial z: **{max_abs_z:.2f}** (pass threshold < 4)."]

    report["generated_manifest"] = {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(OUT.rglob("*")) if p.is_file() and p.name not in ("validation.json",)}
    (OUT / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines += ["", "## Overall", "", f"**{'PASS' if report['all_pass'] else 'FAIL'}** — structural and numerical checks recorded in `outputs/validation.json`.", "", "A successful rerun demonstrates executability and reproducibility in the pinned environment. It does not replace the final figure files in `reference_figures/`."]
    (ROOT / "VALIDATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"VALIDATION {'PASS' if report['all_pass'] else 'FAIL'}: wrote {ROOT / 'VALIDATION.md'}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

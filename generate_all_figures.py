"""One executable that regenerates every supplied final figure in order.

Default order: Fig. 2, 3, 5, 6, 7, 8, 9, 10, 11 (Fig. 1 and Fig. 4 are not
part of this computational package by request).  Each figure runs in a fresh
Python subprocess so module state cannot leak between figures.  The exit code
is nonzero if any figure fails.  After all figures succeed, the validation
script is run automatically.

Examples:
    python generate_all_figures.py
    python generate_all_figures.py --only 2 3 6 7 9 10 11
    python generate_all_figures.py --only 5 --fig05-workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
OUT = ROOT / "outputs"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


FIGURES = {
    2: {
        "title": "Thin-film correction factor",
        "argv": ["fig02_thin_film_correction.py", "--data", str(ROOT / "data" / "dielectric"), "--output", str(OUT / "thin_film_correction")],
        "outputs": ["thin_film_correction.pdf", "thin_film_correction.png"],
    },
    3: {"title": "Transport time scales", "argv": ["fig03_transport_timescales.py"], "outputs": ["SiO2_characteristic_timescales_L1mm.pdf", "SiO2_characteristic_timescales_L1mm.png"]},
    5: {"title": "Phonon collection efficiency (fresh 3D diffusion simulation)", "argv": ["fig05_diffusion_efficiency.py"], "outputs": ["strip_length.pdf", "strip_length.png", "strip_length_simulation_results.csv", "strip_length_simulation_signals.npz", "fig05_simulation_metadata.json"]},
    6: {"title": "Background and signal rates", "argv": ["fig06_background_signal.py"], "outputs": ["BkgAndSignal_film.pdf", "BkgAndSignal_film.png", "tls_crossings.json"]},
    7: {"title": "TLS double-well schematic", "argv": ["fig07_tls_double_well.py"], "outputs": ["double_well_annotated_midpoint.pdf", "double_well_annotated_midpoint.png"]},
    9: {"title": "TLS relaxation rates", "argv": ["fig09_tls_relaxation_rate.py"], "outputs": ["Si3N4_relaxation_rates_wu_yu.pdf", "Si3N4_relaxation_rates_wu_yu.png"]},
    10: {"title": "Energy resolution budget", "argv": ["fig10_resolution.py"], "outputs": ["Resolution_film.pdf", "Resolution_film.png"]},
    11: {"title": "Sensitivity percentile curves", "argv": ["fig11_sensitivity.py"], "outputs": ["Sensitivity_film.pdf", "Sensitivity_film.png", "sensitivity_v32_SiO2.csv", "sensitivity_v32_SiN.csv"]},
    8: {"title": "TLS V-tau contours (fresh root solves)", "argv": ["fig08_tls_lifetime_contours.py"], "outputs": ["V_vs_tau_SiO2_Si3N4.pdf", "V_vs_tau_SiO2_Si3N4.png", "fig08_tls_lifetime_contours_grids.npz"]},
}
DEFAULT_ORDER = [2, 3, 5, 6, 7, 8, 9, 10, 11]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", type=int, choices=sorted(FIGURES), help="run only these figure numbers (default: all nine in order)")
    ap.add_argument("--fig05-workers", type=int, default=int(os.environ.get("FIG05_WORKERS", str(min(6, os.cpu_count() or 1)))))
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args()
    order = args.only if args.only else DEFAULT_ORDER
    OUT.mkdir(exist_ok=True)
    logs = OUT / "logs"
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "glassdm_figure_code_mpl")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    env["FIG05_WORKERS"] = str(args.fig05_workers)
    status_path = OUT / "run_status.json"
    status = {"python": sys.version.split()[0], "started": time.strftime("%Y-%m-%d %H:%M:%S%z"), "figures": {}}
    if status_path.exists() and args.only:
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    all_ok = True
    for fig in order:
        spec = FIGURES[fig]
        cmd = [sys.executable, str(SRC / spec["argv"][0]), *spec["argv"][1:]]
        print(f"\n=== Fig. {fig}: {spec['title']} ===\n$ {' '.join(cmd)}", flush=True)
        started = time.perf_counter()
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        lines = []
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            print(line, end="", flush=True)
        rc = proc.wait()
        elapsed = time.perf_counter() - started
        logpath = logs / f"fig{fig:02d}.log"
        logpath.write_text("".join(lines), encoding="utf-8")
        missing = [name for name in spec["outputs"] if not (OUT / name).is_file() or (OUT / name).stat().st_size == 0]
        ok = rc == 0 and not missing
        status["figures"][f"Fig. {fig}"] = {
            "status": "PASS" if ok else "FAIL",
            "exit_code": rc,
            "duration_s": round(elapsed, 3),
            "outputs": {name: {"bytes": (OUT / name).stat().st_size, "sha256": sha256(OUT / name)} for name in spec["outputs"] if (OUT / name).is_file()},
            "missing": missing,
            "log": f"outputs/logs/fig{fig:02d}.log",
        }
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(f"=== Fig. {fig} {'PASS' if ok else 'FAIL'} in {elapsed:.1f} s ===", flush=True)
        if not ok:
            all_ok = False
            break
    status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S%z")
    status["all_ok"] = all_ok
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    if all_ok and not args.no_validate:
        rc = subprocess.call([sys.executable, str(ROOT / "validate_generated.py")], cwd=str(ROOT), env=env)
        all_ok = all_ok and rc == 0
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

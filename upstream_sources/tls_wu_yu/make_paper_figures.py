"""Paper-style figures from the cached Wu--Yu TLS spectra.

Run with /opt/anaconda3/bin/python output/tls_wu_yu_preview/make_paper_figures.py
Writes NEW files only (suffix _wu_yu / _midpoint); existing paper assets are untouched.
  overleaf/figures/Si3N4_relaxation_rates_wu_yu.pdf   (TLS relaxation-rate figure)
  overleaf/figures/double_well_annotated_midpoint.pdf (schematic, V from the midpoint)
  output/tls_wu_yu_preview/tls_one_year_fiducial_rates.csv (input for the background,
      resolution and sensitivity figures, whose plotting code is not in this folder)
"""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from natural_units_GeV import eV, Hz  # noqa: E402

FIGS = ROOT / "overleaf" / "figures"
BLUE, RED = (64/255, 83/255, 211/255), (181/255, 29/255, 20/255)

# Same style as preamble.py / main.ipynb cell 0
plt.rcdefaults()
plt.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.size": 14,
    "axes.labelsize": 16, "axes.titlesize": 18, "xtick.labelsize": 14,
    "ytick.labelsize": 14, "legend.fontsize": 14, "lines.linewidth": 1.8,
    "axes.linewidth": 1.2, "xtick.major.size": 6, "xtick.major.width": 1.2,
    "xtick.minor.size": 4, "xtick.minor.width": 1.0, "ytick.major.size": 6,
    "ytick.major.width": 1.2, "ytick.minor.size": 4, "ytick.minor.width": 1.0,
    "figure.constrained_layout.use": True, "legend.frameon": True,
    "legend.framealpha": 0.9, "legend.fancybox": True, "legend.edgecolor": "0.6",
    "legend.facecolor": "white", "legend.borderpad": 0.6,
    "legend.labelspacing": 0.4, "legend.handlelength": 1.8,
})


def load(name):
    with np.load(HERE / f"relic_{name}_wu_yu.npz") as d:
        return d["E_grid"] / eV, d["rates"].copy()   # eV ; events/(eV ms ug), rows week/month/year


def relaxation_rates():
    scale = eV / (2 * np.pi) / Hz / 1e12              # eV -> THz
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, color, label in [("sio2", BLUE, r"a-$\mathrm{SiO_2}$"),
                               ("si3n4", RED, r"a-$\mathrm{Si_3N_4}$")]:
        E, rates = load(name)
        for row, style in zip(rates, ["-", "--", "-."]):
            ax.plot(E, row, color=color, linestyle=style,
                    label=label if style == "-" else None)
    ax.set(xscale="log", yscale="log", xlim=(1e-6, 1), ylim=(1e-4, 1e5),
           xlabel=r"$\omega$ (eV)",
           ylabel=r"TLS relaxation rate [eV$^{-1}$ ms$^{-1}$ $\mu$g$^{-1}$]")
    top = ax.secondary_xaxis("top", functions=(lambda x: scale * x, lambda x: x / scale))
    top.set_xlabel("Frequency [THz]", labelpad=10)
    ax.legend()
    ax.grid(True, color="0.85", linewidth=0.5)
    out = FIGS / "Si3N4_relaxation_rates_wu_yu.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def double_well():
    """Asymmetric double well; V is drawn from the mean of the two minima."""
    x = np.linspace(-1.62, 1.72, 800)
    tilt = 0.16
    U = lambda s: s**4 - 2 * s**2 - tilt * s
    xs = np.linspace(-1.5, 1.5, 20001)
    left = xs[xs < 0][np.argmin(U(xs[xs < 0]))]
    right = xs[xs > 0][np.argmin(U(xs[xs > 0]))]
    mid = xs[abs(xs) < 0.5][np.argmax(U(xs[abs(xs) < 0.5]))]
    Ul, Ur, Ut = U(left), U(right), U(mid)
    Umean = 0.5 * (Ul + Ur)
    with plt.rc_context({"figure.constrained_layout.use": False}):
        fig, ax = plt.subplots(figsize=(4.6, 3.1))
        ax.plot(x, U(x), color="k", lw=2.6, solid_capstyle="round")
        for level in (Ul, Ur):
            ax.axhline(level, color="0.6", ls="--", lw=1.6, zorder=0)
        ax.plot([mid - 0.42, mid + 0.42], [Umean, Umean], color="0.6", ls=":", lw=1.6, zorder=0)
        arrow = dict(arrowstyle="<|-|>", color="k", lw=1.8, shrinkA=0, shrinkB=0, mutation_scale=11)
        ax.annotate("", xy=(mid, Ut), xytext=(mid, Umean), arrowprops=arrow)
        ax.text(mid - 0.09, 0.5 * (Ut + Umean), r"$V$", ha="right", va="center", fontsize=15)
        xd = left + 0.2
        ax.annotate("", xy=(xd, Ul), xytext=(xd, Ur), arrowprops=arrow)
        ax.text(xd + 0.09, Umean, r"$\Delta$", ha="left", va="center", fontsize=15)
        s = np.linspace(left - 0.17, left + 0.17, 50)
        ax.plot(s, Ul + 0.09 + 2.2 * (s - left)**2, color="0.45", ls="--", lw=1.8)
        ax.text(left, Ul + 0.17, r"$\Omega_0$", ha="center", va="bottom", fontsize=14)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(Ur - 0.45, U(x[0]) + 0.05)
        ax.axis("off")
        fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
        out = FIGS / "double_well_annotated_midpoint.pdf"
        fig.savefig(out)
        plt.close(fig)
    return out


def fiducial_table():
    """One-year spectra in the units of the background figure: events/(eV s) in the
    2e6 um^3 fiducial volume (4.40 ug SiO2, 6.36 ug Si3N4)."""
    volume_cm3 = 2e6 * 1e-12
    out = HERE / "tls_one_year_fiducial_rates.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["material", "energy_eV", "rate_events_per_eV_ms_ug",
                    "fiducial_mass_ug", "rate_events_per_eV_s_fiducial"])
        for name, label, rho in [("sio2", "SiO2", 2.2), ("si3n4", "Si3N4", 3.18)]:
            mass = volume_cm3 * rho * 1e6
            E, rates = load(name)
            for e, r in zip(E, rates[2]):
                w.writerow([label, f"{e:.8e}", f"{r:.8e}", f"{mass:.3f}", f"{r * 1e3 * mass:.8e}"])
    return out


if __name__ == "__main__":
    for path in (relaxation_rates(), double_well(), fiducial_table()):
        print(path)

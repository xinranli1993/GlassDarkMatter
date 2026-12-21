"""TLS relaxation rates for the three waiting times (final Fig. 9).

Extracted from ``relaxation_rates()`` in the original
``output/tls_wu_yu_preview/make_paper_figures.py``.  Reads the two frozen
Wu--Yu spectrum archives in ``data/``.  Set USE_USETEX=1 to use an external
LaTeX installation for the original typography.
"""
from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"
OUT.mkdir(exist_ok=True)
# natural_units_GeV is a sibling on sys.path when run from this folder.
import sys
sys.path.insert(0, str(HERE))
from natural_units_GeV import eV, Hz  # noqa: E402

BLUE, RED = (64 / 255, 83 / 255, 211 / 255), (181 / 255, 29 / 255, 20 / 255)
plt.rcdefaults()
plt.rcParams.update({
    "text.usetex": os.environ.get("USE_USETEX", "0") == "1",
    "font.family": "serif", "font.size": 14, "axes.labelsize": 16,
    "axes.titlesize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 14, "lines.linewidth": 1.8, "axes.linewidth": 1.2,
    "xtick.major.size": 6, "xtick.major.width": 1.2, "xtick.minor.size": 4,
    "xtick.minor.width": 1.0, "ytick.major.size": 6, "ytick.major.width": 1.2,
    "ytick.minor.size": 4, "ytick.minor.width": 1.0,
    "figure.constrained_layout.use": True, "legend.frameon": True,
    "legend.framealpha": 0.9, "legend.fancybox": True, "legend.edgecolor": "0.6",
    "legend.facecolor": "white", "legend.borderpad": 0.6,
    "legend.labelspacing": 0.4, "legend.handlelength": 1.8,
})


def load(name):
    with np.load(HERE.parent / "data" / "tls_wu_yu" / f"relic_{name}_wu_yu.npz") as d:
        return d["E_grid"] / eV, d["rates"].copy()  # eV ; events/(eV ms ug), week/month/year


scale = eV / (2 * np.pi) / Hz / 1e12  # eV -> THz
fig, ax = plt.subplots(figsize=(6, 5))
for name, color, label in [("sio2", BLUE, r"a-$\mathrm{SiO_2}$"), ("si3n4", RED, r"a-$\mathrm{Si_3N_4}$")]:
    E, rates = load(name)
    for row, style in zip(rates, ["-", "--", "-."]):
        ax.plot(E, row, color=color, linestyle=style, label=label if style == "-" else None)
ax.set(xscale="log", yscale="log", xlim=(1e-6, 1), ylim=(1e-4, 1e5),
       xlabel=r"$\omega$ (eV)",
       ylabel=r"TLS relaxation rate [eV$^{-1}$ ms$^{-1}$ $\mu$g$^{-1}$]")
top = ax.secondary_xaxis("top", functions=(lambda x: scale * x, lambda x: x / scale))
top.set_xlabel("Frequency [THz]", labelpad=10)
ax.legend()
ax.grid(True, color="0.85", linewidth=0.5)
fig.savefig(OUT / "Si3N4_relaxation_rates_wu_yu.pdf")
fig.savefig(OUT / "Si3N4_relaxation_rates_wu_yu.png", dpi=200)
plt.close(fig)
print("wrote", OUT / "Si3N4_relaxation_rates_wu_yu.pdf")

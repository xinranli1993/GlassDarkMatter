"""Symmetric/biased double-well schematic with V measured from the midpoint.

Extracted from ``double_well()`` in the original
``output/tls_wu_yu_preview/make_paper_figures.py``.  The drawing is analytic
and has no input data.  Set USE_USETEX=1 to use an external LaTeX installation
for the original typography; the default mathtext route needs no LaTeX.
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
    ax.plot(s, Ul + 0.09 + 2.2 * (s - left) ** 2, color="0.45", ls="--", lw=1.8)
    ax.text(left, Ul + 0.17, r"$\Omega_0$", ha="center", va="bottom", fontsize=14)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(Ur - 0.45, U(x[0]) + 0.05)
    ax.axis("off")
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    fig.savefig(OUT / "double_well_annotated_midpoint.pdf")
    fig.savefig(OUT / "double_well_annotated_midpoint.png", dpi=200)
plt.close(fig)
print("wrote", OUT / "double_well_annotated_midpoint.pdf")

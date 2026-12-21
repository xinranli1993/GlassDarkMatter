"""Mean free path and characteristic phonon time scales (final Fig. 3).

Standalone extraction of cells 1, 2 and 4 of
``code_simon/plots_for_paper.ipynb``.  It reads the digitized Zeller-Pohl
SiO2 frequency table in ``data/`` and writes the two-panel PDF/PNG to
``output/``.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "transport"
OUT = HERE.parent / "outputs"
OUT.mkdir(exist_ok=True)

# Colors from the original notebook; cb_colours[0] is black.
xgfs_normal6 = [
    (64 / 255, 83 / 255, 211 / 255),
    (221 / 255, 179 / 255, 16 / 255),
    (181 / 255, 29 / 255, 20 / 255),
    (0 / 255, 190 / 255, 255 / 255),
    (251 / 255, 73 / 255, 176 / 255),
    (0 / 255, 178 / 255, 93 / 255),
    (202 / 255, 202 / 255, 202 / 255),
]
cb_colours = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "cyan"]

invsectomeV = 4.14e-12  # Hz to meV
lambda_SiO2_freq = np.loadtxt(DATA / "mean_free_path_SiO2_Pohl_zeller_71_frequency.txt")
lambda_SiO2_freq[:, 0] = lambda_SiO2_freq[:, 0] * invsectomeV
lambda_SiO2_freq[:, 1] = lambda_SiO2_freq[:, 1] * 1e4
lambda_fun = {"SiO2": interp1d(lambda_SiO2_freq[:, 0], lambda_SiO2_freq[:, 1], bounds_error=False, fill_value="extrapolate")}

v = {"SiO2": 3.75 * 10**9 * 10**-9}  # microm/ns
Thickness = 1000  # micrometre
tau_MFP = {"SiO2": (lambda o: lambda_fun["SiO2"](o) / v["SiO2"])}  # ns
tau_decay = {"SiO2": np.vectorize((lambda o: np.max([40 * 10**-3 * (10 / o) ** 5, tau_MFP["SiO2"](o)])))}
tau_thoules = {"SiO2": (lambda o: Thickness**2 / (1 / 3 * v["SiO2"] * lambda_fun["SiO2"](o)))}

fig, ax = plt.subplots(2, 1, figsize=(4, 6), sharex=True)
omega = np.logspace(-2.5, 2, 1000)
ax[0].plot(lambda_SiO2_freq[:, 0], lambda_SiO2_freq[:, 1], "-", color=cb_colours[0])
ax[0].plot([1, 1], [1e-4, 1e5], "k--", linewidth=1.0)
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].tick_params(axis="both", which="major", labelsize=12)
ax[0].set_xticks([0.01, 0.1, 1, 10])
ax[0].set_xlim(0.01, 10)
ax[0].set_ylim(1e-3, 1e3)
ax[0].set_ylabel(r"$\lambda$ [$\mu$m]", fontsize=12)
ax[0].grid()
ax[0].text(0.55, 0.85, "TLS", transform=ax[0].transAxes, fontsize=12, color=cb_colours[0], verticalalignment="bottom")
ax[0].text(0.7, 0.85, "Rayleigh", transform=ax[0].transAxes, fontsize=12, color=cb_colours[0], verticalalignment="bottom", horizontalalignment="left")
ax[0].plot([0.36, 0.36], [1e-3, 1e5], "k--", linewidth=0.5)
ax[0].text(0.48, 0.10, "threshold Al", transform=ax[0].transAxes, fontsize=8, color="black", verticalalignment="bottom", rotation=90)
ax[1].plot([0.36, 0.36], [1e-3, 1e6], "k--", linewidth=0.5)
ax[1].plot(omega, tau_MFP["SiO2"](omega), color=cb_colours[0], label=r"$\tau_{MFP}$")
ax[1].plot(omega, tau_decay["SiO2"](omega), color=xgfs_normal6[0], label=r"$\tau_{decay}$")
ax[1].plot(omega, tau_thoules["SiO2"](omega), color=xgfs_normal6[1], label=r"$\tau_{Thouless}$")
ax[1].grid()
ax[1].tick_params(axis="both", which="major", labelsize=12)
ax[1].set_ylim(1e-3, 1e6)
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_yticks([1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
ax[1].set_xlabel(r"$\omega$ [meV]", fontsize=12)
ax[1].set_ylabel(r"$\tau$ [ns]", fontsize=12)
ax[1].text(0.74, 0.27, r"$\tau_{MFP}$", transform=ax[1].transAxes, fontsize=12, color=cb_colours[0], verticalalignment="bottom")
ax[1].text(0.71, 0.7, r"$\tau_{decay}$", transform=ax[1].transAxes, fontsize=12, color=xgfs_normal6[0], verticalalignment="bottom")
ax[1].text(0.14, 0.82, r"$\tau_{Thouless}$", transform=ax[1].transAxes, fontsize=12, color=xgfs_normal6[1], verticalalignment="bottom")
ax[1].text(0.48, 0.10, "threshold Al", transform=ax[1].transAxes, fontsize=8, color="black", verticalalignment="bottom", rotation=90)
fig.tight_layout()
fig.savefig(OUT / "SiO2_characteristic_timescales_L1mm.pdf")
fig.savefig(OUT / "SiO2_characteristic_timescales_L1mm.png", dpi=200)
plt.close(fig)
print("wrote", OUT / "SiO2_characteristic_timescales_L1mm.pdf")

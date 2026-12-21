"""Regenerate Fig. 10 (Resolution.pdf) with the Wu--Yu TLS shot noise.

The plotting code is cell 47 of the notebook: QP Fano, LEE bulk, LEE film, TLS
SiO2, TLS SiNx, Total SiO2, Total SiNx, same colours and axis labels.

Only sigma_TLS / sigma_TLS2 change.  They are recomputed from the new spectra
as the per-channel shot-noise integral

    sigma_TLS^2 = tau_s * int (dR/dE)_channel * E^2 dE,

with (dR/dE)_channel = (fiducial rate at 4.40 ug / 6.36 ug) / n_channel.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import style
import v32model as v

FIGDIR = HERE.parent / "outputs"


def main():
    st = v.build_model_v32()
    style.apply()
    xgfs = style.XGFS_NORMAL6

    E_plot = np.arange(0.01, 0.2, 0.001)  # eV
    sigma_TLS = st["sigma_TLS"]           # eV, physical per channel
    sigma_TLS2 = st["sigma_TLS2"]

    fig, ax = plt.subplots()
    ax.plot(E_plot, 1e3 * st["sigma_Fano"](E_plot), ":", color=xgfs[4], label="QP fano")
    ax.plot(E_plot, 1e3 * np.ones(len(E_plot)) * st["sigma_LEE_share"], ":",
            color=xgfs[1], label="LEE bulk")
    ax.plot(E_plot, 1e3 * np.ones(len(E_plot)) * st["sigma_LEE_single"], ":",
            color=xgfs[3], label="LEE film")
    ax.plot(E_plot, 1e3 * np.ones(len(E_plot)) * sigma_TLS, ":", color=xgfs[0],
            label=r"TLS SiO$_2$")
    ax.plot(E_plot, 1e3 * np.ones(len(E_plot)) * sigma_TLS2, ":", color=xgfs[2],
            label=r"TLS SiN$_x$")
    ax.plot(E_plot, 1e3 * (st["sigma_Fano"](E_plot) ** 2 + sigma_TLS**2
                           + st["sigma_LEE_share"] ** 2 + st["sigma_LEE_single"] ** 2) ** 0.5,
            color=xgfs[0], label=r"Total SiO$_2$")
    ax.plot(E_plot, 1e3 * (st["sigma_Fano"](E_plot) ** 2 + sigma_TLS2**2
                           + st["sigma_LEE_share"] ** 2 + st["sigma_LEE_single"] ** 2) ** 0.5,
            color=xgfs[2], label=r"Total SiN$_x$")
    ax.set_ylabel(r"Resolution $\sigma$ [meV]")
    ax.set_xlabel("E [eV]")
    ax.legend()
    fig.savefig(FIGDIR / "Resolution_film.pdf")
    fig.savefig(FIGDIR / "Resolution_film.png", dpi=150)
    plt.close(fig)

    # numbers for the report
    for mev in (50, 100):
        e = mev * 1e-3
        for tag, sig in (("SiO2", sigma_TLS), ("SiN", sigma_TLS2)):
            tot = np.sqrt(st["sigma_Fano"](e) ** 2 + sig**2
                          + st["sigma_LEE_share"] ** 2 + st["sigma_LEE_single"] ** 2)
            print(f"{mev} meV {tag}: sigma_TLS {sig * 1e3:.6e} meV, "
                  f"total {tot * 1e3:.7f} meV")
    print("wrote", FIGDIR / "Resolution_film.pdf")


if __name__ == "__main__":
    main()

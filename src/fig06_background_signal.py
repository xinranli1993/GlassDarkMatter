"""Regenerate Fig. 6 (BkgAndSignal_film.pdf) with the Wu--Yu TLS background.

Same axes, colours, legend and figure geometry as
``make_bkg_signal.py`` / the paper's ``BkgAndSignal_film.pdf``; only the two
TLS curves and the two "Total bkg" curves change (LEE and the signal curves are
untouched).

The SiN_x TLS curve is cut where it reaches the axis floor 1e-7 (the Wu--Yu
curve reaches it at a lower energy than the old freeze-out curve); the cut
energy is found from the data and written to the console and to
``figures_v32/tls_crossings.json``.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nbmodel as nb
import style
import thin_film
import v32model as v

FIGDIR = HERE.parent / "outputs"
YLOG_BOTTOM = -7
YLOG_TOP = 9


def floor_crossing(E, Y, level):
    """First energy where the (descending) TLS curve crosses `level`."""
    for i in range(len(E) - 1):
        if Y[i] >= level > Y[i + 1]:
            return E[i] + (E[i + 1] - E[i]) * (np.log10(Y[i]) - np.log10(level)) / (
                np.log10(Y[i]) - np.log10(Y[i + 1])
            )
    return None


def plot(state, use_thinfilm=True, cut=None):
    style.apply()
    E_plot_eV = state["E_plot_eV"]
    E_MC = state["E_MC"]
    xgfs = style.XGFS_NORMAL6

    fig, ax = plt.subplots()
    ax.loglog(E_plot_eV, state["Bkg_LEE_film"], ":", label="Bkg - LEE film", color=xgfs[3])
    ax.loglog(E_plot_eV, state["Bkg_LEE_bulk"], ":", label="Bkg - LEE bulk", color=xgfs[1])
    ax.loglog(
        state["bg"]["SiO2"]["E_TLS"],
        state["bg"]["SiO2"]["Bkg_TLS"],
        ":",
        label=r"Bkg - SiO$_2$ TLS",
        color=xgfs[0],
    )

    e_sin = state["bg"]["SiN"]["E_TLS"]
    y_sin = state["bg"]["SiN"]["Bkg_TLS"]
    x_cut = cut["SiN"]
    keep = e_sin <= x_cut
    e_sin, y_sin = e_sin[keep], y_sin[keep]
    e_sin = np.append(e_sin, x_cut)
    y_sin = np.append(y_sin, 10.0**YLOG_BOTTOM)
    ax.loglog(e_sin, y_sin, ":", label=r"Bkg - SiN$_x$ TLS", color=xgfs[2])

    ax.loglog(
        E_MC * 1e3,
        state["bg"]["SiO2"]["Bkg_Total_plot"],
        "--",
        label=r"Total bkg SiO$_2$",
        color=xgfs[0],
    )
    ax.loglog(
        E_MC * 1e3,
        state["bg"]["SiN"]["Bkg_Total_plot"],
        "--",
        label=r"Total bkg SiN$_x$",
        color=xgfs[2],
    )

    rates = nb.load_rates()
    for tag, mat, table, label, color in (
        ("SiO2", "a-SiO2", rates["a_SiO2"], "a-SiO2 max signal rate", xgfs[0]),
        ("SiN", "a-SiN", rates["a_SiN"], "a-SiN max signal rate", xgfs[2]),
    ):
        e_meV = table[:, 0]
        y = nb.signal_spectrum(table, e_meV * 1e-3, state, tag)
        if use_thinfilm:
            y = y * thin_film.ratio_array(e_meV, mat)
        ax.plot(e_meV * 1e-3, y, label=label, color=color)

    ax.set_xlabel("E [eV]")
    ax.set_ylabel("dR/dE [Event/eV/s]")
    ax.set_xlim(0.36e-3 / 10, 0.2)
    ax.set_ylim(10.0**YLOG_BOTTOM, 10.0**YLOG_TOP)
    ax.set_xscale("linear")
    ax.legend()
    return fig


def main():
    FIGDIR.mkdir(exist_ok=True)
    st = v.build_model_v32()

    floor = 10.0**YLOG_BOTTOM
    cross = {}
    for tag in ("SiO2", "SiN"):
        cross[tag] = floor_crossing(st["bg"][tag]["E_TLS"], st["bg"][tag]["Bkg_TLS"], floor)
    # keep the same behaviour as the v3.1 script: SiO2 is not cut, it simply
    # runs off the bottom of the axes; only SiN_x is terminated on the floor.
    cuts = {"SiO2": st["bg"]["SiO2"]["E_TLS"][-1], "SiN": cross["SiN"]}

    fig = plot(st, use_thinfilm=True, cut=cuts)
    fig.savefig(FIGDIR / "BkgAndSignal_film.pdf")
    fig.savefig(FIGDIR / "BkgAndSignal_film.png", dpi=150)
    plt.close(fig)

    meta = {
        "sio2_floor_crossing_meV": cross["SiO2"] * 1e3,
        "sin_floor_crossing_meV": cross["SiN"] * 1e3,
        "sin_tls_cut_eV": cuts["SiN"],
        "sio2_last_plotted_eV": cuts["SiO2"],
        "ntotalBkg": {t: st["bg"][t]["ntotalBkg"] for t in ("SiO2", "SiN")},
        "sigma_TLS_eV": {
            "SiO2": st["sigma_TLS"],
            "SiN": st["sigma_TLS2"],
        },
    }
    (FIGDIR / "tls_crossings.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print("wrote", FIGDIR / "BkgAndSignal_film.pdf")


if __name__ == "__main__":
    main()

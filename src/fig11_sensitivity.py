"""Draw Fig. 11 (Sensitivity_film.pdf) from the headless V3.2 MC results.

Reads ``mc_v32_{SiO2,SiN}.npz`` (written by ``mc_headless.py``), forms the
10/30/50/70/90 percentiles of sigma_abs, converts to kappa exactly as
``sens_mc.py`` does, and uses the same figure styling as
``figures/Sensitivity_mc.pdf``.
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
import v32_common as C

FIGDIR = HERE.parent / "outputs"
DATA = HERE.parent / "data" / "mc"
PUB = {
    "SiO2": DATA / "sensitivity_mc_SiO2.csv",
    "SiN": DATA / "sensitivity_mc_SiN.csv",
}


def load(tag):
    d = np.load(DATA / f"mc_v32_{tag}.npz")
    sig = d["sigma_abs"]
    q = np.percentile(sig, [10, 30, 50, 70, 90], axis=0)
    edm = d["edm"]
    m_meV = edm * 1e3
    out = dict(
        mass=edm,
        median=C.kappa(q[2], m_meV),
        p10=C.kappa(q[0], m_meV),
        p30=C.kappa(q[1], m_meV),
        p70=C.kappa(q[3], m_meV),
        p90=C.kappa(q[4], m_meV),
        nobkg_1ug=C.kappa(d["nobkg_1ug"], m_meV),
        nobkg_1mg=C.kappa(d["nobkg_1mg"], m_meV),
        nreal=int(d["nreal"]),
        ntotalBkg=int(d["ntotalBkg"]),
        n_patch=int(d["n_patch"]),
        sigma=sig,
    )
    return out


def on(m, y, x):
    return 10 ** np.interp(m, x, np.log10(y))


def make_figure(panels, outstem):
    style.apply()
    xgfs = style.XGFS_NORMAL6
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)

    xx = np.arange(0.02, 0.205, 0.005)
    ax.fill_between(xx, C.kappa0(xx * 1e3), np.ones(len(xx)), color="lightgray")
    ax.text(0.15, 1e-10, "XENON1T", color="white")

    for tag in ("SiO2", "SiN"):
        d = panels[tag]
        color = xgfs[C.MATS[tag]["color_index"]]
        g = d["mass"]
        ax.fill_between(g, d["p10"], d["p90"], alpha=0.3, color=color)
        ax.fill_between(g, d["p30"], d["p70"], alpha=0.5, color=color)
        ax.plot(g, d["median"], color=color, label=r"1 $\mu$g yr")
        ax.plot(g, d["nobkg_1ug"], "--", color=color, label=r"1 $\mu$g yr, no bkg")
        ax.plot(g, d["nobkg_1mg"], ":", color=color, label=r"1 mg yr, no bkg")

    ax.set_yscale("log")
    ax.set_xlabel("DM mass [eV]")
    ax.set_ylabel(r"$\kappa$")
    ax.set_xlim(0.02, 0.2)
    ax.set_ylim(1e-16, 1e-9)
    fig.legend(frameon=False, ncol=2, bbox_to_anchor=(0.97, 0.33))
    ax.text(0.046, 4e-15, r"SiO$_2$")
    ax.text(0.14, 4e-15, r"SiN$_x$")

    fig.savefig(FIGDIR / f"{outstem}.pdf")
    fig.savefig(FIGDIR / f"{outstem}.png", dpi=150)
    plt.close(fig)


def main():
    FIGDIR.mkdir(exist_ok=True)
    panels = {tag: load(tag) for tag in ("SiO2", "SiN")}

    for tag, d in panels.items():
        cols = np.column_stack([
            d["mass"] * 1e3, d["median"], d["p10"], d["p30"], d["p70"], d["p90"],
            d["nobkg_1ug"], d["nobkg_1mg"],
        ])
        np.savetxt(
            FIGDIR / f"sensitivity_v32_{tag}.csv", cols, delimiter=",",
            header="mass_meV,kappa_median,kappa_p10,kappa_p30,kappa_p70,"
                   "kappa_p90,kappa_nobkg_1ug,kappa_nobkg_1mg",
            comments="", fmt="%.8g",
        )

    make_figure(panels, "Sensitivity_film")

    print("| m [meV] | SiO2 pub | SiO2 new | ratio | SiN pub | SiN new | ratio |")
    print("|---|---|---|---|---|---|---|")
    for m in (50, 100, 150, 200):
        row = [f"{m}"]
        for tag in ("SiO2", "SiN"):
            d = panels[tag]
            new = on(m, d["median"], d["mass"] * 1e3) if m <= d["mass"][-1] * 1e3 + 0.5 else float("nan")
            pub_tab = np.loadtxt(PUB[tag], delimiter=",", skiprows=1)
            old = on(m, pub_tab[:, 1], pub_tab[:, 0]) if m <= pub_tab[-1, 0] + 0.5 else float("nan")
            row += [f"{old:.4e}", f"{new:.4e}", f"{new / old:.3f}"]
        print("| " + " | ".join(row) + " |")

    for tag, d in panels.items():
        print(f"[{tag}] nreal={d['nreal']} ntotalBkg={d['ntotalBkg']} "
              f"n_patch={d['n_patch']} median@50="
              f"{on(50, d['median'], d['mass'] * 1e3):.4e}")


if __name__ == "__main__":
    main()

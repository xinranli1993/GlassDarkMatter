"""Fig. 8 — V versus tau contours for a-SiO2 and a-Si3N4.

Standalone execution of the computational + plotting cells of the author's
original ``main v5.ipynb`` (archived in upstream_sources/background_model).
The formulas, material parameters, grids, root brackets and plotting choices
are those of cells 1/5/6/8/10/26/27/29/30/32.  The original notebook contains
many unrelated production/Monte-Carlo cells; this file isolates the exact
cells needed for Fig. 8 and saves the figure directly into ../outputs/.
"""
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"
import sys

sys.path.insert(0, str(HERE))
from natural_units_GeV import eV, meV, second, year, meter, kg, Kelvin, Joule  # noqa: E402


# Cell 1 and cell 26: materials (verbatim).
SiO2 = {
    "gamma_L": 2.24 * eV,
    "gamma_T": 1.73 * eV,
    "v_L": 5.8 * 10**3 * meter / second,
    "v_T": 3.75 * 10**3 * meter / second,
    "rho": 2.2 * 10**3 * kg / meter**3,
    "Omega0": 12 * Kelvin,
    "V0": 0 * eV,
    "sigma": 0.445 * 10**3 * Kelvin,
    "P_bar": 0.16 * 10**45 / (Joule * meter**3),
    "Tg": 1500 * Kelvin,
}


# Cell 5: analytic zero-temperature Delta0(Delta,tau), used to build V grids.
def Delta0(material, Delta, tau):
    rho = material["rho"]
    v_L = material["v_L"]
    v_T = material["v_T"]
    gamma_L = material["gamma_L"]
    gamma_T = material["gamma_T"]
    return np.sqrt((2 * np.pi * rho) / (Delta * tau) * (v_L**5 / gamma_L**2 + 2 * v_T**5 / gamma_T**2))


# Cell 8 + 29: WKB Delta0(V) curve whose root in V is the plotted barrier height.
def Delta0_root(V, material, Delta0_target):
    Omega0 = material["Omega0"]
    Lambda = 2 * V / Omega0
    return (Omega0 / np.pi) * (np.sqrt(Lambda + 1) + np.sqrt(Lambda)) * np.exp(-np.sqrt(Lambda**2 + Lambda)) - Delta0_target


def solve_grid(material, Delta_vals, tau_vals, vmax):
    """Cells 6/10 (SiO2) and 27/30 (Si3N4): solve V at every (Delta,tau)."""
    Delta_grid, tau_grid = np.meshgrid(Delta_vals, tau_vals, indexing="ij")
    delta0_grid = Delta0(material, Delta_grid, tau_grid)
    V_grid = np.full_like(delta0_grid, np.nan)
    V_min = 1e-6 * eV
    V_max = vmax
    for i in range(delta0_grid.shape[0]):
        for j in range(delta0_grid.shape[1]):
            d0 = delta0_grid[i, j]
            if d0 <= 0 or not np.isfinite(d0):
                continue
            try:
                f_min = Delta0_root(V_min, material, d0)
                f_max = Delta0_root(V_max, material, d0)
                if np.sign(f_min) != np.sign(f_max):
                    V_sol = brentq(Delta0_root, V_min, V_max, args=(material, d0), xtol=1e-20)
                    if V_sol > 0:
                        V_grid[i, j] = V_sol
            except Exception:
                continue
    return V_grid


def main():
    OUT.mkdir(exist_ok=True)
    started = time.time()
    # Cell 6: SiO2 grid (Delta range is exactly as in the notebook).
    num_E = 200
    num_tau = 10**3
    Delta_vals = np.logspace(np.log10(1e-3 * meV), np.log10(1 * eV), num_E)
    tau_vals_sio2 = np.logspace(np.log10(1 * second), np.log10(10**6 * year), num_tau)
    print("[Fig08] solving SiO2 V(tau, Delta) grid ...", flush=True)
    V_grid_SiO2 = solve_grid(SiO2, Delta_vals, tau_vals_sio2, 0.2 * eV)
    print(f"[Fig08] SiO2 grid done {time.time() - started:.1f} s", flush=True)

    # Cell 26/27: Si3N4 material and its grid. The original notebook assigns
    # tau_vals again here; its plotting cell uses that later shared variable.
    Si3N4 = {
        "gamma_L": 5.6 * eV,
        "gamma_T": 5.6 * eV,
        "v_L": 11.17 * 10**3 * meter / second,
        "v_T": (11.17 / 2) * 10**3 * meter / second,
        "rho": 3.18 * 10**3 * kg / meter**3,
        "Omega0": 130 * Kelvin,
        "V0": 3.05 * 10**4 * Kelvin,
        "sigma": 7.5 * 10**3 * Kelvin,
        "P_bar": 0.39 * 10**45 / (Joule * meter**3),
        "Tg": 1220 * Kelvin,
    }
    E_vals = np.logspace(np.log10(1e-3 * meV), np.log10(1 * eV), 10**2)
    tau_vals = np.logspace(np.log10(1 * second), np.log10(10**5 * year), 10**3)
    print("[Fig08] solving Si3N4 V(tau, Delta) grid ...", flush=True)
    V_grid_Si3N4 = solve_grid(Si3N4, E_vals, tau_vals, 1 * eV)
    print(f"[Fig08] Si3N4 grid done {time.time() - started:.1f} s", flush=True)

    # Save the numerical contours produced by this fresh run for inspection.
    np.savez_compressed(
        OUT / "fig08_tls_lifetime_contours_grids.npz",
        SiO2_V_grid=V_grid_SiO2,
        SiO2_Delta_vals=Delta_vals,
        SiO2_tau_vals=tau_vals_sio2,
        Si3N4_V_grid=V_grid_Si3N4,
        Si3N4_E_vals=E_vals,
        Si3N4_tau_vals=tau_vals,
    )

    # Cell 32: plotting, including the exact colors, legend handles and masks.
    omega_targets = [1e-5 * eV, 1e-3 * eV, 1e-1 * eV]
    omega_labels = {
        1e-5 * eV: r"$\omega = 10^{-5}\,\mathrm{eV}$",
        1e-3 * eV: r"$\omega = 10^{-3}\,\mathrm{eV}$",
        1e-1 * eV: r"$\omega = 10^{-1}\,\mathrm{eV}$",
    }
    linestyles = {1e-5 * eV: "-", 1e-3 * eV: "--", 1e-1 * eV: ":"}
    xgfs_normal6 = [
        (64 / 255, 83 / 255, 211 / 255),
        (221 / 255, 179 / 255, 16 / 255),
        (181 / 255, 29 / 255, 20 / 255),
        (0 / 255, 190 / 255, 255 / 255),
        (251 / 255, 73 / 255, 176 / 255),
        (0 / 255, 178 / 255, 93 / 255),
        (202 / 255, 202 / 255, 202 / 255),
    ]
    materials = {
        "SiO$_2$": dict(V_grid=V_grid_SiO2, color=xgfs_normal6[0]),
        "Si$_3$N$_4$": dict(V_grid=V_grid_Si3N4, color=xgfs_normal6[2]),
    }
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D([0], [0], color=xgfs_normal6[2], lw=plt.rcParams["lines.linewidth"], label="a-Si$_3$N$_4$"),
        Line2D([0], [0], color=xgfs_normal6[0], lw=plt.rcParams["lines.linewidth"], label="a-SiO$_2$"),
    ]
    fig = plt.figure(figsize=(5, 4))
    for mat_label, mat in materials.items():
        for omega in omega_targets:
            idx = np.argmin(np.abs(E_vals - omega))
            V_vs_tau = mat["V_grid"][idx, :]
            mask = np.isfinite(V_vs_tau) & (V_vs_tau > 0)
            plt.plot(tau_vals[mask] / second, V_vs_tau[mask] / eV, color=mat["color"], linestyle=linestyles[omega])
    plt.legend(handles=legend_elements, loc="center left")
    plt.xscale("log")
    plt.xlabel(r"$\tau$ [s]")
    plt.ylabel(r"$V$ [eV]")
    plt.yscale("log")
    plt.grid(True, color="0.85", linewidth=0.5)
    plt.tight_layout()
    fig.savefig(OUT / "V_vs_tau_SiO2_Si3N4.pdf")
    fig.savefig(OUT / "V_vs_tau_SiO2_Si3N4.png", dpi=150)
    plt.close(fig)
    print(f"[Fig08] wrote {OUT / 'V_vs_tau_SiO2_Si3N4.pdf'} in {time.time() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()

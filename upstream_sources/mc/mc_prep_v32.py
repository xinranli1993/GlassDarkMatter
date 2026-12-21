"""Pre-compute everything scipy-dependent for the V3.2 sensitivity MC.

Writes ``mc_v32_input.npz``; the darklim environment (numpy only) then runs
``mc_headless.py`` on it.  This is the same signal model as ``sens_mc.py``
cells 69/70: rate table -> per-kg/day, Gaussian of width rms(e) in
reconstructed energy, step at the analysis threshold.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.special import erf  # noqa: F401  (kept for parity with sens_mc)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nbmodel as nb
import v32_common as C
import v32model as v

OUT = HERE / "mc_v32_input.npz"


def main():
    st = v.build_model_v32()
    E_MC = st["E_MC"]
    out = {"E_MC": E_MC}

    for tag in ("SiO2", "SiN"):
        cfg = C.MATS[tag]
        table = np.loadtxt(HERE / "rates_corrected" / cfg["corr"], delimiter=",")
        edm = np.arange(*cfg["edm"], 0.002)
        threshold = cfg["threshold"]
        bg = st["bg"][tag]
        s_tls = st[cfg["tls"]]
        leak = st["sigma_LEE_share"] ** 2 + st["sigma_LEE_single"] ** 2
        target = st[cfg["target"]]

        rate = np.empty(len(edm))
        rms = np.empty(len(edm))
        patch = np.empty(len(edm))
        B_plot = bg["Bkg_Total_plot"]
        for i, e in enumerate(edm):
            r = np.interp(e, table[:, 0] * 1e-3, table[:, 1])
            r *= 1 / 365 * 1e3  # per kg per day
            rate[i] = r
            s = (st["sigma_Fano"](e) ** 2 + s_tls**2 + leak) ** 0.5
            rms[i] = s
            pdf = np.exp(-0.5 * ((E_MC - e * 1e-3) / (s * 1e-3)) ** 2) / (
                s * 1e-3 * np.sqrt(2 * np.pi)
            )
            sig = r / 24 / 3600 * target * pdf
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                patch[i] = np.min(B_plot / sig)

        mask = E_MC * 1e3 > threshold
        effenergy = E_MC[mask][::10]
        exposure = bg["targetMass"] * (bg["exposure_time"] / 24 / 3600)

        out[f"{tag}_edm"] = edm
        out[f"{tag}_rate"] = rate
        out[f"{tag}_rms"] = rms
        out[f"{tag}_patch"] = patch
        out[f"{tag}_E_bkg"] = E_MC[mask]
        out[f"{tag}_P_bkg"] = bg["Bkg_Total"][mask]
        out[f"{tag}_effenergy"] = effenergy
        out[f"{tag}_ntot"] = np.array(bg["ntotalBkg"])
        out[f"{tag}_exposure"] = np.array(exposure)
        out[f"{tag}_threshold"] = np.array(threshold)
        out[f"{tag}_target"] = np.array(target)

        print(f"[{tag}] n_mass={len(edm)} threshold={threshold} eV "
              f"ntotalBkg={bg['ntotalBkg']} exposure={exposure:.6g} kg d "
              f"E_bkg points={mask.sum()} eff points={len(effenergy)}")

    np.savez(OUT, **out)
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

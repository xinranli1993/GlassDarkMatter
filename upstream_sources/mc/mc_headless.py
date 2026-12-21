"""Headless Yellin optimum-interval MC for the V3.2 background (numpy only).

Runs inside the darklim environment, which has numpy 1.26 and the compiled
``darklim.limit._upper`` extension but no scipy/matplotlib.  Everything
scipy-dependent is pre-computed by ``mc_prep_v32.py`` into
``mc_v32_input.npz``; this script rebuilds the Gaussian signal PDFs on the
fixed E_MC grid with numpy and calls ``darklim.limit.optimuminterval`` exactly
as ``sens_mc.py`` does (same seeds, same threshold patch for SiNx).

Usage
-----
    python mc_headless.py --timing
    python mc_headless.py --nreal-sio2 1000 --nreal-sin 300 --seed 20260707
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import darklim.limit as DARKLIM

HERE = Path(__file__).resolve().parent
SQRT2PI = np.sqrt(2 * np.pi)


class Lin:
    """interp1d(..., bounds_error=False, fill_value=0) replacement (numpy only)."""

    def __init__(self, x, y):
        self.x = np.asarray(x, float)
        self.y = np.asarray(y, float)

    def __call__(self, q):
        return np.interp(q, self.x, self.y, left=0.0, right=0.0)


def build_funcs(d, tag, mask_threshold=None):
    E_MC = d["E_MC"]
    edm = d[f"{tag}_edm"]
    rate = d[f"{tag}_rate"]
    rms = d[f"{tag}_rms"]
    threshold = float(d[f"{tag}_threshold"])
    out = []
    for e, r, s in zip(edm, rate, rms):
        pdf = np.exp(-0.5 * ((E_MC - e * 1e-3) / (s * 1e-3)) ** 2) / (s * 1e-3 * SQRT2PI)
        y = r * pdf
        if mask_threshold is not None:
            y = y * (E_MC > threshold * 1e-3)
        out.append(Lin(E_MC, y))
    return out


def run_mc(d, tag, nreal, seed, save_every=25, verbose=True):
    E_MC = d["E_MC"]
    edm = d[f"{tag}_edm"]
    threshold = float(d[f"{tag}_threshold"])
    ntot = int(d[f"{tag}_ntot"])
    exposure = float(d[f"{tag}_exposure"])
    E_bkg = d[f"{tag}_E_bkg"]
    P_bkg = d[f"{tag}_P_bkg"]
    effenergy = d[f"{tag}_effenergy"]
    patch = d[f"{tag}_patch"] if tag == "SiN" else None

    funcs = build_funcs(d, tag, mask_threshold=True)

    rand_digits = (np.random.default_rng([seed, 999999]).random(
        int(ntot + 10 * ntot**0.5)) - 0.5) * 0.1e-8
    if len(rand_digits) < int(ntot + 10 * ntot**0.5) + 10:
        rand_digits = np.concatenate(
            [rand_digits, (np.random.default_rng([seed, 999998]).random(50) - 0.5) * 0.1e-8]
        )

    sigma = np.full((nreal, len(edm)), np.nan)
    sigma_raw = np.full((nreal, len(edm)), np.nan)
    n_patch = 0
    t0 = time.time()
    for i in range(nreal):
        rng = np.random.default_rng([seed, i])
        nBkg = int(rng.poisson(ntot))
        bkg = rng.choice(E_bkg, nBkg, p=P_bkg) + rand_digits[:nBkg]
        sig, a, b = DARKLIM.optimuminterval(
            bkg, effenergy, np.ones(len(effenergy)), edm * 1e-3, exposure,
            tm="Si", cl=0.9, res=None, gauss_width=None, verbose=False,
            drdefunction=funcs, hard_threshold=threshold * 1e-3,
        )
        sigma[i] = sig
        sigma_raw[i] = sig
        if patch is not None:
            sel = a == threshold * 1e-3
            n_patch += int(np.count_nonzero(sel))
            sigma[i] = np.where(sel, patch, sig)
        if (i + 1) % 10 == 0 or i + 1 == nreal:
            el = time.time() - t0
            print(f"[{tag}] {i + 1:5d}/{nreal}  {el:7.1f}s  "
                  f"{el / (i + 1) * 1000:6.0f} ms/real  "
                  f"eta {el / (i + 1) * (nreal - i - 1) / 60:5.1f} min", flush=True)
        if (i + 1) % save_every == 0 or i + 1 == nreal:
            np.savez(
                HERE / f"mc_v32_{tag}.npz",
                sigma_abs=sigma[: i + 1], sigma_abs_raw=sigma_raw[: i + 1],
                edm=edm, seed=seed, done=i + 1, nreal=nreal, exposure=exposure,
                ntotalBkg=ntot, threshold=threshold, n_patch=n_patch,
            )
    elapsed = time.time() - t0
    if verbose:
        print(f"[{tag}] {nreal} realisations in {elapsed:.1f} s "
              f"({elapsed / nreal:.3f} s/real), threshold patches: {n_patch}")
    return dict(tag=tag, seconds=elapsed, nreal=nreal, ntotalBkg=ntot,
                n_patch=n_patch, exposure=exposure)


def ideal_curves(d, tag, seed=1):
    E_MC = d["E_MC"]
    edm = d[f"{tag}_edm"]
    funcs_full = build_funcs(d, tag, mask_threshold=None)
    effenergy = E_MC[E_MC * 1e3 > 0.05][::10]
    ones = np.ones(len(effenergy))
    out = {}
    for label, exposure in (("1ug", 1e-9 * 365), ("1mg", 1e-6 * 365)):
        sig, _, _ = DARKLIM.optimuminterval(
            [], effenergy, ones, edm * 1e-3, exposure,
            tm="Si", cl=0.9, res=None, gauss_width=None, verbose=False,
            drdefunction=funcs_full, hard_threshold=0.05e-3,
        )
        out[label] = sig
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(HERE / "mc_v32_input.npz"))
    ap.add_argument("--nreal-sio2", type=int, default=1000)
    ap.add_argument("--nreal-sin", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20260707)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--materials", default="SiO2,SiN")
    args = ap.parse_args(argv)

    t0 = time.time()
    d = np.load(args.input)
    tags = [t for t in args.materials.split(",") if t]
    meta = {"seed": args.seed, "materials": {}}
    for tag in tags:
        nreal = {"SiO2": args.nreal_sio2, "SiN": args.nreal_sin}[tag]
        if args.timing:
            nreal = 3
        print(f"[{tag}] E_bkg points {len(d[f'{tag}_E_bkg'])}, "
              f"ntotalBkg {int(d[f'{tag}_ntot'])}, "
              f"mass points {len(d[f'{tag}_edm'])}, nreal {nreal}", flush=True)
        res = run_mc(d, tag, nreal, args.seed)
        ideal = ideal_curves(d, tag)
        np.savez(
            HERE / f"mc_v32_{tag}.npz",
            sigma_abs=np.load(HERE / f"mc_v32_{tag}.npz")["sigma_abs"],
            edm=d[f"{tag}_edm"], seed=args.seed, done=nreal, nreal=nreal,
            exposure=res["exposure"], ntotalBkg=res["ntotalBkg"],
            threshold=float(d[f"{tag}_threshold"]), n_patch=res["n_patch"],
            nobkg_1ug=ideal["1ug"], nobkg_1mg=ideal["1mg"],
        )
        meta["materials"][tag] = res
    meta["total_seconds"] = time.time() - t0
    with open(HERE / "mc_v32_timing.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[done] {meta['total_seconds']:.1f} s")


if __name__ == "__main__":
    main()

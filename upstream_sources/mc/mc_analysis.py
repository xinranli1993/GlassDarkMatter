"""Collect the numbers for MC_REPORT.md from the finished MC runs.

Reads
    mc_mc_{SiO2,SiN}.npz                new run (thin-film corrected table)
    sensitivity_mc_{SiO2,SiN}.csv       kappa vs mass, median + percentiles
    sensitivity_{SiO2,SiN}_old_new.csv  previous pass: digitised published
                                        curve + rescaled estimate
    mc_regress_{SiO2,SiN}.npz           regression run (uncorrected table,
                                        100 realisations)
    mc_mc_timing.json                   seed / counts / wall time

Prints a markdown block; nothing is written.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIGMA0 = 1e-41
MASSPOINTS = (50, 100, 150, 200)

KAPPA_0 = np.array(
    [
        [2.56616e1, 5.37872e-11], [3.12685e1, 4.37306e-11], [3.57704e1, 3.81258e-11],
        [4.11136e1, 3.34052e-11], [4.58431e1, 2.97646e-11], [5.13101e1, 2.68650e-11],
        [5.57091e1, 2.46257e-11], [6.09891e1, 2.23127e-11], [6.57945e1, 2.09415e-11],
        [7.09558e1, 1.91387e-11], [7.60939e1, 1.80305e-11], [8.12854e1, 1.70358e-11],
        [8.60428e1, 1.56399e-11], [9.07992e1, 1.49898e-11], [9.60685e1, 1.41740e-11],
        [1.00867e2, 1.36774e-11], [1.05658e2, 1.31054e-11], [1.10823e2, 1.24375e-11],
        [1.15877e2, 1.19434e-11], [1.20789e2, 1.14379e-11], [1.25773e2, 1.10238e-11],
        [1.30756e2, 1.05543e-11], [1.35878e2, 1.02814e-11], [1.40819e2, 9.95000e-12],
        [1.45280e2, 9.43866e-12], [1.50415e2, 9.09523e-12], [1.55673e2, 8.84300e-12],
        [1.60656e2, 8.60937e-12], [1.65639e2, 8.27046e-12], [1.70623e2, 8.16048e-12],
        [1.75296e2, 8.05196e-12],
    ]
)


def kappa0(m_meV):
    """Same interpolation/extrapolation as notebook cell 72 (scipy interp1d)."""
    from scipy.interpolate import interp1d

    f = interp1d(KAPPA_0[:, 0], KAPPA_0[:, 1], bounds_error=False,
                 fill_value="extrapolate")
    return f(np.asarray(m_meV, float))


def kappa(sigma, m_meV):
    return kappa0(m_meV) * (np.asarray(sigma, float) / SIGMA0) ** 0.5


def on(m, y, x):
    return 10 ** np.interp(m, x, np.log10(y))


def median_ci(sigma, m_meV, nboot=400, seed=7):
    """Bootstrap 16/50/84 of the median kappa, plus the analytic SE of the median."""
    rng = np.random.default_rng(seed)
    n = len(sigma)
    idx = rng.integers(0, n, size=(nboot, n))
    med = np.median(sigma[idx], axis=1)
    k = np.atleast_1d(kappa(med, m_meV))
    per_real = np.atleast_1d(kappa(sigma, m_meV))
    se = 1.2533 * np.std(per_real, ddof=1) / np.sqrt(n)
    return np.percentile(k, [16, 50, 84]), se


def main():
    meta = json.loads((HERE / "mc_mc_timing.json").read_text())
    print("## meta")
    print(json.dumps(meta, indent=1))

    for tag, mat in (("SiO2", "SiO2"), ("SiN", "SiN")):
        new = np.loadtxt(HERE / f"sensitivity_mc_{tag}.csv", delimiter=",", skiprows=1)
        old = np.loadtxt(HERE / f"sensitivity_{tag}_old_new.csv", delimiter=",", skiprows=1)
        reg = np.loadtxt(HERE / f"sensitivity_regress_{tag}.csv", delimiter=",", skiprows=1)
        d = np.load(HERE / f"mc_mc_{tag}.npz")
        dr = np.load(HERE / f"mc_regress_{tag}.npz")

        m_new, k_new = new[:, 0], new[:, 1]
        m_old, k_old, k_scaled = old[:, 0], old[:, 1], old[:, 2]
        m_reg, k_reg = reg[:, 0], reg[:, 1]

        print(f"\n## {tag}  nreal new={int(d['nreal'])} (sigma_abs shape {d['sigma_abs'].shape}), "
              f"regress={int(dr['nreal'])}, ntotalBkg={int(d['ntotalBkg'])}, "
              f"threshold={float(d['threshold'])} eV, "
              f"mass range {m_new[0]:.1f}-{m_new[-1]:.1f} meV")
        print(f"   inf/nan in new sigma_abs: {np.count_nonzero(~np.isfinite(d['sigma_abs']))}")
        print(f"   cell-70 threshold patches: {int(d['n_patch'])}")
        print("\n| m [meV] | old (published) | prev. scaled | new MC | new/old | new/scaled | SE(median) |")
        print("|---|---|---|---|---|---|---|")
        for m in MASSPOINTS:
            if m > m_new[-1] + 0.5:
                print(f"| {m} | — | — | — | — | — | (curve ends at {m_new[-1]:.0f} meV) |")
                continue
            ko = on(m, k_old, m_old)
            ks = on(m, k_scaled, m_old)
            kn = on(m, k_new, m_new)
            # bootstrap at the nearest grid mass
            j = int(np.argmin(np.abs(m_new - m)))
            (lo, md, hi), se = median_ci(d["sigma_abs"][:, j], m_new[j])
            print(f"| {m} | {ko:.4e} | {ks:.4e} | {kn:.4e} | {kn/ko:.3f} "
                  f"| {kn/ks:.3f} | {100*se/md:.1f}% |")

        r = k_reg / on(m_reg, k_old, m_old)
        ok = np.isfinite(r)
        print(f"\n   regression (uncorrected table, {int(dr['nreal'])} real): "
              f"median/published = {np.mean(r[ok]):.3f} (min {np.min(r[ok]):.3f}, "
              f"max {np.max(r[ok]):.3f}); at 50/100/150: "
              + " ".join(f"{x:.3f}" for x in
                         [on(m, r, m_reg) for m in (50, 100, 150)]))
        ru = new[:, 6] / on(m_new, old[:, 4], m_old)
        print(f"   1ug no-bkg new/published: min {np.nanmin(ru):.4f} max {np.nanmax(ru):.4f}")
        print(f"   1ug/1mg no-bkg ratio (should be sqrt(1000)=31.62): "
              f"{np.nanmedian(new[:, 6] / new[:, 7]):.3f}")
        print(f"   p30/p70 inner band width at 100 meV: "
              f"{on(100, new[:, 4], m_new) / on(100, new[:, 2], m_new):.3f} / "
              f"{on(100, new[:, 3], m_new) / on(100, new[:, 2], m_new):.3f}")


if __name__ == "__main__":
    main()

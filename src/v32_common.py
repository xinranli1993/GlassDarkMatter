"""Constants shared by the V3.2 sensitivity scripts (no darklim/scipy import)."""

import numpy as np

SIGMA0 = 1e-41  # cm^2, darklim reference cross section

# kappa_0(m_A') from notebook cell 51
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

MATS = {
    "SiO2": dict(
        label=r"SiO$_2$",
        color_index=0,
        edm=(0.04, 0.176),
        threshold=0.05,
        nreal=1000,
        corr="a_SiO2_corrected.csv",
        tls="sigma_TLS",
        target="targetMass",
        expo="exposure_time",
    ),
    "SiN": dict(
        label=r"SiN$_x$",
        color_index=2,
        edm=(0.04, 0.202),
        threshold=0.05,
        nreal=300,
        corr="a_SiN_corrected.csv",
        tls="sigma_TLS2",
        target="targetMass2",
        expo="exposure_time2",
    ),
}


def kappa0(m_meV):
    """Notebook cell 72 interpolation (linear, extrapolating)."""
    m = np.asarray(m_meV, float)
    xp = KAPPA_0[:, 0]
    fp = KAPPA_0[:, 1]
    y = np.interp(m, xp, fp)
    lo = m < xp[0]
    hi = m > xp[-1]
    y = np.where(lo, fp[0] + (fp[1] - fp[0]) / (xp[1] - xp[0]) * (m - xp[0]), y)
    y = np.where(hi, fp[-1] + (fp[-1] - fp[-2]) / (xp[-1] - xp[-2]) * (m - xp[-1]), y)
    return y


def kappa(sigma, m_meV):
    return kappa0(m_meV) * (np.asarray(sigma, float) / SIGMA0) ** 0.5

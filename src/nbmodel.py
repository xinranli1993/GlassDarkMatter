"""Reproduce the notebook state needed for the two event-rate figures.

This module re-implements, cell by cell, the parts of
``main v5.ipynb`` that feed ``BkgAndSignal.pdf`` and ``Sensitivity.pdf``:

  * units           -> natural_units_GeV.py (imported verbatim)
  * material table  -> cells 1 and 26
  * TLS occupancy   -> cells 15/16/17, 37/38/40  (cached .npz grids are reused)
  * P_Delta_V / delta_0_fromV / tau_inv / P_E_t -> cells 14, 21, 22
  * P_E_week/month/year  -> cells 24 and 42
  * resolution + LEE backgrounds -> cell 45
  * total backgrounds   -> cell 46
  * signal rate tables  -> rates/*.csv (reused, not regenerated)

Nothing here writes to the read-only source trees.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "data" / "background_model"
sys.path.insert(0, str(SRC))

from natural_units_GeV import (  # noqa: E402  (unit definitions, pure numpy)
    Angstrom,
    GeV,
    Hz,
    Joule,
    Kelvin,
    MeV,
    Mpc,
    Watt,
    alpha_EM,
    barn,
    cm,
    eV,
    gram,
    hour,
    keV,
    kg,
    meV,
    meter,
    mm,
    second,
    year,
)

# --------------------------------------------------------------------------
# material parameters (cells 1 and 26)
# --------------------------------------------------------------------------
SiO2 = {
    "gamma_L": 2.24 * eV,
    "gamma_T": 1.73 * eV,
    "v_L": 5.8e3 * meter / second,
    "v_T": 3.75e3 * meter / second,
    "rho": 2.2e3 * kg / meter**3,
    "Omega0": 12 * Kelvin,
    "V0": 0 * eV,
    "sigma": 0.445e3 * Kelvin,
    "P_bar": 0.16 * 10**45 / (Joule * meter**3),
    "Tg": 1500 * Kelvin,
}

Si3N4 = {
    "gamma_L": 5.6 * eV,
    "gamma_T": 5.6 * eV,
    "v_L": 11.17e3 * meter / second,
    "v_T": (11.17 / 2) * 1e3 * meter / second,
    "rho": 3.18e3 * kg / meter**3,
    "Omega0": 130 * Kelvin,
    "V0": 3.05e4 * Kelvin,
    "sigma": 7.5e3 * Kelvin,
    "P_bar": 0.39 * 10**45 / (Joule * meter**3),
    "Tg": 1220 * Kelvin,
}

# --------------------------------------------------------------------------
# grid (cells 15, 41)
# --------------------------------------------------------------------------
logw_grid = np.arange(-6.0, 0.0, 0.1)
E_grid = 10.0**logw_grid * eV
V = np.logspace(np.log10(1e-6 * eV), np.log10(1 * eV), 1000)


# --------------------------------------------------------------------------
# TLS model (cells 14, 21, 22)
# --------------------------------------------------------------------------
def P_Delta_V(material, V):
    P = material["P_bar"]
    Omega0 = material["Omega0"]
    V0 = material["V0"]
    sigma = material["sigma"]
    return (2 * P) / Omega0 * np.exp(-((V - V0) ** 2) / (2 * sigma**2))


def delta_0_fromV(material, V, E_phonon=0):
    Omega0 = material["Omega0"]
    V = np.atleast_1d(V)
    E_phonon = np.atleast_1d(E_phonon)
    dVE = V[:, None]
    Lambda = np.where(dVE > 0.0, 2.0 * dVE / Omega0, 0.0)
    return (Omega0 / np.pi) * (
        np.sqrt(Lambda + 1.0) + np.sqrt(Lambda)
    ) * np.exp(-np.sqrt(Lambda**2 + Lambda))


def tau_inv(material, E, V):
    Delta0 = delta_0_fromV(material, V, E)
    rho = material["rho"]
    sum_term = (material["gamma_L"] ** 2 / material["v_L"] ** 5) + 2 * (
        material["gamma_T"] ** 2 / material["v_T"] ** 5
    )
    E = np.atleast_1d(E)[None, :]
    return sum_term * (E * Delta0**2) / (2.0 * np.pi * rho)


def trapz(y, x, axis=-1):
    fn = getattr(np, "trapezoid", None) or np.trapz
    return fn(y, x, axis=axis)


def P_E_t(material, E, V, t, relic_interp_func):
    Vg, Eg = np.meshgrid(V, E, indexing="ij")
    points = np.stack([Vg.ravel(), Eg.ravel()], axis=-1)
    relic = relic_interp_func(points).reshape(Vg.shape)
    relic = np.nan_to_num(relic, nan=0.0)
    P = P_Delta_V(material, V)
    integrand = (
        P[:, None] * relic * tau_inv(material, E, V) * np.exp(-t * tau_inv(material, E, V))
    )
    return trapz(integrand, V, axis=0)


def load_interpolator(npz_name, key):
    from scipy.interpolate import RegularGridInterpolator

    data = np.load(SRC / npz_name, allow_pickle=True)
    grid = data[key]
    V_grid = data["V_grid"]
    E_grid_ = data["E_grid"]
    return RegularGridInterpolator(
        (V_grid, E_grid_), grid, method="linear", bounds_error=False, fill_value=1
    )


# --------------------------------------------------------------------------
# detector / rates (cells 24, 42, 45, 46)
# --------------------------------------------------------------------------
def build_state():
    st = {}

    # cell 24: 1 ug of SiO2 sets the "detector_volume" used by P_E_t prefactor
    dv_1ug = 1e-6 * gram / SiO2["rho"]
    prefactor = dv_1ug * 1e-3 * second

    relic_sio2 = load_interpolator("relic_sio2_grid.npz", "relicSiO2")
    P_E_week = P_E_t(SiO2, E_grid, V, year / 52, relic_sio2) * prefactor
    P_E_month = P_E_t(SiO2, E_grid, V, year / 12, relic_sio2) * prefactor
    P_E_year = P_E_t(SiO2, E_grid, V, year, relic_sio2) * prefactor

    # cell 42: cell 35 reset detector_volume to the volume of 1 ug of Si3N4
    dv_1ug_sin = 1e-6 * gram / Si3N4["rho"]
    prefactor42 = dv_1ug_sin * 1e-3 * second
    relic_sin = load_interpolator("relic_si3n4_grid.npz", "relicSi3N4")
    P_E_week2 = P_E_t(Si3N4, E_grid, V, year / 52, relic_sin) * prefactor42
    P_E_month2 = P_E_t(Si3N4, E_grid, V, year / 12, relic_sin) * prefactor42
    P_E_year2 = P_E_t(Si3N4, E_grid, V, year, relic_sin) * prefactor42

    # cell 45: the actual fiducial volume
    tau_signal = 1e-3
    n_channel = 20
    detector_volume = 1 * mm * mm * 0.002 * mm
    m_SiO2 = detector_volume * SiO2["rho"]
    m_SiNx = detector_volume * Si3N4["rho"]

    P_E_SiO2 = (
        np.array([P_E_week * eV, P_E_month * eV, P_E_year * eV])
        * m_SiO2
        / gram
        / n_channel
        * 1e3
    )
    P_E_SiNx = (
        np.array([P_E_week2 * eV, P_E_month2 * eV, P_E_year2 * eV])
        * m_SiNx
        / gram
        / n_channel
        * 1e3
    )
    sigma_TLS_SiO2 = [
        trapz(P_E_i * (E_grid / eV) ** 2 * tau_signal, E_grid / eV) ** 0.5
        for P_E_i in P_E_SiO2
    ]
    sigma_TLS_SiNx = [
        trapz(P_E_i * (E_grid / eV) ** 2 * tau_signal, E_grid / eV) ** 0.5
        for P_E_i in P_E_SiNx
    ]

    E2avg_over_Eavg = 0.68e-3
    noise_power = 6.24e3 / 100 / mm**3 * detector_volume / n_channel
    sigma_LEE_share = (noise_power * E2avg_over_Eavg * tau_signal) ** 0.5

    sensor_area = 0.1 * 0.025 * 2 * n_channel
    noise_power_film = 6.24e3 / 1.6 * sensor_area / n_channel
    sigma_LEE_single = (noise_power_film * E2avg_over_Eavg * tau_signal) ** 0.5

    sigma_Fano = lambda e: (e * 0.5 / 0.36e-3) ** 0.5 * 0.36e-3 * 2  # eV

    st.update(
        dict(
            E_grid=E_grid,
            V=V,
            P_E_week=P_E_week,
            P_E_month=P_E_month,
            P_E_year=P_E_year,
            P_E_week2=P_E_week2,
            P_E_month2=P_E_month2,
            P_E_year2=P_E_year2,
            P_E_SiO2=P_E_SiO2,
            P_E_SiNx=P_E_SiNx,
            sigma_TLS_SiO2=sigma_TLS_SiO2,
            sigma_TLS_SiNx=sigma_TLS_SiNx,
            sigma_TLS=sigma_TLS_SiO2[2],
            sigma_TLS2=sigma_TLS_SiNx[2],
            sigma_LEE_share=sigma_LEE_share,
            sigma_LEE_single=sigma_LEE_single,
            sigma_Fano=sigma_Fano,
            tau_signal=tau_signal,
            n_channel=n_channel,
            detector_volume=detector_volume,
            m_SiO2=m_SiO2,
            m_SiNx=m_SiNx,
            targetMass=detector_volume / mm**3 * (SiO2["rho"] / gram * mm**3) * 1e-3,
            targetMass2=detector_volume / mm**3 * (Si3N4["rho"] / gram * mm**3) * 1e-3,
        )
    )
    return st


# --------------------------------------------------------------------------
# backgrounds (cell 46)
# --------------------------------------------------------------------------
def build_backgrounds(st):
    E_plot_eV = st["E_grid"] / eV
    E_MC = np.arange(1e-3 * 1e-3, 0.3e-3, 0.1e-8)

    threshold = 0.05
    threshold2 = 0.08
    targetMass = st["targetMass"]
    targetMass2 = st["targetMass2"]
    exposure_time = 365 * 3600 * 24 * 1e-9 / targetMass
    exposure_time2 = 365 * 3600 * 24 * 1e-9 / targetMass2

    Bkg_TLS2 = st["P_E_year2"] * eV * st["m_SiNx"] / 1e-6 / gram * 1e3
    Bkg_TLS = st["P_E_year"] * eV * st["m_SiO2"] / 1e-6 / gram * 1e3

    E0 = 0.62e-3
    Delta_Al = 0.36e-3
    Bkg_LEE_bulk = (E_plot_eV / E0) ** -5 * (E_plot_eV > Delta_Al)
    P_LEE_bulk = trapz(Bkg_LEE_bulk * E_plot_eV, E_plot_eV)
    noise_power = 6.24e3 * st["detector_volume"] / 100 / mm**3
    Bkg_LEE_bulk *= 1 / P_LEE_bulk * noise_power

    Bkg_LEE_film = (E_plot_eV / E0) ** -5 * (E_plot_eV > Delta_Al)
    P_LEE_film = trapz(Bkg_LEE_film * E_plot_eV, E_plot_eV)
    noise_power_film = 6.24e3 / 1.6 * 0.1 * 0.025 * 2 * st["n_channel"]
    Bkg_LEE_film *= 1 / P_LEE_film * noise_power_film

    rms = (
        st["sigma_Fano"](0.05) ** 2
        + st["sigma_TLS"] ** 2
        + st["sigma_LEE_share"] ** 2
        + st["sigma_LEE_single"] ** 2
    ) ** 0.5
    import scipy.special

    rejection = (1 - 0.998 * scipy.special.erf((E_plot_eV - 5 * rms) / rms)) / 1.998

    out = {}
    for tag, sigma_tls, thr, exp_t, target in (
        ("SiO2", st["sigma_TLS"], threshold, exposure_time, targetMass),
        ("SiN", st["sigma_TLS2"], threshold2, exposure_time2, targetMass2),
    ):
        tls = Bkg_TLS if tag == "SiO2" else Bkg_TLS2
        tls = np.array(tls, dtype=float)
        tls[np.isnan(tls)] = 1e-30
        tls[tls <= 1e-30] = 1e-30
        # the notebook emits "divide by zero encountered in log" here; the
        # non-positive entries are then mapped to exp(-30) exactly as in cell 46
        with np.errstate(divide="ignore"):
            log_shared = np.log(Bkg_LEE_bulk + Bkg_LEE_film * rejection)
            log_tls = np.log(tls)
        B = np.exp(np.interp(E_MC * 1e3, E_plot_eV, log_shared)) + np.exp(
            np.interp(E_MC * 1e3, st["E_grid"] / eV, log_tls, right=-30)
        )
        B[np.isnan(B)] = 1e-30
        B_plot = np.array(B, copy=True)
        mask = E_MC * 1e3 > thr
        ntot = int(trapz(B_plot[mask], E_MC[mask] * 1e3) * exp_t)
        B /= np.sum(B[mask])
        out[tag] = dict(
            Bkg_Total=B,
            Bkg_Total_plot=B_plot,
            ntotalBkg=ntot,
            E_MC=E_MC,
            threshold=thr,
            exposure_time=exp_t,
            targetMass=target,
            rms=rms,
            rejection=rejection,
            Bkg_LEE_bulk=Bkg_LEE_bulk,
            Bkg_LEE_film=Bkg_LEE_film,
            Bkg_TLS=tls,
        )

    st["bg"] = out
    st.update(
        E_plot_eV=E_plot_eV,
        E_MC=E_MC,
        threshold=threshold,
        threshold2=threshold2,
        exposure_time=exposure_time,
        exposure_time2=exposure_time2,
        rms=rms,
        rejection=rejection,
        Bkg_LEE_bulk=Bkg_LEE_bulk,
        Bkg_LEE_film=Bkg_LEE_film,
    )
    return st


# --------------------------------------------------------------------------
# signal tables
# --------------------------------------------------------------------------
def load_rates():
    rates = {}
    for mat in ("a_GaAs", "a_SiN", "a_SiO2"):
        rates[mat] = np.loadtxt(SRC / "rates" / f"{mat}.csv", delimiter=",")
    return rates


def signal_spectrum(rate_table, energy_eV, st, tag):
    """Notebook's BkgAndSignal conversion: photons/g/yr -> photons/eV/s in fiducial volume."""
    if tag == "SiO2":
        rho = SiO2["rho"] / gram * mm**3
        sigma = (
            st["sigma_Fano"](energy_eV) ** 2
            + st["sigma_TLS"] ** 2
            + st["sigma_LEE_share"] ** 2
            + st["sigma_LEE_single"] ** 2
        ) ** 0.5
    else:
        rho = Si3N4["rho"] / gram * mm**3
        sigma = (
            st["sigma_Fano"](energy_eV) ** 2
            + st["sigma_TLS2"] ** 2
            + st["sigma_LEE_share"] ** 2
            + st["sigma_LEE_single"] ** 2
        ) ** 0.5
    yeartos = 365 * 24 * 3600
    vol_mm3 = st["detector_volume"] / mm**3
    return rate_table[:, 1] / yeartos * vol_mm3 * rho / sigma

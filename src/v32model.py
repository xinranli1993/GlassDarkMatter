"""V3.2 model: replace the notebook freeze-out TLS background by Wu--Yu.

The notebook's TLS background (``P_E_year`` / ``P_E_year2`` in ``nbmodel``) is
replaced by the one-year Wu--Yu spectra in

    code_src/tls_v31/amorphous-phonon-detector/output/tls_wu_yu_preview/

The new fiducial rate (last CSV column, events/eV/s in the 2e6 um^3 fiducial,
i.e. 4.40 ug SiO2 / 6.36 ug Si3N4) is numerically the same quantity as the
notebook's ``Bkg_TLS`` array, so ``build_backgrounds_v32`` is a line-by-line
copy of ``nbmodel.build_backgrounds`` with the TLS array (and its energy grid)
passed in instead of being computed from ``P_E_year``.

Only the TLS piece changes; LEE, thresholds, exposures, signal tables and the
thin-film correction are untouched.
"""

from pathlib import Path

import numpy as np

import nbmodel as nb

HERE = Path(__file__).resolve().parent
TLS_DIR = HERE.parent / "data" / "tls_wu_yu"
CSV = TLS_DIR / "tls_one_year_fiducial_rates.csv"

TAGS = ("SiO2", "SiN")
NPZ = {"SiO2": TLS_DIR / "relic_sio2_wu_yu.npz", "SiN": TLS_DIR / "relic_si3n4_wu_yu.npz"}
CSV_NAME = {"SiO2": "SiO2", "SiN": "Si3N4"}
N_CHANNEL = 20
TAU_SIGNAL = 1e-3

# numpy 1.26 (the V3.2 environment) has no np.trapezoid; numpy >= 2.0 has no np.trapz
if hasattr(np, "trapezoid"):
    _trapz = np.trapezoid
else:  # numpy < 2.0
    _trapz = np.trapz


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_csv():
    """One-year fiducial spectra: tag -> (E_eV, events/eV/s over the fiducial)."""
    rows = np.genfromtxt(CSV, delimiter=",", names=True, dtype=None, encoding="utf-8")
    out = {}
    for tag in TAGS:
        m = rows["material"] == CSV_NAME[tag]
        e = np.asarray(rows["energy_eV"][m], float)
        r = np.asarray(rows["rate_events_per_eV_s_fiducial"][m], float)
        mass = np.asarray(rows["fiducial_mass_ug"][m], float)
        order = np.argsort(e)
        out[tag] = dict(E=e[order], rate=r[order], mass_ug=float(np.unique(mass)[0]))
    return out


def load_npz(tag):
    """All three waiting times: E_eV, rates (week, month, year) events/eV/s/fiducial."""
    z = np.load(NPZ[tag])
    E = np.asarray(z["E_grid"], float) * 1e9  # npz grid is in GeV
    rates = np.asarray(z["rates"], float)  # events/(eV ms ug), rows week/month/year
    # fiducial mass from the CSV (4.40 / 6.36 ug)
    mass = load_csv()[tag]["mass_ug"]
    return E, rates * 1e3 * mass


def sigma_tls(rate_s, E_eV, n_channel=N_CHANNEL, tau=TAU_SIGNAL, physical=True):
    """TLS shot noise, sqrt(int rate/N E^2 tau dE) [eV].

    ``physical=True`` uses the fiducial rate / N_channels, i.e. the shot noise
    of the actual per-channel event rate (the paper's eq. for sigma_ph).
    ``physical=False`` reproduces the notebook's ``P_E_SiO2`` prefactor, which
    carries an extra 1e-6 (mass in grams instead of number of micrograms), so
    those values are 1e-3 of the physical ones.
    """
    factor = 1.0 if physical else 1e-6
    return float(np.sqrt(_trapz(rate_s * factor / n_channel * E_eV**2 * tau, E_eV)))


# ---------------------------------------------------------------------------
# state + backgrounds
# ---------------------------------------------------------------------------
def build_state_v32():
    """``nbmodel`` state with sigma_TLS / sigma_TLS2 from the Wu--Yu spectra."""
    st = nb.build_state()
    tls = load_csv()
    E_npz, rates_npz = {}, {}
    sig_lists = {}
    for tag in TAGS:
        E_npz[tag], rates_npz[tag] = load_npz(tag)
        # consistency: npz year row must reproduce the CSV
        sig_lists[tag] = [sigma_tls(r, E_npz[tag]) for r in rates_npz[tag]]

    st["E_tls_v32"] = E_npz
    st["tls_rate_v32"] = {tag: tls[tag]["rate"] for tag in TAGS}
    st["tls_rate_all_v32"] = rates_npz
    st["sigma_TLS_SiO2_v32"] = sig_lists["SiO2"]
    st["sigma_TLS_SiNx_v32"] = sig_lists["SiN"]
    # same integrals with the notebook's 1e-6 prefactor (for like-for-like
    # comparison with the values stored in the published figure)
    st["sigma_TLS_SiO2_v32_notebook"] = [
        sigma_tls(r, E_npz["SiO2"], physical=False) for r in rates_npz["SiO2"]
    ]
    st["sigma_TLS_SiNx_v32_notebook"] = [
        sigma_tls(r, E_npz["SiN"], physical=False) for r in rates_npz["SiN"]
    ]
    st["sigma_TLS_SiO2_old"] = st["sigma_TLS_SiO2"]
    st["sigma_TLS_SiNx_old"] = st["sigma_TLS_SiNx"]
    st["sigma_TLS"] = sig_lists["SiO2"][2]
    st["sigma_TLS2"] = sig_lists["SiN"][2]
    return st


def build_backgrounds_v32(st):
    """Copy of nbmodel.build_backgrounds with the Wu--Yu TLS arrays."""
    E_plot_eV = st["E_grid"] / nb.eV
    E_MC = np.arange(1e-3 * 1e-3, 0.3e-3, 0.1e-8)

    threshold = 0.05
    threshold2 = 0.05
    targetMass = st["targetMass"]
    targetMass2 = st["targetMass2"]
    exposure_time = 365 * 3600 * 24 * 1e-9 / targetMass
    exposure_time2 = 365 * 3600 * 24 * 1e-9 / targetMass2

    E0 = 0.62e-3
    Delta_Al = 0.36e-3
    Bkg_LEE_bulk = (E_plot_eV / E0) ** -5 * (E_plot_eV > Delta_Al)
    P_LEE_bulk = _trapz(Bkg_LEE_bulk * E_plot_eV, E_plot_eV)
    noise_power = 6.24e3 * st["detector_volume"] / 100 / nb.mm**3
    Bkg_LEE_bulk *= 1 / P_LEE_bulk * noise_power

    Bkg_LEE_film = (E_plot_eV / E0) ** -5 * (E_plot_eV > Delta_Al)
    P_LEE_film = _trapz(Bkg_LEE_film * E_plot_eV, E_plot_eV)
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
        E_tls = st["E_tls_v32"][tag]
        tls = np.array(st["tls_rate_v32"][tag], dtype=float)
        tls[np.isnan(tls)] = 1e-30
        tls[tls <= 1e-30] = 1e-30
        with np.errstate(divide="ignore"):
            log_shared = np.log(Bkg_LEE_bulk + Bkg_LEE_film * rejection)
            log_tls = np.log(tls)
        B = np.exp(np.interp(E_MC * 1e3, E_plot_eV, log_shared)) + np.exp(
            np.interp(E_MC * 1e3, E_tls, log_tls, right=-30)
        )
        B[np.isnan(B)] = 1e-30
        B_plot = np.array(B, copy=True)
        mask = E_MC * 1e3 > thr
        ntot = int(_trapz(B_plot[mask], E_MC[mask] * 1e3) * exp_t)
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
            E_TLS=E_tls,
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


def build_model_v32():
    return build_backgrounds_v32(build_state_v32())


if __name__ == "__main__":
    st = build_model_v32()
    for tag in TAGS:
        old = st["sigma_TLS"] if tag == "SiO2" else st["sigma_TLS2"]
        print(tag, "sigma_TLS old", old, "new", st[f"sigma_TLS_{'SiO2' if tag == 'SiO2' else 'SiNx'}_v32"])
    print("rms", st["rms"])

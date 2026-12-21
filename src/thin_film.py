"""Thin-film correction factor R_film/R_bulk for dark-photon absorption.

Mirrors code_src/thin_film/thin_film_plot/plot_thin_film_correction.py
exactly: same dielectric tables, same shape-preserving PCHIP interpolation,
same Gauss-Legendre 64-node quadrature, same HBAR_C, same default thickness
d = 2 um.  Only the presentation is different: this module exposes
``ratio(energy_meV, material)`` for use in the event-rate pipeline.
"""

from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

# --- constants copied verbatim from plot_thin_film_correction.py ---
HBAR_C = 197.3269804593          # meV * um
H_MEV_PER_THZ = 4.135667696923859  # meV per THz (4.14 used for the a-SiN table)
DEFAULT_THICKNESS = 2.0           # um

# (label, data folder, filename suffix, meV per table-energy-unit)
MATERIALS = {
    "a-SiO2": (r"a-SiO$_2$", "a-SiO2", "meV", 1.0),
    "a-SiN": (r"a-SiN$_x$", "a-SiN", "extended", 4.14),
}

_HERE = Path(__file__).resolve().parent
_DEFAULT_DATA = _HERE.parent / "data" / "dielectric"

_DATA = Path(_DEFAULT_DATA)


def set_data_dir(path):
    """Override the location of the Data/ directory (a-SiO2, a-SiN)."""
    global _DATA
    _DATA = Path(path)


def optical_data(material):
    """Return PCHIP interpolators (eps1, eps2) on their native energy grids."""
    _, folder, suffix, scale = MATERIALS[material]
    components = []
    for part in (1, 2):
        energy, value = np.loadtxt(
            _DATA / folder / f"eps{part}_{suffix}.csv", delimiter=",", unpack=True
        )
        components.append(PchipInterpolator(energy * scale, value, extrapolate=False))
    return components


def film_over_bulk(energy, epsilon, thickness=DEFAULT_THICKNESS):
    """Appendix slab integral, Gauss-Legendre 64 nodes (exact same form)."""
    n = np.sqrt(np.asarray(epsilon, dtype=complex))
    phase = n * np.asarray(energy) * thickness / HBAR_C
    nodes, weights = np.polynomial.legendre.leggauss(64)
    # x = (z + d/2)/d
    x = (nodes + 1) / 2
    reflected = (n - 1) / (n + 1) * np.exp(1j * phase)
    amplitude = (n - 1) / (1 - reflected)
    field = 1 + amplitude[..., None] * (
        np.exp(1j * phase[..., None] * x) + np.exp(1j * phase[..., None] * (1 - x))
    )
    return (1 + 2 * (np.abs(field) ** 2 @ (weights / 2))) / 3


def epsilon(energy, material):
    real, imag = optical_data(material)
    return real(energy) + 1j * imag(energy)


def ratio(energy_meV, material, thickness=DEFAULT_THICKNESS):
    """R_film/R_bulk at ``energy_meV`` (scalar or array) for ``material``.

    Outside the measured dielectric range the PCHIP interpolators return NaN
    with ``extrapolate=False``; we therefore raise instead of silently
    returning NaN, so the caller can decide how to extrapolate.
    """
    energy = np.atleast_1d(np.asarray(energy_meV, dtype=float))
    eps = epsilon(energy, material)
    if np.any(~np.isfinite(eps)):
        bad = energy[~np.isfinite(eps)]
        raise ValueError(
            f"{material}: dielectric data not available at {bad} meV "
            f"(valid range is the intersection of the eps1/eps2 tables)"
        )
    out = film_over_bulk(energy, eps, thickness)
    return out if out.size > 1 else float(out[0])


def band(material):
    """Energy range over which both eps components are available."""
    real, imag = optical_data(material)
    return max(50.0, real.x[0], imag.x[0]), min(200.0, real.x[-1], imag.x[-1])


def data_band(material):
    """Full energy range over which the dielectric tables are defined (meV)."""
    real, imag = optical_data(material)
    return max(real.x[0], imag.x[0]), min(real.x[-1], imag.x[-1])


def ratio_array(energy_meV, material, outside=1.0, thickness=DEFAULT_THICKNESS):
    """Ratio on an array, with ``outside`` where the dielectric data are absent.

    ``plot_thin_film_correction.py`` restricts the *plotted* band to 50-200 meV,
    but both dielectric tables extend further.  For the event-rate figures we
    use every energy where the tables are defined and leave the factor equal to
    ``outside`` beyond them, so the signal curve has no artificial step at the
    50 meV edge of the plotting window.
    """
    energy = np.atleast_1d(np.asarray(energy_meV, dtype=float))
    lo, hi = data_band(material)
    out = np.full(energy.shape, float(outside))
    mask = (energy >= lo) & (energy <= hi)
    if mask.any():
        out[mask] = film_over_bulk(energy[mask], epsilon(energy[mask], material), thickness)
    return out


if __name__ == "__main__":
    energy = [50, 60, 75, 100, 125, 150, 175, 200]
    for mat in MATERIALS:
        lo, hi = data_band(mat)
        print(f"\n{mat}: dielectric tables cover {lo:.2f}-{hi:.2f} meV "
              f"(plot band {band(mat)[0]:.0f}-{band(mat)[1]:.1f} meV)")
        for e in energy:
            if lo <= e <= hi:
                print(f"  {e:5.0f} meV   R_film/R_bulk = {ratio(e, mat):9.4f}")
            else:
                print(f"  {e:5.0f} meV   R_film/R_bulk =   n/a   (outside table)")

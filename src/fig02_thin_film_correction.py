"""Plot the dark-photon absorption ratio for a freestanding glass film.

Run with Python, NumPy, SciPy and Matplotlib. The portable ZIP includes the
dielectric tables in Data/ alongside this script. Use --data to override this
location. Re(epsilon) and Im(epsilon) use the same
shape-preserving interpolation and frequency units as plot_projections.py.
The square figure uses the width, fonts, colors and resolution from matplotlibrc.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter
from scipy.interpolate import PchipInterpolator


HBAR_C = 197.3269804593  # meV µm
H_MEV_PER_THZ = 4.135667696923859  # E [meV] = h * frequency [THz]
BAND_MEV = (50.0, 200.0)
MATERIALS = (
    (r"a-SiO$_2$", "a-SiO2", "meV", 1.0),
    (r"a-SiN$_x$", "a-SiN", "extended", 4.14),
)


def optical_data(directory, suffix, meV_per_unit):
    """Load the two permittivity components on their individual energy grids."""
    components = []
    for part in (1, 2):
        energy, value = np.loadtxt(
            directory / f"eps{part}_{suffix}.csv", delimiter=",", unpack=True
        )
        components.append(PchipInterpolator(energy * meV_per_unit, value, extrapolate=False))
    return components


def film_over_bulk(energy, epsilon, thickness):
    """Evaluate the appendix's slab integral using Gauss–Legendre quadrature."""
    n = np.sqrt(np.asarray(epsilon, dtype=complex))
    phase = n * np.asarray(energy) * thickness / HBAR_C
    nodes, weights = np.polynomial.legendre.leggauss(64)
    # x=(z+d/2)/d. This form of the cosine solution uses decaying exponentials.
    x = (nodes + 1) / 2
    reflected = (n - 1) / (n + 1) * np.exp(1j * phase)
    amplitude = (n - 1) / (1 - reflected)
    field = 1 + amplitude[..., None] * (
        np.exp(1j * phase[..., None] * x) + np.exp(1j * phase[..., None] * (1 - x))
    )
    return (1 + 2 * (np.abs(field)**2 @ (weights / 2))) / 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    local_data = Path(__file__).resolve().parent / "Data"
    default_data = local_data if local_data.is_dir() else Path.home() / "Code/2025/Glasses/Data"
    parser.add_argument("--data", type=Path, default=default_data,
                        help="directory containing the a-SiO2 and a-SiN tables")
    parser.add_argument("--thickness", type=float, default=2.0, help="film thickness in µm")
    parser.add_argument("--output", type=Path, default=Path("thin_film_correction"),
                        help="output filename stem for PDF and PNG")
    args = parser.parse_args()
    if args.thickness <= 0:
        parser.error("--thickness must be positive")

    side = plt.rcParams["figure.figsize"][0]
    fig, ax = plt.subplots(figsize=(side, side), layout="constrained")
    ax.set_box_aspect(1)
    ax.axhline(1, color="0.55", linestyle=":", zorder=0)
    for label, folder, suffix, scale in MATERIALS:
        real, imag = optical_data(args.data / folder, suffix, scale)
        low = max(BAND_MEV[0], real.x[0], imag.x[0])
        high = min(BAND_MEV[1], real.x[-1], imag.x[-1])
        energy = np.unique(np.concatenate((np.linspace(low, high, 4001),
                                            real.x, imag.x)))
        energy = energy[(energy >= low) & (energy <= high)]
        epsilon = real(energy) + 1j * imag(energy)
        ratio = film_over_bulk(energy, epsilon, args.thickness)
        ax.plot(energy, ratio, label=label)

    ax.set(xlim=BAND_MEV, yscale="log", xlabel=r"$m_{A'}c^2$ [meV]",
           ylabel=r"$R_{\mathrm{film}}/R_{\mathrm{bulk}}$")
    ax.set_xticks(np.arange(50, 201, 25))
    frequency_axis = ax.secondary_xaxis(
        "top", functions=(lambda energy: energy / H_MEV_PER_THZ,
                          lambda frequency: frequency * H_MEV_PER_THZ)
    )
    frequency_axis.set_xlabel("Frequency [THz]")
    frequency_axis.set_xticks(np.arange(15, 46, 5))
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(frameon=False, loc="upper right", fontsize="small",
              handlelength=1.7, labelspacing=0.18)
    fig.savefig(args.output.with_suffix(".pdf"))
    fig.savefig(args.output.with_suffix(".png"))
    plt.close(fig)


if __name__ == "__main__":
    main()

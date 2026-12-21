"""TLS material model and spectra, sharing the Wu--Yu midpoint barrier V.

The material parameters and zero-temperature tunneling formula are those
already used in main.ipynb. Rates normalized per microgram use each
material's own density.
"""
import numpy as np
from natural_units_GeV import *

SiO2 = {
    "gamma_L": 2.24 * eV, #deformation potential for longitudinal phonons
    "gamma_T": 1.73 * eV, #deformation potential for transverse phonons
    "v_L": 5.8*10**3*meter/second, # longitudinal sound speed
    "v_T": 3.75*10**3*meter/second, # transverse sound speed
    "rho": 2.2*10**3*kg/meter**3, # material density
    "Omega0": 12 * Kelvin, # energy level spacing is hbar Omega_0
    "V0": 0 * eV, #average potential in Gaussian distribution of barrier heights
    "sigma": 0.445*10**3*Kelvin, # standard deviation of Gaussian distribution of barrier heights
    "P_bar": 0.16*10**45/(Joule*meter**3), #normalization factor for the distribution of barrier heights
    "Tg": 1500 * Kelvin #glass transition temperature
}

Si3N4 = {
    "gamma_L": 5.6 * eV, #deformation potential for longitudinal phonons
    "gamma_T": 5.6 * eV, #deformation potential for transverse phonons
    "v_L": 11.17*10**3*meter/second, # longitudinal sound speed
    "v_T": (11.17/2)*10**3*meter/second, # transverse sound speed
    "rho": 3.18*10**3*kg/meter**3, # material density
    "Omega0": 130 * Kelvin, # energy level spacing is hbar Omega_0
    "V0": 3.05*10**4 * Kelvin, #average potential in Gaussian distribution of barrier heights
    "sigma": 7.5*10**3*Kelvin, # standard deviation of Gaussian distribution of barrier heights
    "P_bar": 0.39*10**45/(Joule*meter**3), #normalization factor for the distribution of barrier heights
    "Tg": 1220 * Kelvin #glass transition temperature
}

def P_Delta_V(material, V):
    P = material["P_bar"]
    Omega0 = material["Omega0"]
    V0 = material["V0"]
    sigma = material["sigma"]
    return (2 * P) / Omega0 * np.exp(- (V - V0)**2 / (2 * sigma**2))

def delta_0_fromV(material, V, E_phonon=0):
    """
    Δ0 = (Ω0/π) * (sqrt(Λ+1) + sqrt(Λ)) * exp(-sqrt(Λ^2 + Λ)),
    with Λ = 2V/Ω0. V is the barrier above the mean well energy.
    E_phonon is retained for compatibility; this imported WKB model
    depends on the midpoint barrier V, not a directional activation barrier.

    Supports vectorized V (shape (nV,)) and E_phonon (shape (nE,)) and
    returns a grid of shape (nV, nE).
    """
    Omega0 = material["Omega0"]  # this is ℏΩ0 (energy)

    V = np.atleast_1d(V)                   # (nV,)
    E_phonon = np.atleast_1d(E_phonon)     # (nE,) or scalar

    dVE = V[:, None]

    # Midpoint barrier, matching the fitted material distribution.
    Lambda = np.where(dVE > 0.0, 2.0 * dVE / Omega0, 0.0)

    # Δ0 formula on the (nV, nE) grid
    # Δ0 = (Ω0/π) * (sqrt(Λ+1) + sqrt(Λ)) * exp(-sqrt(Λ^2 + Λ))
    Delta0 = (Omega0 / np.pi) * (np.sqrt(Lambda + 1.0) + np.sqrt(Lambda)) * np.exp(-np.sqrt(Lambda**2 + Lambda))
    return Delta0  # (nV, nE)

def tau_inv(material, E, V):
    """
    τ_d^{-1} = [Σ_a (γ_a^2 / v_a^5)] * [ E * Δ0^2 / (2π ρ) ]  at T = 0

    Returns τ on the (nV, nE) grid.
    """
    # Build Δ0(V, E) on the grid
    Delta0 = delta_0_fromV(material, V, E)   # (nV, nE)

    rho = material["rho"]
    sum_term = (material["gamma_L"]**2 / material["v_L"]**5) + 2*(material["gamma_T"]**2 / material["v_T"]**5)

    # Broadcast E to (1, nE) so math stays on (nV, nE)
    E = np.atleast_1d(E)[None, :]  # (1, nE)

    # τ^{-1}(V,E)
    inv_tau = sum_term * (E * (Delta0**2)) / (2.0 * np.pi * rho)  # (nV, nE)

    return inv_tau  # (nV, nE)



MATERIALS = {"SiO2": SiO2, "Si3N4": Si3N4}


def P_E_t(material, E, V, t, use_relic=True, relic_interp_func=None,
          occupations=None):
    """Unnormalized spectrum, integrated on the occupation grid when supplied.

    Arrays have shape (nV, nE); t is in natural units. The physical domain
    is E <= 2V. Supplying occupations avoids interpolation in the tail.
    """
    E, V = np.atleast_1d(E), np.atleast_1d(V)
    Vg, Eg = np.meshgrid(V, E, indexing="ij")
    if use_relic:
        if occupations is not None:
            relic = np.asarray(occupations)
            if relic.shape != Vg.shape:
                raise ValueError("Occupation array must have shape (len(V), len(E))")
        elif relic_interp_func is not None:
            points = np.column_stack([Vg.ravel(), Eg.ravel()])
            relic = relic_interp_func(points).reshape(Vg.shape)
        else:
            raise ValueError("Supply occupations or relic_interp_func")
        valid = Eg <= 2*Vg
        if np.any(~np.isfinite(relic[valid])) or np.any(relic[valid] < 0):
            raise ValueError("Nonfinite or negative occupation inside the TLS domain")
        relic = np.where(valid, relic, 0.)
    else:
        relic = (Eg <= 2*Vg).astype(float)
    inv_tau = tau_inv(material, E, V)
    integrand = P_Delta_V(material, V)[:, None]*relic*inv_tau*np.exp(-t*inv_tau)
    return np.trapz(integrand, V, axis=0)


def spectrum_per_microgram(material, E, V, occupations, t):
    """Events/(eV ms microgram); t is in natural units."""
    conversion = (1e-6*gram/material['rho'])*(1e-3*second)*eV
    return P_E_t(material, E, V, t, occupations=occupations)*conversion

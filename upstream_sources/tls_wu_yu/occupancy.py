"""TLS cooldown with the midpoint barrier convention of Wu--Yu, Eq. (8).

Energies (including k_B T and hbar Omega0) use natural_units_GeV.
Times are ordinary seconds; rates are in s^-1.
V is above the mean of the well minima, so 0 <= omega <= 2V.
"""
import numpy as np
from scipy.special import expit
from natural_units_GeV import Kelvin, meV, Hz

RATE_MODEL = "wu_yu_midpoint_v1"


def directional_rates(V, omega, T, Omega0=1*meV):
    """Return (Gamma_up, Gamma_down), with prefactor Omega0/(4 hbar).

    Separate exponentials avoid exp(-V/T)*cosh(omega/2T) overflow.
    Unphysical omega > 2V pairs return NaN.
    """
    V, omega, T = np.broadcast_arrays(V, omega, T)
    if np.any(T <= 0) or np.any(omega < 0) or np.any(V < 0):
        raise ValueError("Require T > 0, V >= 0, and omega >= 0")
    valid = omega <= 2*V
    prefactor = Omega0 / (4*Hz)
    up = prefactor*np.exp(-(V + omega/2)/T)
    down = prefactor*np.exp(-np.maximum(V - omega/2, 0)/T)
    return np.where(valid, up, np.nan), np.where(valid, down, np.nan)


def Gamma(V, T, Omega0=1*meV, omega=0.0):
    """Total relaxation rate in s^-1; omega=0 is the symmetric-well limit.

    Cooldown solvers always supply the actual splitting.
    """
    up, down = directional_rates(V, omega, T, Omega0)
    return up + down


def delta_n_eq(omega, T):
    return np.tanh(-np.asarray(omega)/(2*np.asarray(T)))


def n1_eq(omega, T):
    """Stable equilibrium excited fraction, including tiny occupations."""
    return expit(-np.asarray(omega)/np.asarray(T))


def _cooling_state(t, Tmin, Tmax, mode, t_cool, tau, Thold, thold, tau2):
    """Temperature, its slope, and the next cooling-phase boundary."""
    if mode == "linear":
        end = t_cool*(1 - Tmin/Tmax)
        if t < end:
            return Tmax*(1 - t/t_cool), -Tmax/t_cool, end
        return Tmin, 0., np.inf
    if mode == "exp":
        excess = (Tmax - Tmin)*np.exp(-t/tau)
        return Tmin + excess, -excess/tau, np.inf
    if mode == "exp_clamped":
        end = tau*np.log(Tmax/Tmin)
        if t < end:
            T = Tmax*np.exp(-t/tau)
            return T, -T/tau, end
        return Tmin, 0., np.inf
    if mode == "exp_hold":
        t1 = tau*np.log((Tmax - Tmin)/(Thold - Tmin))
        t2 = t1 + thold
        if t < t1:
            excess = (Tmax - Tmin)*np.exp(-t/tau)
            return Tmin + excess, -excess/tau, t1
        if t < t2:
            return Thold, 0., t2
        excess = (Thold - Tmin)*np.exp(-(t - t2)/tau2)
        return Tmin + excess, -excess/tau2, np.inf
    raise ValueError(f"Unknown cooling mode: {mode}")


def _check_cooling(Tmin, Tmax, mode, t_cool, tau, Thold, thold, tau2):
    if not (0 < Tmin <= Tmax):
        raise ValueError("Require 0 < Tmin <= Tmax")
    if mode == "linear" and (t_cool is None or t_cool <= 0):
        raise ValueError("mode='linear' requires positive t_cool")
    if mode in ("exp", "exp_clamped", "exp_hold") and (tau is None or tau <= 0):
        raise ValueError("Exponential cooling requires positive tau")
    if mode == "exp_hold":
        if Thold is None or not Tmin < Thold <= Tmax:
            raise ValueError("Require Tmin < Thold <= Tmax")
        if thold is None or thold < 0 or tau2 is None or tau2 <= 0:
            raise ValueError("Require thold >= 0 and tau2 > 0")
    if mode not in ("linear", "exp", "exp_clamped", "exp_hold"):
        raise ValueError(f"Unknown cooling mode: {mode}")


def Tcool(t, Tmin, Tmax, mode="linear", t_cool=None, tau=None,
          Thold=None, thold=None, tau2=None):
    _check_cooling(Tmin, Tmax, mode, t_cool, tau, Thold, thold, tau2)
    args = (Tmin, Tmax, mode, t_cool, tau, Thold, thold, tau2)
    values = np.asarray(t)
    if values.ndim == 0:
        return _cooling_state(float(t), *args)[0]
    return np.array([_cooling_state(float(x), *args)[0] for x in values.flat]).reshape(values.shape)


def _cooling_steps(t_end, cooling, temperature_step, max_step):
    if not np.isfinite(t_end) or t_end < 0:
        raise ValueError("t_end must be finite and nonnegative")
    if not 0 < temperature_step <= .1:
        raise ValueError("temperature_step must be in (0, 0.1]")
    if max_step is not None and max_step <= 0:
        raise ValueError("max_step must be positive")
    _check_cooling(*cooling)
    t = 0.
    while t < t_end:
        T, slope, boundary = _cooling_state(t, *cooling)
        dt = temperature_step*T/abs(slope) if slope else np.inf
        dt = min(dt, t_end - t, boundary - t,
                 np.inf if max_step is None else max_step)
        following = min(t + dt, t_end, boundary)
        if following <= t:
            raise RuntimeError("Cooling timestep cannot advance")
        midpoint_T = _cooling_state((t + following)/2, *cooling)[0]
        yield following, following - t, midpoint_T
        t = following


def _evolve(V, omega, t_end, Omega0, cooling, temperature_step,
            max_step, n_initial, timeseries=False):
    if not 0 <= n_initial <= 1 or not np.isfinite(Omega0) or Omega0 <= 0:
        raise ValueError("Require 0 <= n_initial <= 1 and Omega0 > 0")
    n = np.full(np.shape(V), n_initial, dtype=float)
    up_barrier, down_barrier = V + omega/2, V - omega/2
    attempt = Omega0/(4*Hz)
    times = [0.]
    history = [n.copy()] if timeseries else []
    for t, dt, T in _cooling_steps(t_end, cooling, temperature_step, max_step):
        rate = attempt*(np.exp(-up_barrier/T) + np.exp(-down_barrier/T))
        a = rate*dt
        # Exact update for midpoint coefficients; a convex combination keeps
        # n positive without clipping, including far below machine epsilon.
        n = n*np.exp(-a) + expit(-omega/T)*(-np.expm1(-a))
        if timeseries:
            times.append(t)
            history.append(n.copy())
    if timeseries:
        times = np.array(times)
        temperatures = Tcool(times, *cooling[:2], mode=cooling[2],
            t_cool=cooling[3], tau=cooling[4], Thold=cooling[5],
            thold=cooling[6], tau2=cooling[7])
        return times, np.asarray(history), n1_eq(omega, temperatures)
    return n


def get_relic(V, omega, t_end, Omega0, Tmin=.001*Kelvin, Tmax=100*Kelvin,
              mode="linear", t_cool=None, tau=None, Thold=None,
              thold=None, tau2=None, timeseries=False, *,
              temperature_step=.002, max_step=None, n_initial=.5):
    """Evolve n1 directly. Default initial 1/2 preserves the old notebook.

    Pass n_initial=n1_eq(omega, Tmax) for thermal initial conditions.
    Halve temperature_step to check convergence of the tail.
    """
    if V < 0 or omega < 0:
        raise ValueError("V and omega must be nonnegative")
    if omega > 2*V:
        return np.nan
    cooling = (Tmin, Tmax, mode, t_cool, tau, Thold, thold, tau2)
    result = _evolve(np.asarray(V), np.asarray(omega), t_end, Omega0,
        cooling, temperature_step, max_step, n_initial, timeseries)
    return result if timeseries else float(result)


def relic_grid_parallel(V_vals, omega_vals, t_end, Omega0=1*meV,
              Tmin=.001*Kelvin, Tmax=100*Kelvin, mode="linear",
              t_cool=1000, tau=None, Thold=None, thold=None, tau2=None,
              n_jobs=-1, *, temperature_step=.002, max_step=None,
              n_initial=.5):
    """Vectorized cooldown, shape (nV, nOmega); invalid omega > 2V is NaN.

    The historical name and n_jobs argument are retained for compatibility.
    NumPy now evolves all valid pairs together instead of separate ODEs.
    """
    V, omega = np.meshgrid(np.asarray(V_vals, float),
                          np.asarray(omega_vals, float), indexing="ij")
    if np.any(V < 0) or np.any(omega < 0):
        raise ValueError("V and omega must be nonnegative")
    valid = omega <= 2*V
    output = np.full(V.shape, np.nan)
    cooling = (Tmin, Tmax, mode, t_cool, tau, Thold, thold, tau2)
    output[valid] = _evolve(V[valid], omega[valid], t_end, Omega0,
        cooling, temperature_step, max_step, n_initial)
    return output

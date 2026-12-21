from preamble import *
from natural_units_GeV import *
from scipy.integrate import solve_ivp

def Gamma(V, T, Omega0=1*meV):
    """
    Arrhenius relaxation rate Γ(V, T) = (Ω0/2) * exp[-V / (T)]
    V : barrier height in eV
    T : temperature 
    IMPORTANT: RETURNS RATE IN Hz!!! )
    """
    Omega0 = Omega0 / Hz
    return 0.5 * Omega0 * np.exp(-V / (T))

def delta_n_eq(omega, T):
    """
    Equilibrium population imbalance Δn_eq(ω, T) = tanh[-ω / (2T)]
    """
    return np.tanh(-omega / (2.0 * T))

def n1_eq(omega, T):
    """
    Excited-state equilibrium occupation n1_eq = (Δn_eq + 1) / 2
    """
    return 0.5 * (delta_n_eq(omega, T) + 1.0)


def Tcool(t, Tmin, Tmax, mode="linear", t_cool=None, tau=None, Thold=None, thold=None, tau2=None):
    if mode == "linear":
        if t_cool is None:
            raise ValueError("mode='linear' requires t_cool")
        #my second unit is so small it messes things up, so we need to rescale to dimensionless things
        Tmax = Tmax/Kelvin
        t_step = t*Tmax/t_cool
        return max((Tmax - t_step)*Kelvin, Tmin)

    if mode == "exp":
        if tau is None:
            raise ValueError("mode='exp' requires tau")
        return Tmin + (Tmax - Tmin) * np.exp(-t / tau)

    if mode == "exp_hold":
        if tau is None or Thold is None or thold is None or tau2 is None:
            raise ValueError("mode='exp_hold' requires tau, Thold, thold, and tau2")
        t1 = tau * np.log((Tmax - Tmin) / (Thold - Tmin))
        t2_start = t1 + thold

        if t < t1:
            return Tmin + (Tmax - Tmin) * np.exp(-t / tau)
        if t < t2_start:
            return Thold
        # restart exponential from T_hold toward T_min
        return Tmin + (Thold - Tmin) * np.exp(-(t - t2_start) / tau2)

    raise ValueError(f"Unknown mode: {mode}")


from scipy.integrate import solve_ivp

def get_relic(V, omega, t_end, Omega0, Tmin=0.001*Kelvin, Tmax=100*Kelvin,
              mode="linear", t_cool=None, tau=None, Thold=None, thold=None, tau2=None, timeseries=False):
    """
    Return 0.5 * (Δn(t_final) + 1)
    """

    if V < omega:
        return np.nan

    def rhs(t, y):
        Tc = Tcool(t, Tmin, Tmax, mode=mode, t_cool=t_cool, tau=tau, Thold=Thold, thold=thold, tau2=tau2)
        eq = delta_n_eq(omega, Tc)
        return np.array([-Gamma(V, Tc, Omega0=Omega0) * (y[0] - eq)])

    def jac(t, y):
        Tc = Tcool(t, Tmin, Tmax, mode=mode, t_cool=t_cool, tau=tau, Thold=Thold, thold=thold, tau2=tau2)
        return np.array([[-Gamma(V, Tc, Omega0=Omega0)]])

    if timeseries:
        sol = solve_ivp(
            rhs, (0.0, t_end), y0=[0.0],
            method="BDF",
            jac=jac,
            rtol=1e-7, atol=1e-9,
            max_step=5.0,
            dense_output=True
            )

        t = sol.t
        dn = sol.y[0]
        n1 = 0.5*(dn + 1.0)
        n1_eq = 0.5*(delta_n_eq(omega, np.array([Tcool(tt, Tmin, Tmax, mode=mode, t_cool=t_cool, tau=tau, Thold=Thold, thold=thold, tau2=tau2) for tt in t])) + 1.0)
        return t, n1, n1_eq
    
    sol = solve_ivp(
        rhs, (0.0, float(t_end)), y0=[0.0],
        method="BDF",
        jac=jac,
        rtol=1e-7, atol=1e-9,
        max_step=5.0,
        t_eval=[float(t_end)],
        dense_output=False
    )
    
    delta_n_tf = sol.y[0, -1]
    return 0.5 * (delta_n_tf + 1.0)



#Parallel version of relic_grid to take input arrays of V and omega values

from joblib import Parallel, delayed

def relic_grid_parallel(V_vals, omega_vals, t_end, Omega0=1*meV, Tmin=0.001*Kelvin, Tmax=100*Kelvin,
              mode="linear", t_cool=1000, tau=None, Thold=None, thold=None, tau2=None, n_jobs=-1):
    V_vals = np.asarray(V_vals, float)
    omega_vals = np.asarray(omega_vals, float)
    pairs = [(i, j, float(V), float(w))
             for i, V in enumerate(V_vals)
             for j, w in enumerate(omega_vals)]

    vals = Parallel(n_jobs=n_jobs, backend="threading", verbose=10)(
        delayed(get_relic)(V, w, float(t_end), Omega0, Tmin=Tmin, Tmax=Tmax,
                           mode=mode, t_cool=t_cool, tau=tau, Thold=Thold, 
                           thold=thold, tau2=tau2, timeseries=False) 
        for _, _, V, w in pairs
    )

    out = np.empty((len(V_vals), len(omega_vals)), float)
    for (i, j, *_), v in zip(pairs, vals):
        out[i, j] = v

    
    return out
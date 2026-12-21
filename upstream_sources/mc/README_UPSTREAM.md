# Upstream Monte Carlo code and third-party dependency

`mc_prep_v32.py` precomputes the signal inputs on the standard figure-generation environment. `mc_headless.py` is the production optimum-interval Monte Carlo driver used to create the final `data/mc/mc_v32_*.npz` ensembles. It imports the third-party `darklim` package (`darklim.limit.optimuminterval`, upstream version 0.1.3; <https://github.com/spice-herald/darklim>).

The production run needed a local CPython 3.11 / NumPy 1.26 Windows build of that upstream package. That third-party source tree and compiled extension are **not redistributed in this public repository**; install `darklim==0.1.3` from PyPI or its upstream repository, or build it from the upstream source for the platform used. `mc_v32_timing.json` and `MC_REPORT.md` retain the recorded production timing and numerical validation notes.

The default top-level entry point `generate_all_figures.py` redraws Fig. 11 from the frozen final Monte Carlo arrays in `data/mc/` and does **not** require darklim.

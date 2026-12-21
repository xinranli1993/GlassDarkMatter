"""Fig. 5 — phonon collection efficiency from the author's 3D diffusion model.

The original ``DiffusionSim.ipynb`` (user-supplied; archived unchanged under
``upstream_sources/diffusion/``) defines ParticleDiffusion3D and runs twenty
independent simulations with a scalar per-particle Python loop.  Its stored
realization is kept in the notebook; a fresh scalar rerun on this machine
would cost roughly 6.3 CPU-hours because the notebook's own output records a
sum of 22,821.7 s over the 20 calls.

This module executes the SAME scattering/boundary/collection/decay model, but
keeps all active particles of one simulation in NumPy arrays instead of a
Python loop over particles. It also uses one explicit NumPy RandomState seed
per task (the original notebook set no seed). The physical parameters,
geometry, initial positions, time horizon, path-length/decay distributions,
boundary reflection/escape rules, sensor geometry and hit criteria are those
of the original code.  A fresh realization is not supposed to be integer-for-
integer identical to the notebook's stored realization; validation compares
the 20x2 fresh counts statistically with the stored counts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
SEED_BASE = 20261220

# Original notebook / cell 2 parameters, all units mm and microseconds.
SPEED = 3.7                 # mm/us
MEAN_FREE_PATH_UM = 10.0    # um
LIFETIME_MS = 0.66          # ms
TOTAL_TIME_US = 1000.0      # us
N_PARTICLES = 1000
LENGTHS_MM = [0.5, 1.0, 1.5, 2.0]
LOCATIONS = [0.1, 0.2, 0.3, 0.4, 0.5]


def _directions(rng, n):
    """Isotropic unit vectors; same spherical sampling as ParticleDiffusion3D."""
    phi = 2.0 * np.pi * rng.random_sample(n)
    theta = np.arccos(2.0 * rng.random_sample(n) - 1.0)
    return np.column_stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)))


def simulate_one(length_mm, location, seed, n_particles=N_PARTICLES):
    """One notebook simulation (1000 particles), vectorized over particles."""
    rng = np.random.RandomState(seed)
    domain = np.array([0.002, float(length_mm), 0.1], dtype=float)  # mm (x,y,z)
    sensor = (0.025, float(length_mm) - 0.025)                       # y interval covered by end collectors
    initial = np.array([domain[0] / 2.0, domain[1] * location, domain[2] * 0.5])
    mfp = MEAN_FREE_PATH_UM / 1000.0       # mm
    lifetime_us = LIFETIME_MS * 1000.0     # us

    positions = np.tile(initial, (n_particles, 1))
    directions = _directions(rng, n_particles)
    decay_times = rng.exponential(scale=lifetime_us, size=n_particles)
    active = np.ones(n_particles, dtype=bool)
    elapsed = np.zeros(n_particles)
    counts = [0, 0]
    steps_total = 0
    while np.any(active):
        ix = np.flatnonzero(active)
        n = len(ix)
        step_lengths = rng.exponential(scale=mfp, size=n)
        p = positions[ix]
        d = directions[ix]
        # The six planes checked by find_boundary_intersection(), in its order:
        # x=0, x=Lx, y=0, y=Ly, z=0, z=Lz.
        planes = np.array([0.0, domain[0], 0.0, domain[1], 0.0, domain[2]])
        dims = np.array([0, 0, 1, 1, 2, 2])
        # Boundary normal sign for random_direction_boundary: lower -> +, upper -> -.
        facing = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        with np.errstate(divide="ignore", invalid="ignore"):
            ts = (planes[None, :] - p[:, dims]) / d[:, dims]
        ts[~(np.isfinite(ts) & (ts > 0))] = np.inf
        nearest = np.argmin(ts, axis=1)
        tmin = ts[np.arange(n), nearest]
        hit = tmin < step_lengths                         # original uses strict <
        travel = np.where(hit, tmin, step_lengths)
        newp = p + d * travel[:, None]
        positions[ix] = newp

        # Original collect_by_sensor(): only the upper x face (boundary_dim=0,
        # facing=-1); y below the first collector edge or above its far edge.
        collected = np.zeros(n, dtype=bool)
        sensor_id = np.zeros(n, dtype=np.int8)
        x_top_hit = hit & (nearest == 1)
        left = x_top_hit & (newp[:, 1] < sensor[0])
        right = x_top_hit & (newp[:, 1] > sensor[1])
        sensor_id[left] = 1
        sensor_id[right] = 2
        collected = left | right
        counts[0] += int(np.count_nonzero(left))
        counts[1] += int(np.count_nonzero(right))

        elapsed[ix] += travel / SPEED
        steps_total += n
        # Original deactivates on either y boundary (escape), on sensor
        # collection, on exponential decay (> decay time), or at total_time.
        escaped_y = hit & ((nearest == 2) | (nearest == 3))
        alive = ~(escaped_y | collected)
        alive &= elapsed[ix] <= decay_times[ix]
        alive &= elapsed[ix] <= TOTAL_TIME_US
        active[ix] = alive

        survivor_ix = ix[alive]
        if len(survivor_ix):
            newd = _directions(rng, len(survivor_ix))
            alive_subset = np.flatnonzero(alive)
            h = hit[alive_subset]
            if np.any(h):
                # Vectorized boundary reflection: only x or z survivors exist
                # here because boundary_dim==1 escapes. The component normal
                # to the hit face is folded inward with the original facing.
                rows = np.flatnonzero(h)
                boundary_index = nearest[alive_subset[rows]]
                dim = dims[boundary_index]
                newd[rows, dim] = np.abs(newd[rows, dim]) * facing[boundary_index]
            directions[survivor_ix] = newd
    return counts, {"steps_particle_updates": steps_total}


def _plot_final_style(signals):
    """Draw the final manuscript-style Fig. 5 from the fresh counts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xgfs_normal6 = [
        (64 / 255, 83 / 255, 211 / 255),
        (221 / 255, 179 / 255, 16 / 255),
        (181 / 255, 29 / 255, 20 / 255),
        (0 / 255, 190 / 255, 255 / 255),
    ]
    fig, ax = plt.subplots(figsize=(5, 5), dpi=300)
    for i, label in enumerate(["0.5 mm", "1 mm", "1.5 mm", "2 mm"]):
        ax.plot(
            np.append(signals[i, :, 0], signals[i, -2::-1, 1]) / N_PARTICLES,
            np.append(signals[i, :, 1], signals[i, -2::-1, 0]) / N_PARTICLES,
            "-o",
            label=label,
            color=xgfs_normal6[i],
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Left channel collection fraction")
    ax.set_ylabel("Right channel collection fraction")
    ax.legend()
    fig.savefig(OUT / "strip_length.pdf")
    fig.savefig(OUT / "strip_length.png", dpi=200)
    plt.close(fig)


def main(workers=None, seed_base=SEED_BASE):
    OUT.mkdir(exist_ok=True)
    if workers is None:
        workers = int(os.environ.get("FIG05_WORKERS", str(min(6, os.cpu_count() or 1))))
    tasks = []
    for li, length in enumerate(LENGTHS_MM):
        for pi, location in enumerate(LOCATIONS):
            idx = li * len(LOCATIONS) + pi
            tasks.append((idx, length, location, seed_base + idx))
    rows = []
    started = time.time()
    if workers <= 1:
        for idx, length, location, seed in tasks:
            t0 = time.time()
            counts, stats = simulate_one(length, location, seed)
            rows.append([idx, length, location, seed, counts[0], counts[1], time.time() - t0, stats["steps_particle_updates"]])
            print(f"[Fig05] {idx + 1:02d}/20 length={length} mm loc={location} seed={seed} -> {counts[0]} + {counts[1]} ({time.time() - t0:.2f} s)", flush=True)
    else:
        # Independent subprocesses avoid multiprocessing.Pool's named pipes,
        # which restricted/sandboxed environments can deny. Each task has its
        # own seed and NumPy RandomState, independent of worker count.
        result_dir = OUT / ".fig05_workers"
        result_dir.mkdir(exist_ok=True)
        pending = list(tasks)
        running = {}
        print(f"[Fig05] vectorized model, {len(tasks)} simulations, workers={workers}", flush=True)
        while pending or running:
            while pending and len(running) < workers:
                t = pending.pop(0)
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(t[0]), str(t[1]), str(t[2]), str(t[3]), str(result_dir)]
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                running[proc] = t
            for proc in list(running):
                if proc.poll() is None:
                    continue
                out, _ = proc.communicate()
                t = running.pop(proc)
                result_file = result_dir / f"task_{t[0]:02d}.json"
                if proc.returncode != 0 or not result_file.exists():
                    raise RuntimeError(f"Fig05 worker failed for {t}, rc={proc.returncode}: {out[-2000:]}")
                row = list(json.loads(result_file.read_text(encoding="utf-8")))
                rows.append(row)
                print(f"[Fig05] {len(rows):02d}/20 length={row[1]} mm loc={row[2]} seed={row[3]} -> {row[4]} + {row[5]} ({row[6]:.2f} s)", flush=True)
            if pending or running:
                time.sleep(0.1)
        rows.sort(key=lambda r: r[0])
    signals = np.array([[int(r[4]), int(r[5])] for r in rows], dtype=int).reshape(len(LENGTHS_MM), len(LOCATIONS), 2)
    table = np.array([[r[1], r[2], r[3], r[4], r[5], r[6], r[7]] for r in rows], dtype=float)
    np.savetxt(OUT / "strip_length_simulation_results.csv", table, delimiter=",",
               header="length_mm,source_position_fraction,seed,left_hits,right_hits,elapsed_s,particle_steps", comments="", fmt="%.8g")
    np.savez(OUT / "strip_length_simulation_signals.npz", signals=signals, lengths_mm=LENGTHS_MM, locations=LOCATIONS)
    meta = {
        "notebook_original_archived": "upstream_sources/diffusion/DiffusionSim.ipynb",
        "implementation": "NumPy vectorization over particles of the exact scattering/boundary/collection/decay model in the original notebook",
        "original_notebook_recorded_seconds_sum": 22821.73,
        "workers": workers,
        "n_particles_per_run": N_PARTICLES,
        "lengths_mm": LENGTHS_MM, "source_positions": LOCATIONS,
        "seed_base": seed_base, "seed_rule": "seed_base + length_index*5 + location_index",
        "elapsed_seconds_total": time.time() - started,
        "signals": signals.tolist(),
    }
    (OUT / "fig05_simulation_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _plot_final_style(signals)
    print(f"[Fig05] vectorized fresh run finished in {time.time() - started:.2f} s; wrote {OUT / 'strip_length.pdf'}; signals={signals.tolist()}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 7 and sys.argv[1] == "--worker":
        idx = int(sys.argv[2])
        length, location, seed = float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
        t0 = time.time()
        counts, stats = simulate_one(length, location, seed)
        row = [idx, length, location, seed, counts[0], counts[1], time.time() - t0, stats["steps_particle_updates"]]
        result_dir = Path(sys.argv[6])
        (result_dir / f"task_{idx:02d}.json").write_text(json.dumps(row), encoding="utf-8")
        print(f"[Fig05-worker] {idx + 1}/20 -> {counts} ({row[6]:.2f} s)", flush=True)
    else:
        main()

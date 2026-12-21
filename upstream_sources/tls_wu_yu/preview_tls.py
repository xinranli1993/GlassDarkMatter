"""Regenerate and preview the Wu--Yu TLS spectra without altering paper assets.

Run with /opt/anaconda3/bin/python preview_tls.py.
The two material caches can also be generated separately with --compute.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time
import numpy as np

from occupancy import RATE_MODEL, relic_grid_parallel
from tls_spectrum import MATERIALS, spectrum_per_microgram
from natural_units_GeV import eV, meV, Kelvin, year

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'output/tls_wu_yu_preview'
BASELINE = ROOT/'output/tls_correction_impact/comparison_dt_2.5.npz'
WAITING = [('week', year/52), ('month', year/12), ('year', year)]
COOLING = dict(t_end=1e5, Tmin=.001*Kelvin, Tmax=300*Kelvin,
               mode='exp', tau=1e4, n_initial=.5)


def barrier_grid(name, refinement=1):
    # Add dense linear sampling where the week-to-year decay kernel lives.
    # The coarse logarithmic extension still covers the full original range.
    lo, hi, count = (.002, .04, 700) if name == 'SiO2' else (.02, .4, 900)
    return np.unique(np.r_[np.geomspace(1e-6, 1., 180*refinement),
                            np.linspace(lo, hi, count*refinement)])*eV


def energy_grid():
    with np.load(BASELINE) as d:
        saved = d['E_grid']/eV
    return np.unique(np.r_[saved, np.geomspace(1e-6, .2, 100),
               np.arange(30., 112., 2.)/1000., .001, .01, .1])*eV


def fingerprint():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            for name in ['occupancy.py', 'tls_spectrum.py', 'preview_tls.py']}


def cache_path(name):
    return OUT/f'relic_{name.lower()}_wu_yu.npz'


def load_or_compute(name, force=False):
    OUT.mkdir(parents=True, exist_ok=True)
    path = cache_path(name)
    hashes = fingerprint()
    if path.exists() and not force:
        with np.load(path) as d:
            metadata = json.loads(str(d['metadata']))
            if metadata.get('source_hashes') == hashes:
                return {key: d[key].copy() for key in d.files}
    V, E = barrier_grid(name), energy_grid()
    start = time.monotonic()
    print(f'{name}: evolving {len(V)} barriers x {len(E)} energies', flush=True)
    n = relic_grid_parallel(V, E, Omega0=MATERIALS[name]['Omega0'],
                             temperature_step=.002, **COOLING)
    rates = np.array([spectrum_per_microgram(MATERIALS[name], E, V, n, t)
                       for label, t in WAITING])
    metadata = dict(model=RATE_MODEL, barrier_reference='mean of well minima',
        domain='0 <= omega <= 2V', prefactor_per_direction='Omega0/4',
        source_hashes=hashes, temperature_step=.002,
        cooling=dict(mode='exp', Tmin_K=.001, Tmax_K=300., tau_s=1e4,
                     t_end_s=1e5, initial_excited_fraction=.5),
        polarizations='longitudinal plus two transverse; original notebook parameters',
        rate_units='events/(eV ms microgram)',
        waiting_times=[label for label, _ in WAITING])
    np.savez_compressed(path, V_grid=V, E_grid=E, occupations=n,
                         rates=rates, metadata=json.dumps(metadata))
    print(f'{name}: saved {path.name}; {time.monotonic()-start:.1f}s', flush=True)
    return dict(V_grid=V, E_grid=E, occupations=n, rates=rates,
                metadata=np.array(json.dumps(metadata)))


def validate():
    results = {}
    for name in MATERIALS:
        d = load_or_compute(name)
        targets = np.array([.001,.01,.1,1.,3.,10.,50.1187233627253,
                            79.43282347242496,100.])*meV
        indices = np.unique([np.argmin(abs(d['E_grid'] - x)) for x in targets])
        E = d['E_grid'][indices]
        V = barrier_grid(name, refinement=2)
        n = relic_grid_parallel(V, E, Omega0=MATERIALS[name]['Omega0'],
            temperature_step=.001, **COOLING)
        reference = np.array([spectrum_per_microgram(MATERIALS[name], E, V, n, t)
                               for _, t in WAITING])
        current = d['rates'][:, indices]
        mask = reference > 1e-18
        error = float(np.max(np.abs(current[mask]/reference[mask] - 1)))
        valid = np.isfinite(d['occupations'])
        positive = bool(np.all(d['occupations'][valid] >= 0))
        bounded = bool(np.all(d['occupations'][valid] <= .5 + 1e-14))
        results[name] = dict(max_relative_spectrum_change=error,
            comparison='double barrier resolution and halve temperature step',
            rate_floor=1e-18, energies_meV=(E/meV).tolist(),
            nonnegative_populations=positive, populations_at_most_half=bounded,
            passed=error < .01 and positive and bounded)
        print(name, 'convergence', error, 'passed', results[name]['passed'], flush=True)
    (OUT/'validation.json').write_text(json.dumps(results, indent=2))
    if not all(r['passed'] for r in results.values()):
        raise RuntimeError('Spectrum validation failed; see validation.json')
    return results


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import ScalarFormatter
    data = {name: load_or_compute(name) for name in MATERIALS}
    with np.load(BASELINE) as b:
        old_E = b['E_grid']/meV
        old = b['cached_spectra'].copy()
    plt.rcParams.update({'text.usetex':False, 'font.family':'DejaVu Sans',
        'font.size':10, 'axes.titlesize':13, 'axes.labelsize':10,
        'axes.spines.top':False, 'axes.spines.right':False,
        'figure.facecolor':'white', 'savefig.facecolor':'white'})
    colors = {'SiO2':'#2865b0', 'Si3N4':'#bf4a31'}
    titles = {'SiO2':r'Silica  ·  a-SiO$_2$', 'Si3N4':r'Nitride  ·  a-Si$_3$N$_4$'}
    fig, axes = plt.subplots(1,3,figsize=(14.4,5.1))
    for i, name in enumerate(MATERIALS):
        d = data[name]; ax = axes[i]
        ax.plot(old_E, old[i,2], color='#69737d', ls='--', lw=1.9,
                 label='Existing figure')
        ax.plot(d['E_grid']/meV, d['rates'][2], color=colors[name], lw=2.4,
                 label='Updated Wu–Yu')
        ax.set(xscale='log', yscale='log', title=titles[name],
               xlim=(.01,30) if i == 0 else (.1,200),
               ylim=(1e-12,3e4) if i == 0 else (1e-12,.3),
               xlabel='Phonon energy [meV]')
        ax.set_ylabel(r'TLS rate [events / (eV ms $\mu$g)]')
        ax.grid(which='major', alpha=.18)
        ax.legend(frameon=False, loc='lower left', fontsize=9)
    d=data['Si3N4']; ax=axes[2]
    ax.plot(old_E, old[1,2], color='#69737d', ls='--', lw=1.9)
    ax.plot(d['E_grid']/meV, d['rates'][2], color=colors['Si3N4'], lw=2.4)
    target=float(old[1,2,np.argmin(abs(old_E-100))])
    positive=d['rates'][2] > 0
    crossing=float(np.interp(np.log(target),
        np.log(d['rates'][2,positive][::-1]), (d['E_grid'][positive]/meV)[::-1]))
    ax.axhline(target, color='#96a0aa', lw=.9, ls=':')
    ax.scatter([crossing,100],[target,target],s=30,
               color=[colors['Si3N4'],'#69737d'], zorder=4)
    ax.annotate('',xy=(crossing,target*2.4),xytext=(100,target*2.4),
        arrowprops=dict(arrowstyle='->',color='#374151',lw=1.4))
    ax.text((crossing+100)/2,target*5.,f'100 → {crossing:.0f} meV',
              ha='center', fontsize=11,color='#243247',
              bbox=dict(facecolor='white',edgecolor='none',alpha=.95,pad=2))
    ax.set(yscale='log',xlim=(30,115),ylim=(1e-13,3e-4),
           title='Nitride tail',xlabel='Phonon energy [meV]')
    ax.grid(which='major',alpha=.18)
    ax.text(.03,.04,'Arrow compares equal differential rates.\nIt is not a detector threshold.',
             transform=ax.transAxes,fontsize=9,color='#526071',va='bottom')
    fig.suptitle('Updated TLS spectra',fontsize=21,fontweight='semibold',x=.065,ha='left',y=.98)
    fig.text(.065,.895,'One year after cooldown • Full upward + downward rates • Same material parameters and cooling history',
              fontsize=11,color='#526071')
    fig.subplots_adjust(left=.065,right=.985,bottom=.17,top=.79,wspace=.32)
    fig.text(.065,.045,'V is measured from the midpoint of the wells. Occupations are evolved directly on a refined barrier grid.',
              fontsize=9,color='#526071')
    fig.savefig(OUT/'tls_wu_yu_comparison.png',dpi=200)
    fig.savefig(OUT/'tls_wu_yu_comparison.svg')
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10.8,4.7))
    for i,name in enumerate(MATERIALS):
        d=data[name];ax=axes[i]
        for it,(label,style) in enumerate([('1 week','-'),('1 month','--'),('1 year',':')]):
            ax.plot(d['E_grid']/meV,d['rates'][it],color=colors[name],ls=style,lw=2,label=label)
        ax.set(xscale='log',yscale='log',xlim=(.01,200),ylim=(1e-12,1e5),
               title=titles[name],xlabel='Phonon energy [meV]',
               ylabel=r'TLS rate [events / (eV ms $\mu$g)]')
        ax.grid(which='major',alpha=.18);ax.legend(frameon=False)
    fig.suptitle('Updated spectra at three waiting times',fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT/'tls_wu_yu_waiting_times.png',dpi=200)
    plt.close(fig)

    rows=[]
    for i,name in enumerate(MATERIALS):
        d=data[name]
        for it,(label,_) in enumerate(WAITING):
            for energy,rate in zip(d['E_grid']/eV,d['rates'][it]):
                rows.append(dict(material=name,waiting_time=label,energy_eV=energy,
                                 updated_rate_events_per_eV_ms_ug=rate))
    with (OUT/'updated_spectra.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=dict(nitride_equal_rate_energy_meV=crossing,
                 old_energy_meV=100.,rate_events_per_eV_ms_ug=target,
                 waiting_time='1 year',model=RATE_MODEL,
                 comparison='existing archived curve versus refined Wu--Yu calculation')
    (OUT/'preview_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)
    print(OUT/'tls_wu_yu_comparison.png',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compute',choices=list(MATERIALS))
    p.add_argument('--force',action='store_true')
    p.add_argument('--validate',action='store_true')
    p.add_argument('--plot',action='store_true')
    args=p.parse_args()
    if args.compute:
        load_or_compute(args.compute,force=args.force)
    else:
        for name in MATERIALS:load_or_compute(name,force=args.force)
        if args.validate or not args.plot:validate()
        plot()

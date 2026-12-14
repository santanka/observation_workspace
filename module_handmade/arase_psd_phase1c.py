"""Continue the saved Arase Phase 1-B case without refitting DAW windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
import json
from multiprocessing import get_context
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import xarray as xr

from . import arase_daw_fit as daw
from . import arase_daw_spectral as sp
from .arase_daw_products import save_dataset
from .arase_epsilon_uncertainty import evaluate
from .arase_jacobian import phase_derivative_term
from .arase_psd_spectral_sensitivity import regress_window
from .arase_psd_floor import FLOORS
from .arase_performance import start_profile, timed, measure


@timed('epsilon_wave_number_propagation')
def wave_uncertainty(raw, inputs, codes, estimate):
    candidate = raw.final.values
    it, jf = np.nonzero(candidate)
    fields = daw._candidate_fields(inputs.assign(candidate=raw.final,v_a_use=raw.aw_speed),candidate)
    nu, u, va, vthi, te, ti, beta, rhoi, de = fields
    eps = [float(estimate.bootstrap_epsilon.sel(percentile=16)),float(estimate.original_epsilon),
           float(estimate.bootstrap_epsilon.sel(percentile=84))]
    samples = []
    for i, value in enumerate(eps):
        if i==1:
            x = raw.k_rho_i.values[candidate]
        elif np.isfinite(value):
            x = daw._evaluate_bins(fields,codes[it],value)[0]
        else:
            x = np.full(len(it),np.nan)
        phase = np.full(len(it),np.nan)
        gradient = phase.copy()
        y = x*de/rhoi
        for code in (daw.LOW,daw.HIGH,daw.IAW):
            sel = codes[it]==code
            phase[sel],gradient[sel] = phase_derivative_term(code,x[sel],y[sel],te[sel]/ti[sel],beta[sel])
        intrinsic = value*(va*1e3/vthi)*x*phase/nu
        denominator = u + value*(va*1e3/vthi)*gradient
        derivative = -value*(va*1e3/vthi)*phase/denominator if value>0 else np.full(len(it),np.nan)
        samples.append(np.stack([x/rhoi,value*x/rhoi,x,y,raw.k_rho_e.values[candidate]*x/
                                raw.k_rho_i.values[candidate],intrinsic,derivative]))
    samples = np.stack(samples)
    k = samples[:,0]
    monotonic = (k[0]>=k[1]) & (k[1]>=k[2]) & np.isfinite(k).all(axis=0)
    width = np.log10(np.divide(k[0],k[2],out=np.full(len(it),np.nan),where=monotonic & (k[2]>0)))
    return xr.Dataset(dict(values=(('epsilon_sample','quantity','bin'),samples),
        epsilon=('epsilon_sample',eps),perpendicular_log_width=('bin',width), endpoints_monotonic=('bin',monotonic),
        bin_time=('bin',raw.time.values[it]),bin_frequency=('bin',raw.freq.values[jf]),regime_code=('bin',codes[it])),
        coords={'epsilon_sample':['p16','optimum','p84'],'quantity':['k_perp','k_parallel_abs','k_rho_i',
                'k_d_e','k_rho_e','omega_over_omega_sc','local_log_sensitivity']})


def one_window(archive, previous, output, index):
    start_wall = perf_counter()
    profile = start_profile()
    with ExitStack() as stack:
        def read(path):
            return stack.enter_context(xr.open_dataset(path))
        row = read(previous/'magnetic_noise_floor_summary.nc').isel(window_center=index).load()
        name = str(row.window_id.item())
        old = read(archive/'daw_summary.nc').isel(window_center=index)
        opts = json.loads(old.attrs['daw_fit_settings'])
        cfg = sp.SpectralConfig(**json.loads(read(archive/'turnover_summary.nc').attrs['spectral_config']))
        start = old.window_start.values
        duration = float(old.window_duration_sec)
        source = [read(path) for path in (archive/'wavelet').glob('*.nc')]
        path = previous/'magnetic_noise_floor_diagnostics'
        q = read(path/f'{name}_quality.nc').load()
        state = read(archive/'alfven_fit.nc').sel(time=q.time).load()
        codes, _, _, rhoi, rhoe, de, _ = daw._aw_model_geometry(state,q.x_taylor,opts)
        flow = q.projected_flow_kms*1000
        inputs = xr.Dataset(dict(rho_i_m=rhoi,d_e_m=de,rho_e_m=rhoe,beta_i=state.beta_i_obs,beta_e=state.beta_e_obs,
            ion_thermal_speed=state.ion_thermal_speed,temp_electron_eV=state.temp_electron_eV,temp_ion_eV=state.temp_ion_eV,
            nu=q.freq/state.ion_cycl_freq_Hz,u=flow/state.ion_thermal_speed))
        raw = {j:read(path/f'{name}_B1_{j}.nc').load() for j in (0,3,4)}
        t = perf_counter()
        result,support = regress_window(raw,q,inputs,codes.values,source,state,cfg,start,duration,row.daw_detected)
        b3_elapsed = perf_counter()-t
        with measure('spectral_dataset_save'):
            save_dataset(result,output/'magnetic_noise_floor_spectral_diagnostics'/f'{name}.nc')
            save_dataset(support,output/'magnetic_noise_floor_spectral_diagnostics'/f'{name}_jacobian.nc')
        fits = {}
        t = perf_counter()
        for j in range(len(FLOORS)):
            file = previous/'epsilon_objective_profiles'/f'{name}_B1_{j}.nc'
            if not file.exists():
                continue
            with measure('epsilon_profile_load'):
                p = read(file).load()
            r = row.sel(condition=f'B1_{j}')
            for ci, tag in enumerate(row.case.values):
                estimate = evaluate(p.sel(case=tag),float(r.epsilon.isel(case=ci)),int(r.fit_count.isel(case=ci)),
                                    opts['min_bins'],opts['epsilon_max'])
                if estimate is None:
                    continue
                reconstruction = estimate.objective.reindex(trial_epsilon=r.epsilon_trial.values).values
                np.testing.assert_allclose(reconstruction,r.objective.isel(case=ci),rtol=1e-12,atol=1e-12)
                if j==3 and np.isfinite(float(estimate.original_epsilon)):
                    wave = wave_uncertainty(raw[j].isel(case=ci),inputs,codes.values,estimate)
                    save_dataset(wave,output/'epsilon_uncertainty_diagnostics'/f'{name}_wave_{ci}.nc')
                    estimate['median_k_perp_log_width'] = wave.perpendicular_log_width.median()
                    estimate['median_intrinsic_fraction'] = wave['values'].sel(epsilon_sample='optimum',
                                                  quantity='omega_over_omega_sc').median()
                fits.setdefault(j,[]).append(estimate.expand_dims(case=[tag]))
        fit = xr.concat([xr.concat(items,dim='case',join='outer',data_vars='all').expand_dims(floor_index=[j])
                         for j,items in fits.items()],dim='floor_index',join='outer',data_vars='all')
        save_dataset(fit,output/'epsilon_uncertainty_diagnostics'/f'{name}.nc')
        specs = result.drop_dims(['spectral_trial','block'])
        for k in ('bootstrap_fit','paired_difference'):
            x = result[k]
            specs[f'{k}_percentile'] = x.quantile([.025,.16,.5,.84,.975],dim='spectral_trial',skipna=True)
        trial = result.bootstrap_fit.sel(parameter='kappa')
        e,b,s = [trial.sel(component=c,drop=True) for c in sp.AXES['component']]
        specs['component_contrast_bootstrap'] = xr.concat([b-e,s-(e+b)/2],
            dim=xr.IndexVariable('contrast',['B_minus_E','S_minus_EB_mean'])).quantile(
                [.025,.16,.5,.84,.975],dim='spectral_trial',skipna=True)
        scalar = fit.drop_dims(['trial_epsilon','draw','block'])
        scalar = scalar.assign(daw_detected=row.daw_detected.isel(condition=slice(0,5)).rename(
            condition='floor_index').assign_coords(floor_index=np.arange(5)))
        timing = xr.Dataset(dict(wall_sec=perf_counter()-start_wall,spectral_sec=b3_elapsed,
                                 uncertainty_and_save_sec=perf_counter()-t,
                                 worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(name,float(timing.wall_sec),flush=True)
        profile.save(output/'epsilon_uncertainty_diagnostics'/f'{name}_performance.csv')
        return tuple(x.expand_dims(window_center=[row.window_center.values]).assign(window_id=name)
                     for x in (specs,scalar,timing))


def run(archive, previous, output, workers):
    from .arase_detection_reevaluation import _single_thread_children
    for d in ('magnetic_noise_floor_spectral_diagnostics','epsilon_uncertainty_diagnostics'):
        (output/d).mkdir(exist_ok=True,parents=True)
    with xr.open_dataset(previous/'magnetic_noise_floor_summary.nc') as d:
        n = d.sizes['window_center']
    effective = min(workers,n,len(os.sched_getaffinity(0)))
    task = partial(one_window,archive,previous,output)
    if effective==1:
        rows = list(map(task,range(n)))
    else:
        with _single_thread_children(), ProcessPoolExecutor(effective,mp_context=get_context('spawn')) as pool:
            rows = list(pool.map(task,range(n)))
    for parts,name in zip(zip(*rows),('magnetic_noise_floor_spectral_summary','epsilon_uncertainty_summary','performance')):
        ds = xr.concat(parts,dim='window_center',join='outer',data_vars='all')
        ds.attrs.update(worker_requested=workers,worker_effective=effective)
        save_dataset(ds,output/f'{name}.nc')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive','previous','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    run(args.archive,args.previous,args.output,args.workers)

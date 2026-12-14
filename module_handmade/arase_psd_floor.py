"""B0–B2 magnetic PSD selection sensitivity on saved native wavelet grids."""
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter
import argparse
import json
import os
import resource

import numpy as np
import pandas as pd
import xarray as xr

from .wavelet_quality import saved_limit

from . import arase_daw_fit as daw, arase_kaw_fit as kaw, arase_turnover as turn
from .arase_aw_daw_comparison import compare_window
from .arase_alfven_fit import COI_VARS, _inside_coi
from .arase_daw_spectral import SpectralConfig
from .arase_daw_products import save_dataset, window_directory

FLOORS=(None,1e-5,3e-5,1e-4,3e-4)
REFERENCE=3


def window(archive, output, index):
    start=perf_counter()
    with ExitStack() as stack:
        def read(path):
            return stack.enter_context(xr.open_dataset(path))
        old=read(archive/'daw_summary.nc')
        saved=read(archive/'turnover_summary.nc')
        state=read(archive/'alfven_fit.nc')
        spin=read(archive/'spin_noise.nc')
        opts=json.loads(old.attrs['daw_fit_settings'])
        thresholds=json.loads(old.attrs['daw_detection_thresholds'])
        cfg=turn.TurnoverConfig(**dict(json.loads(saved.attrs['turnover_config']),sensitivity=False,spectral_comparison=False))
        spectral=SpectralConfig(**json.loads(saved.attrs['spectral_config']))
        w=old.isel(window_center=index)
        begin,end=map(pd.Timestamp,(w.window_start.values,w.window_end.values))
        duration=float(w.window_duration_sec)
        name=window_directory(output,begin,duration).name
        sources=[read(p).sel(time=slice(begin,end)) for p in sorted((archive/'wavelet').glob('*.nc'))]
        sources=[p for p in sources if p.sizes['time']]
        if any(saved_limit(p.attrs, 'magnetic_noise_floor_nT2_Hz') is not None for p in sources):
            raise ValueError('Verify that the Wavelet cache predates PSD selection')
        diagnostic_fields = ('G_E2', 'Q_B', 'svd_phi_k', 'svd_direction_valid')
        sources = [src[list(dict.fromkeys([*kaw.SPECTRAL_VARS,
                    *(field for field in diagnostic_fields if field in src)]))].load()
                   for src in sources]

        def inputs(floor):
            return kaw._window_inputs(sources,state.assign_attrs(magnetic_noise_floor_nT2_Hz=np.nan if floor is None else floor),
                begin,end,opts,retain_cwt_times=True,spin_noise=spin,model_inputs=partial(daw._prepare_models,options=opts))
        native=[inputs(floor) for floor in FLOORS]
        base=native[0]
        t=base.time.values
        p=state.sel(time=t)
        widths=daw._sample_widths(t,base.sampling_interval_sec.values,begin.to_datetime64(),
                                  min(end,pd.Timestamp(w.window_data_end.values)).to_datetime64())
        codes=daw._plasma_regime(p,opts)
        elapsed=(t-begin.to_datetime64())/np.timedelta64(1,'s')
        quality_names=('PSD_By_prime','PSD_Ex_prime','EB_coherence_primed','svd_anisotropy','G_E2','Q_B',
                       'EB_phase_primed','svd_phi_k','svd_valid_mask','svd_direction_valid')
        quality=xr.concat([src[[k for k in quality_names if k in src]].sel(time=src.get_index('time').intersection(base.get_index('time')))
                          for src in sources],dim='time',join='outer').reindex(time=base.time,freq=base.freq).load()
        precut=base.geometry_valid & base.coherence_valid & base.spin_quality_mask & np.isfinite(base.observed_ratio)
        passes=quality.PSD_By_prime>FLOORS[REFERENCE]
        quality['quality_population']=(('population','time','freq'),np.stack([precut,precut&passes,precut&~passes]))
        quality=quality.assign_coords(population=['before_floor','reference_pass','floor_only_excluded'])
        for key in ('geometry_valid','coherence_valid','spin_quality_mask','projected_flow_kms','observed_ratio','x_taylor'):
            quality[key]=base[key]
        for key in COI_VARS:
            series = [src[key] for src in sources]
            quality[key] = xr.concat(series,dim='time').reindex(time=base.time)
        quality['inside_coi'] = _inside_coi(quality).transpose('time','freq')
        quality.attrs.update(window_duration_sec=duration,
            coherence_squared_min=state.attrs['coherence_squared_min'])
        anisotropy = [v for v in (saved_limit(state.attrs,'min_anisotropy'),
                       saved_limit(sources[0].attrs,'svd_min_anisotropy')) if v is not None]
        if anisotropy:
            quality.attrs['anisotropy_min'] = max(anisotropy)
        max_gain = saved_limit(sources[0].attrs,'svd_max_noise_gain_squared')
        if max_gain is not None:
            quality.attrs['G_E2_max'] = max_gain
        quality['time_support_sec']=('time',widths)
        quality['frequency_count']=quality.quality_population.sum('time')
        quality['coverage']=(quality.quality_population.any('freq')*quality.time_support_sec).sum('time')/duration
        save_dataset(quality,output/'magnetic_noise_floor_diagnostics'/f'{name}_quality.nc')
        rows=[]; reference={}
        for mode in ('B1','B2'):
            last=None
            for j,item in enumerate(native):
                adopt=native[REFERENCE] if mode=='B1' else item
                candidate=(base.within_taylor_range & base.geometry_valid & base.coherence_valid &
                           base.plasma_input_valid & np.isfinite(base.observed_ratio) & np.isfinite(base.x_taylor) &
                           item.above_magnetic_noise_floor & adopt.aw_accepted)
                if mode=='B1' and last is not None:
                    assert not (candidate&~last).any()
                last=candidate
                synthetic=xr.Dataset(dict(pass_full_after_spin=adopt.aw_accepted,fit_count=adopt.aw_n_bins,
                    candidate_count=adopt.aw_n_bins,v_A_fit=adopt.aw_speed,v_A_obs=p.v_A_obs)).expand_dims(method=['conventional'])
                if mode=='B2' and j==REFERENCE:
                    row=reference['summary'].copy()
                else:
                    row,bins=compare_window(base.assign(candidate=candidate,above_magnetic_noise_floor=item.above_magnetic_noise_floor),
                        codes,widths,synthetic,np.ones(candidate.shape,bool),opts,thresholds,duration,elapsed,cfg,spectral,
                        methods=('conventional',),modes=('independent_turnover',),profiles=True)
                    if j==0:
                        no_floor=candidate
                    common=candidate&no_floor
                    row['intersection_with_no_floor']=int(common.sum())
                    row['added_to_no_floor']=int((candidate&~no_floor).sum())
                    row['removed_from_no_floor']=int((no_floor&~candidate).sum())
                    counts=[]
                    for mask in (True,bins.turnover_mask):
                        counts.append((bins.final&bins.kinetic&bins.matched&no_floor&mask).sum(('time','freq'))/(int(no_floor.sum()) or np.nan))
                    row['match_no_floor_denominator']=xr.concat(counts,dim=xr.IndexVariable('evaluation_domain',['full','restricted']))
                    profiles=bins[['block_residual_squares','block_valid_count']] if 'block_residual_squares' in bins else xr.Dataset()
                    if profiles.data_vars:
                        profiles['objective_profile']=np.sqrt(profiles.block_residual_squares.sum('block',skipna=False)/
                                                              profiles.block_valid_count.sum('block',skipna=False))
                        count = profiles.block_valid_count.sum('block', skipna=False)
                        profiles['objective_profile'] = xr.where(count == row.fit_count,
                            profiles.objective_profile, np.inf).where(count.notnull())
                        row['objective_min']=profiles.objective_profile.min('profile_epsilon')
                        save_dataset(profiles,output/'epsilon_objective_profiles'/f'{name}_{mode}_{j}.nc')
                    bins=bins.drop_vars(['block_residual_squares','block_valid_count','observed_eb','taylor_k_rho_i','regime',
                                        'fixed_turnover_mask','common_candidate','wave_ratio_to_conventional'],errors='ignore')
                    bins=bins.drop_dims('profile_epsilon',errors='ignore')
                    bins['aw_rmse']=adopt.aw_log_rmse
                    bins['aw_bin_count']=adopt.aw_n_bins
                    save_dataset(bins,output/'magnetic_noise_floor_diagnostics'/f'{name}_{mode}_{j}.nc')
                    if mode=='B1' and j==REFERENCE:
                        np.testing.assert_array_equal(candidate,native[REFERENCE].candidate)
                        reference['summary']=row.copy()
                if mode=='B2' and j==REFERENCE:
                    common=candidate&no_floor
                    row['intersection_with_no_floor']=int(common.sum())
                    row['added_to_no_floor']=int((candidate&~no_floor).sum())
                    row['removed_from_no_floor']=int((no_floor&~candidate).sum())
                    with xr.open_dataset(output/'magnetic_noise_floor_diagnostics'/f'{name}_B1_{j}.nc') as bins:
                        row['match_no_floor_denominator']=xr.concat(
                            [(bins.final&bins.kinetic&bins.matched&no_floor&mask).sum(('time','freq'))/(int(no_floor.sum()) or np.nan)
                             for mask in (True,bins.turnover_mask)],dim=xr.IndexVariable('evaluation_domain',['full','restricted'])).load()
                rows.append(row.expand_dims(condition=[f'{mode}_{j}']))
        result=xr.concat(rows,dim='condition',join='outer').assign_coords(
            mode=('condition',['B1']*5+['B2']*5),psd_floor=('condition',list(map(float,[np.nan,*FLOORS[1:]]))*2))
        result['window_id']=name
        result['window_start']=begin.to_datetime64()
        result['window_end']=end.to_datetime64()
        result['window_duration_sec']=duration
        result['wall_seconds']=perf_counter()-start
        result['worker_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(name,float(result.wall_seconds),flush=True)
        return result.expand_dims(window_center=[w.window_center.values])


def run(archive, output, workers=12):
    from .arase_detection_reevaluation import _single_thread_children
    output.mkdir(parents=True,exist_ok=True)
    for name in ('magnetic_noise_floor_diagnostics','epsilon_objective_profiles'):
        (output/name).mkdir(exist_ok=True)
    with xr.open_dataset(archive/'daw_summary.nc') as old:
        n=old.sizes['window_center']
        detection_thresholds = old.attrs['daw_detection_thresholds']
    effective=min(max(1,workers),n,len(os.sched_getaffinity(0)))
    task=partial(window,archive,output)
    start=perf_counter()
    if effective==1:
        rows=list(map(task,range(n)))
    else:
        with _single_thread_children(),ProcessPoolExecutor(effective,mp_context=get_context('spawn')) as pool:
            rows=list(pool.map(task,range(n)))
    result=xr.concat(rows,dim='window_center',join='outer')
    result.attrs.update(workers=effective,wall_seconds=perf_counter()-start,
                        reference_bin_files='B2_3 uses B1_3',daw_detection_thresholds=detection_thresholds)
    save_dataset(result,output/'magnetic_noise_floor_summary.nc')
    result[['wall_seconds','worker_peak_rss_kib']].to_dataframe().to_csv(output/'magnetic_noise_floor_performance.csv')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    run(args.archive,args.output,args.workers)

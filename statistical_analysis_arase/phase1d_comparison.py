"""Window-level B2 replay and native-range spectral diagnostics for Phase 1-D."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from itertools import product
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from module_handmade import arase_daw_fit as daw, arase_kaw_fit as kaw, arase_turnover as turn
from module_handmade import arase_daw_spectral as sp
from module_handmade.arase_aw_daw_comparison import compare_window
from module_handmade.arase_daw_products import save_dataset
from module_handmade.arase_jacobian import phase_derivative_term

FLOORS = {'none':None,'reference':1e-4,'high':3e-4}
FITS = ('conventional','turnover')


def spectral(raw, base, sources, state, width, elapsed, codes, cfg, begin, restricted):
    used = raw.final
    scope = raw.turnover_mask.values if restricted else np.ones_like(used.values)
    detail = xr.Dataset(dict(used=used,k_perp_fit=raw.corrected_k,rho_i_m=base.rho_i_m,d_e_m=base.d_e_m),
                        attrs={'window_start':str(begin)})
    observed,mapped,phase,flux,jac,fold,unstable = sp.prepare_spectra(detail,sources,state,cfg)
    n_blocks=int(np.ceil(60/cfg.bootstrap_block_sec))
    blocks=np.floor(elapsed/cfg.bootstrap_block_sec).astype(int)
    draws=sp._block_draws(n_blocks,cfg.bootstrap_n if cfg.bootstrap_enabled else 0,cfg.bootstrap_seed)
    freq=np.broadcast_to(base.freq.values,used.shape)
    rows=[]
    for regime, norm, selection, density, component in product(
        ('kaw','iaw'),('rho_i','d_e'),('all_valid','eb_matched'),
        ('fsc','frequency_density','matched_frequency_density','wave_number_density'),sp.AXES['component']):
        reg = codes==daw.IAW if regime=='iaw' else np.isin(codes,[daw.LOW,daw.HIGH])
        mask=raw.spectral.values & scope & reg[:,None]
        if selection=='eb_matched':
            mask &= np.abs(raw.residual.sel(theory='DAW').values)<=cfg.eb_residual_max_dex
        wave=raw['k_rho_i' if norm=='rho_i' else 'k_d_e'].values
        axis=freq if density=='fsc' else wave
        values=mapped[norm][component] if density=='wave_number_density' else observed[component]
        if density in ('wave_number_density','matched_frequency_density'):
            mask &= np.isfinite(jac[norm])
        row,status,_=sp._fit_one(axis,values,mask,width,blocks,draws,60.,cfg)
        span=row['log_wave_number_span']
        rows.append(xr.Dataset(row).assign(regression_status=status,bootstrap_success=row['bootstrap_n_valid']>0,
            span_quality=-1 if status!='success' else (2 if span>=.5 else 1 if span>=.3 else 0)).expand_dims(regime=[regime],normalization=[norm],
            selection=[selection],density=[density],component=[component]))
    payload=xr.Dataset(dict(jacobian_rho_i=(('time','freq'),jac['rho_i']),
        jacobian_d_e=(('time','freq'),jac['d_e']),jacobian_fold=(('time','freq'),fold),
        jacobian_unstable=(('time','freq'),unstable)),coords=base.coords)
    result=xr.combine_by_coords(rows)
    units=sp._empty(cfg,'insufficient_bins').spectral_units
    result['density_units']=xr.concat([units.sel(spectrum_type='wavenumber_psd' if k=='wave_number_density'
                                                else 'frequency_psd',drop=True) for k in result.density.values],
                                      dim=result.density)
    return result,payload


def compare_one(output,name,index):
    begin_wall=perf_counter()
    event=output/'events'/name
    meta=json.loads((event/'prepared.json').read_text())
    archive=event/meta['data_relative'] if 'data_relative' in meta else Path(meta['data'])
    destination=event/'data'
    destination.mkdir(exist_ok=True)
    marker=destination/f'window_{index:02}.nc'
    raw_path=destination/f'window_{index:02}_bins'
    required=['common.nc',*(f'{floor}_{fit}.nc' for floor in FLOORS for fit in FITS)]
    if marker.exists() and all((raw_path/key).is_file() for key in required):
        with xr.open_dataset(marker) as dataset:
            if dataset.attrs.get('notebook_sha256')==meta['notebook_sha256'] and dataset.attrs.get('complete')==1:
                return dataset.load()
    opts=meta['options']
    cfg=sp.SpectralConfig(**meta['spectral'])
    turnover=turn.TurnoverConfig(**dict(meta['turnover'],sensitivity=False,spectral_comparison=False))
    begin=pd.Timestamp(meta['start'])+pd.Timedelta(minutes=index)
    end=begin+pd.Timedelta(minutes=1)
    with ExitStack() as stack:
        def read(path):
            return stack.enter_context(xr.open_dataset(path))
        observed=read(archive/'alfven_fit.nc')
        spin=read(archive/'spin_noise.nc')
        sources=[]
        for path in sorted((archive/'wavelet').glob('*.nc')):
            source=read(path)
            if source.get_index('time').searchsorted(begin)<source.get_index('time').searchsorted(end):
                fields=list(dict.fromkeys([*kaw.SPECTRAL_VARS,*sp.NAMES]))
                sources.append(source[fields].sel(time=slice(begin,end)).load())
        if not sources:
            raise ValueError('No matching cached CWT samples')
        rows=[]
        same_inputs=[]
        raw_path.mkdir(exist_ok=True)
        for condition,floor in FLOORS.items():
            base=kaw._window_inputs(sources,observed.assign_attrs(magnetic_noise_floor_nT2_Hz=np.nan if floor is None else floor),
                begin,end,opts,retain_cwt_times=True,spin_noise=spin,model_inputs=partial(daw._prepare_models,options=opts))
            time=base.time.values
            state=observed.sel(time=time)
            codes=daw._plasma_regime(state,opts)
            width=daw._sample_widths(time,base.sampling_interval_sec.values,begin.to_datetime64(),end.to_datetime64())
            elapsed=(time-begin.to_datetime64())/np.timedelta64(1,'s')
            if condition=='none':
                no_floor=base.candidate
                no_floor_adopted=base.aw_accepted
                no_floor_speed=base.aw_speed
                support=xr.Dataset(dict(regime_code=('time',codes),time_support_sec=('time',width),
                                         projected_flow_kms=base.projected_flow_kms,observed_ratio=base.observed_ratio,
                                         spin_quality=base.spin_quality_mask,geometry_valid=base.geometry_valid,
                                         coherence_valid=base.coherence_valid,x_taylor=base.x_taylor),coords=base.coords)
                for key in ('rho_i_m','rho_e_m','d_e_m','beta_i','beta_e','mass_ratio'):
                    support[key]=base[key]
                for key in ('v_A_obs','B_total_nT','n_e_obs','temp_ion_eV','temp_electron_eV','ion_mass_kg'):
                    support[key]=state[key]
                for key in ('sys_velocity_x','sys_velocity_y','sys_velocity_z'):
                    if key in state:
                        support[key]=state[key]
                if 'sys_velocity_z' in support:
                    support['v_sys_perp_kms']=np.hypot(support.sys_velocity_x,support.sys_velocity_y)/1000
                    support['v_sys_kms']=np.hypot(support.v_sys_perp_kms,support.sys_velocity_z/1000)
                orbit_path=destination/'orbit_context.nc'
                if orbit_path.exists():
                    orbit=read(orbit_path)
                    support=support.merge(orbit.reindex(time=support.time,method='nearest',
                                                        tolerance=pd.Timedelta(seconds=60)).load())
                save_dataset(support,raw_path/'common.nc')
            aw=xr.Dataset(dict(pass_full_after_spin=base.aw_accepted,fit_count=base.aw_n_bins,
                candidate_count=base.aw_n_bins,v_A_fit=base.aw_speed,v_A_obs=state.v_A_obs)).expand_dims(method=['conventional'])
            identity=(base.candidate.values,base.aw_speed.values,base.aw_accepted.values)
            reuse=next(((r,b) for old,r,b in same_inputs if all(np.array_equal(x,y,equal_nan=True)
                       for x,y in zip(identity,old))),None)
            if reuse is None:
                row,bins=compare_window(base,codes,width,aw,np.ones(base.candidate.shape,bool),opts,meta['thresholds'],
                    60.,elapsed,turnover,cfg,methods=('conventional',),modes=('independent_turnover',),profiles=True)
                same_inputs.append((identity,row,bins))
            else:
                row,bins=reuse
            row=row.copy()
            bins=bins.copy()
            row=row.assign_coords(case=list(FITS))
            bins=bins.assign_coords(case=list(FITS))
            counts=[]
            spectral_rows=[]
            wave_metrics=[]
            cached_spectra=[]
            for ci,fit in enumerate(FITS):
                raw=bins.isel(case=ci,drop=True)
                selected = raw.final & raw.kinetic & raw.matched & no_floor
                counts.append(xr.concat([selected.sum(),(selected&raw.turnover_mask).sum()],
                    dim=xr.IndexVariable('evaluation_domain',['full','restricted']))/(int(no_floor.sum()) or np.nan))
                restricted = raw.turnover_mask.values if ci else np.ones_like(raw.final.values)
                key = (raw.corrected_k.values, raw.final.values, raw.spectral.values & restricted,
                       raw.matched.values & restricted)
                match = next(((s,j) for old,s,j in cached_spectra
                              if all(np.array_equal(x,y,equal_nan=True) for x,y in zip(key,old))),None)
                if match is None:
                    sr,jac=spectral(raw,base,sources,state,width,elapsed,codes,cfg,begin,fit=='turnover')
                    cached_spectra.append((key,sr,jac))
                else:
                    sr,jac=match
                detected=row.daw_detected.sel(case=fit,evaluation_domain='full' if ci==0 else 'restricted',drop=True)
                spectral_rows.append(sr.assign(spectrum_from_detected_daw=detected).expand_dims(case=[fit]))
                k=raw.corrected_k
                intrinsic=(1-k*base.projected_flow_kms*1e3/(2*np.pi*base.freq)).where(raw.final)
                xi=xr.full_like(k,np.nan)
                ratio=k*base.rho_i_m/base.x_taylor
                for rg in range(3):
                    mask=raw.final.values&(codes[:,None]==rg)
                    if mask.any():
                        it,jf=np.nonzero(mask)
                        tau=(base.temp_electron_eV/base.temp_ion_eV).values[it]
                        beta=(base.beta_i+base.beta_e).values[it]
                        phase=phase_derivative_term(rg,raw.k_rho_i.values[mask],raw.k_d_e.values[mask],tau,beta)[0]
                        xi.values[mask]=raw.aw_speed.values[it]*1000*phase/np.sqrt(
                            2*1.60217663e-19*base.temp_electron_eV.values[it]/opts['electron_mass_kg'])
                omega_i=intrinsic*base.freq/base.ion_cycl_freq_Hz
                wave_metrics.append(xr.Dataset(dict(
                    omega_over_omega_sc_median=intrinsic.median(),k_to_taylor_median=ratio.where(raw.final).median(),
                    epsilon_at_zero=bool(row.epsilon.sel(case=fit)==0),
                    objective_min=row.objective.sel(case=fit).where(np.isfinite(row.objective.sel(case=fit))).min(),
                    turnover_blocks=len(np.unique(np.floor(elapsed[(raw.fit_mask&raw.turnover_mask).any('freq').values]/10))),
                    )).expand_dims(case=[fit]))
                payload=raw.merge(jac).assign(omega_over_omega_sc=intrinsic,k_to_taylor=ratio.where(raw.final),
                    xi_e=xi,omega_over_omega_i=omega_i,aw_log_rmse=base.aw_log_rmse,aw_n_bins=base.aw_n_bins)
                save_dataset(payload,raw_path/f'{condition}_{fit}.nc')
            row['match_no_floor_denominator']=xr.concat(counts,dim=row.case)
            row['no_floor_initial_count']=int(no_floor.sum())
            row['candidate_intersection_no_floor']=int((base.candidate&no_floor).sum())
            row['candidate_added_no_floor']=int((base.candidate&~no_floor).sum())
            row['candidate_removed_no_floor']=int((no_floor&~base.candidate).sum())
            row['aw_adoption_coverage']=float(width[base.aw_accepted.values].sum()/60)
            row['aw_ratio_median']=(base.aw_speed/state.v_A_obs).where(base.aw_accepted).median()
            row['aw_hfa_speed_median']=state.v_A_obs.where(base.aw_accepted).median()
            row['aw_speed_median']=base.aw_speed.where(base.aw_accepted).median()
            row['aw_fit_log_rmse_median']=base.aw_log_rmse.where(base.aw_accepted).median()
            row['aw_bin_count_median']=base.aw_n_bins.where(base.aw_accepted).median()
            common_adoption=base.aw_accepted & no_floor_adopted
            row['aw_adopted_common_time_sec']=float(width[common_adoption.values].sum())
            row['aw_adoption_gained_time_sec']=float(width[(base.aw_accepted & ~no_floor_adopted).values].sum())
            row['aw_adoption_lost_time_sec']=float(width[(~base.aw_accepted & no_floor_adopted).values].sum())
            row['aw_speed_ratio_to_none_common_median']=(base.aw_speed/no_floor_speed).where(common_adoption).median()
            row['nominal_regime_fraction']=('observed_regime',[width[codes==j].sum()/60 for j in range(5)])
            row['classifiable_regime_fraction']=('observed_regime',[width[codes==j].sum()/width[codes!=daw.INVALID].sum()
                if j!=daw.INVALID and (codes!=daw.INVALID).any() else np.nan for j in range(5)])
            row=row.assign_coords(observed_regime=list(daw.REGIMES))
            row=row.merge(xr.concat(wave_metrics,dim='case')).merge(xr.concat(spectral_rows,dim='case').rename(
                {'regime':'spectral_regime'}))
            rows.append(row.expand_dims(floor=[condition]))
        result=xr.concat(rows,dim='floor',join='outer',data_vars='all',coords='minimal',compat='no_conflicts').assign_coords(
            magnetic_psd_floor=('floor',[np.nan,1e-4,3e-4])).expand_dims(
            window_center=[(begin+pd.Timedelta(seconds=30)).to_datetime64()])
        result=result.assign(event_id=name,window_start=begin.to_datetime64(),window_end=end.to_datetime64(),
            elapsed_seconds=perf_counter()-begin_wall,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        result.attrs.update(notebook_sha256=meta['notebook_sha256'],complete=1)
        save_dataset(result,marker)
        return result


def compare_all(output,events,workers,*,wait_for_preparation=False):
    from concurrent.futures import FIRST_COMPLETED, wait
    from time import sleep
    outstanding=set(events)
    status=[]
    records=[]
    jobs={}
    effective=min(max(1,workers),5)
    print(f'Comparison workers: {effective}; requested {workers}',flush=True)
    with ProcessPoolExecutor(effective) as pool:
        while outstanding or jobs:
            for name in sorted(outstanding.copy()):
                path=output/'configuration'/f'{name}_status.json'
                if not path.exists() and wait_for_preparation:
                    continue
                item=json.loads(path.read_text()) if path.exists() else {
                    'status':'not_prepared','reason':'No preparation status'}
                outstanding.remove(name)
                for i in range(5):
                    if item['status']=='prepared':
                        jobs[pool.submit(compare_one,output,name,i)]=(name,i)
                    else:
                        status.append((name,i,item['status'],item.get('reason','')))
            if not jobs:
                if outstanding:
                    sleep(2)
                continue
            done,_=wait(jobs,timeout=3,return_when=FIRST_COMPLETED)
            for job in done:
                name,i=jobs.pop(job)
                try:
                    records.append(job.result())
                    result='complete'
                    reason=''
                except Exception as exc:
                    result='comparison_failed'
                    reason=f'{type(exc).__name__}: {exc}'
                    import traceback
                    (output/'logs'/f'{name}_window_{i:02}.log').write_text(traceback.format_exc())
                status.append((name,i,result,reason))
                print(name,i,result,reason,flush=True)
    from phase1d_report import report
    report(output,records,status)

"""Replay AW–DAW comparisons independently of the production fit."""
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import perf_counter
import argparse
import json
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import xarray as xr

from . import arase_daw_fit as daw, arase_kaw_fit as kaw
from . import arase_main_component as mc, arase_turnover as turn
from .arase_daw_products import save_dataset, window_directory
from .arase_performance import start_profile, timed, measure

METHODS = ('conventional', 'median', 'central', 'dominant')
TH = ('AW', 'Taylor', 'DAW')
SCOPES = ('full', 'restricted')


@timed('aw_daw_residual_statistics')
def residual_stats(r, times):
    if not r.shape[-1]:
        return np.full((3, 9), np.nan)
    mean = r.mean(axis=1)
    variance = r.var(axis=1)
    square = (r*r).mean(axis=1)
    counts = np.bincount(times)
    moment = np.stack([np.bincount(times, weights=v) for v in r])
    temporal = (moment[:, counts>0]**2/counts[counts>0]).sum(axis=1)/len(times)
    np.testing.assert_allclose(square, mean**2+variance, atol=1e-12)
    median = np.median(r, axis=1)
    return np.column_stack((mean, np.sqrt(variance), np.sqrt(square), median,
                            np.percentile(r,15,axis=1),np.percentile(r,85,axis=1),
                            np.median(abs(r-median[:,None]),axis=1),
                            np.divide(mean**2,square,out=np.full(3,np.nan),where=square>0),temporal))


def compare_window(data, codes, widths, aw, ref_mask, options, thresholds, duration, elapsed, config, spectral, *, methods=METHODS, modes=('fixed_turnover','independent_turnover'), profiles=False):
    grid=kaw._epsilon_grid(options['epsilon_max'])
    base=data.within_taylor_range & data.geometry_valid & data.coherence_valid & data.above_magnetic_noise_floor
    base=(base & data.plasma_input_valid & np.isfinite(data.observed_ratio) & np.isfinite(data.x_taylor)).values
    adopt=(aw.pass_full_after_spin & (aw.fit_count>=options['aw_min_bins']) &
           (aw.candidate_count>=options['aw_min_bins']) & np.isfinite(aw.v_A_fit) & (aw.v_A_fit>0)).values
    candidates=base[None] & adopt[:,:,None]
    np.testing.assert_array_equal(candidates[0],data.candidate.values)
    common=candidates.all(axis=0)
    rows=[]; payload=[]
    for mode in modes:
        for i,method in enumerate(methods):
            parent=common if mode=='fixed_turnover' else candidates[i]
            it,jf=np.nonzero(parent)
            observed=data.observed_ratio.values[parent]
            v=aw.v_A_fit.values[i]
            fields=daw._candidate_fields(data.assign(v_a_use=('time',v)),parent)
            regimes=codes[it]
            taylor=daw._evaluate_bins(fields,regimes,0.)
            solves={}
            @timed('aw_daw_fit_including_solver')
            def fit(mask):
                key=np.packbits(mask).tobytes()
                if key not in solves:
                    eps=np.nan
                    curve=np.full(len(grid),np.nan)
                    profile={}
                    if mask.sum()>=options['min_bins']:
                        sub=[a[mask] for a in fields]
                        obs=np.log10(observed[mask])
                        block=np.floor(elapsed[it[mask]]/spectral.bootstrap_block_sec).astype(int)
                        nb=int(np.ceil(duration/spectral.bootstrap_block_sec))
                        profile={}
                        def loss(e):
                            if profiles and e in profile:
                                ss,nn=profile[e]
                                return np.sqrt(ss.sum()/nn.sum()) if nn.sum()==len(obs) else np.inf
                            pred=daw._evaluate_bins(sub,regimes[mask],e)[2]
                            valid=np.isfinite(pred)&(pred>0)
                            if profiles:
                                residual=obs[valid]-np.log10(pred[valid])
                                profile[e]=(np.bincount(block[valid],weights=residual**2,minlength=nb),
                                            np.bincount(block[valid],minlength=nb))
                            return daw._rms(obs-np.log10(pred)) if valid.all() else np.inf
                        e,curve=kaw._minimize_epsilon(loss,grid)
                        if np.isfinite(loss(e)):
                            eps=e
                    run=mc._evaluation(eps,fields,regimes,observed,options,taylor_solution=taylor)
                    solves[key]=(eps,curve,run,profile)
                return solves[key]
            meta=xr.Dataset(coords={'regime':list(turn.MODEL)})
            reference=np.full(len(it),np.nan)
            keep=ref_mask[parent].copy()
            if mode=='independent_turnover':
                first=fit(np.ones(len(it),bool))[2]
                reference=first['wave']
                xt=taylor[0]
                kt=np.where(regimes==daw.IAW,xt*np.maximum(1,fields[-1]/fields[-2]),xt)
                valid=first['final'] & np.isfinite(kt)&(kt>0)&np.isfinite(reference)&(reference>0)
                cut=np.full(3,np.nan)
                if valid.any():
                    hist,_,_=turn._statistics(np.stack((reference,kt)),np.log10(observed/fields[2]),
                        np.log10(first['predicted']/fields[2]),regimes,it,widths,elapsed,valid,
                        np.asarray(options['kinetic_limits']),duration,spectral.bootstrap_block_sec,config)
                    meta=hist[['cutoff_wave','peak_wave','turnover_status','cumulative_decrease']].sel(wave_domain='reference',drop=True).rename(regime_code='regime')
                    cut=meta.cutoff_wave.sel(cutoff_rule='sustained').values
                keep,_,_=turn.cutoff_mask(cut,regimes,reference,valid)
            packed_keep=mc._pack(data,parent,keep,False)
            overlap=candidates[0]&parent
            union=overlap&(packed_keep|ref_mask)
            jaccard=(overlap&packed_keep&ref_mask).sum()/union.sum() if union.any() else np.nan
            for fit_name,selected in ([('turnover',keep)] if mode=='fixed_turnover' else
                                      [('conventional',np.ones(len(it),bool)),('turnover',keep)]):
                eps,curve,run,profile=fit(selected)
                k=run['k']; rhoe=data.rho_e_m.values[it]
                coords={'theory':list(TH),'metric':['mean','sd','rmse','median','p15','p85','mad','offset_fraction','time_offset_mse']}
                ds=xr.Dataset(dict(epsilon=eps,objective=('epsilon_trial',curve),initial_count=len(it),
                    fit_count=int(selected.sum()),common_candidate_count=int(overlap.sum()),
                    original_conventional_count=int(candidates[0].sum()),turnover_fraction=keep.mean() if len(it) else np.nan,
                    mask_jaccard=jaccard,aw_coverage=widths[adopt[i]].sum()/duration),
                    coords={**coords,'epsilon_trial':grid})
                ds=ds.merge(meta)
                electron=k*rhoe
                limit=np.where(regimes==daw.IAW,spectral.kinetic_min_iaw,spectral.kinetic_min_kaw)
                sp=run['final']&(run['wave']>=limit)&(electron<=spectral.electron_scale_max)
                matched=abs(run['residual'][2])<=.3
                domain=[]
                for name,mask in zip(SCOPES,(np.ones(len(it),bool),keep)):
                    final=run['final']&mask
                    kinetic=run['kinetic']&final
                    n, nk, nm=final.sum(),kinetic.sum(),(kinetic&matched).sum()
                    r=residual_stats(run['residual'][:,final],it[final])
                    coverage=widths[np.unique(it[final])].sum()/duration
                    absolute=nm/len(it) if len(it) else np.nan
                    classification=daw._classify_windows(xr.Dataset(dict(log_rmse_kaw=r[2,2],
                        delta_rmse_aw=r[0,2]-r[2,2],match_kinetic_fraction_03=absolute,f_coverage_nominal=coverage,
                        epsilon_fit_success=np.isfinite(eps),daw_fit_success=np.isfinite(eps),
                        epsilon_at_upper_bound=bool(np.isclose(eps,options['epsilon_max'],rtol=1e-10,atol=0)),
                        rejection_reason='fitting_failed')),thresholds)
                    use=sp&mask
                    def q(a):
                        return np.percentile(a[np.isfinite(a)],[25,50,75]) if np.isfinite(a).any() else [np.nan]*3
                    times=np.unique(it[final])
                    observed_speed = aw.v_A_obs
                    if 'method' in observed_speed.dims:
                        observed_speed = observed_speed.sel({'method': method})
                    obs = observed_speed.values[times]
                    wave=run['wave'][use]
                    domain.append(classification.assign(residual=(('theory','metric'),r),
                        retained_fraction=n/len(it) if len(it) else np.nan,kinetic_fraction=nk/n if n else np.nan,
                        conditional_match=nm/nk if nk else np.nan,valid_count=int(n),kinetic_count=int(nk),
                        matched_count=int(nm),absolute_match_conventional_denominator=nm/candidates[0].sum() if candidates[0].any() else np.nan,
                        speed=('quartile',q(v[times])),speed_hfa_ratio=('quartile',q(v[times]/obs)),
                        epsilon_speed=('quartile',q(eps*v[times])),spectral_count=int(use.sum()),
                        spectral_match_count=int((use&matched).sum()),spectral_span=np.ptp(np.log10(wave)) if len(wave) else np.nan,
                        spectral_coverage=widths[np.unique(it[use])].sum()/duration,
                        spectral_blocks=len(np.unique(np.floor(elapsed[it[use]]/spectral.bootstrap_block_sec))),
                        wave_range=('bound',[wave.min(),wave.max()] if len(wave) else [np.nan]*2))
                        .expand_dims(evaluation_domain=[name]))
                ds=ds.merge(xr.concat(domain,dim='evaluation_domain')).assign_coords(quartile=[25,50,75],bound=['min','max'])
                pack=lambda x,fill=np.nan:mc._pack(data,parent,x,fill)
                arrays=dict(candidate=pack(np.ones(len(it),bool),False),turnover_mask=packed_keep,
                    fit_mask=pack(selected,False), reference_wave=pack(reference), corrected_k=pack(k),
                    corrected_wave=pack(run['wave']), k_rho_i=pack(k*fields[-2]),k_d_e=pack(k*fields[-1]),k_rho_e=pack(electron),
                    final=pack(run['final'],False),kinetic=pack(run['kinetic'],False),
                    matched=pack(matched&run['final'],False),spectral=pack(sp,False))
                raw=xr.Dataset({n:(('time','freq'),z) for n,z in arrays.items()},
                               coords={'time':data.time,'freq':data.freq})
                raw['residual']=(('theory','time','freq'),pack(run['residual']))
                raw['theory_eb']=(('time','freq'),pack(run['predicted']))
                raw['aw_speed']=('time',v); raw['aw_adopted']=('time',adopt[i])
                if profiles and profile:
                    trials=sorted(profile)
                    sums,counts=map(np.stack,zip(*(profile[e] for e in trials)))
                    raw=raw.assign_coords(profile_epsilon=trials)
                    raw['block_residual_squares']=(('profile_epsilon','block'),sums)
                    raw['block_valid_count']=(('profile_epsilon','block'),counts)
                    reconstructed=np.sqrt(sums.sum(axis=1)/np.maximum(counts.sum(axis=1),1))
                    reconstructed[counts.sum(axis=1)!=selected.sum()]=np.inf
                    np.testing.assert_allclose(reconstructed[np.searchsorted(trials,grid)],curve,atol=1e-12)

                tag=f'{mode}/{method}/{fit_name}'
                rows.append(ds.expand_dims(case=[tag])); payload.append(raw.expand_dims(case=[tag]))
    s=xr.concat(rows,dim='case',join='outer',data_vars='all')
    b=xr.concat(payload,dim='case',data_vars='all',join='outer').assign_coords(theory=list(TH))
    for z in (s,b):
        z.coords.update({k:('case',[tag.split('/')[i] for tag in z.case.values])
                         for i,k in enumerate(('comparison_mode','aw_method','daw_method'))})
    b['observed_eb']=data.observed_ratio
    b['taylor_k_rho_i']=data.x_taylor
    b['regime']=('time',codes)
    b['fixed_turnover_mask']=(('time','freq'),ref_mask)
    b['common_candidate']=(('time','freq'),common)
    ratios=np.full(b.corrected_k.shape,np.nan)
    both=np.full((len(rows),2,3,9),np.nan)
    for n,tag in enumerate(b.case.values):
        mode,method,style=tag.split('/')
        baseline=b.sel(case=f'{mode}/conventional/{style}')
        with np.errstate(divide='ignore',invalid='ignore'):
            ratios[n]=(b.corrected_k.isel(case=n)/baseline.corrected_k).where(b.final.isel(case=n)&baseline.final)
        cases=[p for p in b.case.values if p.startswith(mode+'/') and p.endswith('/'+style)]
        group=b.sel(case=cases)
        shared=group.final.values.all(axis=0)
        for j,m in enumerate((shared,shared&group.turnover_mask.values.all(axis=0))):
            both[n,j]=residual_stats(b.residual.values[n][:,m],np.nonzero(m)[0])
    s['common_residual']=(('case','evaluation_domain','theory','metric'),both)
    s['time_within_residual_mse']=s.residual.sel(metric='rmse',drop=True)**2-s.residual.sel(metric='time_offset_mse',drop=True)
    full=s.kinetic_count.sel(evaluation_domain='full',drop=True)
    s['retained_kinetic_fraction']=s.kinetic_count.sel(evaluation_domain='restricted',drop=True)/full.where(full>0)
    b['wave_ratio_to_conventional']=(('case','time','freq'),ratios)
    return s,b


def _window(archive, aw_path, output, i):
    from .arase_daw_spectral import SpectralConfig
    profile=start_profile()
    folder=output/'aw_daw_comparison_diagnostics'
    with ExitStack() as stack:
        def read(path):
            return stack.enter_context(xr.open_dataset(path))
        state=read(archive/'alfven_fit.nc').load()
        spin=read(archive/'spin_noise.nc')
        old=read(archive/'daw_summary.nc')
        with measure('aw_fit_loading'):
            aw=read(aw_path).sel(aw_range='model').sel({'method':list(METHODS)}).load()
        options=json.loads(old.attrs['daw_fit_settings'])
        thresholds=json.loads(old.attrs['daw_detection_thresholds'])
        archived_turnover=read(archive/'turnover_summary.nc')
        config=turn.TurnoverConfig(**dict(json.loads(archived_turnover.attrs['turnover_config']),
                                         sensitivity=False,spectral_comparison=False))
        spec=SpectralConfig(**json.loads(archived_turnover.attrs['spectral_config']))
        if (float(state.attrs['magnetic_noise_floor_nT2_Hz'])!=1e-4
                or float(aw.attrs['magnetic_noise_floor_nT2_Hz'])!=1e-4):
            raise ValueError('Phase 1-A requires the 1e-4 nT^2/Hz magnetic PSD floor')
        sources=[read(p) for p in sorted((archive/'wavelet').glob('*.nc'))]
        start=perf_counter()
        prior=old.isel(window_center=i)
        begin,end=map(pd.Timestamp,(prior.window_start.values,prior.window_end.values))
        duration=float(prior.window_duration_sec)
        name=window_directory(folder,begin,duration).name
        data=kaw._window_inputs(sources,state,begin,end,options,retain_cwt_times=True,
                                spin_noise=spin,model_inputs=partial(daw._prepare_models,options=options))
        t=data.time.values
        change=aw.sel(time=t)
        local=state.sel(time=t)
        codes=daw._plasma_regime(local,options)
        cadence=data.sampling_interval_sec.values
        widths=daw._sample_widths(t,cadence,begin.to_datetime64(),min(end,pd.Timestamp(prior.window_data_end.values)).to_datetime64())
        mask=read(archive/'turnover_diagnostics'/f'turnover_{name}.nc').cutoff_mask.sel(cutoff_rule='sustained')
        ref=mask.reindex(time=data.time,freq=data.freq,fill_value=False).values
        summary,bins=compare_window(data,codes,widths,change,ref,options,thresholds,duration,
                                     (t-begin.to_datetime64())/np.timedelta64(1,'s'),config,spec)
        save_dataset(bins,folder/f'aw_daw_{name}.nc')
        summary=summary.assign(window_id=name,window_start=begin.to_datetime64(),window_end=end.to_datetime64(),
                               wall_seconds=perf_counter()-start)
        summary['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        profile.save(folder/f'performance_{name}.csv')
        print(name,float(summary.wall_seconds),flush=True)
        return summary.expand_dims(window_center=[prior.window_center.values])


def run(archive, aw_path, output, workers=12):
    start=perf_counter()
    with xr.open_dataset(archive/'daw_summary.nc') as old:
        count=old.sizes['window_center']
        thresholds=json.loads(old.attrs['daw_detection_thresholds'])
    cpus=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    memory=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
    effective=min(max(1,workers),count,cpus,max(1,memory//(5*1024**2)))
    output.mkdir(parents=True,exist_ok=True)
    (output/'aw_daw_comparison_diagnostics').mkdir(exist_ok=True)
    work=partial(_window,archive,aw_path,output)
    if effective==1:
        rows=list(map(work,range(count)))
    else:
        from .arase_detection_reevaluation import _single_thread_children
        with _single_thread_children(),ProcessPoolExecutor(effective,mp_context=get_context('spawn')) as pool:
            rows=list(pool.map(work,range(count)))
    summary=xr.concat(rows,dim='window_center',join='outer',data_vars='all')
    with xr.open_dataset(archive/'turnover_summary.nc') as archived:
        summary['fixed_reference_cutoff']=archived.cutoff_wave.sel(
            wave_domain='reference',cutoff_rule='sustained',drop=True).rename(regime_code='regime').load()
    summary.attrs.update(detection_thresholds=json.dumps(thresholds),status_scope='A conditional on common initial candidates; B method-specific')
    summary.attrs.update(workers=effective,total_wall_seconds=perf_counter()-start)
    save_dataset(summary,output/'aw_daw_comparison_summary.nc')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','aw_path','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=12)
    args=p.parse_args()
    run(args.archive,args.aw_path,args.output,args.workers)

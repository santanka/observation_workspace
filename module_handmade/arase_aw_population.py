"""Phase 1-A AW diagnostics on saved CWT inputs and on the native time grid."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import xarray as xr

from . import arase_alfven_fit as aw, arase_daw_fit as daw
from .arase_daw_products import save_dataset, window_directory
from .arase_main_component import _bin_ids, _peak_region
from .arase_performance import measure, start_profile, timed

METHODS = ('conventional', 'median', 'central', 'dominant', 'robust')
RANGES = ('rho_i_0.5', 'rho_i_0.8', 'rho_i_1.0', 'model')
STATS = ('v_A_fit', 'log_speed_ratio', 'fit_rmse', 'full_rmse', 'candidate_count',
         'fit_count', 'selection_fraction')
STATUS = ('no_candidates', 'insufficient_parent', 'insufficient_selected', 'unresolved', 'ambiguous', 'fitted')
DIMS = ('aw_range', 'method', 'time')


@dataclass(frozen=True)
class PopulationConfig:
    eb_step_dex: float = .05
    smooth_bins: float = 1.
    peak_prominence: float = .1
    peak_tie_ratio: float = .9
    huber_delta_dex: float = .3

    def __post_init__(self):
        values = tuple(asdict(self).values())
        if (not np.isfinite(values).all() or min(self.eb_step_dex,self.huber_delta_dex)<=0
                or self.smooth_bins<0 or not 0<self.peak_prominence<=1 or not 0<self.peak_tie_ratio<=1):
            raise ValueError('Invalid histogram or Huber settings')


def _quantiles(values, mask, quantiles):
    """Row-wise linear quantiles on finite masked samples, including tied values."""
    order = np.sort(np.where(mask,values,np.inf),axis=1)
    n = mask.sum(axis=1)
    index = np.maximum(n-1,0)[:,None]*np.asarray(quantiles)
    left, right = np.floor(index).astype(int),np.ceil(index).astype(int)
    lo, hi = np.take_along_axis(order,left,axis=1),np.take_along_axis(order,right,axis=1)
    with np.errstate(invalid='ignore'):
        return np.where(n[:,None]>0,lo+(hi-lo)*(index-left),np.nan)


def _mean(y, mask):
    n=mask.sum(axis=1)
    return np.divide(np.where(mask,y,0.).sum(axis=1),n,out=np.full(len(n),np.nan),where=n>0)


def huber_location(y, mask, delta):
    """Solve the monotone Huber score at all times in a chunk."""
    if len(y)>1024:
        return np.concatenate([huber_location(y[i:i+1024],mask[i:i+1024],delta)
                               for i in range(0,len(y),1024)])
    active = mask.any(axis=0)
    if not active.any():
        return np.full(len(y),np.nan)
    y,mask=y[:,active],mask[:,active]
    lo = np.min(np.where(mask,y,np.inf),axis=1)
    hi = np.max(np.where(mask,y,-np.inf),axis=1)
    valid=mask.any(axis=1)
    lo,hi=np.where(valid,lo,0.),np.where(valid,hi,0.)
    for _ in range(40):
        mid=(lo+hi)/2
        score=np.where(mask,np.clip(y-mid[:,None],-delta,delta),0.).sum(axis=1)
        above=score>0
        below=score<0
        lo=np.where(below,lo,mid)
        hi=np.where(above,hi,mid)
    return np.where(valid,(lo+hi)/2,np.nan)


@timed('aw_population_estimators')
def fit_rows(y, parent, min_bins, config):
    parent = parent & np.isfinite(y)
    n = parent.sum(axis=1)
    p = _quantiles(y,parent,[.15,.5,.85])
    central=parent & (y>=p[:,0,None]) & (y<=p[:,2,None])
    dominant=np.zeros_like(parent)
    peak_status=np.where(n==0,0,1).astype('int8')
    peak=np.full((len(y),3),np.nan)
    peaks=np.zeros(len(y),dtype='int16')
    for i in np.flatnonzero(n>=min_bins):
        values=y[i,parent[i]]
        ids=_bin_ids(values,config.eb_step_dex)
        first,last=ids.min()-4,ids.max()+4
        edges=np.arange(first,last+2)*config.eb_step_dex
        h=np.bincount(ids-first,minlength=len(edges)-1)
        status, location, limits, maxima, _ = _peak_region(h,edges,config)
        peak[i]=location,*limits
        peaks[i]=len(maxima)
        if status=='resolved':
            dominant[i]=parent[i] & (y[i]>=limits[0]) & (y[i]<limits[1])
            peak_status[i]=5 if dominant[i].sum()>=min_bins else 2
        else:
            peak_status[i]=STATUS.index(status)
    selections = (parent,parent,central,dominant,parent)
    counts = np.stack([m.sum(axis=1) for m in selections])
    status = np.where(n==0,0,np.where(n<min_bins,1,np.where(counts<min_bins,2,5))).astype('int8')
    status[3]=peak_status
    center=np.stack((_mean(y,parent),p[:,1],_mean(y,central),_mean(y,dominant),
                     huber_location(y,parent,config.huber_delta_dex)))
    center[status!=5]=np.nan
    residual=y[None,:,:]-center[:,:,None]
    fit=np.sqrt(np.stack([_mean(residual[i]**2,m) for i,m in enumerate(selections)]))
    full=np.sqrt(np.stack([_mean(r**2,parent) for r in residual]))
    subset_percentiles=np.stack((p,p,_quantiles(y,central,[.15,.5,.85]),
                                  _quantiles(y,dominant,[.15,.5,.85]),p))
    return dict(location=center,fit_rmse=fit,full_rmse=full,fit_count=counts,fit_status=status,
                residual_percentile=p[None,:,:]-center[:,:,None],peak=peak,significant_peaks=peaks,
                fit_residual_percentile=subset_percentiles-center[:,:,None],
                selected=np.stack((central,dominant)),parent=parent)


def _source_diagnostics(source, state):
    spec=source[aw.SPECTRAL_VARS].sel(time=source.get_index('time').intersection(state.get_index('time')))
    spec=spec.isel(freq=spec.freq.values>=state.attrs['min_spacecraft_frequency_hz']).load()
    state=state.sel(time=spec.time)
    flow=aw._positive(abs(state.sys_velocity_x*spec.svd_kperp_hat_x_FAC
                          + state.sys_velocity_y*spec.svd_kperp_hat_y_FAC))
    ratio,geometry,coherence,noise=aw._eb_quality(spec,state.attrs['coherence_squared_min'],
        aw.saved_limit(state.attrs,'min_anisotropy'),aw.saved_limit(state.attrs,'magnetic_noise_floor_nT2_Hz'))
    wave=(aw._positive(state.ion_thermal_speed)/flow)*(aw._positive(spec.freq)/aw._positive(state.ion_cycl_freq_Hz))
    return xr.Dataset(dict(ratio=ratio.where(geometry&coherence&noise),krho=wave.where(geometry)),
                      attrs={'sampling_interval_sec':source.attrs['sampling_interval_sec']})


def compare_segment(diag, state, config, *, limits, beta_high, mass_factor, electron_mass, min_bins, rmse):
    state=state.sel(time=diag.time)
    ratio=diag.ratio.transpose('time','freq').values
    with np.errstate(divide='ignore',invalid='ignore'):
        y=np.log10(ratio)
    krho=diag.krho.transpose('time','freq').values
    options=dict(electron_mass_kg=electron_mass,beta_high=beta_high,electron_beta_factor=mass_factor,aw_limits=limits)
    arho=xr.DataArray(krho,coords=dict(time=diag.time,freq=diag.freq))
    regime, k_model, k_limit, _, _, _, _=daw._aw_model_geometry(state,arho,options)
    regime,k_model,k_limit=regime.values,k_model.transpose('time','freq').values,k_limit.values
    obs=state.v_A_obs.values
    spin=state.spin_quality_mask.fillna(False).astype(bool).values
    parents=[np.isfinite(y)&(krho<=limit) for limit in (.5,.8,1.)]
    parents.append(np.isfinite(y)&(k_model<=k_limit[:,None]))
    seen={}
    fits=[]
    for parent in parents:
        key=np.packbits(parent).tobytes()
        if key not in seen:
            seen[key]=fit_rows(y,parent,min_bins,config)
        fits.append(seen[key])
    def stack(name):
        return np.stack([result[name] for result in fits])
    location=stack('location')
    speed=10**location
    with np.errstate(divide='ignore',invalid='ignore'):
        reference=np.where(np.isfinite(obs)&(obs>0),np.log10(obs),np.nan)
    fit_status=stack('fit_status')
    n=np.stack([x.sum(axis=1) for x in parents])
    count=stack('fit_count')
    full,fit=stack('full_rmse'),stack('fit_rmse')
    pass_fit=(fit_status==5)&(fit<=rmse)
    pass_full=(fit_status==5)&(full<=rmse)
    result=xr.Dataset({
        'v_A_fit':(DIMS,speed,{'units':'km/s'}),'log_speed_ratio':(DIMS,location-reference),
        'fit_rmse':(DIMS,fit,{'units':'dex'}),'full_rmse':(DIMS,full,{'units':'dex'}),
        'fit_count':(DIMS,count),'candidate_count':(('aw_range','time'),n),
        'selection_fraction':(DIMS,count/np.where(n[:,None,:]>0,n[:,None,:],np.nan)),
        'fit_status':(DIMS,fit_status,{'codes':json.dumps(dict(enumerate(STATUS)))}),
        'pass_fit_rmse':(DIMS,pass_fit),'pass_full_rmse':(DIMS,pass_full),
        'pass_fit_after_spin':(DIMS,pass_fit&spin),'pass_full_after_spin':(DIMS,pass_full&spin),
        'residual_percentile':((*DIMS,'percentile'),stack('residual_percentile')),
        'fit_residual_percentile':((*DIMS,'percentile'),stack('fit_residual_percentile')),
        'dominant_peak':(('aw_range','time','peak_stat'),stack('peak')),
        'significant_peaks':(('aw_range','time'),stack('significant_peaks')),
        'regime':('time',regime,{'codes':json.dumps(dict(enumerate(daw.REGIMES)))}),
        'wave_upper':(('aw_range','time'),np.vstack([np.broadcast_to(v,len(obs)) for v in (.5,.8,1.)]+[k_limit])),
        'v_A_obs':('time',obs,{'units':'km/s'}),'spin_pass':('time',spin),
        'cadence_sec':('time',np.full(len(obs),diag.attrs['sampling_interval_sec'])),
    },coords=dict(aw_range=list(RANGES),method=list(METHODS),time=diag.time,percentile=[15,50,85],
                  peak_stat=['mode','lower','upper']))
    delta=location-location[2:3]
    delta[3]=np.nan
    result['log_speed_vs_rho_i_1']=(DIMS,delta)
    result['log_speed_vs_conventional']=(DIMS,location-location[:,0:1])
    raw=xr.Dataset({
        'log_eb':(('time','freq'),y,{'definition':'log10(E/B in km/s)'}),
        'log_eb_over_observed':(('time','freq'),y-reference[:,None]),
        'k_rho_i':(('time','freq'),krho),'k_model':(('time','freq'),k_model),
        'parent_mask':(('aw_range','time','freq'),np.stack(parents)),
        'population_mask':(('aw_range','selection','time','freq'),stack('selected')),
    },coords=dict(time=diag.time,freq=diag.freq,aw_range=list(RANGES),selection=['central','dominant']))
    return result,raw


def window_summary(ds,start,end,duration,step):
    times=ds.time.values
    limits=pd.date_range(pd.Timestamp(start),pd.Timestamp(end),freq=pd.Timedelta(seconds=step),inclusive='left')
    windows=[]
    for begin in limits:
        stop=begin+pd.Timedelta(seconds=duration)
        take=(times>=begin.to_datetime64())&(times<min(stop,pd.Timestamp(end)).to_datetime64())
        w=ds.isel(time=take)
        widths=daw._sample_widths(w.time.values,w.cadence_sec.values,begin.to_datetime64(),
                                 min(stop,pd.Timestamp(end)).to_datetime64()) if take.any() else np.empty(0)
        subset=w.fit_status.values==5
        common=subset.all(axis=1,keepdims=True)
        valid=np.stack([subset,np.broadcast_to(common,subset.shape)])
        spins=w.spin_pass.values
        stats=np.full((2,len(RANGES),len(METHODS),len(STATS),3),np.nan)
        counts=np.zeros((2,len(RANGES),len(METHODS),len(STATS)),int)
        for j,name in enumerate(STATS):
            values=w[name].broadcast_like(w.v_A_fit).transpose(*DIMS).values
            select=np.isfinite(values)&valid
            counts[...,j]=select.sum(axis=-1)
            if take.any():
                shape=select.shape
                stats[...,j,:]=_quantiles(np.broadcast_to(values,shape).reshape(-1,shape[-1]),
                                           select.reshape(-1,shape[-1]),[.25,.5,.75]).reshape(*shape[:-1],3)
        initial=(w.candidate_count>0).values[:,None,:]
        norm=initial.sum(axis=-1)
        before=w.pass_full_rmse.values
        spin_den=before.sum(axis=-1)
        denom=np.where(norm>0,norm,np.nan)
        row=xr.Dataset({
            'statistics':(('time_scope',*DIMS[:2],'quantity','quartile'),stats),
            'stat_sample_count':(('time_scope',*DIMS[:2],'quantity'),counts),
            'coverage':(('time_scope',*DIMS[:2]),(valid&spins).astype(float)@widths/duration),
            'fit_coverage':(('time_scope',*DIMS[:2]),valid.astype(float)@widths/duration),
            'adopted_coverage':(DIMS[:2],(w.pass_full_after_spin.values.astype(float)@widths)/duration),
            'failure_fraction':(DIMS[:2],(initial&~subset).sum(axis=-1)/denom),
            'spin_rejection_fraction':(DIMS[:2],(before&~spins).sum(axis=-1)/np.where(spin_den>0,spin_den,np.nan)),
            'spin_candidate_rejection_fraction':(DIMS[:1],((initial&~spins).sum(axis=-1)/denom)[:,0]),
            'v_A_obs_quartiles':('quartile',np.nanpercentile(w.v_A_obs.values,[25,50,75])
                                 if np.isfinite(w.v_A_obs.values).any() else np.full(3,np.nan)),
            'window_id':window_directory(Path('.'),begin,duration).name,
            'window_start':begin.to_datetime64(),'window_end':stop.to_datetime64(),'window_duration_sec':duration,
            'window_status':'available' if take.any() and bool(initial.any()) else 'no_aw_candidates',
        },coords=dict(time_scope=['method','common'],aw_range=list(RANGES),method=list(METHODS),
                      quantity=list(STATS),quartile=[25,50,75]))
        windows.append(row.expand_dims(window_center=[begin+pd.Timedelta(seconds=duration/2)]))
    return xr.concat(windows,dim='window_center')


@timed('aw_population_analysis')
def analyze(state, segments, start, end, data_dir, *, diagnostics=None, config=PopulationConfig(),
            limits=(1.,.8,1.), beta_high=.5, mass_factor=1., electron_mass=9.1093837139e-31,
            min_bins=10, rmse=.3, duration=60., step=60., model_reference=None):
    if not np.isclose(aw.saved_limit(state.attrs,'magnetic_noise_floor_nT2_Hz') or 0.,1e-4,rtol=0,atol=0):
        raise ValueError('Phase 1-A requires Section 9 inputs using the 1e-4 nT^2/Hz floor')
    if min_bins!=state.attrs['min_valid_bins']:
        raise ValueError('Section 9 and comparison use different minimum bin counts')
    options=dict(config=config,limits=limits,beta_high=beta_high,mass_factor=mass_factor,
                 electron_mass=electron_mass,min_bins=min_bins,rmse=rmse)
    data_dir=Path(data_dir)
    raw_dir=data_dir/'alfven_fit_diagnostics'
    raw_dir.mkdir(parents=True,exist_ok=True)
    paths=[]
    rows=[]
    sources=diagnostics if diagnostics is not None else (_source_diagnostics(s,state) for s in segments)
    for diag in sources:
        if not diag.sizes['time'] or not diag.sizes['freq']:
            continue
        row,raw=compare_segment(diag,state,**options)
        rows.append(row)
        path=raw_dir/f'aw_{np.datetime_as_string(diag.time.values[0],unit="ns").replace(":","")}.nc'
        save_dataset(raw,path)
        paths.append(path)
    if not rows:
        raise ValueError('No saved AW input samples in the selected event')
    result=xr.concat(rows,dim='time').sortby('time')
    if not result.get_index('time').is_unique:
        raise ValueError('Overlapping AW diagnostic segments')
    conventional=result.v_A_fit.sel({'method':'conventional'}).isel(aw_range=slice(0,3)).values
    prior=state.v_A_fit.sel(time=result.time,K=[.5,.8,1.]).transpose('K','time').values
    np.testing.assert_allclose(conventional,prior,rtol=1e-12,atol=0,equal_nan=True)
    if model_reference is not None:
        held=result.get_index('time').intersection(model_reference.get_index('time'))
        where=dict(aw_range='model',method='conventional',time=held)
        actual=model_reference.sel(time=held)
        calculated=result.sel(aw_range='model',time=held).isel(method=0)
        finite=np.isfinite(actual.aw_n_bins) & np.isfinite(actual.aw_limit)
        held=held[finite.values]
        where['time']=held
        actual=actual.sel(time=held)
        calculated=calculated.sel(time=held)
        np.testing.assert_array_equal(calculated.candidate_count,actual.aw_n_bins)
        np.testing.assert_array_equal(result.wave_upper.sel(aw_range='model',time=held),actual.aw_limit)
        # The archived Section 10 reduction can sum float32 spectra in a different order.
        np.testing.assert_allclose(calculated.v_A_fit,actual.aw_speed,rtol=2e-5,atol=0,equal_nan=True)
        np.testing.assert_allclose(calculated.full_rmse,actual.aw_log_rmse,rtol=0,atol=1e-5,equal_nan=True)
        delta=np.log10(actual.aw_speed.values/calculated.v_A_fit.values)
        result['v_A_fit'].loc[where]=actual.aw_speed.values
        result['log_speed_ratio'].loc[where]=calculated.log_speed_ratio.values+delta
        result['residual_percentile'].loc[where]=calculated.residual_percentile.values-delta[:,None]
        result['fit_residual_percentile'].loc[where]=calculated.fit_residual_percentile.values-delta[:,None]
        result['log_speed_vs_conventional'].loc[dict(aw_range='model',time=held)] -= delta
        for name in ('fit_rmse','full_rmse'):
            result[name].loc[where]=actual.aw_log_rmse.values
            passed=np.isfinite(actual.aw_speed.values)&(actual.aw_log_rmse.values<=rmse)
            mode='fit' if name=='fit_rmse' else 'full'
            result[f'pass_{mode}_rmse'].loc[where]=passed
            result[f'pass_{mode}_after_spin'].loc[where]=passed&calculated.spin_pass.values
    result.attrs.update(magnetic_noise_floor_nT2_Hz=1.e-4,rmse_limit_dex=rmse,min_bins=min_bins,
        frequency_min_hz=state.attrs['min_spacecraft_frequency_hz'],config=json.dumps(asdict(config)),
        diagnostic_paths=json.dumps([str(path.relative_to(data_dir)) for path in paths]),
        wave_number='Section 9 Taylor ion gyroradius; Section 10 max(ion gyroradius,electron inertial length) for IAW',
        spin_stage='Fits are computed before spin screening; both RMSE diagnostics have explicit post-spin flags.')
    windows=window_summary(result,start,end,duration,step)
    save_dataset(result,data_dir/'alfven_fit_comparison.nc')
    save_dataset(windows,data_dir/'alfven_fit_window_summary.nc')
    return result,windows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--figures',type=Path)
    parser.add_argument('--plot-only',action='store_true')
    parser.add_argument('--plot-workers',type=int,default=1)
    parser.add_argument('--reuse-figures',action='store_true')
    args=parser.parse_args()
    profile=start_profile()
    if not args.plot_only:
        with ExitStack() as stack:
            state=stack.enter_context(xr.open_dataset(args.archive/'alfven_fit.nc')).load()
            daw_state=stack.enter_context(xr.open_dataset(args.archive/'daw_summary.nc')).load()
            files=sorted((args.archive/'wavelet').glob('*.nc'))
            segments=[stack.enter_context(xr.open_dataset(path)) for path in files]
            options=json.loads(daw_state.attrs['daw_fit_settings'])
            result,_=analyze(state,segments,daw_state.window_start.values[0],daw_state.window_end.values[-1],args.output,
                beta_high=options['beta_high'],mass_factor=options['electron_beta_factor'],
                electron_mass=options['electron_mass_kg'], limits=options['aw_limits'],min_bins=options['aw_min_bins'],
                rmse=options['aw_rmse_dex'],duration=float(daw_state.window_duration_sec[0]),
                step=float(daw_state.window_step_sec[0]),model_reference=daw_state)
            archived=daw_state.aw_speed.reindex(time=result.time)
            calc=result.v_A_fit.sel(aw_range='model').sel({'method':'conventional'})
            present=result.get_index('time').isin(daw_state.get_index('time'))
            np.testing.assert_allclose(calc.values[present],archived.values[present],rtol=1e-12,atol=0,equal_nan=True)
            print(f'Maximum difference from archived Section 10 speed: {float(abs(calc-archived).max()):.8g} km/s')
    if args.figures:
        from .arase_aw_population_plots import render_saved
        with measure('aw_population_figures'):
            render_saved(args.output,args.figures,dpi=150,workers=args.plot_workers,reuse=args.reuse_figures)
    profile.save(args.output/'aw_phase_1a_performance.csv')


if __name__=='__main__':
    main()

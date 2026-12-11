"""Reevaluate saved DAW solutions and regressions without fitting again."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import argparse
import csv
import json
import os
import resource

import numpy as np
import xarray as xr

from . import arase_daw_fit as daw, arase_daw_spectral as spectral, arase_turnover as turnover
from .arase_daw_products import save_dataset

DOMAINS = ('full', 'restricted')
STATUS = ('not_evaluated', 'insufficient_evaluation_data', 'fitting_failed', 'undetected', 'detected')
SPANS = (0., .2, .3, .5, 1.)
THRESHOLDS = 'daw_detection_thresholds'
CHECKS = ('fit_success','log_rmse','delta_rmse_aw','kinetic_match','nominal_coverage','epsilon_bound')


def _ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=den>0)


def _taylor_residual(bins, plasma_path, codes):
    if 'taylor_eb_residual' in bins:
        return bins.taylor_eb_residual.values
    if plasma_path is None:
        raise ValueError('The legacy bin file requires its matching alfven_fit.nc to recover Taylor E/B')
    names = ['rho_i_m','d_e_m','temp_electron_eV','temp_ion_eV','beta_i_obs','beta_e_obs']
    with xr.open_dataset(plasma_path) as source:
        missing = [name for name in names if name not in source]
        state = source[[name for name in names if name in source]].reindex(time=bins.time).load()
    if missing:
        with xr.open_dataset(Path(plasma_path).with_name('daw_summary.nc')) as companion:
            state = state.merge(companion[missing].reindex(time=bins.time).load(),join='exact')
    wave = bins.taylor_normalized_wave.values
    result = np.full_like(wave,np.nan)
    active = bins.initial_candidate.values.any(axis=1)
    for code in range(3):
        times = (codes==code) & active
        if not times.any():
            continue
        p = state.isel(time=times)
        ratio = (p.d_e_m/p.rho_i_m).values[:,None]
        tau = (p.temp_electron_eV/p.temp_ion_eV).values[:,None]
        beta = (p.beta_i_obs+p.beta_e_obs).values[:,None]
        x = wave[times]/np.maximum(1.,ratio) if code==daw.IAW else wave[times]
        _, eb = daw.phase_and_eb(code,x,x*ratio,tau,beta)
        with np.errstate(invalid='ignore',divide='ignore'):
            result[times] = bins.log_normalized_observed_eb.values[times]-np.log10(eb)
    return result


def evaluate(row, bins, thresholds, *, plasma_path=None, kinetic_limits=None):
    """Use each method's final mask for detection and the intersection for comparison."""
    methods = xr.IndexVariable('method', list(turnover.METHODS))
    domain = xr.IndexVariable('evaluation_domain', list(DOMAINS))
    coords = {'method':methods,'evaluation_domain':domain}
    dims = tuple(coords)
    shape = (len(methods),len(domain))
    info = {k:row[k] for k in ('window_id','window_start','window_end','window_duration_sec')}
    fit = row.get('daw_fit_success',xr.DataArray(np.zeros(len(methods),bool),coords={'method':methods})).fillna(False)
    bound = row.get('epsilon_at_upper_bound',~fit).fillna(True)
    fit, bound = fit.astype(bool),bound.astype(bool)
    if bins is not None:
        if bins.attrs.get('window_id') != row.window_id.item():
            raise ValueError('Bin file window ID does not match summary')
        for name in ('window_start','window_end'):
            if np.datetime64(bins.attrs[name],'ns') != row[name].values:
                raise ValueError(f'Incompatible {name} in {bins.attrs["window_id"]}')
        if not np.isclose(float(bins.attrs['reference_epsilon']),float(row.reference_epsilon),rtol=0.,atol=0.):
            raise ValueError('Reference epsilon differs between the saved inputs')
        if list(bins.method.values) != list(methods.values):
            raise ValueError('Saved method order differs from the evaluation schema')
        candidate = bins.initial_candidate.values.astype(bool)
        n0 = int(candidate.sum())
        if not np.all(row.initial_bin_count.fillna(n0).values==n0):
            raise ValueError('Initial candidate count differs between the saved inputs')
        keep = bins.cutoff_mask.sel(cutoff_rule='sustained').values & candidate
        final = bins.final_evaluation.values.astype(bool) & candidate
        codes = bins.regime_at_time.values
        if 'detection_kinetic_mask' in bins:
            kinetic = bins.detection_kinetic_mask.values
        else:
            if kinetic_limits is None:
                kinetic_limits = row.kinetic_reference_min.values
            limits = np.asarray(kinetic_limits)[np.clip(codes,0,2)][:,None]
            kinetic = (bins.corrected_normalized_wave.values >= limits) & ((codes>=0)&(codes<3))[:,None]
        aw = bins.log_normalized_observed_eb.values
        rt = _taylor_residual(bins,plasma_path,codes)
        rd = bins.eb_residual.values
        if np.any(final & (~np.isfinite(aw) | ~np.isfinite(rt) | ~np.isfinite(rd))):
            raise ValueError('A final bin has no finite AW, Taylor or DAW residual')
        widths = bins.time_support_sec.values
        common = final[fit.values].all(axis=0) if fit.any() else np.zeros_like(candidate)
        counts = np.zeros((*shape,3),int)
        rmse = np.full((*shape,3),np.nan)
        common_rmse = rmse.copy()
        coverage = np.zeros(shape)
        for j, scope in enumerate((candidate,keep)):
            for i in range(len(methods)):
                use = final[i] & scope
                k = use & kinetic[i]
                counts[i,j]=use.sum(),k.sum(),np.count_nonzero(k & (np.abs(rd[i])<=.3))
                if use.any():
                    rmse[i,j]=[daw._rms(r[use]) for r in (aw,rt,rd[i])]
                    coverage[i,j]=widths[use.any(axis=1)].sum()/float(row.window_duration_sec)
                shared = common & scope
                if shared.any() and fit.values[i]:
                    common_rmse[i,j]=[daw._rms(r[shared]) for r in (aw,rt,rd[i])]
        turn_count = int(keep.sum())
        common_counts = [int(common.sum()),int((common & keep).sum())]
    else:
        n0 = int(row.get('initial_bin_count',xr.DataArray([0])).max().fillna(0).item())
        turn_count = -1
        common_counts = [-1,-1]
        counts = np.full((*shape,3),-1,int)
        rmse = np.full((*shape,3),np.nan)
        common_rmse = rmse.copy()
        coverage = np.full(shape,np.nan)
    n, nk, nm = np.moveaxis(counts,-1,0)
    c = xr.Dataset(dict(info, initial_bin_count=n0, turnover_count=turn_count,
                        f_turn=turn_count/n0 if n0 and turn_count >= 0 else np.nan,
                        evaluation_bin_count=(dims,n),kinetic_bin_count=(dims,nk),kinetic_matched_bin_count=(dims,nm),
                        f_retained=(dims,_ratio(np.where(n>=0,n,np.nan),n0)),f_kinetic=(dims,_ratio(nk,n)),
                        f_match_given_kinetic=(dims,_ratio(nm,nk)),
                        f_match_abs=(dims,_ratio(np.where(nm>=0,nm,np.nan),n0)),
                        f_coverage_nominal=(dims,coverage),log_rmse=(dims+('theory',),rmse),
                        common_log_rmse=(dims+('theory',),common_rmse),
                        common_count=('evaluation_domain',common_counts),
                        daw_fit_success=fit,epsilon_at_upper_bound=bound),
                   coords={**coords,'theory':['AW','Taylor','DAW']})
    c['log_rmse_kaw']=c.log_rmse.sel(theory='DAW',drop=True)
    c['delta_rmse_aw']=c.log_rmse.sel(theory='AW',drop=True)-c.log_rmse_kaw
    c['delta_rmse_taylor']=c.log_rmse.sel(theory='Taylor',drop=True)-c.log_rmse_kaw
    provisional=c.assign(epsilon_fit_success=fit,match_kinetic_fraction_03=c.f_match_abs,rejection_reason=xr.full_like(fit,'',dtype=str))
    classified=daw._classify_windows(provisional,thresholds)
    passed=xr.concat([classified[f'daw_pass_{k}'].broadcast_like(c.f_match_abs) for k in CHECKS],
                     dim=xr.IndexVariable('criterion',list(CHECKS))).transpose(*dims,'criterion')
    has_data=c.evaluation_bin_count>0
    available=bins is not None
    status=xr.where(classified.daw_detected,4,xr.where(has_data,3,1))
    status=xr.where(~fit,2,status)
    if not available:
        status=xr.where((n0>0)&~fit,2,0)
    c['detection_status']=status.transpose(*dims)
    c.detection_status.attrs['codes']=json.dumps(dict(enumerate(STATUS)))
    c['criterion_pass']=passed
    c['criterion_evaluated']=xr.concat([
        xr.ones_like(has_data) & (available or n0>0) if k=='fit_success' else
        xr.ones_like(has_data) & fit if k=='epsilon_bound' else has_data & fit
        for k in CHECKS],dim=xr.IndexVariable('criterion',list(CHECKS))).transpose(*dims,'criterion')
    c['detected']=c.detection_status==4
    if 'epsilon' in row:
        c['epsilon']=row.epsilon
    c['failed_criteria']=(dims,np.asarray([
        ','.join(k for k,p,e in zip(CHECKS,pv,ev) if e and not p)
        for pv,ev in zip(passed.values.reshape(-1,len(CHECKS)),c.criterion_evaluated.values.reshape(-1,len(CHECKS)))
    ]).reshape(shape))
    c.attrs[THRESHOLDS]=json.dumps(thresholds)
    return c


def spectral_quality(summary, baseline, detection, spans=SPANS):
    """Attach span flags and count saved regressions without rerunning OLS or bootstrap."""
    if 'fit_success' not in summary or 'fit_success' not in baseline:
        return xr.Dataset(attrs={'status':'no_saved_regressions'})
    xr.align(summary.window_center,baseline.window_center,detection.window_center,join='exact')
    keys = [k for k in spectral._empty(spectral.SpectralConfig(),'insufficient_bins').data_vars
            if k in summary and k in baseline]
    standard=baseline[list(keys)].expand_dims(spectral_scope=['standard'])
    added=summary[list(keys)].rename(turnover_method='method')
    saved=xr.concat([standard,added],dim='method',join='outer',data_vars='all').sel({'method':list(turnover.METHODS)})
    saved.attrs.clear()
    saved['detected']=detection.detected
    cutoff=xr.DataArray(np.asarray(spans,float),dims='min_span_dex',coords={'min_span_dex':list(spans)})
    for prefix, span in (('','log_wave_number_span'),('fsc_','fsc_log_frequency_span')):
        fit=saved[prefix+'fit_success']
        boot=saved[prefix+'bootstrap_success'].fillna(False).astype(bool)
        success=fit.fillna(False).astype(bool)
        passed=success & ((cutoff==0) | (saved[span]>=cutoff))
        saved[prefix+'span_pass']=passed
        saved[prefix+'span_quality']=xr.where(~success,-1,xr.where(saved[span]>=.5,2,xr.where(saved[span]>=.3,1,0)))
        available=fit.notnull()
        detected=detection.detected
        for label, qty in (('detected',xr.ones_like(available)),('saved',available),('regression',success),
                           ('span_pass',passed),('bootstrap',success & boot),('span_and_bootstrap',passed & boot)):
            saved[prefix+label+'_window_count']=(detected & qty).sum('window_center')
        for label in ('saved','regression','span_pass','bootstrap','span_and_bootstrap'):
            total=saved[prefix+'detected_window_count']
            saved[prefix+label+'_fraction']=saved[prefix+label+'_window_count']/total.where(total>0)
    saved.attrs.update(span_zero='Existing fit criteria', span_quality='-1 absent; 0 below 0.3; 1 from 0.3 up to 0.5; 2 at least 0.5 dex',
                       spectral_scope='Baseline four methods: saved standard only. Other scopes available where archived by the turnover comparison.')
    return saved


@contextmanager
def _single_thread_children():
    names=('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS')
    old={key:os.environ.get(key) for key in names}
    try:
        os.environ.update(dict.fromkeys(names,'1'))
        yield
    finally:
        for key,value in old.items():
            if value is None:
                os.environ.pop(key,None)
            else:
                os.environ[key]=value


def _window(row, data_dir, plasma_path, thresholds, kinetic_limits):
    start=perf_counter()
    name=row.window_id.item()
    path=data_dir/'turnover_diagnostics'/f'turnover_{name}.nc'
    if path.is_file():
        keys=['initial_candidate','cutoff_mask','final_evaluation','regime_at_time','corrected_normalized_wave',
              'log_normalized_observed_eb','eb_residual','time_support_sec','taylor_normalized_wave',
              'taylor_eb_residual','detection_kinetic_mask']
        with xr.open_dataset(path) as bins:
            selected=bins[[k for k in keys if k in bins]].load()
    else:
        selected=None
        if str(row.window_status.item())=='evaluated':
            raise FileNotFoundError(f'Missing bin data for evaluated window {name}: {path}')
    loaded=perf_counter()
    result=evaluate(row,selected,thresholds,plasma_path=plasma_path,kinetic_limits=kinetic_limits)
    return result, (('read_window',loaded-start),('detection_reevaluation',perf_counter()-loaded)), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run_saved(data_dir, *, baseline_path=None, plasma_path=None, workers=12, kinetic_limits=None, thresholds=None, spans=SPANS,
              figure_dir=None, save=True, show=False, dpi=None, figure_format=None, record=None, performance_path=None):
    data_dir=Path(data_dir)
    start=perf_counter()
    records=[]
    def perf(stage, wall, window='', peak=None):
        records.append(dict(stage=stage,window_id=window,wall_seconds=wall,peak_rss_kib=peak,
                            workers=effective,requested_workers=workers,available_cpus=cpus,
                            available_memory_kib=memory_kib))
    with xr.open_dataset(data_dir/'turnover_summary.nc') as s:
        summary=s.load()
    baseline_path=Path(baseline_path) if baseline_path else data_dir/'main_component_summary.nc'
    with xr.open_dataset(baseline_path) as b:
        baseline=b.load()
    xr.testing.assert_equal(summary.window_id,baseline.window_id)
    if 'epsilon' in summary and 'epsilon' in baseline:
        xr.testing.assert_allclose(summary.epsilon.isel(method=slice(0,4)),baseline.epsilon,rtol=0.,atol=0.)
    cpus=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    memory_kib=None
    meminfo=Path('/proc/meminfo')
    if meminfo.is_file():
        memory_kib=next((int(line.split()[1]) for line in meminfo.read_text().splitlines()
                         if line.startswith('MemAvailable:')),None)
    effective=min(max(1,int(workers)),cpus,max(1,summary.sizes['window_center']))
    print(f'Detection reevaluation: {effective}/{workers} workers, {cpus} available CPUs, '
          f'{memory_kib/1024**2:.1f} GiB available' if memory_kib is not None else
          f'Detection reevaluation: {effective}/{workers} workers, {cpus} available CPUs',flush=True)
    perf('read_summary',perf_counter()-start)
    rules=json.loads(summary.attrs[THRESHOLDS]) if thresholds is None else thresholds
    metadata=('window_id','window_start','window_end','window_duration_sec','window_status','reference_epsilon',
              'initial_bin_count','daw_fit_success','epsilon_at_upper_bound','kinetic_reference_min','epsilon')
    inputs=summary[[k for k in metadata if k in summary]]
    job=partial(_window,data_dir=data_dir,plasma_path=plasma_path,thresholds=rules,kinetic_limits=kinetic_limits)
    failures={}
    results={}
    checkpoint=data_dir/'detection_windows'
    checkpoint.mkdir(exist_ok=True)
    def collect(idx, work):
        row=inputs.isel(window_center=idx)
        name=row.window_id.item()
        try:
            out, timings, peak=work()
        except Exception as exc:
            failures[name]=str(exc)
        else:
            for stage,wall in timings:
                perf(stage,wall,name,peak)
            writing=perf_counter()
            save_dataset(out,checkpoint/f'detection_{name}.nc')
            perf('save_window',perf_counter()-writing,name)
            results[idx]=out
        complete=len(results)+len(failures)
        total=len(inputs.window_center)
        print(f'Detection reevaluation: {complete}/{total} ({complete/total:.0%}), '
              f'workers {min(effective,total-complete)}/{effective}, failures {len(failures)}, {perf_counter()-start:.1f} s',flush=True)
    if effective==1:
        for i in range(len(inputs.window_center)):
            collect(i,lambda: job(inputs.isel(window_center=i)))
    else:
        with _single_thread_children(), ProcessPoolExecutor(effective,mp_context=get_context('spawn')) as pool:
            jobs={pool.submit(job,inputs.isel(window_center=i)):i for i in range(len(inputs.window_center))}
            for future in as_completed(jobs):
                collect(jobs[future],future.result)
    if failures:
        raise RuntimeError(f'Detection reevaluation failed for {failures}. Successful windows are saved in {checkpoint}.')
    detection=xr.concat([results[i].expand_dims(window_center=[summary.window_center.values[i]])
                         for i in sorted(results)],dim='window_center')
    full=detection.sel(evaluation_domain='full',drop=True)
    check=full.detection_status>=3
    if check.any():
        for model in ('AW','Taylor','DAW'):
            np.testing.assert_allclose(full.log_rmse.sel(theory=model).values[check],
                                       summary[f'log_rmse_{model.lower()}'].values[check],rtol=0.,atol=1e-10)
        if thresholds is None:
            archived=summary.daw_detected.fillna(False).astype(bool)
            np.testing.assert_array_equal(full.detected.values[check],archived.values[check])
    phase=perf_counter()
    quality=spectral_quality(summary,baseline,detection,spans)
    perf('spectral_quality_flags',perf_counter()-phase)
    phase=perf_counter()
    save_dataset(detection,data_dir/'detection_reevaluation.nc')
    save_dataset(quality,data_dir/'spectral_quality_reevaluation.nc')
    perf('save_netcdf',perf_counter()-phase)
    if figure_dir is not None and (save or show):
        from . import arase_detection_reevaluation_plots as plots
        phase=perf_counter()
        plots.render(detection,quality,figure_dir,save=save,show=show,dpi=dpi,figure_format=figure_format,record=record)
        perf('figure_generation',perf_counter()-phase)
    perf('total',perf_counter()-start,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if performance_path is None:
        performance_path=data_dir/'performance_summary.csv'
    with Path(performance_path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return detection,quality


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir',type=Path)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--plasma',type=Path)
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--figures',type=Path)
    parser.add_argument('--performance',type=Path)
    parser.add_argument('--spans',nargs='+',type=float,default=SPANS)
    parser.add_argument('--thresholds',type=json.loads,help='JSON object in the existing detection threshold schema.')
    parser.add_argument('--plot-only',action='store_true')
    args=parser.parse_args()
    if args.plot_only:
        if args.figures is None:
            parser.error('--plot-only requires --figures')
        from . import arase_detection_reevaluation_plots as plots
        with xr.open_dataset(args.data_dir/'detection_reevaluation.nc') as d, xr.open_dataset(
                args.data_dir/'spectral_quality_reevaluation.nc') as q:
            plots.render(d.load(),q.load(),args.figures)
        return
    run_saved(args.data_dir,baseline_path=args.baseline,plasma_path=args.plasma,workers=args.workers,
              figure_dir=args.figures,performance_path=args.performance,thresholds=args.thresholds,spans=args.spans)


if __name__=='__main__':
    main()

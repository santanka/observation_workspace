"""Fixed-reference turnover diagnostics and DAW refits."""

from .arase_performance import timed
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.signal import find_peaks

from . import arase_daw_fit as daw, arase_daw_spectral as spectral
from . import arase_main_component as population, arase_polarization as polarization
from .arase_daw_products import save_dataset, window_directory
from .arase_kaw_fit import _minimize_epsilon

RULES = ('global', 'smoothed', 'sustained')
ADDED = ('turnover', 'turnover_central', 'turnover_dominant')
METHODS = (*population.METHODS, *ADDED)
MODEL = daw.REGIMES[:3]
DIMS = ('time', 'freq')
STATUSES = ('no_data', 'insufficient_support', 'no_turnover', 'ambiguous_turnover',
            'below_kinetic_range', 'confirmed')
SPECTRAL_SCOPES = ('standard', 'cutoff', 'cutoff_population')


@dataclass(frozen=True)
class TurnoverConfig:
    wave_step_dex: float = .1
    eb_step_dex: float = .05
    smoothing_bins: int = 3
    consecutive_decreases: int = 2
    decrease_dex: float = .15
    min_bins: int = 30
    min_blocks: int = 3
    sensitivity_points: int = 7
    save_bins: bool = True
    spectral_comparison: bool = True
    sensitivity: bool = True

    def __post_init__(self):
        sizes = (self.smoothing_bins, self.consecutive_decreases, self.min_bins,
                 self.min_blocks, self.sensitivity_points)
        scales = (self.wave_step_dex, self.eb_step_dex, self.decrease_dex)
        if min(sizes) < 1 or not np.isfinite(scales).all() or min(scales) <= 0 or self.smoothing_bins % 2 != 1:
            raise ValueError('Invalid turnover width, support or sensitivity setting')


def _continuous(indices):
    return [block for block in np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1) if len(block)]


def detect_turnover(median, good, log_edges, kinetic_min, config):
    """Find the high-side fall in observed E/B, respecting gaps and time support."""
    median = np.asarray(median, float)
    good = np.asarray(good, bool) & np.isfinite(median)
    valid = np.flatnonzero(good)
    smooth = np.full_like(median, np.nan)
    raw_derivative, trend_derivative = smooth.copy(), smooth.copy()
    peak = np.full(2, -1, dtype=int)
    cuts = np.full(3, np.nan)
    fall = np.nan
    end = -1
    status = 'no_data' if not np.isfinite(median).any() else 'insufficient_support'
    if not len(valid):
        return peak, cuts, status, fall, end, smooth, raw_derivative, trend_derivative
    half = config.smoothing_bins//2
    locations = (log_edges[:-1] + log_edges[1:])/2
    for chunk in _continuous(valid):
        val = median[chunk]
        for i, j in enumerate(chunk):
            smooth[j] = val[max(0,i-half):i+half+1].mean()
        if len(chunk) > 1:
            raw_derivative[chunk] = np.gradient(val, locations[chunk])
            trend_derivative[chunk] = np.gradient(smooth[chunk], locations[chunk])
    for i, values in enumerate((median, smooth)):
        choice = valid[values[valid] == values[valid].max()][-1]
        peak[i] = choice
        if choice < valid[-1]:
            cuts[i] = 10**log_edges[choice+1]
    top = peak[1]
    run = next(chunk for chunk in _continuous(valid) if top in chunk)
    after = run[run > top]
    if top == valid[-1] and not np.isfinite(median[top+1:]).any():
        status = 'no_turnover' if len(valid) >= config.consecutive_decreases+1 else 'insufficient_support'
    elif len(after) >= config.consecutive_decreases:
        track = np.r_[top, after]
        falling = np.diff(smooth[track]) < -1e-12
        stop = int(np.flatnonzero(~falling)[0]) if (~falling).any() else len(falling)
        end = track[stop]
        fall = smooth[top]-smooth[end]
        status = 'no_turnover'
        if stop >= config.consecutive_decreases and fall >= config.decrease_dex:
            # A second comparable peak after a deep valley leaves the cutoff ambiguous.
            later = _continuous(valid[valid > end])
            ambiguous = False
            for chunk in later:
                if (smooth[chunk].max() >= smooth[top]-config.decrease_dex/2
                        and np.nanmin(smooth[end:chunk[-1]+1]) <= smooth[top]-config.decrease_dex):
                    ambiguous = True
            for chunk in _continuous(valid[valid < top]):
                rival = find_peaks(np.r_[smooth[chunk][0], smooth[chunk], smooth[top]])[0]-1
                for q in chunk[rival[(rival >= 0) & (rival < len(chunk))]]:
                    if (smooth[q] >= smooth[top]-config.decrease_dex/2
                            and np.nanmin(smooth[q:top+1]) <= smooth[q]-config.decrease_dex):
                        ambiguous = True
            if ambiguous:
                status = 'ambiguous_turnover'
            elif 10**log_edges[end+1] <= kinetic_min:
                status = 'below_kinetic_range'
            else:
                status = 'confirmed'
                cuts[2] = 10**log_edges[top+1]
    return peak, cuts, status, fall, end, smooth, raw_derivative, trend_derivative


@timed('turnover_determination')
def _statistics(waves, y, theory, regimes, time_ids, widths, elapsed, reference_valid,
                kinetic_limits, duration, block_sec, config):
    ids = np.zeros_like(waves, dtype=int)
    ids[:, reference_valid] = population._bin_ids(np.log10(waves[:, reference_valid]), config.wave_step_dex)
    lo, hi = ids[:, reference_valid].min(), ids[:, reference_valid].max()
    keys = np.arange(lo, hi+1)
    xedge = np.r_[keys, hi+1] * config.wave_step_dex
    yid = population._bin_ids(y[reference_valid], config.eb_step_dex)
    yedge = np.arange(yid.min(), yid.max()+2) * config.eb_step_dex
    shape = (2, 3, len(keys))
    hist = np.zeros((*shape,len(yedge)-1),dtype=np.int64)
    q = np.full((*shape,3,3),np.nan)
    support = np.zeros((*shape,4))
    smooth = np.full(shape,np.nan)
    deriv = np.full((*shape,3),np.nan)
    modes = np.full(shape,np.nan)
    peaks = np.full((2,3,2),np.nan)
    cut = np.full((2,3,3),np.nan)
    status = np.full((2,3),'no_data',dtype='<U24')
    fall = np.full((2,3),np.nan)
    end = np.full((2,3),np.nan)
    peak_stats = np.full((2,3,3),np.nan)
    blocks = np.floor(elapsed/block_sec).astype(int)
    for axis in range(2):
        for r in range(3):
            mask = reference_valid & (regimes == r)
            for k in np.unique(ids[axis,mask]):
                sel = mask & (ids[axis] == k)
                j = k-lo
                t = np.unique(time_ids[sel])
                h = np.histogram(y[sel],bins=yedge)[0]
                hist[axis,r,j] = h
                modes[axis,r,j] = (yedge[np.argmax(h)]+yedge[np.argmax(h)+1])/2
                q[axis,r,j] = np.percentile(np.stack((y[sel],theory[sel],(y-theory)[sel])),
                                             [15,50,85],axis=1).T
                support[axis,r,j] = sel.sum(),len(t),np.unique(blocks[t]).size,widths[t].sum()/duration
            acceptable = (support[axis,r,:,0] >= config.min_bins) & (support[axis,r,:,2] >= config.min_blocks)
            pick,c,st,drop,last,sm,raw,ds = detect_turnover(q[axis,r,:,0,1],acceptable,xedge,
                                                           kinetic_limits[r],config)
            for i,j in enumerate(pick):
                if j >= 0:
                    peaks[axis,r,i] = 10**((xedge[j]+xedge[j+1])/2)
            k = pick[1]
            if k >= 0:
                peak_stats[axis,r] = sm[k],support[axis,r,k,2],support[axis,r,k,3]
            cut[axis,r], status[axis,r], fall[axis,r], smooth[axis,r] = c,st,drop,sm
            if last >= 0:
                end[axis,r] = 10**((xedge[last]+xedge[last+1])/2)
            deriv[axis,r,:,0],deriv[axis,r,:,1] = raw,ds
            for chunk in _continuous(np.flatnonzero(acceptable)):
                if len(chunk)>1:
                    deriv[axis,r,chunk,2] = np.gradient(q[axis,r,chunk,1,1],config.wave_step_dex)
    d = ('wave_domain','regime_code','log_wave_bin')
    sums = hist.sum(axis=-1,keepdims=True)
    ds = xr.Dataset({
        'eb_histogram': ((*d,'eb_bin'),hist),
        'eb_probability': ((*d,'eb_bin'),hist/np.where(sums>0,sums,np.nan)),
        'eb_quantile': ((*d,'eb_quantity','percentile'),q),
        'eb_mode': (d,modes), 'smoothed_median': (d,smooth),
        'median_derivative': ((*d,'derivative'),deriv),
        'bin_support': ((*d,'support_metric'),support),
        'bin_supported': (d,(support[...,0]>=config.min_bins)&(support[...,2]>=config.min_blocks)),
        'peak_wave': ((*d[:2],'peak_kind'),peaks),
        'cutoff_wave': ((*d[:2],'cutoff_rule'),cut),
        'turnover_status': (d[:2],status),'cumulative_decrease': (d[:2],fall),
        'decrease_end_wave': (d[:2],end),'peak_support': ((*d[:2],'peak_metric'),peak_stats),
    },coords={'wave_domain':['reference','taylor'],'regime_code':list(MODEL),'log_wave_bin':keys,
              'log_wave_lower':('log_wave_bin',xedge[:-1]),'log_wave_upper':('log_wave_bin',xedge[1:]),
              'eb_bin':(yedge[:-1]+yedge[1:])/2,'eb_lower':('eb_bin',yedge[:-1]),'eb_upper':('eb_bin',yedge[1:]),
              'eb_quantity':['observed','theoretical','residual'],'percentile':[15,50,85],
              'derivative':['observed','smoothed','theoretical'],'peak_kind':['raw','smoothed'],
              'support_metric':['bins','times','blocks','coverage'],'cutoff_rule':list(RULES),
              'peak_metric':['median','blocks','coverage']})
    return ds, ids, xedge


def cutoff_mask(cutoffs, regimes, wave, valid):
    active = np.isfinite(cutoffs[regimes])
    keep = ~active | (valid & (wave <= cutoffs[regimes]))
    return keep, active & valid & ~keep, active & ~valid


def setting_sensitivity(waves, y, theory, regimes, time_ids, widths, elapsed, valid,
                        kinetic_limits, duration, block_sec, config):
    """Test each turnover-identification setting without changing the adopted mask."""
    settings = {
        'narrower_wave_bins': replace(config, wave_step_dex=.5*config.wave_step_dex),
        'wider_wave_bins': replace(config, wave_step_dex=1.5*config.wave_step_dex),
        'wider_smoothing': replace(config, smoothing_bins=config.smoothing_bins+2),
        'stricter_support': replace(config, min_bins=2*config.min_bins, min_blocks=config.min_blocks+1),
    }
    names = ('cutoff_wave','turnover_status','cumulative_decrease')
    rows = []
    for variant in settings.values():
        stats, _, _ = _statistics(waves, y, theory, regimes, time_ids, widths, elapsed, valid,
                                  kinetic_limits, duration, block_sec, variant)
        rows.append(stats[list(names)])
    result = xr.concat(rows, dim=xr.IndexVariable('turnover_setting', list(settings)))
    result.attrs['turnover_sensitivity_settings'] = json.dumps({k:asdict(v) for k,v in settings.items()})
    return result.rename({name:f'setting_{name}' for name in names})


def wave_limits(ref_wave, electron_wave, regimes, valid, kinetic_limits, electron_max):
    """Express the existing spectral electron limit in the local reference normalization."""
    upper = electron_max*np.divide(ref_wave,electron_wave,out=np.full_like(ref_wave,np.nan),
                                   where=valid & np.isfinite(electron_wave) & (electron_wave>0))
    quantiles = np.full((len(MODEL),3),np.nan)
    for code in range(len(MODEL)):
        values = upper[(regimes==code) & np.isfinite(upper)]
        if values.size:
            quantiles[code] = np.percentile(values,[15,50,85])
    return xr.Dataset({'kinetic_reference_min':('regime_code',kinetic_limits),
                       'spectral_electron_limit_reference':(('regime_code','percentile'),quantiles)},
                      coords={'regime_code':list(MODEL),'percentile':[15,50,85]})


@timed('cutoff_sensitivity_fit')
def _fit_masks(fields, regimes, y, grid, masks, group, min_bins, references):
    """Share one Doppler prediction per trial; reduce residuals over equivalent bin memberships."""
    count = masks.sum(axis=1)
    unique, first, index = np.unique(group,return_index=True,return_inverse=True)
    lookup = masks[:,first].astype(float)
    n = len(unique)
    eps = np.full(len(count),np.nan)
    objective = np.full((len(count),len(grid)),np.nan)
    best = eps.copy()

    @lru_cache(maxsize=None)
    def costs(value):
        prediction = daw._evaluate_bins(fields,regimes,value)[2]
        with np.errstate(divide='ignore',invalid='ignore'):
            residual = y-np.log10(prediction)
        valid = np.isfinite(residual)
        sq = np.bincount(index,np.where(valid,residual**2,0.),minlength=n)
        failed = np.bincount(index,~valid,minlength=n)
        return np.where(lookup@failed==0,np.sqrt((lookup@sq)/np.maximum(count,1)),np.inf)

    previous = {}
    for i,baseline in enumerate(references):
        if baseline is not None:
            eps[i], objective[i], best[i] = baseline
        elif count[i]>=min_bins:
            key = np.packbits(lookup[i].astype(bool)).tobytes()
            if key not in previous:
                def loss(value):
                    return costs(float(value))[i]
                value, curve = _minimize_epsilon(loss,grid)
                score = loss(value)
                previous[key] = (value,curve,score) if np.isfinite(score) else (np.nan,curve,np.nan)
            eps[i],objective[i],best[i] = previous[key]
    return eps,np.where(np.isfinite(objective),objective,np.nan),best


def _run_metrics(run, epsilon, mask, reference_wave, electron, time_ids, widths, blocks, duration, options, thresholds,
                 regimes, spectral_config):
    residual = run['residual']
    final = run['final']
    rms = daw._rms(residual[:,final])
    spectral_min = np.where(regimes==daw.IAW,spectral_config.kinetic_min_iaw,spectral_config.kinetic_min_kaw)
    kinetic = final & (run['wave']>=spectral_min) & (electron <= spectral_config.electron_scale_max)
    support = lambda flag: widths[np.unique(time_ids[flag])].sum()/duration
    def limits(wave, use):
        values=wave[use & np.isfinite(wave)]
        return (values.min(),values.max()) if len(values) else (np.nan,np.nan)
    min_wave,max_wave = limits(run['wave'],final)
    min_kin,max_kin = limits(run['wave'],kinetic)
    low,high = limits(reference_wave,mask)
    at_upper = bool(np.isclose(epsilon,options['epsilon_max'],rtol=1e-10,atol=0.))
    fitted = bool(final.any())
    status = 'fitted' if fitted else 'insufficient_bins' if mask.sum()<options['min_bins'] else 'fit_unavailable'
    values = dict(epsilon=epsilon,log_rmse_kaw=rms[2],log_rmse_daw=rms[2],log_rmse_aw=rms[0],
                  log_rmse_taylor=rms[1],delta_rmse_aw=rms[0]-rms[2],delta_rmse_taylor=rms[1]-rms[2],
                  log_rmse_fit_subset=daw._rms(residual[2,mask & run['solved']]),
                  initial_bin_count=len(mask),fit_bin_count=mask.sum(),fit_fraction=mask.mean(),
                  final_bin_count=final.sum(),doppler_solved_fraction=run['solved'].mean(),
                  kinetic_bin_count=kinetic.sum(),kinetic_fraction=kinetic.mean(),
                  kinetic_lower_pass_count=run['kinetic'].sum(),electron_upper_pass_count=(final & (electron<=options['electron_scale_max'])).sum(),
                  match_kinetic_fraction_03=np.count_nonzero(run['kinetic'] & (abs(residual[2])<=.3))/len(mask) if fitted else np.nan,
                  f_coverage_nominal=support(final), fit_time_coverage=support(mask),
                  fit_block_count=np.unique(blocks[time_ids[mask]]).size,
                  fit_reference_min=low,fit_reference_max=high,corrected_wave_min=min_wave,corrected_wave_max=max_wave,
                  corrected_kinetic_min=min_kin,corrected_kinetic_max=max_kin,log_wave_span=np.log10(max_wave/min_wave),
                  epsilon_at_upper_bound=at_upper,epsilon_at_lower_bound=bool(epsilon==0),
                  daw_fit_success=fitted,epsilon_fit_success=fitted,fit_status=status,rejection_reason=status)
    classified=daw._classify_windows(xr.Dataset(values),thresholds)
    for key,use in (('fit_residual_percentile',mask & run['solved']),('final_residual_percentile',final)):
        classified[key]=('percentile',np.percentile(residual[2,use],[15,50,85]) if use.any() else [np.nan]*3)
    return classified


def _restrict_prepared(prepared, use):
    values,converted,phase,flux,jac,fold,unstable = prepared
    return values,converted,phase,flux,{k:np.where(use,v,np.nan) for k,v in jac.items()},fold & use,unstable & use


def _comparison_spectra(sources, state, duration, config, variants, cut, pop, baseline, eps):
    schema = spectral._empty(config,'insufficient_bins')
    keys = list(schema.data_vars)
    include = [k for k in keys if k not in ('spectral_units','fsc_units')]
    rows = []
    for i, variant in enumerate(variants):
        final = variant.used.values
        memo = {}
        if eps[i] == baseline.epsilon.values[i] and 'fsc_fit_success' in baseline:
            memo[np.packbits(final).tobytes()] = baseline.isel(method=i,drop=True)[keys].reset_coords(drop=True)
        prepared = None
        for keep in (final,final & cut,final & cut & pop[i]):
            key = np.packbits(keep).tobytes()
            if key not in memo:
                if keep.any():
                    if prepared is None:
                        prepared = spectral.prepare_spectra(variant,sources,state,config)
                    item = variant.assign(used=(DIMS,keep))
                    memo[key] = spectral.fit_window(item,sources,state,duration,config,
                                                     prepared=_restrict_prepared(prepared,keep))[0]
                else:
                    memo[key] = spectral._empty(config,'insufficient_bins')
        rows.append(xr.concat(list(memo[np.packbits(keep).tobytes()] for keep in
                                   (final,final & cut,final & cut & pop[i])),
                              dim=xr.IndexVariable('spectral_scope',list(SPECTRAL_SCOPES)),data_vars=include))
    results = xr.concat(rows,dim=xr.IndexVariable('turnover_method',list(ADDED)),data_vars=include)
    results['kappa_b_minus_e'] = results.kappa.sel(component='magnetic',drop=True)-results.kappa.sel(component='electric',drop=True)
    return results


def _physical_statistics(detail, sources, state, candidate, reference, selected, archived):
    it = np.nonzero(candidate)[0]
    fields = ('PSD_By_prime','PSD_Ex_prime','EB_coherence_primed','svd_anisotropy','EB_phase_primed')
    pieces = []
    for source in sources:
        times = source.get_index('time').intersection(detail.get_index('time'))
        if len(times):
            freq = source.get_index('freq').intersection(detail.get_index('freq'))
            pieces.append(source[[name for name in fields if name in source]].sel(time=times,freq=freq).load())
    arrays = {}
    if pieces:
        source = xr.concat(pieces,dim='time',join='outer').reindex(time=detail.time,freq=detail.freq)
        arrays.update({name:source[name].values[candidate] for name in fields if name in source})
        if 'EB_phase_primed' in arrays:
            arrays['EB_phase_primed'] = abs(arrays['EB_phase_primed'])
        floor = float(state.attrs.get('magnetic_noise_floor_nT2_Hz',np.nan))
        if 'PSD_By_prime' in arrays and np.isfinite(floor) and floor > 0:
            arrays['magnetic_psd_over_floor'] = arrays['PSD_By_prime']/floor
    for key in ('beta_i','beta_e'):
        arrays[key] = detail[key].values[it]
    arrays['Te_over_Ti'] = detail.temp_electron_eV.values[it]/detail.temp_ion_eV.values[it]
    arrays['k_rho_e'] = reference['k']*detail.rho_e_m.values[it]
    for key in ('omega_over_omega_i','xi_e'):
        if key in reference:
            arrays[key] = reference[key]
    if archived is not None:
        aligned = archived.reindex(time=detail.time,freq=detail.freq)
        for key in ('G_E2','C_V','theta_k'):
            arrays[key] = aligned[key].values[candidate]
    elif pieces:
        axes = ('svd_kperp_hat_x_FAC','svd_kperp_hat_y_FAC','G_E2')
        aligned = xr.concat([s[list(axes)].sel(time=s.get_index('time').intersection(detail.get_index('time')))
                             for s in sources],dim='time',join='outer').reindex(time=detail.time,freq=detail.freq)
        qa,qb,gain = (aligned[key].values[candidate] for key in axes)
        _,theta,_,_,_ = polarization.axial_orientation(qa,qb)
        perpendicular = np.hypot(state.sys_velocity_x.values,state.sys_velocity_y.values)[it]
        cv = np.divide(1e3*detail.projected_flow_kms.values[candidate],perpendicular,
                       out=np.full(len(it),np.nan),where=perpendicular>0)
        arrays.update(G_E2=gain,C_V=np.clip(cv,0,1),theta_k=theta)
    codes = detail.regime_at_time.values[it]
    regions = ('retained','excluded','near_cutoff')
    values = np.full((3,len(regions),len(arrays),3),np.nan)
    for i in range(3):
        for j,flag in enumerate(selected):
            for k,arr in enumerate(arrays.values()):
                keep = flag & (codes==i) & np.isfinite(arr)
                if keep.any():
                    values[i,j,k] = np.percentile(arr[keep],[15,50,85])
    return xr.Dataset({'physical_quantile':(('regime_code','cutoff_population','physical_metric','percentile'),values)},
                      coords={'regime_code':list(MODEL),'cutoff_population':list(regions),
                              'physical_metric':list(arrays),'percentile':[15,50,85]})


def compare_window(decision, detail, sources, state, options, thresholds, baseline, baseline_bins, config,
                   spectral_config, polarization_config, *, polarization_bins=None):
    attrs = dict(reference_method='conventional', epsilon_max=options['epsilon_max'],
                 daw_detection_thresholds=decision.attrs['daw_detection_thresholds'])
    result = xr.Dataset({name:decision[name] for name in ('window_start','window_end','window_duration_sec','window_data_end')},
                        attrs=attrs)
    result['reference_epsilon'] = decision.epsilon_fit
    result['window_status'] = 'missing_reference' if baseline_bins is not None else 'no_initial_candidates'
    if baseline_bins is None:
        return result,None
    candidate = detail.candidate.values
    it,_ = np.nonzero(candidate)
    codes = detail.regime_at_time.values[it]
    fields = daw._candidate_fields(detail,candidate)
    observed = detail.observed_ratio.values[candidate]
    conventional = baseline_bins.isel(method=0)
    ref_wave = conventional.corrected_normalized_wave.values[candidate]
    ref_k = conventional.doppler_wave_number.values[candidate]
    reference_valid = conventional.final_evaluation.values[candidate] & np.isfinite(ref_wave) & (ref_wave>0)
    taylor = baseline_bins.taylor_normalized_wave.values[candidate]
    reference_valid &= np.isfinite(taylor) & (taylor>0)
    y = baseline_bins.log_normalized_observed_eb.values[candidate]
    theory = np.log10(conventional.theoretical_eb_normalized.values[candidate])
    reference_valid &= np.isfinite(y) & np.isfinite(theory)
    if not reference_valid.any():
        return result,None
    elapsed = (detail.time.values-decision.window_start.values)/np.timedelta64(1,'s')
    duration = decision.window_duration_sec.item()
    width = detail.time_support_sec.values
    block_sec = spectral_config.bootstrap_block_sec
    blocks = np.floor(elapsed/block_sec).astype(int)
    kinetic_limits = np.asarray(options['kinetic_limits'])
    stats,ids,edges = _statistics(np.stack((ref_wave,taylor)),y,theory,codes,it,width,elapsed,reference_valid,
                                  kinetic_limits,duration,block_sec,config)
    cut_values = stats.cutoff_wave.sel(wave_domain='reference').transpose('cutoff_rule','regime_code').values
    cut, excluded, unavailable = zip(*(cutoff_mask(c,codes,ref_wave,reference_valid) for c in cut_values))
    prior = baseline_bins.population_mask.values[:,candidate]
    base_methods = baseline.isel(method=slice(0,3))
    baseline_optimum = list(zip(base_methods.epsilon.values,base_methods.objective.values,base_methods.objective_min.values))
    masks = [prior[i] & rule for rule in cut for i in range(3)]
    scan_meta = []
    if config.sensitivity:
        supported = stats.bin_supported.sel(wave_domain='reference').values
        for regime in range(3):
            available = np.flatnonzero(supported[regime])
            indices = np.linspace(0,len(available)-1,min(config.sensitivity_points,len(available)),dtype=int)
            for j in available[indices]:
                cutoff = 10**edges[j+1]
                ones = np.full(3,np.nan)
                ones[regime] = cutoff
                keep,_,_ = cutoff_mask(ones,codes,ref_wave,reference_valid)
                for i in range(3):
                    masks.append(prior[i]&keep)
                    scan_meta.append((regime,cutoff,i))
    masks = np.asarray(masks)
    # Search edges from the left so a point on an upper boundary stays in its lower bin.
    membership = np.searchsorted(10**edges,ref_wave,side='left')
    group = ((3*membership+codes)*8 + 4*reference_valid + 2*prior[1]+prior[2])
    if any(not np.all(np.bincount(group,weights=m)[group[m]]==np.bincount(group)[group[m]]) for m in masks):
        # The fallback preserves boundary membership even with unusual input grids.
        _, group = np.unique(np.packbits(masks.T,axis=1),axis=0,return_inverse=True)
    references = [baseline_optimum[i%3] if np.array_equal(mask,prior[i%3]) else None
                  for i,mask in enumerate(masks)]
    grid = baseline.epsilon_trial.values
    eps, objective, minimum = _fit_masks(fields,codes,np.log10(observed),grid,masks,group,options['min_bins'],references)
    all_eps = np.r_[baseline.epsilon.values,eps[6:9]]
    rho_e = detail.rho_e_m.values[it]
    rho_i,de = fields[-2:]
    taylor_solution = daw._evaluate_bins(fields,codes,0.)
    @lru_cache(maxsize=6)
    def solve(value):
        return population._evaluation(value,fields,codes,observed,options,taylor_solution=taylor_solution)
    # Keep the solution cache bounded while reducing each sweep trial to metrics.
    runs = [solve(value) if i>=4 else None for i,value in enumerate(all_eps)]
    final_masks = [baseline_bins.final_evaluation.values[i,candidate] if i<4 else runs[i]['final']
                   for i in range(7)]
    common = np.logical_and.reduce([mask for mask,e in zip(final_masks,all_eps) if np.isfinite(e)])
    common_cut = common & cut[2]
    common_res = []
    for i,r in enumerate(runs):
        values = baseline_bins.eb_residual.values[i,candidate] if i<4 else r['residual'][2]
        common_res.append([daw._rms(values[mask]) for mask in (common,common_cut)])

    rows = []
    orientation_masks = []
    variants = []
    for i in range(3):
        r = runs[4+i]
        electron = r['k']*rho_e
        variant = population._spectral_detail(detail,candidate,r,electron)
        variants.append(variant)
        row = _run_metrics(r,eps[6+i],masks[6+i],ref_wave,electron,it,width,blocks,duration,options,thresholds,
                           codes,spectral_config)
        k,eb,_ = spectral.spectral_selection(variant,spectral_config)
        k,eb = k[candidate],eb[candidate]
        row['spectral_candidate_count'] = int(k.sum())
        row['spectral_eb_matched_count'] = int((k&eb).sum())
        # Seven-stage representation grouped into two calls to the existing axial statistic helper.
        orientation_masks.append((masks[6+i],k,k&eb,
                                  k&cut[2],k&eb&cut[2],k&cut[2]&prior[i],k&eb&cut[2]&prior[i]))
        rows.append(row)
    methods = xr.IndexVariable('method',list(METHODS))
    compatible = [k for k in rows[0] if k in baseline]
    row = xr.concat([baseline[compatible],xr.concat([v[compatible] for v in rows],
                    dim=xr.IndexVariable('method',list(ADDED)))],dim=methods)
    extra = [k for k in rows[0] if k not in compatible]
    extra_rows = xr.concat([v[extra] for v in rows],dim=xr.IndexVariable('method',list(ADDED)))
    row = xr.merge([row,extra_rows.reindex({'method':list(METHODS)})],join='exact')
    row['objective'] = (('method','epsilon_trial'),np.vstack([baseline.objective.values,objective[6:9]]))
    row['objective_min'] = ('method',np.r_[baseline.objective_min.values,minimum[6:9]])
    row['common_log_rmse'] = (('method','comparison_scope'),common_res)
    row['common_bin_count'] = ('comparison_scope',[common.sum(),common_cut.sum()])
    row = row.assign_coords(epsilon_trial=grid,comparison_scope=['all','below_cutoff'],percentile=[15,50,85])

    all_trial_metrics = []
    scan_residuals = {}
    scan_common = baseline_bins.final_evaluation.values[0,candidate].copy()
    for i,value in enumerate(eps):
        r = runs[4+i-6] if 6<=i<9 else solve(value)
        if i>=9 and np.isfinite(value):
            scan_common &= r['final']
            scan_residuals.setdefault(value,[]).append(i-9)
        metric = _run_metrics(r,value,masks[i],ref_wave,r['k']*rho_e,it,width,blocks,duration,options,thresholds,
                              codes,spectral_config)
        all_trial_metrics.append(metric)
    sensitivities = xr.concat(all_trial_metrics[:9],dim='trial').assign_coords(
        trial_rule=('trial',np.repeat(RULES,3)),trial_population=('trial',np.tile(population.SUBSETS,3)))
    sensitivities['objective'] = (('trial','epsilon_trial'),objective[:9])
    sensitivities['objective_min'] = ('trial',minimum[:9])
    row = xr.merge([row,sensitivities.rename({k:f'rule_{k}' for k in sensitivities.data_vars})])
    if scan_meta:
        scan = xr.concat(all_trial_metrics[9:],dim='sensitivity').assign_coords(
            scan_regime=('sensitivity',[MODEL[r] for r,_,_ in scan_meta]),
            scan_cutoff=('sensitivity',[k for _,k,_ in scan_meta]),
            scan_population=('sensitivity',[population.SUBSETS[i] for _,_,i in scan_meta]))
        scan = scan.reset_coords(['scan_regime','scan_cutoff','scan_population'])
        scan_scores = np.full(len(scan_meta),np.nan)
        for value, indexes in scan_residuals.items():
            scan_scores[indexes] = daw._rms(solve(value)['residual'][2,scan_common])
        scan['common_log_rmse'] = ('sensitivity',scan_scores)
        scan['common_bin_count'] = int(scan_common.sum())
        scan['common_reference_rmse'] = ('population_comparison',
            [daw._rms(baseline_bins.eb_residual.values[i,candidate][scan_common]) for i in range(3)])
        row = xr.merge([row,scan.rename({k:f'scan_{k}' for k in scan.data_vars if not k.startswith('scan_')})])

    if config.spectral_comparison:
        regrid = lambda values: population._pack(detail,candidate,values,False)
        sp = _comparison_spectra(sources,state,duration,spectral_config,variants,
                                  regrid(cut[2]),[regrid(v) for v in prior],baseline,eps[6:9])
        row = xr.merge([row,sp])
    # Reuse the existing axial statistic definitions. The fourth entry compares the excluded high side.
    existing = [baseline_bins.kinetic_mask.values[0,candidate],baseline_bins.eb_matched_mask.values[0,candidate]]
    phase_a = [(prior[0],*existing),*(tuple(m[:3]) for m in orientation_masks)]
    phase_b = [(reference_valid & cut[2],excluded[2],unavailable[2]),*(tuple(m[3:6]) for m in orientation_masks)]
    phase_c = [(prior[0],*existing),*((m[6],m[4],m[2]) for m in orientation_masks)]
    labels = ['conventional',*ADDED]
    for a, domain in ((phase_a,'fit_and_standard'),(phase_b,'restricted'),(phase_c,'restricted_matched')):
        pol = population._orientation_stats(detail,sources,state,candidate,a,it,duration,polarization_config,polarization_bins)
        pol = pol.assign_coords(method=labels).rename(method='turnover_method_all')
        pol = pol.assign_coords(orientation_stage=['first','second','third'])
        meanings = {
            'fit_and_standard': 'fit subset, standard kinetic, standard E/B-matched',
            'restricted': 'conventional retained/excluded/missing reference; alternatives cutoff kinetic, cutoff matched, cutoff+population kinetic',
            'restricted_matched': 'alternatives cutoff+population matched, cutoff matched, standard matched',
        }
        for name in pol.data_vars:
            pol[name].attrs['stage_definition'] = meanings[domain]
        row = xr.merge([row,pol.rename({k:f'{domain}_{k}' for k in pol.data_vars})])

    ref = {'k':ref_k}
    if {'omega_over_omega_i','xi_e'} <= set(detail):
        ref.update({key:detail[key].values[candidate] for key in ('omega_over_omega_i','xi_e')})
    elif np.isfinite(all_eps[0]):
        resolved = daw._evaluate_solution(fields,codes,all_eps[0],observed,options)
        ref.update(omega_over_omega_i=resolved[6],xi_e=resolved[7])
    kk = cut_values[2][codes]
    near = reference_valid & np.isfinite(kk) & (ref_wave>kk*10**(-config.wave_step_dex)) & (ref_wave<=kk*10**config.wave_step_dex)
    physical = _physical_statistics(detail,sources,state,candidate,ref,
                                    (reference_valid&cut[2],excluded[2],near),polarization_bins)
    scales = np.array([ref_k*rho_i,ref_k*de,ref_k*rho_e])
    peak_values = np.full((3,3,3),np.nan)
    summary_cut = np.zeros((3,3,5))
    for i in range(3):
        ref_regime = reference_valid & (codes==i)
        local_peak = ref_regime & np.isfinite(kk) & (ref_wave<=kk) & (ref_wave>kk*10**(-config.wave_step_dex))
        if local_peak.any():
            peak_values[i] = np.percentile(scales[:,local_peak],[15,50,85],axis=1).T
        n = ref_regime.sum()
        kinetic_count = (ref_regime & (ref_wave>=kinetic_limits[i])).sum()
        for j,flag in enumerate(cut):
            retained=ref_regime & flag
            times=np.unique(it[retained])
            summary_cut[i,j]=(retained.sum()/n if n else np.nan,width[times].sum()/duration,
                              (retained & (ref_wave>=kinetic_limits[i])).sum()/kinetic_count if kinetic_count else np.nan,
                              (excluded[j] & (codes==i)).sum(),(unavailable[j] & (codes==i)).sum())
    row['peak_normalization_quantiles'] = (('regime_code','reference_normalization','percentile'),peak_values)
    row['cutoff_support'] = (('regime_code','cutoff_rule','cutoff_metric'),summary_cut)
    row = row.assign_coords(reference_normalization=['rho_i','d_e','rho_e'],
                            cutoff_metric=['retained_fraction','time_coverage','retained_kinetic_fraction',
                                           'excluded_high_bins','excluded_invalid_reference_bins'])
    row = xr.merge([result.assign(window_status='evaluated'),row,physical,
                    stats[['peak_wave','cutoff_wave','turnover_status','cumulative_decrease','decrease_end_wave','peak_support']]],
                   compat='no_conflicts')
    if config.sensitivity:
        settings = setting_sensitivity(np.stack((ref_wave,taylor)),y,theory,codes,it,width,elapsed,reference_valid,
                                       kinetic_limits,duration,block_sec,config)
        row = xr.merge([row,settings],combine_attrs='no_conflicts')
    row = xr.merge([row,wave_limits(ref_wave,ref_k*rho_e,codes,reference_valid,kinetic_limits,
                                  spectral_config.electron_scale_max)])
    new_bins = []
    for r,m in zip(runs[4:],masks[6:9]):
        wave = r['wave']
        variant = population._spectral_detail(detail,candidate,r,r['k']*rho_e)
        k,eb,_ = spectral.spectral_selection(variant,spectral_config)
        pack = lambda a,f=np.nan: population._pack(detail,candidate,a,f)
        new_bins.append(xr.Dataset({
            'doppler_wave_number': (DIMS,pack(r['k']),{'units':'m^-1'}),
            'corrected_normalized_wave': (DIMS,pack(wave)),
            'theoretical_eb_normalized': (DIMS,pack(r['predicted']/fields[2])),
            'theoretical_eb_ratio': (DIMS,pack(r['predicted']),{'units':'km s^-1'}),
            'eb_residual': (DIMS,pack(r['residual'][2])),
            'fit_mask': (DIMS,pack(m,False)),
            'doppler_solution': (DIMS,pack(r['solved'],False)),
            'final_evaluation': (DIMS,pack(r['final'],False)),
            'kinetic_mask': (DIMS,k),'eb_matched_mask':(DIMS,k&eb),
            'restricted_kinetic_mask': (DIMS,k & pack(cut[2],False)),
            'restricted_eb_matched_mask': (DIMS,k & eb & pack(cut[2],False)),
            'restricted_population_kinetic_mask': (DIMS,k & pack(m,False)),
            'restricted_population_eb_matched_mask': (DIMS,k & eb & pack(m,False)),
        }, coords={'time':detail.time,'freq':detail.freq}))
    existing = baseline_bins[[key for key in new_bins[0].data_vars if key in baseline_bins]]
    bins = xr.concat([existing,xr.concat(new_bins,dim=xr.IndexVariable('method',list(ADDED)))],dim=methods)
    bins['initial_candidate'] = baseline_bins.initial_candidate
    for key in ('population_mask','taylor_normalized_wave','log_normalized_observed_eb','regime_at_time','time_support_sec'):
        bins[key] = baseline_bins[key]
    pack = lambda a,f=np.nan: population._pack(detail,candidate,a,f)
    with np.errstate(divide='ignore',invalid='ignore'):
        bins['taylor_eb_residual'] = (DIMS,pack(np.log10(observed/taylor_solution[2])),{'units':'dex'})
    bins['detection_kinetic_mask'] = (('method',*DIMS),
        bins.final_evaluation.values & (bins.corrected_normalized_wave.values >= kinetic_limits[np.clip(detail.regime_at_time.values,0,2)][None,:,None]))
    for key,value in (('reference_valid',reference_valid),('common_final',common),('common_below_cutoff',common_cut)):
        bins[key] = (DIMS,pack(value,False))
    for key,value in (('cutoff_mask',cut),('excluded_high_wave',excluded),('excluded_invalid_reference',unavailable)):
        bins[key] = (('cutoff_rule',*DIMS),pack(np.stack(value),False))
    bins['reference_doppler_solved'] = conventional.doppler_solution
    bins['reference_outside_model_domain'] = (DIMS,pack(conventional.doppler_solution.values[candidate] & ~reference_valid,False))
    row['excluded_without_doppler_solution'] = ('cutoff_rule',np.sum(np.stack(unavailable) & ~conventional.doppler_solution.values[candidate],axis=1))
    row['excluded_with_solution_outside_domain'] = ('cutoff_rule',np.sum(np.stack(unavailable) & conventional.doppler_solution.values[candidate],axis=1))
    bins['reference_normalized_wave'] = (DIMS,pack(ref_wave))
    bins['reference_doppler_wave_number'] = (DIMS,pack(ref_k),{'units':'m^-1'})
    bins['reference_theory_normalized_log_eb'] = (DIMS,pack(theory))
    if scan_meta:
        bins['sensitivity_fit_mask'] = (('sensitivity',*DIMS),pack(masks[9:],False))
        bins['sensitivity_common_final'] = (DIMS,pack(scan_common,False))
    bins['rule_fit_mask'] = (('trial',*DIMS),pack(masks[:9],False))
    bins = xr.merge([bins,stats,physical])
    return row,bins


class TurnoverWindows:
    """Consume one in-memory main-component result or an existing saved window."""

    def __init__(self,data_dir,figure_dir,spectral_config,polarization_config,*,config=TurnoverConfig(),
                 defer_plot=None,plot=False,omissions=None):
        self.data_dir,self.figure_dir = Path(data_dir),Path(figure_dir)
        self.config,self.spectral_config,self.polarization_config = config,spectral_config,polarization_config
        self.defer_plot,self.plot,self.omissions = defer_plot,plot,omissions
        self.rows=[]

    def __call__(self,center,decision,detail,sources,state,options,thresholds,baseline,bins,polarization_bins=None):
        folder = window_directory(self.figure_dir,decision.window_start.values,decision.window_duration_sec.item())
        row, data = compare_window(decision,detail,sources,state,options,thresholds,baseline,bins,self.config,
                                   self.spectral_config,self.polarization_config,polarization_bins=polarization_bins)
        row['window_id'] = folder.name
        self.rows.append(row.expand_dims(window_center=[center]))
        if data is None:
            if self.omissions is not None:
                self.omissions.append(dict(window=folder.name,figure='turnover',reason=row.window_status.item()))
            return
        if self.config.save_bins:
            path=self.data_dir/'turnover_diagnostics'/f'turnover_{folder.name}.nc'
            path.parent.mkdir(parents=True,exist_ok=True)
            data.attrs.update(window_id=folder.name,window_start=str(row.window_start.values),
                              window_end=str(row.window_end.values),reference_epsilon=row.reference_epsilon.item(),
                              turnover_config=json.dumps(asdict(self.config)))
            save_dataset(data,path)
        if self.plot:
            from .arase_turnover_plots import window_figures
            if self.defer_plot is not None:
                self.defer_plot(window_figures,row,data,folder)
            else:
                window_figures(row,data,folder)

    def save_summary(self):
        # Sensitivity designs depend on the observed supported range in each window.
        rows=[r.assign_coords(sensitivity=np.arange(r.sizes['sensitivity'])) if 'sensitivity' in r.dims else r for r in self.rows]
        result=xr.concat(rows,dim='window_center',data_vars='all',coords='minimal',compat='equals',join='outer',
                         combine_attrs='drop_conflicts')
        result.attrs.update(turnover_config=json.dumps(asdict(self.config)),
                            spectral_config=json.dumps(asdict(self.spectral_config)),
                            threshold_support='Diagnostic only. No added DAW detection criterion.',
                            sensitivity_design='Evenly spaced supported edges; one model cutoff varied at a time.')
        self.data_dir.mkdir(parents=True,exist_ok=True)
        save_dataset(result,self.data_dir/'turnover_summary.nc')
        return result

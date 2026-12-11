"""Diagnostic-only population selections and alternative DAW objectives."""

from .arase_performance import timed
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import arase_daw_fit as daw, arase_daw_spectral as spectral
from . import arase_polarization as polarization
from .arase_daw_products import save_dataset, window_directory
from .arase_kaw_fit import _epsilon_grid, _minimize_epsilon

METHODS = ('conventional', 'central', 'dominant', 'robust')
SUBSETS = ('all_candidates', 'central', 'dominant')
ORIENTATION_STAGES = ('fit_selection', 'kinetic', 'eb_matched')
PEAK_STATUS = ('empty', 'insufficient_support', 'unresolved', 'ambiguous', 'resolved')
DIMS = ('time', 'freq')


@dataclass(frozen=True)
class MainComponentConfig:
    wave_step_dex: float = .1
    eb_step_dex: float = .05
    smooth_bins: float = 1.
    peak_prominence: float = .1
    peak_tie_ratio: float = .9
    min_peak_bins: int = 30
    min_peak_blocks: int = 2
    huber_delta_dex: float = .3
    save_bins: bool = True
    spectral_comparison: bool = True
    common_spectra: bool = True

    def __post_init__(self):
        steps = (self.wave_step_dex, self.eb_step_dex, self.huber_delta_dex)
        if (not np.isfinite(steps).all() or min(steps) <= 0 or not np.isfinite(self.smooth_bins)
                or self.smooth_bins < 0 or not 0 < self.peak_prominence <= 1 or not 0 < self.peak_tie_ratio <= 1
                or min(self.min_peak_bins, self.min_peak_blocks) < 1):
            raise ValueError('Invalid population or Huber settings')


def _bin_ids(values, step):
    return np.floor(np.asarray(values) / step + 1e-10).astype(int)


def _peak_region(counts, edges, config):
    """Return resolved peak limits and the significant extrema on a shared grid."""
    smooth = gaussian_filter1d(counts.astype(float), config.smooth_bins) if config.smooth_bins else counts
    prominence = config.peak_prominence * smooth.max(initial=0)
    # Zero padding permits a peak in the first or last occupied bin.
    peaks, props = find_peaks(np.r_[0., smooth, 0.], prominence=max(prominence, np.finfo(float).eps))
    peaks = peaks - 1
    minima = find_peaks(-smooth)[0]
    centers = (edges[:-1] + edges[1:]) / 2
    support = np.flatnonzero(counts)
    flat = (len(support) >= 5 and support[-1]-support[0]+1 == len(support)
            and np.ptp(counts[support]) <= config.peak_prominence * counts.max())
    if not len(peaks) or flat:
        return 'unresolved', np.nan, (np.nan, np.nan), centers[peaks], centers[minima]
    order = np.argsort(-props['prominences'], kind='stable')
    best = peaks[order[0]]
    if len(order) > 1 and props['prominences'][order[1]] >= config.peak_tie_ratio * props['prominences'][order[0]]:
        return 'ambiguous', centers[best], (np.nan, np.nan), centers[peaks], centers[minima]
    half = smooth[best] / 2
    left, right = best, best
    while left > 0 and smooth[left-1] >= half:
        left -= 1
    while right+1 < len(smooth) and smooth[right+1] >= half:
        right += 1
    # Separate resolved neighboring peaks at the intervening valley.
    lower, upper = peaks[peaks < best], peaks[peaks > best]
    if len(lower):
        a = lower[-1]
        left = a + np.argmin(smooth[a:best+1]) + 1
    if len(upper):
        right = best + np.argmin(smooth[best:upper[0]+1])
    return 'resolved', centers[best], (edges[left], edges[right+1]), centers[peaks], centers[minima]


@timed('main_component_selection')
def populations(log_wave, y, regimes, time_ids, elapsed, widths, duration, config, block_sec):
    """Build fixed observation-only masks, with model-specific conditional distributions."""
    k_id = _bin_ids(log_wave, config.wave_step_dex)
    y_id = _bin_ids(y, config.eb_step_dex)
    # Zero-anchored grids have identical edges across windows; omit empty tails in window files.
    ki = np.arange(k_id.min(), k_id.max()+1)
    yi = np.arange(y_id.min()-3, y_id.max()+4)
    y_edges = np.r_[yi, yi[-1]+1] * config.eb_step_dex
    dims = ('population_regime', 'taylor_bin')
    shp = (3, len(ki))
    counts = np.zeros((*shp, len(yi)), dtype=np.int64)
    status = np.zeros(shp, dtype=np.int8)
    peaks = np.zeros((*shp, len(yi)), bool)
    valleys = peaks.copy()
    mode = np.full(shp, np.nan)
    ranges = np.full((*shp, 2), np.nan)
    pct = np.full((*shp, 3), np.nan)
    support = np.zeros((*shp, 3))
    selection = np.zeros((*shp, 3), dtype=np.int64)
    masks = np.vstack([np.ones(y.size, bool), np.zeros((2, y.size), bool)])
    time_blocks = np.floor(elapsed / block_sec).astype(int)
    for regime in np.unique(regimes):
        for k in np.unique(k_id[regimes == regime]):
            use = np.flatnonzero((regimes == regime) & (k_id == k))
            idx = (regime, k-ki[0])
            c = np.bincount(y_id[use]-yi[0], minlength=len(yi))
            counts[idx] = c
            times = np.unique(time_ids[use])
            blocks = np.unique(time_blocks[times]).size
            support[idx] = (times.size, blocks, widths[times].sum()/duration)
            pct[idx] = np.percentile(y[use], [15, 50, 85])
            lo, _, hi = pct[idx]
            masks[1,use] = (y[use] >= lo) & (y[use] <= hi)
            fit_status, peak, edges, maxima, minima = _peak_region(c, y_edges, config)
            mode[idx] = peak
            peaks[idx][np.rint(maxima/config.eb_step_dex-.5).astype(int)-yi[0]] = True
            valleys[idx][np.rint(minima/config.eb_step_dex-.5).astype(int)-yi[0]] = True
            if use.size < config.min_peak_bins or blocks < config.min_peak_blocks:
                fit_status = 'insufficient_support'
            status[idx] = PEAK_STATUS.index(fit_status)
            if fit_status == 'resolved':
                ranges[idx] = edges
                masks[2,use] = (y[use] >= edges[0]) & (y[use] < edges[1])
            selection[idx] = masks[:,use].sum(axis=1)
    selected_mode = np.where(status == PEAK_STATUS.index('resolved'), mode, np.nan)
    jump = np.pad(np.diff(selected_mode, axis=1), ((0, 0), (1, 0)), constant_values=np.nan)
    total = selection[..., :1]
    stats = xr.Dataset({
        'population_bin_count': ((*dims, 'subset'), selection),
        'population_fraction': ((*dims, 'subset'), selection / np.where(total > 0, total, np.nan)),
        'eb_histogram_count': ((*dims, 'eb_bin'), counts),
        'eb_conditional_probability': ((*dims, 'eb_bin'), counts / np.where(total > 0, total, np.nan)),
        'eb_percentile': ((*dims, 'percentile'), pct),
        'eb_mode': (dims, mode), 'dominant_bounds': ((*dims, 'limit'), ranges),
        'peak_status': (dims, status, {'categories': json.dumps(dict(enumerate(PEAK_STATUS)))}),
        'local_peak': ((*dims, 'eb_bin'), peaks), 'local_minimum': ((*dims, 'eb_bin'), valleys),
        'adjacent_peak_displacement': (dims, jump),
        **{name: (dims, support[..., i]) for i, name in enumerate(('population_n_times', 'population_n_blocks',
                                                                  'population_time_coverage'))},
    }, coords={'population_regime': list(daw.REGIMES[:3]), 'taylor_bin': ki,
               'taylor_lower': ('taylor_bin', ki*config.wave_step_dex),
               'taylor_upper': ('taylor_bin', (ki+1)*config.wave_step_dex),
               'eb_bin': (yi+.5)*config.eb_step_dex, 'eb_lower': ('eb_bin', y_edges[:-1]),
               'eb_upper': ('eb_bin', y_edges[1:]), 'subset': list(SUBSETS),
               'percentile': [15, 50, 85], 'limit': ['min', 'max']})
    return masks, stats


def huber(residual, delta):
    magnitude = np.abs(residual)
    quadratic = np.minimum(magnitude, delta)
    return .5 * quadratic**2 + delta * (magnitude-quadratic)


@timed('main_component_fitting')
def estimate(fields, regimes, observed, masks, grid, reference, config, min_bins):
    """Reuse the conventional solution and share trial E/B predictions across alternatives."""
    eps = np.full(4, np.nan)
    objective = np.full((4, len(grid)), np.nan)
    best = np.full(4, np.nan)
    eps[0] = reference[0]
    objective[0] = reference[1]
    best[0] = reference[2]

    @lru_cache(maxsize=None)
    def scores(value):
        predicted = daw._evaluate_bins(fields, regimes, value)[2]
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.log10(observed) - np.log10(predicted)
        return (*(daw._rms(r[mask]) if mask.any() and np.isfinite(r[mask]).all() else np.inf
                  for mask in masks[1:]),
                np.mean(huber(r, config.huber_delta_dex)) if np.isfinite(r).all() else np.inf)

    for method, mask in zip(range(1, 4), (masks[1], masks[2], masks[0])):
        if mask.sum() < min_bins:
            continue
        def loss(value):
            return scores(float(value))[method-1]
        eps[method], objective[method] = _minimize_epsilon(loss, grid)
        best[method] = loss(eps[method])
        if not np.isfinite(best[method]):
            eps[method], best[method] = np.nan, np.nan
    return eps, np.where(np.isfinite(objective), objective, np.nan), best


def _evaluation(epsilon, fields, regimes, observed, options, *, taylor_solution=None):
    if not np.isfinite(epsilon):
        n = len(observed)
        return dict(k=np.full(n, np.nan), wave=np.full(n, np.nan), x=np.full(n, np.nan), y=np.full(n, np.nan),
                    electron=np.full(n, np.nan), predicted=np.full(n, np.nan), residual=np.full((3, n), np.nan),
                    solved=np.zeros(n, bool), final=np.zeros(n, bool), kinetic=np.zeros(n, bool))
    x, _, y, _, k, _, _, _, _, predicted, residual, solved, outside = daw._evaluate_solution(
        fields, regimes, epsilon, observed, options, taylor_solution=taylor_solution)
    final = solved & ~outside & solved.all()
    wave = np.where(regimes == daw.IAW, np.maximum(x, y), x)
    return dict(k=k, wave=wave, x=x, y=y, predicted=predicted[2], residual=residual, solved=solved,
                final=final, kinetic=final & (wave >= np.asarray(options['kinetic_limits'])[regimes]))


def _pack(detail, candidate, values, fill=np.nan):
    shape = (*values.shape[:-1], *candidate.shape)
    result = np.full(shape, fill, dtype=values.dtype if np.isfinite(fill) else float)
    result[..., candidate] = values
    return result


def _spectral_detail(detail, candidate, run, electron):
    final = _pack(detail, candidate, run['final'], False)
    data = {'used': (DIMS, final),
            'log_residual': (('model', *DIMS), _pack(detail, candidate, run['residual']))}
    for name, value in (('corrected_x', run['x']), ('corrected_y', run['y']), ('k_perp_fit', run['k']),
                        ('corrected_z', np.maximum(run['x'], run['y'])), ('k_perp_rho_e', electron)):
        data[name] = (DIMS, np.where(final, _pack(detail, candidate, value), np.nan))
    return detail.assign(data)


@timed('polarization')
def _orientation_stats(detail, sources, state, candidate, method_masks, time_ids, duration, config, polarization_bins=None):
    if polarization_bins is None:
        fields = ('svd_kperp_hat_x_FAC', 'svd_kperp_hat_y_FAC', 'G_E2')
        pieces = [source[list(fields)].sel(time=source.get_index('time').intersection(detail.get_index('time')))
                  for source in sources]
        coords = xr.concat(pieces, dim='time', join='outer').reindex(time=detail.time, freq=detail.freq)
        x, y, gain = (coords[name].values[candidate] for name in fields)
        phi, theta, pk, _, _ = polarization.axial_orientation(x, y)
        speed = np.hypot(state.sys_velocity_x.values, state.sys_velocity_y.values)[time_ids]
        projection = detail.projected_flow_kms.values[candidate] * 1e3
        cv = np.clip(np.divide(projection, speed, out=np.full_like(projection, np.nan), where=speed > 0), 0, 1)
    else:
        sliced = polarization_bins.reindex(time=detail.time, freq=detail.freq)
        phi, theta, pk, gain, cv = (sliced[name].values[candidate] for name in
                                   ('phi_k', 'theta_k', 'polarization_index', 'G_E2', 'C_V'))
    edges = np.linspace(0, 90, round(90/config.histogram_width_deg)+1)
    widths = detail.time_support_sec.values
    metrics = np.full((4, 3, 3, 2, 10), np.nan)
    hist = np.full((4, 3, 3, 2, len(edges)-1), np.nan)
    for i, selections in enumerate(method_masks):
        for j, selection in enumerate(selections):
            for g, group in enumerate((np.ones_like(time_ids, bool), detail.regime_at_time.values[time_ids] != daw.IAW,
                                       detail.regime_at_time.values[time_ids] == daw.IAW)):
                good = selection & group & np.isfinite(theta)
                ids = time_ids[good]
                if not ids.size:
                    continue
                count = np.bincount(ids, minlength=len(widths))
                for w, weight in enumerate((np.ones(len(ids)), widths[ids]/count[ids])):
                    if not weight.sum():
                        continue
                    angle = 2*np.deg2rad(phi[good].astype(float))
                    classes = [theta[good] <= config.radial_max_deg, theta[good] >= config.azimuthal_min_deg]
                    tor, pol = (np.average(c, weights=weight) for c in classes)
                    metrics[i,j,g,w] = [np.average(pk[good], weights=weight),
                                        abs(np.average(np.exp(1j*angle), weights=weight)),
                                        tor, 1-tor-pol, pol,
                                        *(polarization._weighted_quantiles(value[good], weight)[1]
                                          for value in (theta, gain, cv)),
                                        ids.size, widths[count > 0].sum()/duration]
                    hist[i,j,g,w] = np.histogram(theta[good], bins=edges, weights=weight)[0]/weight.sum()
    dims = ('method', 'orientation_stage', 'orientation_regime', 'orientation_weighting')
    return xr.Dataset({'orientation_statistics': ((*dims, 'orientation_metric'), metrics),
                       'orientation_theta_fraction': ((*dims, 'theta_bin'), hist)},
                      coords={'method': list(METHODS), 'orientation_stage': list(ORIENTATION_STAGES),
                              'orientation_regime': ['daw_all','kaw','iaw'], 'orientation_weighting': ['equal_bin','time'],
                              'orientation_metric': ['mean_pk','R_k','toroidal','intermediate','poloidal',
                                                     'theta_median','gain_median','cv_median','n_bins','coverage'],
                              'theta_bin': (edges[1:]+edges[:-1])/2})


def compare_window(decision, detail, sources, state, options, thresholds, config, spectral_config,
                   polarization_config, *, reference_spectrum=None, polarization_bins=None):
    duration = decision.window_duration_sec.item()
    grid = _epsilon_grid(options['epsilon_max'])
    summary = xr.Dataset(
        {
            'epsilon': ('method', np.full(4, np.nan)),
            'fit_status': ('method', [str(decision.detection_status.item())]*4),
            'daw_detected': ('method', np.zeros(4, bool)),
        }, coords={'method': list(METHODS), 'epsilon_trial': grid},
        attrs={'daw_detection_thresholds': decision.attrs['daw_detection_thresholds']},
    )
    for name in ('window_start', 'window_end', 'window_data_end', 'window_duration_sec'):
        summary[name] = decision[name]
    candidate = detail.candidate.values if detail is not None else None
    if candidate is None or not candidate.any():
        return summary, None
    time_ids, freq_ids = np.nonzero(candidate)
    regimes = detail.regime_at_time.values[time_ids]
    fields = daw._candidate_fields(detail, candidate)
    observed = detail.observed_ratio.values[candidate]
    reference = (decision.epsilon_fit.item(), detail.log_rmse_objective.values, decision.log_rmse_initial.item())
    x_taylor = detail.x_taylor.values[candidate]
    norm_taylor = np.where(regimes == daw.IAW, x_taylor * np.maximum(1, fields[-1]/fields[-2]), x_taylor)
    log_wave = np.log10(norm_taylor)
    y = np.log10(observed / fields[2])
    if not np.isfinite(log_wave).all() or not np.isfinite(y).all():
        raise ValueError('DAW candidate mask contains invalid Taylor wave number or observed E/B')
    widths = detail.time_support_sec.values
    elapsed = (detail.time.values - decision.window_start.values) / np.timedelta64(1, 's')
    masks, population = populations(log_wave, y, regimes, time_ids, elapsed, widths, duration,
                                    config, spectral_config.bootstrap_block_sec)
    fit_masks = masks[[0, 1, 2, 0]]
    eps, objective, best = estimate(fields, regimes, observed, masks, grid, reference, config, options['min_bins'])
    taylor_solution = daw._evaluate_bins(fields, regimes, 0.)
    @lru_cache(maxsize=len(METHODS))
    def evaluate(value):
        return _evaluation(value, fields, regimes, observed, options, taylor_solution=taylor_solution)
    results = [evaluate(value) for value in eps]
    solved_methods = [r['final'] for value, r in zip(eps, results) if np.isfinite(value)]
    common = np.logical_and.reduce(solved_methods) if solved_methods else np.zeros(len(y), bool)
    electron_scale = detail.rho_e_m.values[time_ids]
    comparisons = np.full((4, 2, 3), np.nan)
    support = np.zeros((4, 2, 3), dtype=np.int64)
    rows, spectra, orientation_masks, bin_data, side_details, spec_common = [], [], [], [], [], []
    for i, run in enumerate(results):
        final = run['final']
        residual = run['residual'][2]
        abs_residual = np.abs(residual)
        finite_fit = fit_masks[i] & run['solved']
        selected = fit_masks[i]
        kinetic_fit = run['kinetic'] & (abs_residual <= .3)
        electron = run['k'] * electron_scale
        variant = _spectral_detail(detail, candidate, run, electron)
        kinetic, match, _ = spectral.spectral_selection(variant, spectral_config)
        kinetic, match = kinetic[candidate], match[candidate]
        matched = kinetic & match
        orientation_masks.append((selected, kinetic, matched))
        spec_common.append(kinetic)
        side_details.append(variant)
        for j, valid_set in enumerate((final, common & final)):
            for k, mask in enumerate(masks):
                evaluate = valid_set & mask
                support[i,j,k] = evaluate.sum()
                comparisons[i,j,k] = daw._rms(residual[evaluate])
        rms = daw._rms(run['residual'][:,final])
        coverage = widths[np.unique(time_ids[final])].sum()/duration if final.any() else np.nan
        fit_coverage = widths[np.unique(time_ids[selected])].sum()/duration if selected.any() else np.nan
        pre_quality = bool(final.any())
        at_upper = bool(np.isclose(eps[i], options['epsilon_max'], rtol=1e-10, atol=0.))
        enough = int(selected.sum()) >= options['min_bins']
        fit_status = ('population_unresolved' if i == 2 and not enough else 'insufficient_bins' if not enough
                      else 'fit_failed' if not np.isfinite(eps[i]) or not run['solved'].all() else
                      'no_final_evaluation_bins' if not pre_quality else 'fitted')
        percentile = np.percentile(residual[finite_fit], [15, 50, 85]) if finite_fit.any() else [np.nan]*3
        final_percentile = np.percentile(residual[final], [15, 50, 85]) if final.any() else [np.nan]*3
        metrics = dict(
            epsilon=eps[i], fit_status=fit_status, epsilon_fit_success=pre_quality,
            daw_fit_success=pre_quality, rejection_reason=fit_status, epsilon_at_upper_bound=at_upper,
            epsilon_at_lower_bound=bool(eps[i] == 0), objective_min=best[i],
            log_rmse_kaw=rms[2], log_rmse_daw=rms[2], log_rmse_aw=rms[0], log_rmse_taylor=rms[1],
            delta_rmse_aw=rms[0]-rms[2], delta_rmse_taylor=rms[1]-rms[2],
            log_rmse_fit_subset=daw._rms(residual[finite_fit]), fit_bin_count=int(selected.sum()),
            fit_valid_bin_count=int(finite_fit.sum()), initial_bin_count=len(y), final_bin_count=int(final.sum()),
            fit_fraction=selected.mean(), doppler_solved_fraction=run['solved'].mean(),
            f_coverage_nominal=coverage, fit_time_coverage=fit_coverage,
            match_kinetic_fraction_03=kinetic_fit.sum()/len(y) if pre_quality else np.nan,
            kinetic_bin_count=int(kinetic.sum()), eb_matched_bin_count=int(matched.sum()),
            kinetic_fraction=kinetic.mean(), eb_matched_fraction=matched.mean(),
            eb_matched_given_kinetic=matched.sum()/kinetic.sum() if kinetic.any() else np.nan,
            fit_taylor_min=norm_taylor[selected].min(initial=np.inf) if selected.any() else np.nan,
            fit_taylor_max=norm_taylor[selected].max(initial=-np.inf) if selected.any() else np.nan,
            corrected_wave_min=run['wave'][final].min() if final.any() else np.nan,
            corrected_wave_max=run['wave'][final].max() if final.any() else np.nan,
        )
        result = daw._classify_windows(xr.Dataset(metrics), thresholds)
        if i == 0:
            for name in ('daw_detected','detection_status','rejection_reason','daw_fit_success','epsilon_fit_success'):
                result[name] = decision[name]
            if int(decision.n_bins_eval.item()) != final.sum():
                raise ValueError('Conventional comparison did not reproduce the saved final count')
            np.testing.assert_allclose(rms[2], decision.log_rmse_daw.item(), rtol=1e-10, atol=1e-12, equal_nan=True)
        result['fit_residual_percentile'] = ('percentile', percentile)
        result['final_residual_percentile'] = ('percentile', final_percentile)
        rows.append(result)
        bin_data.append(xr.Dataset({
            'doppler_wave_number': (DIMS, _pack(detail, candidate, run['k']), {'units': 'm^-1'}),
            'corrected_normalized_wave': (DIMS, _pack(detail, candidate, run['wave'])),
            'theoretical_eb_ratio': (DIMS, _pack(detail, candidate, run['predicted']), {'units': 'km s^-1'}),
            'theoretical_eb_normalized': (DIMS, _pack(detail, candidate, run['predicted']/fields[2])),
            'eb_residual': (DIMS, _pack(detail, candidate, residual), {'units': 'dex'}),
            **{name: (DIMS, _pack(detail, candidate, val, False)) for name, val in (
                ('doppler_solution', run['solved']), ('final_evaluation', final), ('kinetic_mask', kinetic),
                ('eb_matched_mask', matched), ('fit_mask', selected),
            )},
        }, coords={'time': detail.time, 'freq': detail.freq}))
    methods = xr.IndexVariable('method', list(METHODS))
    result = xr.concat(rows, dim=methods)
    result['cross_log_rmse'] = (('method','evaluation_mask','subset'), comparisons)
    result['cross_bin_count'] = (('method','evaluation_mask','subset'), support)
    result['objective'] = (('method', 'epsilon_trial'), objective)
    result = result.assign_coords(epsilon_trial=grid, percentile=[15,50,85], subset=list(SUBSETS),
                                  evaluation_mask=['method_final','common_final'])
    result.objective.attrs['definition'] = 'RMSE in dex for conventional, central and dominant. Mean Huber loss for robust.'
    for name in ('window_start','window_end','window_data_end','window_duration_sec'):
        result[name] = summary[name]
    result['common_method_count'] = len(solved_methods)
    result['common_final_bin_count'] = int(common.sum())
    result.attrs['epsilon_max'] = options['epsilon_max']
    result.attrs['daw_thresholds_source'] = 'Same as the primary DAW analysis'
    if config.spectral_comparison:
        spectral_variables = [name for name in spectral._empty(spectral_config,'insufficient_bins')
                              if name not in ('spectral_units','fsc_units')]
        common_spectral = np.zeros(len(y),bool)
        if config.common_spectra:
            spec_masks = [m for eps_i,m in zip(eps,spec_common) if np.isfinite(eps_i)]
            if spec_masks:
                common_spectral = np.logical_and.reduce(spec_masks)
            result['common_spectral_bin_count'] = int(common_spectral.sum())
        fits = []
        for i,variant in enumerate(side_details):
            common_variant = variant.assign(used=variant.used & _pack(detail,candidate,common_spectral,False))
            use_common = config.common_spectra and common_variant.used.any().item()
            reuse = i == 0 and decision.daw_detected.item() and reference_spectrum is not None and bool(
                reference_spectrum.fit_success.any() or reference_spectrum.fsc_fit_success.any())
            fit_standard = variant.used.any().item() and not reuse
            prepared = spectral.prepare_spectra(variant,sources,state,spectral_config) if fit_standard or use_common else None
            if reuse:
                keys = list(spectral._empty(spectral_config,'insufficient_bins').data_vars)
                spectra.append(reference_spectrum[keys].reset_coords(drop=True))
            elif fit_standard:
                spectra.append(spectral.fit_window(variant,sources,state,duration,spectral_config,prepared=prepared)[0])
            else:
                spectra.append(spectral._empty(spectral_config,'daw_unevaluable'))
            if use_common:
                if np.array_equal(common_variant.used.values,variant.used.values):
                    fits.append(spectra[-1])
                else:
                    values,converted,phase,flux,jac,fold,unstable = prepared
                    taken = common_variant.used.values
                    restricted = values,converted,phase,flux,{key:np.where(taken,j,np.nan) for key,j in jac.items()},fold&taken,unstable&taken
                    fits.append(spectral.fit_window(common_variant,sources,state,duration,spectral_config,prepared=restricted)[0])
            elif config.common_spectra:
                fits.append(spectral._empty(spectral_config,'no_common_spectral_bins'))
        spectral_result = xr.concat(spectra,dim=methods,data_vars=spectral_variables,coords='minimal',compat='equals')
        result = xr.merge([result,spectral_result],compat='no_conflicts')
        result['kappa_b_minus_e'] = result.kappa.sel(component='magnetic',drop=True) - result.kappa.sel(component='electric',drop=True)
        if config.common_spectra:
            common_result = xr.concat(fits, dim=methods, data_vars=spectral_variables, coords='minimal', compat='equals')
            result = xr.merge([result, common_result.rename({n:f'common_spectral_{n}' for n in common_result.data_vars})],
                              compat='no_conflicts')
            common_kappa = result.common_spectral_kappa
            result['common_spectral_kappa_b_minus_e'] = (common_kappa.sel(component='magnetic',drop=True)
                                                         - common_kappa.sel(component='electric',drop=True))
    orientation = _orientation_stats(detail,sources,state,candidate,orientation_masks,time_ids,duration,
                                     polarization_config,polarization_bins)
    result = xr.merge([result, orientation], compat='no_conflicts')
    bins = xr.concat(bin_data, dim=methods)
    bins['initial_candidate'] = (DIMS, candidate)
    bins['population_mask'] = (('subset',*DIMS), _pack(detail,candidate,masks,False))
    bins['taylor_wave_number'] = (DIMS, _pack(detail,candidate,2*np.pi*detail.freq.values[freq_ids]/
                                              (1e3*detail.projected_flow_kms.values[candidate])), {'units':'m^-1'})
    bins['taylor_normalized_wave'] = (DIMS, _pack(detail,candidate,norm_taylor))
    bins['log_normalized_observed_eb'] = (DIMS,_pack(detail,candidate,y), {'units':'dex'})
    bins['common_final'] = (DIMS,_pack(detail,candidate,common,False))
    bins['regime_at_time'] = detail.regime_at_time
    bins['time_support_sec'] = detail.time_support_sec
    bins.freq.attrs['units'] = 'Hz'
    k = _bin_ids(log_wave,config.wave_step_dex)-population.taylor_bin.values[0]
    bins['candidate_peak_status'] = (DIMS,_pack(detail,candidate,population.peak_status.values[regimes,k],-1),
                                     {'categories':population.peak_status.attrs['categories']})
    if spectra and config.common_spectra:
        bins['common_spectral_candidate'] = (DIMS,_pack(detail,candidate,common_spectral,False))
    bins = xr.merge([bins,population],compat='no_conflicts')
    return result,bins


class MainComponentWindows:
    """Save window products incrementally while preserving the conventional analysis."""

    def __init__(self, data_dir, figure_dir, spectral_config, *, config=MainComponentConfig(),
                 polarization_config=polarization.PolarizationConfig(), reference_spectra=None,
                 polarization_dir=None, defer_plot=None, plot=False, omissions=None, turnover_comparison=None):
        self.data_dir = Path(data_dir)
        self.figure_dir = Path(figure_dir)
        self.spectral_config = spectral_config
        self.config = config
        self.polarization_config = polarization_config
        self.reference_spectra = reference_spectra if reference_spectra is not None else {}
        self.polarization_dir = Path(polarization_dir) if polarization_dir is not None else None
        self.defer_plot = defer_plot
        self.plot = plot
        self.omissions = omissions
        self.turnover_comparison = turnover_comparison
        self.rows = []

    def __call__(self, center, decision, detail, sources, state, options, thresholds):
        folder = window_directory(self.figure_dir, decision.window_start.values, decision.window_duration_sec.item())
        from contextlib import ExitStack
        with ExitStack() as stack:
            path = self.polarization_dir / f'polarization_{folder.name}.nc' if self.polarization_dir is not None else None
            saved = stack.enter_context(xr.open_dataset(path)) if path is not None and path.is_file() else None
            row, bins = compare_window(decision, detail, sources, state, options, thresholds, self.config,
                                       self.spectral_config, self.polarization_config,
                                       reference_spectrum=self.reference_spectra.get(center), polarization_bins=saved)
            if self.turnover_comparison is not None:
                self.turnover_comparison(center, decision, detail, sources, state, options, thresholds, row, bins, saved)
        row['window_id'] = folder.name
        row.attrs['epsilon_max'] = options['epsilon_max']
        self.rows.append(row.expand_dims(window_center=[center]))
        if bins is None:
            if self.omissions is not None:
                self.omissions.append(dict(window=folder.name, figure='main_component',
                                           reason=str(decision.detection_status.item())))
            return
        if self.omissions is not None and not row.epsilon.notnull().any().item():
            self.omissions.append(dict(window=folder.name, figure='main_component_fitting',
                                       reason='No finite fit for any method'))
        if self.config.save_bins:
            path = self.data_dir/'main_component_diagnostics'/f'main_component_{folder.name}.nc'
            path.parent.mkdir(parents=True,exist_ok=True)
            bins.attrs.update(window_id=folder.name, window_start=str(decision.window_start.values),
                              window_end=str(decision.window_end.values), window_duration_sec=decision.window_duration_sec.item(),
                              config=json.dumps(asdict(self.config)))
            save_dataset(bins,path)
        if self.plot:
            from .arase_main_component_plots import window_figures
            if self.defer_plot is None:
                window_figures(row,bins,folder)
            else:
                self.defer_plot(window_figures,row,bins,folder)

    def save_summary(self):
        result = xr.concat(self.rows,dim='window_center',data_vars='all',coords='minimal',compat='equals',
                           join='exact',combine_attrs='drop_conflicts')
        result.attrs.update(config=json.dumps(asdict(self.config)),
                            spectral_config=json.dumps(asdict(self.spectral_config)),
                            policy='Diagnostic only. Selection in observed Taylor coordinates is fixed during fitting.',
                            detection='Existing thresholds on all initial candidates; conditional spectral bootstrap fixes fitted solutions.',
                            polarization='Equal-bin and time-support results, using existing axial angle and class definitions.')
        self.data_dir.mkdir(parents=True,exist_ok=True)
        save_dataset(result,self.data_dir/'main_component_summary.nc')
        return result

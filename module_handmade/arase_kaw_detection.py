"""Continuous AW–KAW fit evaluation on the native Arase CWT grid."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from . import arase_kaw_fit as kaw
from .arase_alfven_fit import aw_fit_matches_quality
from .arase_spin_noise import FAILED, PASSED, UNDEFINED
from .kaw_wavelet_plots import _epsilon_math

MODELS = ('Ideal AW', *kaw.MODELS)
RESIDUAL_THRESHOLDS = (.1, .2, .3, .4, .5)
OMEGA_THRESHOLDS = (.1, .3, 1.)
XI_E_THRESHOLDS = (.1, .3, 1.)
SENSITIVITY_DEX = (.01, .025, .05)
STATS = (('min', 0), ('p10', 10), ('p25', 25), ('median', 50), ('p75', 75), ('p90', 90), ('max', 100))
QUARTILES = STATS[2:5]
PLASMA_UNITS = {
    'b0': 'nT', 'n_e': 'cm^-3', 't_i': 'eV', 't_e': 'eV', 'ti_te': '1', 'beta_i': '1', 'beta_e': '1',
    'ion_mass': 'kg', 'rho_i': 'm', 'rho_e': 'm', 'f_ci': 'Hz', 'v_a_obs': 'km/s', 'v_a_fit': 'km/s',
    'v_th_i': 'm/s', 'v_th_e': 'm/s', 'v_sys_perp': 'km/s', 'v_sys_xprime': 'km/s',
    'mlat': 'degree', 'mlt': 'hour', 'l_shell': '1', 'log_va_ratio': 'dex',
    'aw_log_rmse': 'dex', 'aw_n_bins': '1',
}
STATUS = ('success', 'boundary_solution', 'no_valid_bins', 'no_valid_aw_fit', 'spin_rejected',
          'invalid_input', 'numerical_failure', 'insufficient_bins')


def aw_cache_matches(aw_fit, segments, *, k_limits, min_bins, min_freq_hz, coherence_min,
                     min_anisotropy, noise_floor, start, end):
    """Check all AW fit settings and native CWT coverage, excluding downstream spin adoption."""
    times = pd.DatetimeIndex(np.concatenate([
        source.get_index('time').to_numpy() for source in segments
    ])).sort_values()
    required = times[(times >= start) & (times < end)]
    return (
        aw_fit_matches_quality(aw_fit, segments, noise_floor=noise_floor,
                               coherence_min=coherence_min, min_anisotropy=min_anisotropy)
        and aw_fit.attrs.get('min_valid_bins') == min_bins
        and aw_fit.attrs.get('min_spacecraft_frequency_hz') == min_freq_hz
        and np.array_equal(aw_fit.K.values, k_limits)
        and required.isin(aw_fit.get_index('time')).all()
    )


def _percentiles(values, stats, *, circular=False):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not values.size:
        return {name: np.nan for name, _ in stats}
    if circular:
        values = np.sort(values % 24.)
        largest_gap = np.argmax(np.diff(np.r_[values, values[0] + 24.]))
        origin = values[(largest_gap + 1) % len(values)]
        values = (values - origin) % 24.
    result = np.percentile(values, [q for _, q in stats])
    if circular:
        result = (result + origin) % 24.
    return dict(zip((name for name, _ in stats), result))


def _distribution(row, name, values, stats=STATS, *, scope='', circular=False):
    values = np.asarray(values)
    suffix = f'_{scope}' if scope else ''
    if scope:
        row[f'{name}_n{suffix}'] = int(np.isfinite(values).sum())
    for stat, value in _percentiles(values, stats, circular=circular).items():
        row[f'{name}_{stat}{suffix}'] = float(value)


def _nominal_coverage(times, sample_sec, begin, duration, observed_duration=None):
    offsets = np.asarray((times - begin) / np.timedelta64(1, 's'))
    half = sample_sec / 2
    limit = duration if observed_duration is None else min(duration, observed_duration)
    left, right = np.clip(offsets - half, 0, limit), np.clip(offsets + half, 0, limit)
    if not len(left):
        return 0.
    # Sum the union of supports so irregular times cannot inflate coverage.
    order = np.argsort(left)
    left, right = left[order], right[order]
    previous = np.r_[0., np.maximum.accumulate(right[:-1])]
    return float(np.maximum(0., right - np.maximum(left, previous)).sum() / duration)


def _plasma(aw_fit, times, *, aw_k, me, orbit, selected_aw=None):
    if not len(times):
        return {name: np.array([], dtype=float) for name in PLASMA_UNITS if name != 'v_sys_xprime'}
    state = aw_fit.reindex(time=times)
    fit = state.sel(K=aw_k, drop=True) if selected_aw is None else selected_aw
    ti, te = state.temp_ion_eV, state.temp_electron_eV
    vthi, fci, mi = state.ion_thermal_speed, state.ion_cycl_freq_Hz, state.ion_mass_kg
    rhoi = vthi / (2 * np.pi * fci.where(fci > 0))
    rho_ratio = np.sqrt((ti * mi / (te.where(te > 0) * me)).where((ti > 0) & (mi > 0)))
    log_va = np.log10(fit.v_A_fit.where(fit.v_A_fit > 0) / state.v_A_obs.where(state.v_A_obs > 0))
    location = {}
    for key, aliases in [('mlat', ('mlat', 'MLAT [deg]')), ('mlt', ('mlt', 'MLT [h]')),
                         ('l_shell', ('l_shell', 'McIlwain L (90°)'))]:
        source = next((orbit[name] for name in aliases if name in orbit), None)
        location[key] = (source.sortby('time').drop_duplicates('time').reindex(
            time=times, method='nearest', tolerance=pd.Timedelta(minutes=2)).values
                         if source is not None else np.full(len(times), np.nan))
    return {
        'b0': state.B_total_nT, 'n_e': state.n_e_obs, 't_i': ti, 't_e': te, 'ti_te': ti / te.where(te > 0),
        'beta_i': state.beta_i_obs, 'beta_e': state.beta_e_obs, 'ion_mass': mi,
        'rho_i': rhoi, 'rho_e': rhoi / rho_ratio, 'f_ci': fci,
        'v_a_obs': state.v_A_obs, 'v_a_fit': fit.v_A_fit, 'v_th_i': vthi,
        'v_th_e': np.sqrt(2 * 1.602176634e-19 * te.where(te > 0) / me),
        'v_sys_perp': np.hypot(state.sys_velocity_x, state.sys_velocity_y) * 1e-3,
        'log_va_ratio': log_va, 'aw_log_rmse': fit.log_rmse, 'aw_n_bins': fit.n_valid_bins, **location,
    }


def _counts(row, data, used, times, spin_status, *, begin, duration, observed_duration):
    total = len(times)
    fit_time = used.any(axis=1)
    before = data.candidate_before_spin.values if data is not None else used
    aw_before = data.aw_accepted_before_spin.values if data is not None else np.zeros(total, dtype=bool)
    aw_after = data.aw_accepted.values if data is not None else np.zeros(total, dtype=bool)
    aw_valid = data.aw_fit_valid.values if data is not None else np.zeros(total, dtype=bool)
    row.update(n_time_total=total, n_time_spin_pass=int((spin_status == PASSED).sum()),
               n_time_spin_failed=int((spin_status == FAILED).sum()),
               n_time_spin_undefined=int((spin_status == UNDEFINED).sum()),
               n_time_aw_valid=int(aw_valid.sum()), n_time_aw_eligible=int(aw_before.sum()),
               n_time_aw_adopted=int(aw_after.sum()), n_time_fit=int(fit_time.sum()),
               n_bins_before_spin=int(before.sum()), n_bins_fit=int(used.sum()),
               n_freq_fit=int(used.any(axis=0).sum()),
               n_bins_per_time_median=float(np.median(used.sum(axis=1))) if total else np.nan)
    for name, count in [('f_spin', 'n_time_spin_pass'), ('f_spin_failed', 'n_time_spin_failed'),
                        ('f_spin_undefined', 'n_time_spin_undefined'), ('f_aw_valid', 'n_time_aw_valid'),
                        ('f_aw_eligible', 'n_time_aw_eligible'), ('f_aw_adopted', 'n_time_aw_adopted'),
                        ('f_coverage', 'n_time_fit')]:
        row[name] = row[count] / total if total else np.nan
    row['f_coverage_nominal'] = (_nominal_coverage(
        times[fit_time], data.sampling_interval_sec.values[fit_time], begin, duration, observed_duration,
    ) if data is not None else 0.)
    return fit_time


def _sensitivity(grid, objective, epsilon, minimum, margin):
    # Report the connected sensitivity range around the refined solution.
    i = np.searchsorted(grid, epsilon)
    if i == len(grid) or grid[i] != epsilon:
        grid, objective = np.insert(grid, i, epsilon), np.insert(objective, i, minimum)
    limit = minimum + margin
    bounds = []
    for indices in (np.arange(i - 1, -1, -1), np.arange(i + 1, len(grid))):
        last = i
        for index in indices:
            score = objective[index]
            if not np.isfinite(score):
                break
            if score > limit:
                bounds.append(grid[last] + (grid[index] - grid[last]) *
                              (limit - objective[last]) / (score - objective[last]))
                break
            last = index
        else:
            bounds.append(grid[last])
            continue
        if not np.isfinite(objective[index]):
            bounds.append(grid[last])
    return bounds


def _fraction_key(threshold):
    return f'{threshold:g}'.replace('.', '')


def _metrics(row, *, residual, xt, x, omega, xi, eps, grid, objective, residual_thresholds,
             omega_thresholds, xi_thresholds, upper, freq, kinetic=None, initial_count=None,
             objective_min=None):
    r = residual[2]
    ls = np.sqrt(np.mean(residual**2, axis=1)) if r.size else np.full(3, np.nan)
    if objective_min is None:
        objective_min = ls[2]
    row.update(log_rmse_aw=ls[0], log_rmse_taylor=ls[1], log_rmse_kaw=ls[2],
               delta_rmse_aw=ls[0]-ls[2], delta_rmse_taylor=ls[1]-ls[2],
               epsilon_fit=eps, kperp_over_kpara=(np.inf if eps == 0 else 1/eps),
               wave_normal_angle_deg=np.degrees(np.arctan2(1., eps)),
               epsilon_at_lower_bound=bool(eps == 0), epsilon_at_upper_bound=bool(eps == upper),
               epsilon_fit_success=bool(r.size))
    absolute = abs(r)
    if kinetic is None:
        kinetic = x >= 1
    low = omega < 1
    def fraction(mask):
        return float(np.mean(mask)) if r.size else np.nan

    row['median_log_residual'] = float(np.median(r)) if r.size else np.nan
    for name, value in _percentiles(absolute, (('median',50), ('max',100), ('p90',90))).items():
        row[f'{name}_abs_log_residual'] = value
    for threshold in residual_thresholds:
        row[f'match_fraction_{_fraction_key(threshold)}'] = fraction(absolute <= threshold)
    for name, mask in zip(('x_le_03','x_03_to_1','x_1_to_3','x_ge_3'), kaw._wave_number_bands(x)):
        row[f'fraction_{name}'] = fraction(mask)
    row['fraction_kinetic'] = fraction(kinetic)
    for t in (.2, .3, .4):
        matches = kinetic & (absolute <= t)
        row[f'match_kinetic_fraction_{_fraction_key(t)}'] = (
            fraction(matches) if initial_count is None else matches.sum() / initial_count if initial_count else np.nan
        )
    row['log_rmse_kinetic'] = np.sqrt(np.mean(r[kinetic]**2)) if kinetic.any() else np.nan

    for label, values in [('x_taylor', xt), ('x_fit', x), ('doppler_ratio', x/xt)]:
        _distribution(row, label, values)
    for t in (.1, .3, .5):
        row[f'fraction_taylor_reduction_ge_{_fraction_key(t)}'] = fraction(1-x/xt >= t)
    for t in omega_thresholds:
        op = 'lt' if t == 1. else 'le'
        valid = omega < t if op == 'lt' else omega <= t
        suffix = f'{op}_{_fraction_key(t)}'
        row[f'fraction_omega_{suffix}'] = fraction(valid)
        row[f'fraction_valid_kinetic_omega_{suffix}'] = fraction(kinetic & valid)
        row[f'fraction_valid_match_omega_{suffix}'] = fraction(kinetic & valid & (absolute <= .3))
    row['fraction_valid_kinetic'] = fraction(kinetic & low)
    row['fraction_valid_match'] = fraction(kinetic & low & (absolute <= .3))
    for t in xi_thresholds:
        row[f'fraction_xi_e_le_{_fraction_key(t)}'] = fraction(xi <= t)
    for label, values in [('omega_ratio', omega), ('xi_e', xi)]:
        _distribution(row, label, values, (('median', 50), ('p90', 90), ('max', 100)))
    _distribution(row, 'f_sc', freq, (('min', 0), ('p10', 10), ('p90', 90), ('max', 100)))
    row['f_sc_log_range'] = np.log10(row['f_sc_max']/row['f_sc_min']) if r.size else np.nan
    for margin in SENSITIVITY_DEX:
        lower, higher = (_sensitivity(grid, objective, eps, objective_min, margin)
                         if np.isfinite(objective_min) else (np.nan, np.nan))
        row[f'epsilon_sensitivity_{_fraction_key(margin)}_min'] = lower
        row[f'epsilon_sensitivity_{_fraction_key(margin)}_max'] = higher


def _window_summary(data, aw_fit, times, begin, end, data_end, duration, options, spin_noise, orbit,
                    residual_thresholds, omega_thresholds, xi_thresholds, keep_detail, *, saved_fit=None):
    row = {'window_start': begin.to_datetime64(), 'window_end': end.to_datetime64(),
           'window_duration_sec': duration}
    component = spin_noise.attrs['spin_component']
    spin_status = spin_noise.spin_status.sel(spin_component=component, drop=True).reindex(
        time=times, fill_value=UNDEFINED).values
    upper, min_bins = options['epsilon_max'], options['min_bins']
    grid = kaw._epsilon_grid(upper) if saved_fit is None else saved_fit.epsilon_trial.values
    objective = np.full_like(grid, np.nan)
    candidate = data.candidate.values if data is not None else np.zeros((len(times), 0), dtype=bool)
    n_candidate = int(candidate.sum())
    used = np.zeros_like(candidate)
    empty = np.array([], dtype=float)
    xt = x = omega = xi = freq = empty
    residual = np.empty((3, 0))
    eps = np.nan
    numerical_failure = False
    if saved_fit is not None:
        eps = saved_fit.epsilon_fit.item()
        objective = saved_fit.log_rmse_objective.values
    should_fit = n_candidate >= min_bins if saved_fit is None else np.isfinite(eps)
    if data is not None and should_fit:
        fields = ('nu', 'u', 'observed_ratio', 'v_a_use', 'factor', 'ion_thermal_speed', 'temp_electron_eV')
        arrays = xr.broadcast(data.candidate, *(data[name] for name in fields))[1:]
        nu, u, observed, va, factor, vthi, te = [field.transpose('time', 'freq').values[candidate] for field in arrays]
        coeff = va * 1e3 / vthi
        if saved_fit is None:
            eps, grid, objective = kaw._fit_doppler_epsilon(
                nu, u, observed, va, factor, coeff, upper, return_objective=True, grid=grid,
            )
        xt = data.x_taylor.values[candidate]
        x = kaw._corrected_x(nu, u, coeff, factor, eps)
        shift = np.hypot(1, factor * x)
        omega = eps * coeff * x * shift
        xi = va * 1e3 / np.sqrt(2 * 1.602176634e-19 * te / options['electron_mass_kg']) * shift
        predicted = np.stack((va, kaw._model_ratio(xt, va, factor), kaw._model_ratio(x, va, factor)))
        with np.errstate(invalid='ignore', divide='ignore'):
            residual = np.log10(observed / predicted)
        numerical_failure = not (np.isfinite(eps) and np.isfinite(objective).any()
                                 and np.isfinite(residual).all() and np.isfinite(xi).all()
                                 and np.isfinite(omega).all())
        if numerical_failure:
            xt = x = omega = xi = empty
            residual = np.empty((3, 0))
            eps = np.nan
        else:
            used = candidate
            freq = data.freq.values[np.nonzero(used)[1]]
    fit_time = _counts(row, data, used, times, spin_status, begin=begin.to_datetime64(), duration=duration,
                       observed_duration=(data_end - begin).total_seconds())
    _metrics(row, residual=residual, xt=xt, x=x, omega=omega, xi=xi, eps=eps, grid=grid,
             objective=objective, residual_thresholds=residual_thresholds, omega_thresholds=omega_thresholds,
             xi_thresholds=xi_thresholds, upper=upper, freq=freq)
    before_spin = row['n_bins_before_spin']
    invalid = data is None or not data.plasma_input_valid.any().item()
    flags = {
        'invalid_input': invalid,
        'no_valid_aw_fit': row['n_time_aw_eligible'] == 0,
        'spin_rejected': before_spin > n_candidate or (
            row['n_time_aw_eligible'] > 0 and row['n_time_aw_adopted'] == 0),
        'no_valid_bins': n_candidate == 0,
        'insufficient_bins': 0 < n_candidate < min_bins,
        'numerical_failure': numerical_failure,
        'boundary_solution': bool(eps == 0 or eps == upper),
        'success': bool(used.any()),
    }
    row.update({f'flag_{key}': value for key, value in flags.items()})
    row['n_bins_candidate'] = n_candidate
    order = ('boundary_solution', 'success', 'invalid_input', 'no_valid_aw_fit',
             'spin_rejected', 'no_valid_bins', 'insufficient_bins', 'numerical_failure')
    if numerical_failure:
        row['status'] = 'numerical_failure'
    else:
        row['status'] = next(status for status in order if flags[status])
    all_times = pd.DatetimeIndex(times)
    fit_times = all_times[fit_time]
    if not len(all_times):
        native = aw_fit.get_index('time')
        all_times = native[(native >= begin) & (native < end)]
    for scope, samples in [('all', all_times), ('fit', fit_times)]:
        for name, values in _plasma(aw_fit, samples, aw_k=options['aw_k'],
                                    me=options['electron_mass_kg'], orbit=orbit).items():
            _distribution(row, name, values, QUARTILES, scope=scope, circular=name == 'mlt')
    _distribution(row, 'v_sys_xprime', data.projected_flow_kms.values[used] if data is not None else empty,
                  QUARTILES, scope='fit')

    detail = None
    if keep_detail and data is not None:
        detail = data.assign_coords(model=list(MODELS), epsilon_trial=grid)
        detail['used'] = (('time', 'freq'), used)
        detail['log_rmse_objective'] = ('epsilon_trial', objective)
        for name, values in [('corrected_x', x), ('omega_over_omega_i', omega), ('xi_e', xi)]:
            values_2d = np.full(used.shape, np.nan)
            values_2d[used] = values
            detail[name] = (('time', 'freq'), values_2d)
        for name, values in [('predicted_ratio', predicted if used.any() else residual),
                             ('log_residual', residual)]:
            values_3d = np.full((len(MODELS), *used.shape), np.nan)
            values_3d[:, used] = values
            detail[name] = (('model', 'time', 'freq'), values_3d)
        detail['doppler_ratio'] = detail.corrected_x / detail.x_taylor
        detail['taylor_reduction'] = 1 - detail.doppler_ratio
        detail.attrs.update(window_start=begin.isoformat(), window_end=end.isoformat(),
                            status=row['status'], epsilon_fit=float(eps))
    return row, objective, detail


def _detection_window_inputs(segments, aw_fit, spin_noise, native, begin, stop, options):
    if not len(native) or not any(
        (source.freq.values >= aw_fit.attrs['min_spacecraft_frequency_hz']).any()
        for source in segments if source.get_index('time').intersection(native).size
    ):
        return None
    data = kaw._window_inputs(segments, aw_fit, begin, stop, options, retain_cwt_times=True,
                              spin_noise=spin_noise).reindex(time=native)
    for name in ('candidate', 'candidate_before_spin', 'aw_accepted', 'aw_accepted_before_spin',
                 'aw_fit_valid', 'plasma_input_valid', 'spin_quality_mask'):
        data[name] = data[name].fillna(False).astype(bool)
    return data


def classify_kaw_windows(summary, *, log_rmse_max=.5, delta_rmse_aw_min=.03,
                         kinetic_match_fraction_min=.3, nominal_coverage_min=.3):
    """Apply the window detection criteria to fitted or previously saved diagnostics."""
    thresholds = dict(log_rmse_max=log_rmse_max, delta_rmse_aw_min=delta_rmse_aw_min,
                      kinetic_match_fraction_min=kinetic_match_fraction_min,
                      nominal_coverage_min=nominal_coverage_min)
    if (not np.all(np.isfinite(list(thresholds.values()))) or log_rmse_max < 0
            or not 0 <= kinetic_match_fraction_min <= 1 or not 0 <= nominal_coverage_min <= 1):
        raise ValueError('Detection thresholds must be finite, with fractions between zero and one')
    rmse, improvement = summary.log_rmse_kaw, summary.delta_rmse_aw
    kinetic_match, coverage = summary.match_kinetic_fraction_03, summary.f_coverage_nominal
    checks = {
        'kaw_pass_fit_success': summary.epsilon_fit_success.fillna(False).astype(bool),
        'kaw_pass_log_rmse': np.isfinite(rmse) & (rmse <= log_rmse_max),
        'kaw_pass_delta_rmse_aw': np.isfinite(improvement) & (improvement >= delta_rmse_aw_min),
        'kaw_pass_kinetic_match': np.isfinite(kinetic_match) & (kinetic_match >= kinetic_match_fraction_min),
        'kaw_pass_nominal_coverage': np.isfinite(coverage) & (coverage >= nominal_coverage_min),
        'kaw_pass_epsilon_bound': ~summary.epsilon_at_upper_bound.fillna(True).astype(bool),
    }
    classified = summary.assign(checks)
    classified['kaw_detected'] = xr.Dataset(checks).to_array(dim='detection_check').all('detection_check')
    classified.kaw_detected.attrs['definition'] = 'All six post-fit KAW detection criteria passed'
    classified.attrs['kaw_detection_thresholds'] = json.dumps(thresholds)
    return classified


def evaluate_kaw_detection(segments, aw_fit, spin_noise, start, end, *, fit_options, duration_sec=60.,
                           step_sec=60., residual_thresholds=RESIDUAL_THRESHOLDS,
                           omega_thresholds=OMEGA_THRESHOLDS, xi_thresholds=XI_E_THRESHOLDS,
                           orbit=None, detail_centers=(), detection_thresholds=None):
    """Evaluate half-open windows, retaining every window and only requested detailed arrays."""
    start, end = pd.to_datetime([start, end], utc=True).tz_localize(None)
    if start >= end or not np.all(np.isfinite([duration_sec, step_sec])) or min(duration_sec, step_sec) <= 0:
        raise ValueError('A positive analysis interval, window duration and step are required')
    if (not fit_options.get('require_aw_fit') or fit_options['aw_relative_dex'] is not None):
        raise ValueError('Set require_aw_fit=True and aw_relative_dex=None for detection evaluation')
    if (spin_noise.attrs['spin_component'] != 'svd_x' or not spin_noise.attrs['spin_filter_enabled']
            or spin_noise.attrs['spin_allow_undefined']):
        raise ValueError('Detection evaluation requires the Ex-prime spin gate with Undefined rejected')
    upper = fit_options['epsilon_max']
    if not np.isfinite(upper) or upper <= 0 or fit_options['min_bins'] < 1:
        raise ValueError('Invalid epsilon search bound or fitting bin count')
    for thresholds in (residual_thresholds, omega_thresholds, xi_thresholds):
        if not np.all(np.isfinite(thresholds)) or min(thresholds) <= 0:
            raise ValueError('Evaluation thresholds must be positive')
    options = {**fit_options, 'spin_filter': True}
    aw_fit = aw_fit.copy(deep=False).load()
    duration = pd.Timedelta(seconds=duration_sec)
    step = pd.Timedelta(seconds=step_sec)
    if min(duration, step) <= pd.Timedelta(0):
        raise ValueError('Window duration and step must exceed timestamp resolution')
    segments = list(segments)
    starts = pd.date_range(start, end, freq=step, inclusive='left')
    centers = starts + duration/2
    requested_detail = set(pd.to_datetime(list(detail_centers), utc=True).tz_localize(None))
    if requested_detail - set(centers):
        raise ValueError('Detailed output centers must coincide with a scheduled window center')
    times = pd.DatetimeIndex(np.concatenate([ds.time.values for ds in segments])).sort_values() if segments else pd.DatetimeIndex([])
    if not times.is_unique:
        raise ValueError('Overlapping CWT segments contain duplicate timestamps')
    times = times[(times >= start) & (times < end)]
    rows, objectives, details = [], [], {}
    for begin, center in zip(starts, centers):
        stop = min(begin + duration, end)
        native = times[(times >= begin) & (times < stop)]
        data = _detection_window_inputs(segments, aw_fit, spin_noise, native, begin, stop, options)
        row, objective, detail = _window_summary(
            data, aw_fit, native, begin, begin + duration, stop, float(duration_sec), options, spin_noise,
            orbit or {}, residual_thresholds, omega_thresholds, xi_thresholds, center in requested_detail,
        )
        row['window_step_sec'] = float(step_sec)
        row['window_data_end'] = stop.to_datetime64()
        rows.append(row)
        objectives.append(objective)
        if detail is not None:
            details[center] = detail

    summary = xr.Dataset.from_dataframe(pd.DataFrame(rows, index=centers.rename('window_center')))
    summary = summary.assign_coords(epsilon_trial=kaw._epsilon_grid(upper))
    summary['log_rmse_objective'] = (('window_center', 'epsilon_trial'), np.stack(objectives))
    summary.n_time_aw_valid.attrs['definition'] = 'Original AW fit validity flag before adoption cuts'
    summary.n_time_aw_eligible.attrs['definition'] = 'AW fit passes current adoption cuts before spin gating'
    summary.n_time_aw_adopted.attrs['definition'] = 'AW fit passes adoption cuts and the Ex-prime spin gate'
    summary.attrs.update(
        analysis_start_utc=start.isoformat(), analysis_end_utc=end.isoformat(),
        dispersion_model='low-beta warm-electron AW–KAW transition with absolute-value additive Doppler term',
        taylor_wave_number='2*pi*f_sc*rho_i/abs(V_sys,xprime) using the local SVD x-prime projection',
        window_interval='start inclusive, end exclusive; last window limited to available analysis interval',
        time_groups='all: available observations on CWT timestamps; fit: each contributing time once',
        mlt_quartiles='unwrap at largest circular gap, then percentiles, wrapped to [0,24) hours',
        bin_weighting='equal weights per bin; counts are not independent samples',
        frequency_summary='percentiles over all used time-frequency bins; range log10(max/min)',
        coverage_nominal='union of contributing sample intervals, clipped to nominal window width',
        epsilon_sensitivity='connected trial interval around optimum; objective tolerance, not confidence interval',
        aw_fit_settings=json.dumps(dict(aw_fit.attrs), default=str),
        kaw_fit_settings=json.dumps(options, default=str),
        residual_thresholds_dex=json.dumps(list(residual_thresholds)),
        omega_thresholds=json.dumps(list(omega_thresholds)),
        xi_e_thresholds=json.dumps(list(xi_thresholds)),
        **spin_noise.attrs,
    )
    for name, variable in summary.data_vars.items():
        for label, units in PLASMA_UNITS.items():
            if name.startswith(f'{label}_') and name.endswith(('_all', '_fit')) and '_n_' not in name:
                variable.attrs['units'] = units
                break
        if name.endswith('_sec'):
            variable.attrs['units'] = 's'
        elif name.startswith('f_sc_') and name != 'f_sc_log_range':
            variable.attrs['units'] = 'Hz'
        elif 'rmse' in name or 'log_residual' in name:
            variable.attrs.setdefault('units', 'dex')
        elif name == 'wave_normal_angle_deg':
            variable.attrs['units'] = 'degree'
    return classify_kaw_windows(summary, **(detection_thresholds or {})), details


def save_kaw_detection(summary, out_dir, *, details=None):
    """Write all window metrics to NetCDF, scalar columns to CSV, and optional details."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nc_path = out_dir / 'Arase_kaw_detection.nc'
    csv_path = out_dir / 'Arase_kaw_detection.csv'
    summary.to_netcdf(nc_path)
    scalar = [name for name, value in summary.data_vars.items() if value.dims == ('window_center',)]
    summary[scalar].to_dataframe().to_csv(csv_path)
    paths = [nc_path, csv_path]
    for time, data in (details or {}).items():
        path = out_dir / f'Arase_kaw_detail_{time:%Y%m%d_%H%M%S_%f}.nc'
        data.to_netcdf(path)
        paths.append(path)
    return paths


def _make_window_figure_data(detail, row, saved, spin_noise, options, thresholds):
    if detail is None:
        # Keep the panel layout when no spectrum can be associated with the window.
        detail = xr.Dataset(coords={'time': np.array([], dtype='datetime64[ns]'),
                                    'freq': np.array([], dtype=float), 'model': list(MODELS)})
        empty = np.empty((0, 0))
        for name in ('observed_ratio', 'corrected_x', 'omega_over_omega_i', 'xi_e'):
            detail[name] = (('time', 'freq'), empty)
        detail['candidate'] = detail['used'] = (('time', 'freq'), empty.astype(bool))
        detail['candidate_before_spin'] = detail.candidate
        detail['v_a_use'] = ('time', empty.ravel())
        for name in ('predicted_ratio', 'log_residual'):
            detail[name] = (('model', 'time', 'freq'), np.empty((len(MODELS), 0, 0)))
        detail['log_rmse_objective'] = saved.log_rmse_objective
        for name in ('epsilon_timestep', 'log_rmse_timestep'):
            detail[name] = ('time', empty.ravel())
        detail['log_rmse_objective_timestep'] = (('time', 'epsilon_trial'),
                                                  np.empty((0, saved.sizes['epsilon_trial'])))
    else:
        detail = kaw._add_timestep_fits(detail, detail.used.values, kaw._window_fit_arrays(detail),
                                        upper=options['epsilon_max'], min_bins=options['min_bins'],
                                        grid=saved.epsilon_trial.values)
    detail['epsilon_window'] = saved.epsilon_fit.reset_coords(drop=True)
    detail['valid_bins_by_time'] = detail.candidate.sum('freq')
    detail['candidate_bins_before_spin_by_time'] = detail.candidate_before_spin.sum('freq')
    detail['spin_pass_fraction'] = row['f_spin']
    residual = detail.log_residual.sel(model=list(kaw.MODELS))
    count = detail.used.sum('freq')
    detail['log_rmse_by_time'] = np.sqrt((residual**2).sum('freq') / count.where(count > 0))
    for name, limit in thresholds.items():
        detail[f'{name}_limit'] = limit
        detail[f'{name}_pass_fraction'] = (float(((detail[name] <= limit) & detail.used).sum()) / row['n_bins_fit']
                                          if row['n_bins_fit'] else np.nan)
    detail.attrs.update(center_utc=str(pd.Timestamp(saved.window_center.values)),
                        window_seconds=row['window_duration_sec'], status=saved.status.item(),
                        n_valid_bins=row['n_bins_fit'], n_valid_timesteps=row['n_time_fit'],
                        n_cwt_times=row['n_time_total'],
                        spin_rmse_max=float(spin_noise.attrs['spin_rmse_max']))
    return detail


def save_kaw_detection_window_figures(summary, segments, aw_fit, spin_noise, out_dir, *,
                                      omega_ratio_limit=.1, xi_e_limit=.1):
    """Write a diagnostic PNG for each scheduled window using its saved common fit."""
    thresholds = {'omega_over_omega_i': omega_ratio_limit, 'xi_e': xi_e_limit}
    if any(not np.isfinite(limit) or limit <= 0 for limit in thresholds.values()):
        raise ValueError('Plot thresholds must be finite and positive')
    segments = list(segments)
    aw_fit = aw_fit.copy(deep=False).load()
    options = json.loads(summary.attrs['kaw_fit_settings'])
    thresholds_used = tuple(json.loads(summary.attrs[k]) for k in
                            ('residual_thresholds_dex', 'omega_thresholds', 'xi_e_thresholds'))
    times = pd.DatetimeIndex(np.concatenate([ds.time.values for ds in segments])).sort_values() if segments else pd.DatetimeIndex([])
    paths = []
    for saved in (summary.isel(window_center=i) for i in range(summary.sizes['window_center'])):
        begin, end, stop = (pd.Timestamp(saved[key].values) for key in
                            ('window_start', 'window_end', 'window_data_end'))
        native = times[(times >= begin) & (times < stop)]
        data = _detection_window_inputs(segments, aw_fit, spin_noise, native, begin, stop, options)
        row, _, detail = _window_summary(
            data, aw_fit, native, begin, end, stop, saved.window_duration_sec.item(), options,
            spin_noise, {}, *thresholds_used, True, saved_fit=saved,
        )
        if (row['n_time_total'] != saved.n_time_total.item()
                or row['n_bins_before_spin'] != saved.n_bins_before_spin.item()
                or row['n_bins_fit'] != saved.n_bins_fit.item()
                or not np.isclose(row['log_rmse_kaw'], saved.log_rmse_kaw.item(), equal_nan=True)):
            raise ValueError(f'CWT or AW inputs no longer reproduce the saved fit at {begin} UTC')
        figure_data = _make_window_figure_data(detail, row, saved, spin_noise, options, thresholds)
        paths.extend(kaw.save_kaw_window(figure_data, out_dir, save_netcdf=False))
    return paths


def _segments_for_plot(segments, summary, max_time_points, *, variables=('PSD_Ex_prime', 'PSD_By_prime')):
    start = np.datetime64(summary.attrs['analysis_start_utc'])
    end = np.datetime64(summary.attrs['analysis_end_utc'])
    pieces = []
    for source in segments:
        times = source.get_index('time')
        times = times[(times >= start) & (times < end)]
        if not len(times):
            continue
        stride = max(1, int(np.ceil(len(times)/max_time_points)))
        piece = source[list(variables)].sel(time=times[::stride].union(times[-1:]))
        pieces.append(piece.sortby('freq').load())
    return pieces


def save_kaw_detection_figures(summary, segments, aw_fit, spin_noise, out_dir, *, max_time_points=2500):
    """Separate high-cadence observations from window-level fit metrics."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from .arase_alfven_fit import _log_norm, _time_edges
    from .arase_spin_noise import _spin_guides
    from .kaw_wavelet_plots import _cell_edges, _grid

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(summary.attrs['analysis_start_utc'])
    end = pd.Timestamp(summary.attrs['analysis_end_utc'])
    styles = {'font.size': 15, 'axes.titlesize': 16, 'axes.labelsize': 15,
              'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15}
    options = json.loads(summary.attrs['kaw_fit_settings'])
    mag_floor = aw_fit.attrs['magnetic_noise_floor_nT2_Hz']
    aw = aw_fit.sel(K=options['aw_k'], drop=True).sel(time=slice(start, end))
    _, _, eligible = kaw._aw_fit_decision(
        aw_fit, aw_k=options['aw_k'], aw_relative_dex=None,
        aw_rmse_dex=options['aw_rmse_dex'], aw_min_bins=options['aw_min_bins'],
    )
    adopted = (eligible.sel(time=aw.time) &
               spin_noise.spin_quality_mask.reindex(time=aw.time, fill_value=False))
    pieces = _segments_for_plot(segments, summary, max_time_points)
    for piece in pieces:
        e = piece.PSD_Ex_prime
        b = piece.PSD_By_prime
        piece['observed_ratio'] = 1e3 * np.sqrt(e.where(e > 0) / b.where(b > 0))
        speed = aw.v_A_fit.where(aw.v_A_fit > 0).reindex(time=piece.time)
        piece['normalized_ratio'] = piece.observed_ratio / speed

    def finish(fig, axes, path):
        for panel in axes.flat:
            panel.set_xlim(start, end)
            panel.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
            _grid(panel)
            if panel.get_legend_handles_labels()[0]:
                panel.legend(loc='best', ncol=2)
        for panel in axes[-1].flat if axes.ndim == 2 else axes[-1:]:
            panel.set_xlabel('UTC')
        fig.savefig(path, dpi=150)
        plt.close(fig)

    # Horizontal intervals preserve the nominal width even for overlapping windows.
    left, right = summary.window_start.values, summary.window_end.values
    center = summary.window_center.values
    def windows(ax, variable, label, color):
        values = summary[variable].values
        valid = np.isfinite(values)
        if np.any(valid):
            ax.hlines(values[valid], left[valid], right[valid], color=color, label=label, lw=2)

    obs_path = out / 'Arase_kaw_detection_observations.png'
    fit_path = out / 'Arase_kaw_detection_windows.png'
    with plt.rc_context(styles):
        fig, axes = plt.subplots(6, 1, figsize=(15, 18), sharex=True, layout='constrained')
        fig.suptitle(f'Arase | Inputs and quality | {start:%Y-%m-%d} UTC', fontsize=20)
        for ax, variable, title, label in zip(
            axes[:4], ['PSD_Ex_prime', 'PSD_By_prime', 'observed_ratio', 'normalized_ratio'],
            ["Electric PSD $E_{x'}$", "Magnetic PSD $B_{y'}$", 'Observed E/B', 'Normalized E/B'],
            [r'[(mV/m)$^2$/Hz]', r'[nT$^2$/Hz]', '[km/s]', r'$(E/B)/v_\mathrm{A}^{fit}$'],
        ):
            ax.set(title=title, ylabel=r'$f_\mathrm{sc}$ [Hz]', yscale='log')
            if not pieces:
                ax.set_ylim(.01, 10.)
                continue
            norm = _log_norm([ds[variable].values for ds in pieces], LogNorm)
            for piece in pieces:
                centers_t, edges = _time_edges(piece, mdates)
                freq = piece.freq.values
                values = piece[variable].transpose('freq', 'time').values
                mesh = ax.pcolormesh(edges, _cell_edges(freq, logarithmic=True), values,
                                     shading='flat', norm=norm, cmap='magma')
                finite = values[np.isfinite(values)]
                if (variable == 'PSD_By_prime' and np.isfinite(mag_floor) and finite.size
                        and finite.min() < mag_floor < finite.max() and min(values.shape) >= 2):
                    ax.contour(centers_t, freq, values, levels=[mag_floor], linestyles='--',
                               colors='cyan', linewidths=1.1)
            bar = fig.colorbar(mesh, ax=ax, label=label)
            bar.ax.tick_params(which='both', labelsize=15)
            if variable == 'PSD_Ex_prime':
                _spin_guides(ax, spin_noise.attrs, vertical=False)
            if variable == 'PSD_By_prime' and np.isfinite(mag_floor):
                ax.set_title(f'{title} · dashed {mag_floor:g} nT²/Hz')
        spin_selected = spin_noise.spin_log_rmse.sel(spin_component=spin_noise.attrs['spin_component'])
        axes[4].plot(spin_selected.time, spin_selected, label="Ex′ Log RMSE", color='tab:purple')
        axes[4].axhline(spin_noise.attrs['spin_rmse_max'], color='0.4', ls='--')
        axes[4].set_ylabel('Log RMSE [dex]')
        twin = axes[4].twinx()
        windows(twin, 'f_spin', 'Spin pass fraction', 'tab:green')
        twin.set(ylabel='Spin pass fraction', ylim=(0, 1.02))
        axes[5].plot(aw.time, aw.v_A_obs, color='0.3', label='Observed')
        axes[5].plot(aw.time, aw.v_A_fit, color='tab:blue', alpha=.5, label='AW fit')
        axes[5].plot(aw.time, aw.v_A_fit.where(adopted), color='tab:orange', label='Adopted')
        axes[5].set(ylabel=r'$v_\mathrm{A}$ [km/s]')
        finish(fig, axes, obs_path)

        fig, axes = plt.subplots(6, 2, figsize=(19, 21), sharex=True, layout='constrained')
        fig.suptitle(f'Arase | AW–KAW evaluation by time window | {start:%Y-%m-%d} UTC', fontsize=20)
        axes = axes.reshape(6, 2)
        panels = [
            ('Model errors', 'Log RMSE [dex]', [('log_rmse_aw','Ideal AW'), ('log_rmse_taylor','Taylor KAW'),
                                                ('log_rmse_kaw','Doppler KAW')]),
            ('Model improvement', r'$\Delta$ Log RMSE [dex]', [('delta_rmse_aw','vs AW'), ('delta_rmse_taylor','vs Taylor')]),
            ('E/B matching', 'Fraction', [(f'match_fraction_{k}',v) for k,v in [('02','0.2 dex'),('03','0.3 dex'),('04','0.4 dex')]]),
            ('Kinetic-scale fractions', 'Fraction', [('fraction_kinetic','Kinetic'),('match_kinetic_fraction_03','Matched'),
                    ('fraction_valid_kinetic','Low-frequency'),('fraction_valid_match','Low-f and matched')]),
            ('Wave-number anisotropy', f'${_epsilon_math()}$', [('epsilon_fit','Window fit')]),
            ('Doppler correction', r'$x_{\mathrm{fit}}/x_\mathrm{T}$', [('doppler_ratio_median','Median')]),
            ('Corrected wave number', r'$k_\perp\rho_i$', [('x_fit_median','Median')]),
            ('Data coverage', 'Fraction', [('f_spin','Spin pass'),('f_aw_adopted','AW adopted'),('f_coverage','Fit times'),
                                            ('f_coverage_nominal','Nominal time')]),
            ('Bin counts', 'Count', [('n_bins_before_spin','Before spin'),('n_bins_fit','Used')]),
            ('Intrinsic frequency', 'Fraction', [('fraction_omega_le_01','≤ 0.1'),('fraction_omega_le_03','≤ 0.3'),
                                                ('fraction_omega_lt_1','< 1')]),
            ('Electron kinetic diagnostics', 'Fraction', [('fraction_xi_e_le_01','≤ 0.1'),('fraction_xi_e_le_03','≤ 0.3'),
                                                         ('fraction_xi_e_le_1','≤ 1')]),
        ]
        colors = ('tab:blue','tab:orange','tab:green','tab:purple')
        for panel, (title, ylabel, series) in zip(axes.flat, panels):
            for color, (key,label) in zip(colors, series):
                if key in summary:
                    windows(panel, key, label, color)
            panel.set(title=title, ylabel=ylabel)
            if ylabel == 'Fraction':
                panel.set_ylim(0, 1.03)
        axes[0,1].axhline(0, ls='--', color='0.4')
        eps = summary.epsilon_fit.values
        for bound, marker in [('lower','o'), ('upper','^')]:
            selected = summary[f'epsilon_at_{bound}_bound'].values
            if selected.any():
                axes[2,0].scatter(center[selected], eps[selected], marker=marker, label=f'{bound.title()} bound')
        for ax, field, quantiles in [(axes[2,1], 'doppler_ratio', [('p25','p75')]),
                                    (axes[3,0], 'x_fit', [('p10','p90'),('p25','p75')])]:
            for i, (low, high) in enumerate(quantiles):
                ax.vlines(center, summary[f'{field}_{low}'], summary[f'{field}_{high}'], alpha=.35 + .1*i,
                          color='tab:blue', label=f'{low[1:]}–{high[1:]} percentile')
        for x in (1,3):
            axes[3,0].axhline(x, ls='--', color='0.45', lw=1)
        status_idx = np.array([STATUS.index(value) for value in summary.status.values])
        present = np.unique(status_idx)
        panel = axes[5,1]
        for index in present:
            selected = status_idx == index
            panel.hlines(status_idx[selected], left[selected], right[selected], color=f'C{index}', linewidth=3)
        if 'kaw_detected' in summary:
            detected = summary.kaw_detected.values
            if detected.any():
                panel.scatter(center[detected], status_idx[detected], color='tab:green',
                              marker='*', s=120, label='KAW detected', zorder=4)
        panel.set(title='Fitting status', yticks=present)
        panel.set_yticklabels([STATUS[index].replace('_',' ') for index in present])
        finish(fig, axes, fit_path)
    return obs_path, fit_path


def save_kaw_event_comparison(events, out_dir):
    """Plot the requested event contrasts and report unsolved windows separately."""
    import matplotlib.pyplot as plt
    from .kaw_wavelet_plots import _grid

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    configs = []
    aw_keys = ('min_valid_bins', 'coherence_squared_min', 'min_spacecraft_frequency_hz',
               'min_anisotropy', 'magnetic_noise_floor_nT2_Hz', 'ion_mass_policy')
    for label, summary in events.items():
        settings = summary.attrs
        aw = json.loads(settings['aw_fit_settings'])
        # Serialize the comparison key so disabled values recorded as NaN compare consistently.
        configs.append(json.dumps({
            'aw': {key: aw.get(key) for key in aw_keys},
            'kaw': json.loads(settings['kaw_fit_settings']),
            'spin': {key: value for key, value in settings.items() if key.startswith('spin_')},
            'thresholds': [settings[key] for key in ('residual_thresholds_dex', 'omega_thresholds', 'xi_e_thresholds')],
            'detection_thresholds': settings.get('kaw_detection_thresholds'),
            'epsilon_trial': summary.epsilon_trial.values.tolist(),
            'duration': sorted(set(summary.window_duration_sec.values)),
            'step': sorted(set(summary.window_step_sec.values)),
        }, sort_keys=True, default=str))
        if configs[-1] != configs[0]:
            raise ValueError(f'Detection settings differ for event {label}')
    colors = ('tab:blue', 'tab:orange', 'tab:green', 'tab:purple')
    comparisons = [
        ('log_rmse_kaw', 'delta_rmse_aw', 'KAW Log RMSE [dex]', 'Improvement vs AW [dex]'),
        ('log_rmse_kaw', 'delta_rmse_taylor', 'KAW Log RMSE [dex]', 'Improvement vs Taylor [dex]'),
        ('log_rmse_kaw', 'match_fraction_03', 'KAW Log RMSE [dex]', 'Match fraction (0.3 dex)'),
        ('log_rmse_kaw', 'fraction_kinetic', 'KAW Log RMSE [dex]', 'Kinetic fraction'),
        ('log_rmse_kaw', 'f_coverage', 'KAW Log RMSE [dex]', 'Fitting coverage'),
        ('delta_rmse_aw', 'match_kinetic_fraction_03', 'Improvement vs AW [dex]', 'Kinetic match fraction'),
        ('f_spin', 'f_coverage', 'Spin pass fraction', 'Fitting coverage'),
        ('match_kinetic_fraction_03', 'fraction_valid_match', 'Kinetic match fraction', 'Low-frequency match fraction'),
        ('log_rmse_kaw', 'epsilon_fit', 'KAW Log RMSE [dex]', f'${_epsilon_math()}$'),
        ('beta_e_median_fit', 'xi_e_median', r'Median $\beta_e$ (fit times)', r'Median $\xi_e$'),
    ]
    counts = pd.DataFrame({label: ds.status.to_series().value_counts() for label, ds in events.items()}).fillna(0).T.astype(int)
    counts = counts.reindex(columns=list(STATUS), fill_value=0)
    counts['n_windows'] = counts[list(STATUS)].sum(axis=1)
    counts['n_unsolved'] = counts.n_windows - counts.success - counts.boundary_solution
    counts['unsolved_fraction'] = counts.n_unsolved / counts.n_windows
    if all('kaw_detected' in ds for ds in events.values()):
        counts['n_detected'] = {label: int(ds.kaw_detected.sum()) for label, ds in events.items()}
    status_path = out / 'Arase_kaw_event_status.csv'
    counts.to_csv(status_path, index_label='event')
    scatter_path = out / 'Arase_kaw_event_comparison.png'
    distribution_path = out / 'Arase_kaw_event_distributions.png'
    with plt.rc_context({'font.size': 15, 'axes.titlesize': 16, 'axes.labelsize': 15,
                         'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15}):
        fig, axes = plt.subplots(5, 2, figsize=(17, 22), layout='constrained')
        for ax, (x,y,xlabel,ylabel) in zip(axes.flat, comparisons):
            for i, (label, ds) in enumerate(events.items()):
                if x not in ds or y not in ds:
                    continue
                xx, yy = ds[x].values, ds[y].values
                valid = np.isfinite(xx) & np.isfinite(yy)
                ax.scatter(xx[valid], yy[valid], s=50, color=colors[i%len(colors)],
                           marker=('o','s','^','D')[i%4], label=label)
            ax.set(xlabel=xlabel, ylabel=ylabel)
            _grid(ax)
        fig.suptitle('Arase | KAW evaluation across events', fontsize=21)
        axes[0,0].legend()
        fig.savefig(scatter_path, dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(3, 2, figsize=(16, 13), layout='constrained')
        for ax, (key, title) in zip(axes.flat, [
            ('log_rmse_kaw', 'KAW Log RMSE [dex]'), ('delta_rmse_aw', 'Improvement over AW [dex]'),
            ('match_kinetic_fraction_03', 'Kinetic match fraction (0.3 dex)'), ('f_spin', 'Spin pass fraction'),
            ('f_coverage_nominal', 'Nominal time coverage'), ('epsilon_fit', f'${_epsilon_math()}$'),
        ]):
            for i, (label, ds) in enumerate(events.items()):
                if key not in ds:
                    continue
                values = np.sort(ds[key].values[np.isfinite(ds[key].values)])
                if len(values):
                    ax.step(values, np.arange(1, len(values)+1)/len(values), where='post',
                            color=colors[i%len(colors)], label=label)
            ax.set(xlabel=title, ylabel='Cumulative fraction')
            _grid(ax)
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
        fig.suptitle('Arase | Event distributions', fontsize=21)
        fig.savefig(distribution_path, dpi=150)
        plt.close(fig)
    return scatter_path, distribution_path, status_path

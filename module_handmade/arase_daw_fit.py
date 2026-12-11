"""Time-dependent DAW model selection and common-epsilon window fits."""

from .arase_performance import measure, timed
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.constants import elementary_charge, mu_0

from . import arase_kaw_detection as detection
from . import arase_kaw_fit as kaw
from .arase_alfven_fit import _constant_aw_fit

MODEL_NAMES = ('low_beta_kaw', 'high_beta_kaw', 'iaw', 'unsupported', 'invalid')
REGIMES = ('low_beta_kaw', 'high_beta_kaw', 'flr_affected_iaw', 'unsupported_regime', 'invalid_regime')
LOW, HIGH, IAW, UNSUPPORTED, INVALID = range(len(REGIMES))
MODEL_ORDER = (HIGH, LOW, IAW)
REGIME_ORDER = (*MODEL_ORDER, UNSUPPORTED, INVALID)
COMPARISONS = ('Ideal AW', 'Taylor DAW', 'Doppler-corrected DAW')
COLORS = ('tab:blue', 'tab:orange', 'tab:purple', '0.45', '0.77')


def classify_regime(beta_i, beta_e, mass_ratio, *, beta_high=.5, electron_beta_factor=1.):
    beta_i, beta_e, mass_ratio = np.broadcast_arrays(beta_i, beta_e, mass_ratio)
    valid = (np.isfinite(beta_i + beta_e) & (beta_i > 0) & (beta_e > 0)
             & np.isfinite(mass_ratio) & (mass_ratio > 0))
    high = beta_i + beta_e >= beta_high
    warm = beta_e >= electron_beta_factor * mass_ratio
    return np.where(valid, np.where(warm, np.where(high, HIGH, LOW),
                                   np.where(high, UNSUPPORTED, IAW)), INVALID).astype('int8')


def _plasma_regime(state, options):
    return classify_regime(state.beta_i_obs, state.beta_e_obs,
                           options['electron_mass_kg'] / state.ion_mass_kg,
                           beta_high=options['beta_high'], electron_beta_factor=options['electron_beta_factor'])


def _initial_daw_scale_mask(regime, xt, zt, rhoi, rhoe, de, options):
    lower = ((regime == LOW) & (xt > options['wave_number_min'])
             | (regime == HIGH) & (xt >= options['high_k_min'])
             | (regime == IAW) & (zt > options['wave_number_min']))
    valid_scales = (np.isfinite(de) & (de > 0) & np.isfinite(rhoe) & (rhoe > 0)
                    & np.isfinite(rhoi) & (rhoi > 0))
    return lower & valid_scales & (xt <= options['electron_scale_max'] * (rhoi / rhoe))


def _aw_model_geometry(state, xt, options):
    me = options['electron_mass_kg']
    rhoi = state.ion_thermal_speed / (2 * np.pi * state.ion_cycl_freq_Hz)
    rhoe = rhoi * np.sqrt(state.temp_electron_eV * me / (state.temp_ion_eV * state.ion_mass_kg))
    de = np.sqrt(me / (mu_0 * state.n_e_obs * 1e6 * elementary_charge**2))
    regime = xr.DataArray(_plasma_regime(state, options), coords={'time': state.time}, dims='time')
    aw_limit = xr.full_like(state.beta_i_obs, np.nan)
    for code, limit in enumerate(options['aw_limits']):
        aw_limit = xr.where(regime == code, limit, aw_limit)
    yt = xt * (de / rhoi)
    zt = np.maximum(xt, yt)
    aw_k = xr.where(regime == IAW, zt, xt)
    return regime, aw_k, aw_limit, rhoi, rhoe, de, zt


def _prepare_models(state, xt, ratio, *, options):
    regime, aw_k, aw_limit, rhoi, rhoe, de, zt = _aw_model_geometry(state, xt, options)
    me = options['electron_mass_kg']
    aw = _constant_aw_fit(np.log10(ratio).where(aw_k <= aw_limit), xt.freq, options['aw_min_bins'])
    accepted = aw.fit_valid & (aw.log_rmse <= options['aw_rmse_dex']) & np.isfinite(aw.v_A_fit) & (aw.v_A_fit > 0)
    within = _initial_daw_scale_mask(regime, xt, zt, rhoi, rhoe, de, options)
    extra = dict(aw_limit=aw_limit, aw_log_rmse=aw.log_rmse, aw_n_bins=aw.n_valid_bins, aw_speed=aw.v_A_fit,
                 v_a_obs=state.v_A_obs, d_e_m=de, beta_i=state.beta_i_obs, beta_e=state.beta_e_obs,
                 mass_ratio=me / state.ion_mass_kg)
    return aw, accepted, within, extra


def phase_and_eb(regime, x, y, tau, beta):
    """Return F and G for a single model, including formal high-beta extrapolation."""
    if regime == LOW:
        phase = np.hypot(1, x * np.sqrt((1 + tau) / 2))
        return phase, (1 + x**2 / 2) / phase
    if regime == HIGH:
        return x * np.sqrt((1 + tau) / (2 + beta)), x / np.sqrt((1 + tau) * (2 + beta))
    if regime == IAW:
        ion_flr = np.hypot(1, x / np.sqrt(2))
        inertia = np.hypot(1, y)
        return ion_flr / inertia, ion_flr * inertia
    raise ValueError('No dispersion relation for this regime')


def solve_doppler(regime, nu, u, coefficient, tau, beta, de_over_rhoi, epsilon):
    """Solve nu = x * (u + epsilon * (v_A/v_th_i) * F) for x."""
    if epsilon == 0:
        return nu / u
    if regime == LOW:
        return kaw._corrected_x(nu, u, coefficient, np.sqrt((1 + tau) / 2), epsilon)
    a = epsilon * coefficient
    if regime == HIGH:
        quadratic = a * np.sqrt((1 + tau) / (2 + beta))
        return 2 * nu / (u + np.sqrt(u**2 + 4 * quadratic * nu))
    if regime != IAW:
        raise ValueError('No Doppler solver for this regime')
    # F is monotone and bounded between 1 and its large-wave-number limit.
    asymptote = 1 / (np.sqrt(2) * de_over_rhoi)
    left = nu / (u + a * np.maximum(1., asymptote))
    right = nu / (u + a * np.minimum(1., asymptote))
    # kF(k) is strictly increasing. Geometric bisection also works for
    # brackets spanning many decades and keeps the relative tolerance uniform.
    for _ in range(52):
        root = np.sqrt(left) * np.sqrt(right)
        phase, _ = phase_and_eb(IAW, root, root * de_over_rhoi, tau, beta)
        below = root * (u + a * phase) < nu
        left = np.where(below, root, left)
        right = np.where(below, right, root)
        if np.all(right - left <= 1e-12 * right):
            break
    return (left + right) / 2


@timed('doppler_solver')
def _evaluate_bins(fields, regime, epsilon):
    nu, u, va, vthi, te, ti, beta, rhoi, de = fields
    x = np.empty_like(nu)
    phase = np.empty_like(nu)
    eb = np.empty_like(nu)
    tau = te / ti
    coefficient = va * 1e3 / vthi
    scale = de / rhoi
    for code in range(3):
        mask = regime == code
        if mask.any():
            root = solve_doppler(code, nu[mask], u[mask], coefficient[mask], tau[mask],
                                 beta[mask], scale[mask], epsilon)
            x[mask] = root
            phase[mask], eb[mask] = phase_and_eb(code, root, root * scale[mask], tau[mask], beta[mask])
    return x, phase, va * eb


def _sample_widths(times, cadence, begin, end):
    """Disjoint, cadence-limited support for each center inside the half-open window."""
    left, right = _sample_support(times, cadence, begin, end)
    return np.maximum(0., right - left)


def _sample_support(times, cadence, begin, end):
    """Return the same clipped support endpoints relative to the given interval start."""
    center = np.asarray((times - begin) / np.timedelta64(1, 's'))
    stop = (end - begin) / np.timedelta64(1, 's')
    midpoints = (center[:-1] + center[1:]) / 2
    left = np.maximum(center - cadence / 2, np.r_[0., midpoints])
    right = np.minimum(center + cadence / 2, np.r_[midpoints, stop])
    return left, right


def _regime_summary(row, codes, widths, fit_time, duration):
    use_width = np.where(fit_time, widths, 0.)
    all_seconds = np.bincount(codes, weights=widths, minlength=len(REGIMES))
    fit_seconds = np.bincount(codes, weights=use_width, minlength=len(REGIMES))
    row['missing_cwt_fraction_all'] = max(0., 1 - all_seconds.sum() / duration)
    row['nominal_time_coverage'] = row['f_coverage_nominal'] = fit_seconds.sum() / duration
    for code in REGIME_ORDER:
        label = MODEL_NAMES[code]
        row[f'{label}_fraction_all'] = all_seconds[code] / duration
        if code < 3:
            row[f'{label}_fraction_fit'] = fit_seconds[code] / fit_seconds.sum() if fit_seconds.sum() else np.nan
            row[f'{label}_nominal_coverage'] = fit_seconds[code] / duration
    for suffix, seconds in [('all', all_seconds), ('fit', fit_seconds)]:
        present = seconds[:3] > 0
        row[f'dominant_regime_{suffix}'] = REGIMES[np.argmax(seconds)] if seconds.any() else 'none'
        row[f'mixed_regime_{suffix}'] = present.sum() > 1
        row[f'high_low_beta_transition_{suffix}'] = present[LOW] and present[HIGH]
        row[f'kaw_iaw_transition_{suffix}'] = present[:2].any() and present[IAW]
        if row[f'kaw_iaw_transition_{suffix}']:
            category = 'kaw_iaw_mixed'
        elif row[f'high_low_beta_transition_{suffix}']:
            category = 'high_low_beta_kaw_mixed'
        elif present.any():
            category = REGIMES[np.flatnonzero(present)[0]]
        else:
            category = row[f'dominant_regime_{suffix}']
        row[f'daw_regime_{suffix}'] = category
    row['daw_regime'] = row['daw_regime_fit']


def _rms(residual):
    return np.sqrt(np.mean(residual**2, axis=-1)) if residual.shape[-1] else np.full(residual.shape[:-1], np.nan)


def _candidate_fields(data, candidate):
    names = ('nu', 'u', 'v_a_use', 'ion_thermal_speed', 'temp_electron_eV', 'temp_ion_eV',
             'beta_total', 'rho_i_m', 'd_e_m')
    shaped = data.assign(beta_total=data.beta_i + data.beta_e)
    return [da.transpose('time', 'freq').values[candidate]
            for da in xr.broadcast(data.candidate, *(shaped[name] for name in names))[1:]]


def _evaluate_solution(fields, regimes, epsilon, observed, options, *, taylor_solution=None):
    nu, u, va, vthi, te, _, _, rhoi, de = fields
    reference = _evaluate_bins(fields, regimes, 0.) if taylor_solution is None else taylor_solution
    xt, _, taylor = reference
    x, phase, corrected = reference if epsilon == 0. else _evaluate_bins(fields, regimes, epsilon)
    k, kt = x / rhoi, xt / rhoi
    y, yt = k * de, kt * de
    omega = epsilon * va * 1e3 / vthi * x * phase
    xi = va * 1e3 / np.sqrt(2 * elementary_charge * te / options['electron_mass_kg']) * phase
    equation_error = (x * u + omega - nu) / nu
    predicted = np.stack((va, taylor, corrected))
    with np.errstate(invalid='ignore', divide='ignore'):
        residual = np.log10(observed / predicted)
    solved = np.isfinite(residual).all(axis=0) & np.isfinite(xi) & (np.abs(equation_error) <= 1e-9)
    outside = (regimes == HIGH) & (x < options['high_k_min'])
    return x, xt, y, yt, k, kt, omega, xi, equation_error, predicted, residual, solved, outside


@timed('conventional_daw_fitting')
def _fit_window(data, state, codes, widths, begin, end, options, orbit, thresholds, keep_detail):
    n_time = len(codes)
    candidate = data.candidate.values if data is not None else np.zeros((n_time, 0), dtype=bool)
    n_initial = int(candidate.sum())
    indices = np.nonzero(candidate)[0]
    regimes = codes[indices]
    grid = kaw._epsilon_grid(options['epsilon_max'])
    objective = np.full_like(grid, np.nan)
    eps = initial_rmse = np.nan
    evaluation = np.zeros(n_initial, dtype=bool)
    used = candidate.copy()
    empty = np.array([], dtype=float)
    x = xt = y = yt = k = kt = rho_e_k = omega = xi = equation_error = empty
    numerical_failure = False
    predicted = residual = np.empty((3, 0))
    outside = transition = below_aw = np.zeros(n_initial, dtype=bool)
    kinetic = np.zeros(0, dtype=bool)
    if n_initial >= options['min_bins']:
        fields = _candidate_fields(data, candidate)
        observed = data.observed_ratio.values[candidate]

        def loss(epsilon):
            prediction = _evaluate_bins(fields, regimes, epsilon)[2]
            return _rms(np.log10(observed) - np.log10(prediction)) if np.isfinite(prediction).all() else np.inf

        solution, objective = kaw._minimize_epsilon(loss, grid)
        initial_rmse = loss(solution)
        if np.isfinite(initial_rmse):
            eps = solution
            (x, xt, y, yt, k, kt, omega, xi, equation_error, predicted, residual,
             solved, outside_domain) = _evaluate_solution(fields, regimes, eps, observed, options)
            rho_e_k = k * data.rho_e_m.values[indices]
            numerical_failure = not solved.all()
            if not numerical_failure:
                outside = outside_domain
                below_aw = outside & (x <= options['aw_limits'][HIGH])
                transition = outside & ~below_aw
                evaluation = ~outside
                wave = np.where(regimes == IAW, np.maximum(x, y), x)
                kinetic = (wave >= np.asarray(options['kinetic_limits'])[regimes])[evaluation]
        else:
            numerical_failure = True
    used[candidate] = evaluation
    f = data.freq.values[np.nonzero(used)[1]] if used.any() else empty
    selected = evaluation if x.size else np.zeros(0, dtype=bool)
    fit_time = used.any(axis=1)
    row = dict(window_start=begin.to_datetime64(), window_end=end.to_datetime64(),
               n_bins_initial=n_initial, n_bins_eval=int(used.sum()), n_bins_candidate=n_initial,
               n_bins_fit=int(used.sum()), n_time_total=n_time, n_time_fit=int(fit_time.sum()),
               log_rmse_initial=initial_rmse if np.isfinite(initial_rmse) else np.nan,
               epsilon_optimization_success=np.isfinite(eps) and not numerical_failure,
               hk_n_bins_initial=int((regimes == HIGH).sum()), hk_n_bins_outside=int(outside.sum()),
               hk_n_bins_transition=int(transition.sum()), hk_n_bins_aw=int(below_aw.sum()),
               hk_domain_evaluated=bool(np.isfinite(eps) and not numerical_failure and (regimes == HIGH).any()))
    row['hk_fraction_outside'] = (outside.sum() / row['hk_n_bins_initial'] if row['hk_domain_evaluated'] else np.nan)
    row['hk_fraction_in_domain'] = 1 - row['hk_fraction_outside']
    detection._metrics(
        row, residual=residual[:, selected], xt=xt[selected], x=x[selected],
        omega=omega[selected], xi=xi[selected], eps=eps, grid=grid, objective=objective,
        residual_thresholds=thresholds['residual'], omega_thresholds=thresholds['omega'],
        xi_thresholds=thresholds['xi'], upper=options['epsilon_max'], freq=f, kinetic=kinetic,
        initial_count=n_initial if row['epsilon_optimization_success'] else 0,
        objective_min=initial_rmse,
    )
    row['log_rmse_daw'] = row['log_rmse_kaw']
    row['epsilon_at_upper_bound'] = bool(np.isclose(eps, options['epsilon_max'], rtol=1e-10, atol=0.))
    row['kinetic_match_fraction_03'] = row['match_kinetic_fraction_03']
    row['daw_fit_success'] = bool(fit_time.any())
    _regime_summary(row, codes, widths, fit_time, options['duration_sec'])
    for name, values in [('k_perp_taylor', kt), ('k_perp_fit', k), ('y_fit', y), ('z_fit', np.maximum(x, y)),
                         ('y_taylor', yt), ('z_taylor', np.maximum(xt, yt)),
                         ('k_perp_rho_e', rho_e_k), ('d_taylor', 1-x/xt),
                         ('doppler_intrinsic_over_convective', xt/x-1), ('doppler_relative_residual', equation_error)]:
        detection._distribution(row, name, values[selected])
    aw_valid = data.aw_accepted.values if data is not None else np.zeros(n_time, dtype=bool)
    spin_pass = state.spin_quality_mask.values
    row.update(f_spin=spin_pass.mean() if n_time else np.nan,
               f_aw_valid=aw_valid.mean() if n_time else np.nan,
               fitting_coverage=fit_time.mean() if n_time else np.nan,
               regime_supported=bool((codes < 3).any()))
    flags = dict(
        missing_cwt=n_time == 0, invalid_input=n_time > 0 and (codes == INVALID).all(),
        unsupported_regime=not (codes < 3).any() and (codes == UNSUPPORTED).any(),
        spin_rejected=bool(((codes < 3) & ~spin_pass).any()),
        no_valid_aw_fit=not aw_valid.any(), no_valid_candidate_bins=n_initial == 0,
        insufficient_bins=0 < n_initial < options['min_bins'], numerical_failure=numerical_failure,
        no_bins_in_domain=bool(np.isfinite(eps) and not numerical_failure and not used.any()),
    )
    row.update({f'flag_{name}': v for name, v in flags.items()})
    if not row['daw_fit_success']:
        reasons = ('missing_cwt', 'invalid_input', 'unsupported_regime', 'numerical_failure', 'no_bins_in_domain',
                   'no_valid_aw_fit', 'no_valid_candidate_bins', 'insufficient_bins')
        supported = codes < 3
        row['rejection_reason'] = ('spin_rejected' if supported.any() and not spin_pass[supported].any()
                                   else next(name for name in reasons if flags[name]))
    else:
        row['rejection_reason'] = ''

    per_model = []
    for code in range(3):
        initial = regimes == code
        group = regimes[evaluation] == code
        fit_group = fit_time & (codes == code)
        rms = _rms(residual[:, selected][:, group])
        absolute = np.abs(residual[2, selected][group])
        record = dict(n_bins_initial=int(initial.sum()), n_bins_eval=int(group.sum()),
                      n_time_fit=int(fit_group.sum()), nominal_coverage=widths[fit_group].sum()/options['duration_sec'],
                      log_rmse_aw=rms[0], log_rmse_taylor=rms[1], log_rmse_daw=rms[2],
                      delta_rmse_aw=rms[0]-rms[2], delta_rmse_taylor=rms[1]-rms[2],
                      kinetic_fraction=kinetic[group].mean() if group.any() else np.nan)
        for threshold in thresholds['residual']:
            key = detection._fraction_key(threshold)
            record[f'match_fraction_{key}'] = (absolute <= threshold).mean() if group.any() else np.nan
        for threshold in (.2, .3, .4):
            key = detection._fraction_key(threshold)
            matches = (kinetic[group] & (absolute <= threshold)).sum()
            record[f'kinetic_match_fraction_{key}'] = (
                matches / initial.sum() if initial.any() and row['epsilon_optimization_success'] else np.nan
            )
            record[f'kinetic_match_contribution_{key}'] = (
                matches / n_initial if n_initial and row['epsilon_optimization_success'] else np.nan
            )
        for name, values in [('k_fit_over_k_t', x/xt), ('xi_e', xi), ('omega_ratio', omega)]:
            detection._distribution(record, name, values[selected][group])
        per_model.append(record)
    row['hk_log_rmse_in_domain'] = per_model[HIGH]['log_rmse_daw']
    row['hk_nominal_coverage_in_domain'] = (
        per_model[HIGH]['nominal_coverage'] if row['hk_domain_evaluated'] else np.nan
    )

    de_time = np.sqrt(options['electron_mass_kg'] / (mu_0 * state.n_e_obs * 1e6 * elementary_charge**2))
    selected_aw = state[['aw_speed', 'aw_n_bins', 'aw_log_rmse']].rename(
        aw_speed='v_A_fit', aw_n_bins='n_valid_bins', aw_log_rmse='log_rmse',
    )
    plasma = detection._plasma(state, state.time.values, aw_k=options['aw_k'],
                               me=options['electron_mass_kg'], orbit=orbit, selected_aw=selected_aw)
    eta = options['electron_mass_kg'] / state.ion_mass_kg
    plasma.update(beta=state.beta_i_obs + state.beta_e_obs, beta_i_over_eta=state.beta_i_obs/eta,
                  beta_e_over_eta=state.beta_e_obs/eta, d_e=de_time, rho_i_over_d_e=plasma['rho_i']/de_time,
                  rho_e_over_d_e=plasma['rho_e']/de_time, va_ratio=state.aw_speed/state.v_A_obs)
    for scope, mask in [('all', np.ones(n_time, dtype=bool)), ('fit', fit_time)]:
        for name, values in plasma.items():
            detection._distribution(row, name, np.asarray(values)[mask], detection.QUARTILES,
                                    scope=scope, circular=name == 'mlt')
    detection._distribution(row, 'v_sys_xprime', data.projected_flow_kms.values[used] if used.any() else empty,
                            detection.QUARTILES, scope='fit')
    detail = None
    if data is not None and keep_detail:
        detail = data.assign_coords(model=list(COMPARISONS), epsilon_trial=grid)
        detail['used'] = (('time', 'freq'), used)
        detail['regime_at_time'] = ('time', codes)
        detail.regime_at_time.attrs['categories'] = json.dumps(dict(enumerate(REGIMES)))
        detail['time_support_sec'] = ('time', widths)
        detail['log_rmse_objective'] = ('epsilon_trial', objective)
        for name, values in [('corrected_x', x), ('corrected_y', y), ('corrected_z', np.maximum(x, y)),
                             ('k_perp_fit', k), ('k_perp_taylor', kt), ('k_perp_rho_e', rho_e_k),
                             ('omega_over_omega_i', omega), ('xi_e', xi), ('doppler_relative_residual', equation_error)]:
            array = np.full_like(candidate, np.nan, dtype=float)
            array[used] = values[selected]
            detail[name] = (('time', 'freq'), array)
        outside_map = np.zeros_like(candidate)
        outside_map[candidate] = outside
        detail['high_beta_outside_domain'] = (('time', 'freq'), outside_map)
        for name, values in [('predicted_ratio', predicted), ('log_residual', residual)]:
            array = np.full((3, *candidate.shape), np.nan)
            array[:, used] = values[:, selected]
            detail[name] = (('model', 'time', 'freq'), array)
        detail.attrs.update(epsilon_fit=eps, window_start=begin.isoformat(), window_end=end.isoformat(),
                            daw_initial_taylor_min=options['wave_number_min'],
                            high_beta_taylor_and_corrected_min=options['high_k_min'],
                            daw_taylor_electron_scale_max=options['electron_scale_max'])
    return row, objective, per_model, detail


def evaluate_daw(segments, observed_state, spin_noise, start, end, *, fit_options, orbit=None,
                 duration_sec=60., step_sec=60., beta_high=.5, electron_beta_factor=1.,
                 aw_limits=(.8, 1/3, .8), high_k_min=3., kinetic_limits=(1., 3., 1.),
                 electron_scale_max=1., detection_thresholds=None, detail_centers=(),
                 window_plot_dir=None, spectral_diagnostic_config=None, window_diagnostic_mode='all', window_consumer=None,
                 defer_plot=None, sample_plot_options=None, figure_omissions=None, comparison_consumer=None):
    """Evaluate windows using aligned observed plasma fields from the AW product."""
    start, end = pd.to_datetime([start, end], utc=True).tz_localize(None)
    if start >= end or not np.all(np.isfinite([duration_sec, step_sec])) or min(duration_sec, step_sec) <= 0:
        raise ValueError('A positive analysis interval, window duration and step are required')
    if window_diagnostic_mode not in ('none', 'selected', 'detected', 'all'):
        raise ValueError('Unknown window diagnostic mode')
    if (spin_noise.attrs['spin_component'] != 'svd_x' or not spin_noise.attrs['spin_filter_enabled']
            or spin_noise.attrs['spin_allow_undefined']):
        raise ValueError('DAW requires the Ex-prime spin gate with Undefined rejected')
    options = {**fit_options, 'aw_k': aw_limits[LOW], 'aw_relative_dex': None, 'require_aw_fit': True,
               'spin_filter': True, 'apply_electron_scale_cut': True, 'duration_sec': duration_sec,
               'beta_high': beta_high, 'electron_beta_factor': electron_beta_factor,
               'aw_limits': aw_limits, 'high_k_min': high_k_min, 'kinetic_limits': kinetic_limits,
               'electron_scale_max': electron_scale_max}
    if options.get('wave_number_min') is None:
        options['wave_number_min'] = aw_limits[LOW]
    positive = (*aw_limits, *kinetic_limits, beta_high, electron_beta_factor, high_k_min,
                electron_scale_max, options['epsilon_max'], options['electron_mass_kg'])
    if (len(aw_limits) != 3 or len(kinetic_limits) != 3 or not np.all(np.isfinite(positive))
            or min(positive) <= 0 or options['min_bins'] < 1 or options['aw_min_bins'] < 1
            or not np.isfinite(options['wave_number_min']) or options['wave_number_min'] < 0):
        raise ValueError('DAW scale limits, epsilon maximum and minimum bin count must be positive')
    # The archived product supplies observations aligned to the CWT grid. The
    # AW estimates and their adoption are computed anew from the selected bins.
    observed_state = observed_state.load()
    segments = list(segments)
    cadence = [pd.Series(float(s.attrs['sampling_interval_sec']), index=s.get_index('time')) for s in segments]
    cadence = pd.concat(cadence).sort_index() if cadence else pd.Series([], index=pd.DatetimeIndex([]), dtype=float)
    if not cadence.index.is_unique or not (np.isfinite(cadence) & (cadence > 0)).all():
        raise ValueError('DAW requires unique CWT timestamps and a positive cadence for each segment')
    cadence = cadence[(cadence.index >= start) & (cadence.index < end)]
    step = pd.Timedelta(seconds=step_sec)
    duration = pd.Timedelta(seconds=duration_sec)
    if min(step, duration) <= pd.Timedelta(0):
        raise ValueError('Window duration and step must exceed timestamp resolution')
    starts = pd.date_range(start, end, freq=step, inclusive='left')
    centers = starts + duration/2
    wanted = set(pd.to_datetime(list(detail_centers), utc=True).tz_localize(None))
    if wanted - set(centers):
        raise ValueError('Detailed output centers must coincide with scheduled window centers')
    rows, objectives, by_model, detail_windows, time_parts = [], [], [], {}, []
    fields = ('aw_limit', 'aw_speed', 'aw_log_rmse', 'aw_n_bins')
    thresholds = dict(residual=detection.RESIDUAL_THRESHOLDS, omega=detection.OMEGA_THRESHOLDS,
                      xi=detection.XI_E_THRESHOLDS)
    for begin, center in zip(starts, centers):
        end_window = begin + duration
        stop = min(end_window, end)
        samples = cadence[(cadence.index >= begin) & (cadence.index < stop)]
        times = samples.index.values
        state = observed_state.reindex(time=times)
        codes = _plasma_regime(state, options)
        widths = _sample_widths(times, samples.values, begin.to_datetime64(), stop.to_datetime64())
        state['regime_at_time'] = ('time', codes)
        state['sampling_interval_sec'] = ('time', samples.values)
        state['spin_quality_mask'] = spin_noise.spin_quality_mask.reindex(time=times, fill_value=False)
        data = None
        min_freq = observed_state.attrs['min_spacecraft_frequency_hz']
        sources = [s for s in segments if s.get_index('time').intersection(samples.index).size
                   and (s.freq.values >= min_freq).any()]
        if sources:
            with measure('window_input_loading',begin):
                data = kaw._window_inputs(sources, observed_state, begin, stop, options, retain_cwt_times=True,
                                          spin_noise=spin_noise, model_inputs=partial(_prepare_models, options=options))
            data = data.reindex(time=times)
            data['sampling_interval_sec'] = state.sampling_interval_sec
            for name in ('candidate', 'candidate_before_spin', 'aw_accepted', 'aw_accepted_before_spin'):
                data[name] = data[name].fillna(False).astype(bool)
        for name in fields:
            state[name] = data[name] if data is not None else xr.full_like(state.beta_i_obs, np.nan)
        state['aw_adopted'] = data.aw_accepted if data is not None else xr.zeros_like(state.regime_at_time, dtype=bool)
        state['log_va_ratio'] = np.log10(state.aw_speed / state.v_A_obs)
        state['beta_total'] = state.beta_i_obs + state.beta_e_obs
        state['mass_ratio'] = options['electron_mass_kg'] / state.ion_mass_kg
        state['d_e_m'] = np.sqrt(options['electron_mass_kg'] / (mu_0 * state.n_e_obs * 1e6 * elementary_charge**2))
        state['rho_i_m'] = state.ion_thermal_speed / (2 * np.pi * state.ion_cycl_freq_Hz)
        with measure('conventional_window',begin):
            row, objective, models, detail = _fit_window(
                data, state, codes, widths, begin, end_window, options, orbit or {}, thresholds,
                center in wanted or window_consumer is not None or comparison_consumer is not None or (
                    window_plot_dir is not None and window_diagnostic_mode in ('all', 'detected')
                ),
            )
        row.update(window_duration_sec=duration_sec, window_step_sec=step_sec,
                   window_data_end=stop.to_datetime64())
        rows.append(row)
        objectives.append(objective)
        by_model.append(models)
        if detail is not None and center in wanted:
            detail_windows[center] = detail
        if window_consumer is not None or window_plot_dir is not None or comparison_consumer is not None:
            decision = _classify_windows(xr.Dataset(row), detection_thresholds)
        if window_plot_dir is not None and (
                window_diagnostic_mode == 'all' or window_diagnostic_mode == 'selected' and center in wanted
                or window_diagnostic_mode == 'detected' and decision.daw_detected.item()):
            from .arase_daw_plots import save_time_diagnostic, save_window
            from .arase_daw_products import window_directory

            rendered_row = {**row, **{name: decision[name].item() for name in decision
                                      if name.startswith('daw_pass_') or name == 'detection_status'}}
            folder = window_directory(window_plot_dir, row['window_start'], duration_sec)
            callbacks = [(save_window, (detail, rendered_row, codes, times, models, folder,
                                        spectral_diagnostic_config))]
            if sample_plot_options is not None:
                targets = sample_plot_options.get('times', {})
                target = next((time for time, window in targets.items() if window == center), center)
                if detail is None or not len(times):
                    if figure_omissions is not None:
                        figure_omissions.append({'window': folder.name, 'figure': 'DAW sample', 'reason': 'No CWT samples'})
                else:
                    usable = np.flatnonzero(detail.used.values.any(axis=1))
                    eligible = usable if usable.size else np.arange(len(times))
                    offsets = abs(times[eligible] - target.to_datetime64())
                    nearest = times[eligible[offsets.argmin()]]
                    callbacks.append((save_time_diagnostic, (detail, sources, nearest, folder,
                                                             spectral_diagnostic_config,
                                                             sample_plot_options['coherence_min'],
                                                             sample_plot_options['min_anisotropy'])))
            for plot, args in callbacks:
                if defer_plot is None:
                    plot(*args)
                else:
                    defer_plot(plot, *args)
        with measure('window_comparisons',begin):
            if window_consumer is not None:
                window_consumer(center, decision, detail, sources, state)
            if comparison_consumer is not None:
                comparison_consumer(center, decision, detail, sources, state, options, detection_thresholds)
        if len(times):
            time_parts.append(state[[*fields, 'regime_at_time', 'sampling_interval_sec', 'spin_quality_mask',
                                     'aw_adopted', 'log_va_ratio', 'v_A_obs', 'beta_i_obs', 'beta_e_obs',
                                     'beta_total', 'mass_ratio', 'd_e_m', 'rho_i_m']].reset_coords(drop=True))
    summary = xr.Dataset.from_dataframe(pd.DataFrame(rows, index=centers.rename('window_center')))
    summary = summary.assign_coords(epsilon_trial=kaw._epsilon_grid(options['epsilon_max']),
                                    dispersion_regime=[REGIMES[code] for code in MODEL_ORDER])
    summary['log_rmse_objective'] = (('window_center', 'epsilon_trial'), np.stack(objectives))
    for key in by_model[0][0]:
        summary[f'regime_{key}'] = (('window_center', 'dispersion_regime'),
                                   np.asarray([[models[code][key] for code in MODEL_ORDER] for models in by_model]))
    if time_parts:
        native = xr.concat(time_parts, dim='time').sortby('time').drop_duplicates('time')
        code = native.regime_at_time.values
        dt = native.sampling_interval_sec.values
        gaps = np.diff(native.time.values) / np.timedelta64(1, 's')
        native['regime_switch'] = ('time', np.r_[False, (code[1:] != code[:-1])
                                                 & (gaps <= 1.5*np.maximum(dt[1:], dt[:-1]))])
        summary = xr.merge([summary, native])
    else:
        summary['regime_at_time'] = ('time', np.empty(0, dtype='int8'))
        summary = summary.assign_coords(time=cadence.index)
    summary.regime_at_time.attrs['categories'] = json.dumps(dict(enumerate(REGIMES)))
    classified = _classify_windows(summary, detection_thresholds)
    classified.attrs.update(
        daw_fit_settings=json.dumps(options), high_beta_method='trial optimization extrapolates the asymptote; final evaluation is domain limited',
        coverage_policy='disjoint cadence-limited supports, clipped to half-open windows; all fractions include missing CWT time',
        comparison_policy='AW, Taylor DAW and Doppler DAW errors use the same final evaluation set',
        optimizer_policy='equal bin weight on fixed initial candidates; no refit after the high-beta domain cut',
        analysis_start_utc=start.isoformat(), analysis_end_utc=end.isoformat(),
        aw_spectral_settings=json.dumps(dict(observed_state.attrs), default=str),
        spin_settings=json.dumps(dict(spin_noise.attrs), default=str),
    )
    classified.log_rmse_initial.attrs['definition'] = 'Minimum Log RMSE over the fixed initial candidates'
    classified.log_rmse_daw.attrs['definition'] = 'Log RMSE over the final evaluation bins at the fixed optimum'
    classified.kinetic_match_fraction_03.attrs['definition'] = (
        'Final evaluation bins with kinetic-scale and residual <= 0.3 dex divided by the initial candidate count'
    )
    for name, variable in classified.data_vars.items():
        if 'rmse' in name and not name.startswith('daw_pass_'):
            variable.attrs['units'] = 'dex'
        elif name.endswith('_sec'):
            variable.attrs['units'] = 's'
    for name, units in {'k_perp_fit': 'm^-1', 'k_perp_taylor': 'm^-1', 'd_e': 'm',
                        'rho_i_m': 'm', 'aw_speed': 'km/s', 'v_A_obs': 'km/s',
                        **detection.PLASMA_UNITS}.items():
        for variable in classified.data_vars:
            if (variable == name or variable.startswith(name + '_')) and '_n_' not in variable:
                classified[variable].attrs.setdefault('units', units)
    return classified, detail_windows


def _classify_windows(summary, thresholds):
    classified = detection.classify_kaw_windows(summary, **(thresholds or {}))
    classified = classified.rename({name: name.replace('kaw_', 'daw_', 1) for name in classified.data_vars
                                    if name.startswith('kaw_pass_') or name == 'kaw_detected'})
    classified.attrs['daw_detection_thresholds'] = classified.attrs.pop('kaw_detection_thresholds')
    classified.daw_detected.attrs['definition'] = 'Fit available and all five DAW detection criteria passed'
    classified['flag_epsilon_upper_bound'] = classified.epsilon_at_upper_bound
    classified['flag_insufficient_coverage'] = ~classified.daw_pass_nominal_coverage
    classified['rejection_reason'] = xr.where(
        classified.daw_detected, '', xr.where(
            ~classified.daw_fit_success, classified.rejection_reason,
            xr.where(classified.flag_epsilon_upper_bound, 'epsilon_upper_bound',
                     xr.where(classified.flag_insufficient_coverage, 'insufficient_coverage', 'detection_thresholds')),
        ),
    )
    classified['detection_status'] = xr.where(
        classified.daw_detected, 'detected',
        xr.where(classified.rejection_reason == 'detection_thresholds', 'not_detected', classified.rejection_reason),
    )
    return classified


def save_daw(summary, directory, details=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    nc = directory / 'Arase_daw_detection.nc'
    summary.to_netcdf(nc)
    csv = directory / 'Arase_daw_detection.csv'
    fields = [name for name, value in summary.data_vars.items() if value.dims == ('window_center',)]
    summary[fields].to_dataframe().to_csv(csv)
    paths = [nc, csv]
    for time, data in (details or {}).items():
        filename = directory / f'Arase_daw_detail_{time:%Y%m%d_%H%M%S}.nc'
        data.to_netcdf(filename)
        paths.append(filename)
    return paths

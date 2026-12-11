"""AW–KAW transition fits and diagnostics for the Arase main pair."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile
from warnings import warn

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import minimize_scalar

from .arase_alfven_fit import COI_VARS, SPECTRAL_VARS, _eb_quality, _inside_coi, _positive
from .kaw_wavelet_plots import _cell_edges, _epsilon_math, _grid
from .wavelet_quality import saved_limit
from .arase_spin_noise import COMPONENTS, STATUS_LABELS


MODELS = ('Taylor', 'Doppler corrected')
COLORS = ('0.35', 'tab:orange')
LINESTYLES = ('--', '-')
NOT_APPLIED, MISSING, FAIL, PASS = -2, -1, 0, 1
DIAGNOSTIC_VARS = (*SPECTRAL_VARS, 'svd_lambda_max', 'EB_phase_primed', 'Spara_Ex_prime_By_prime')
QUALITY_VARS = ('svd_direction_valid', 'Q_B', 'G_E2', 'theta_spin_B')


def _diagnostic_variables(source):
    spin_psd = ('E64_fac_x_cwt',)
    return [*DIAGNOSTIC_VARS, *(name for name in (*QUALITY_VARS, *spin_psd) if name in source)]


def _quality_diagnostics(spectrum, source_attrs, aw_attrs, ratio, coherence, above_noise,
                         raw_flow, x_taylor, within_range, fit_upper_x, plasma_valid, v_a, spin_pass, spin_status):
    """Decompose existing gates. Keep the saved SVD mask as the actual gate."""
    freq = spectrum.freq
    n = freq.size
    masks, labels = {}, []

    def add(name, label, passes=None, available=True):
        if passes is None:
            masks[name] = np.full(n, NOT_APPLIED, dtype=np.int8)
        else:
            masks[name] = np.broadcast_to(np.where(available, np.asarray(passes, dtype=np.int8), MISSING), (n,))
        labels.append(label)

    def upper_gate(variable, key, symbol):
        values = spectrum[variable].values
        limit = source_attrs.get(key, np.nan)
        finite = np.isfinite(values)
        if np.isfinite(limit):
            add(variable, f'{symbol} ≤ {limit:g}', values <= limit, finite)
        else:
            add(variable, f'{symbol} finite (no upper cut)', finite, finite)

    coi_known = all(np.isfinite(float(spectrum[name])) for name in COI_VARS)
    add('coi', 'Inside COI', _inside_coi(spectrum).values, coi_known)
    direction = spectrum.svd_direction_valid
    add('svd_direction', 'SVD axis defined', direction.fillna(False), direction.notnull())
    limits = [value for value in (source_attrs.get('svd_min_anisotropy', np.nan), aw_attrs['min_anisotropy'])
              if np.isfinite(value)]
    if limits:
        anisotropy = spectrum.svd_anisotropy.values
        add('anisotropy', f'A_B ≥ {max(limits):g}', anisotropy >= max(limits), np.isfinite(anisotropy))
    else:
        add('anisotropy', 'A_B (no cut)')
    upper_gate('Q_B', 'svd_max_Q_B', 'Q_B')
    upper_gate('G_E2', 'svd_max_noise_gain_squared', 'G_E²')
    add('magnetic_tilt', 'Magnetic tilt (no cut)')
    pair_observed = np.isfinite(spectrum.PSD_Ex_prime) & np.isfinite(spectrum.PSD_By_prime)
    pair_available = pair_observed & np.isfinite(spectrum.EB_phase_primed) & np.isfinite(spectrum.EB_coherence_primed)
    add('input_data', 'E/B input data', np.isfinite(ratio), pair_available)
    add('cached_svd', 'Saved SVD gate (combined)', spectrum.svd_valid_mask.fillna(False),
        spectrum.svd_valid_mask.notnull())
    add('plasma_inputs', 'Plasma inputs and v_A', plasma_valid and np.isfinite(v_a) and v_a > 0,
        plasma_valid and np.isfinite(v_a))
    flow_available = np.isfinite(raw_flow)
    add('flow_projection', '|V_sys,x′| > 0', raw_flow > 0, flow_available)
    floor = saved_limit(aw_attrs, 'magnetic_noise_floor_nT2_Hz')
    if floor is None:
        add('noise_floor', 'B PSD noise floor (no cut)')
    else:
        add('noise_floor', f'B PSD > {floor:g}', above_noise, np.isfinite(spectrum.PSD_By_prime))
    add('coherence', f'R² > {aw_attrs["coherence_squared_min"]:g}', coherence,
        np.isfinite(spectrum.EB_coherence_primed))
    add('taylor_range', 'Taylor range (|V_sys,x′|)', within_range,
        np.isfinite(x_taylor) & ~np.isnan(fit_upper_x))
    add('phase_angle', 'Phase angle (no cut)')
    add('spin_noise', 'Spin-tone time gate', spin_pass, spin_status != -1)
    return masks, labels


def _corrected_x(nu, u, coefficient, factor, epsilon):
    """Find the positive root of nu = u*x + epsilon*coefficient*x*hypot(1, A*x)."""
    valid = (nu > 0) & (u > 0) & np.isfinite(nu) & np.isfinite(u)
    taylor = np.divide(nu, u, out=np.full_like(nu, np.nan), where=valid)
    if epsilon == 0:
        return taylor
    a = epsilon * coefficient
    with np.errstate(invalid='ignore', divide='ignore'):
        # Both bounds are above the root. Monotonicity and convexity keep
        # Newton steps on the upper side of the root for positive inputs.
        root = np.minimum(nu / (u + a), np.sqrt(nu / (a * factor)))
        for _ in range(12):
            ax = factor * root
            scale = np.hypot(1, ax)
            delta = (root * (u + a * scale) - nu) / (u + a * (scale + ax * (ax / scale)))
            root -= delta
            if np.all(~valid | ~np.isfinite(delta) | (abs(delta) <= 1e-12 * root)):
                break
    return np.where(valid & np.isfinite(root) & (root > 0), root, np.nan)


def _wave_number_mask(x_taylor, lower, upper):
    if not np.isfinite(lower) or lower < 0:
        raise ValueError('wave_number_min must be finite and non-negative')
    return np.isfinite(x_taylor) & (x_taylor > lower) & (x_taylor <= upper)


def _wave_number_bands(x):
    return ((x <= .3), (x > .3) & (x < 1), (x >= 1) & (x < 3), (x >= 3))


WAVE_NUMBER_BANDS = ('x ≤ 0.3', '0.3 < x < 1', '1 ≤ x < 3', 'x ≥ 3')
EPSILON_GRID_SIZE = 65
EPSILON_POSITIVE_MIN = 1e-5


def _epsilon_grid(upper):
    """Sample positive anisotropy logarithmically and include the Taylor endpoint."""
    positive_min = min(EPSILON_POSITIVE_MIN, upper / 10)
    return np.r_[0., np.geomspace(positive_min, upper, EPSILON_GRID_SIZE - 1)]


def _set_epsilon_axis(ax, grid):
    positive = grid[grid > 0]
    if positive.size > 2 and np.allclose(np.diff(np.log(positive)), np.log(positive[1] / positive[0])):
        ax.set_xscale('symlog', linthresh=positive[0])
        ax.set_xlim(left=0.)


def _model_ratio(x, v_a, temperature_factor):
    return v_a * (1 + x**2 / 2) / np.sqrt(1 + (temperature_factor * x)**2)


def _fit_doppler_epsilon(nu, u, observed, v_a, factor, coeff, upper, *, return_objective=False, grid=None):
    """Minimize log RMSE on the fixed bin set, including search endpoints."""
    def objective(epsilon):
        predicted = _model_ratio(_corrected_x(nu, u, coeff, factor, epsilon), v_a, factor)
        residual = np.log10(observed) - np.log10(predicted)
        return np.sqrt(np.mean(residual**2)) if np.isfinite(residual).all() else np.inf

    if grid is None:
        grid = _epsilon_grid(upper)
    epsilon, scores = _minimize_epsilon(objective, grid)
    return (epsilon, grid, scores) if return_objective else epsilon


def _minimize_epsilon(objective, grid):
    upper = grid[-1]
    scores = np.array([objective(value) for value in grid])
    best = int(np.argmin(scores))
    pairs = [(scores[best], grid[best])]
    minima = np.flatnonzero((scores[1:-1] < scores[:-2]) & (scores[1:-1] < scores[2:])) + 1
    # Boundary-adjacent intervals can contain a minimum missed by the grid.
    intervals = {(0, 1), (len(grid) - 2, len(grid) - 1)}
    intervals.update((i - 1, i + 1) for i in minima)
    for left, right in sorted(intervals):
        if grid[left] < grid[right]:
            optimum = minimize_scalar(
                objective, bounds=(grid[left], grid[right]), method='bounded',
                options={'xatol': max(1e-15, upper * 1e-10)},
            )
            if optimum.success:
                pairs.append((optimum.fun, optimum.x))
    _, epsilon = min(pairs)
    return epsilon, scores


class AWFitRejected(ValueError):
    """The selected sample does not pass the AW adoption criteria."""


def _aw_fit_decision(sample, *, aw_k, aw_relative_dex, aw_rmse_dex, aw_min_bins):
    aw = sample.sel(K=aw_k, drop=True)
    speed_fit = aw.v_A_fit.where(np.isfinite(aw.v_A_fit) & (aw.v_A_fit > 0))
    speed_obs = sample.v_A_obs.where(np.isfinite(sample.v_A_obs) & (sample.v_A_obs > 0))
    log_ratio = np.log10(speed_fit / speed_obs)
    accepted = (
        aw.fit_valid.fillna(False).astype(bool)
        & speed_fit.notnull()
        & np.isfinite(aw.log_rmse) & (aw.log_rmse <= aw_rmse_dex)
        & (aw.n_valid_bins >= aw_min_bins)
    )
    if aw_relative_dex is not None:
        accepted = accepted & (abs(log_ratio) <= aw_relative_dex)
    return aw, log_ratio, accepted


def _spin_enabled(aw_fit, override):
    return bool(aw_fit.attrs.get('spin_filter_enabled', False) if override is None else override)


def _spin_gate(sample, enabled):
    if enabled:
        if not sample.attrs.get('spin_filter_enabled', False):
            status = sample.spin_status.sel(spin_component=sample.attrs['spin_component'], drop=True)
            return (status == 1) | ((status == -1) & bool(sample.attrs['spin_allow_undefined']))
        return sample.spin_quality_mask.fillna(False).astype(bool)
    return xr.ones_like(sample.v_A_obs, dtype=bool)


def fit_kaw_diagnostic(segments, aw_fit, t0, *, aw_k, aw_relative_dex, aw_rmse_dex,
                       aw_min_bins, electron_mass_kg, epsilon_max, min_bins, require_aw_fit=False,
                       apply_electron_scale_cut=True, wave_number_min=None, spin_filter=None):
    """Fit one saved wavelet sample with a frequency mask fixed across models."""
    wave_number_min = aw_k if wave_number_min is None else wave_number_min
    if not np.isfinite(epsilon_max) or epsilon_max <= 0 or min_bins < 1:
        raise ValueError('epsilon_max and min_bins must be positive')
    if 'ion_cycl_freq_Hz' not in aw_fit:
        raise ValueError('Run the updated AW fit to obtain the mean-ion cyclotron frequency')
    target = pd.Timestamp(t0)
    if target.tzinfo is not None:
        target = target.tz_convert('UTC').tz_localize(None)
    time = np.datetime64(target, 'ns')
    candidates = []
    for source in segments:
        if not source.sizes['time']:
            continue
        index = source.get_index('time').get_indexer([time], method='nearest')[0]
        delta = abs(source.time.values[index] - time) / np.timedelta64(1, 's')
        if delta <= .5 * source.attrs['sampling_interval_sec']:
            candidates.append((delta, index, source))
    if not candidates:
        raise ValueError(f'No saved wavelet sample within half a sample interval of {target} UTC')
    _, index, source = min(candidates, key=lambda item: item[0])
    # AW and KAW use the same saved CWT timestamp.
    sample = aw_fit.sel(time=source.time.values[index], drop=True)
    aw, log_ratio, accepted = _aw_fit_decision(
        sample, aw_k=aw_k, aw_relative_dex=aw_relative_dex,
        aw_rmse_dex=aw_rmse_dex, aw_min_bins=aw_min_bins,
    )
    speed_obs = float(sample.v_A_obs)
    speed_fit = float(aw.v_A_fit)
    aw_rmse = float(aw.log_rmse)
    aw_bins = int(aw.n_valid_bins)
    aw_ratio = float(log_ratio)
    spin_enabled = _spin_enabled(aw_fit, spin_filter)
    spin_pass = bool(_spin_gate(sample, spin_enabled))
    spin_component = aw_fit.attrs.get('spin_component')
    spin = sample.sel(spin_component=spin_component, drop=True) if spin_component else None
    spin_status = int(spin.spin_status) if spin is not None else None
    use_fit = bool(accepted) and spin_pass
    if require_aw_fit and not use_fit and spin_pass:
        raise AWFitRejected(f'{target} UTC: AW fit not accepted at K={aw_k:g} '
                            f'(log ratio={aw_ratio:.3g}, Log RMSE={aw_rmse:.3g}, bins={aw_bins})')
    v_a = speed_fit if use_fit else speed_obs

    minimum_frequency = aw_fit.attrs['min_spacecraft_frequency_hz']
    spectrum = source[_diagnostic_variables(source)]
    spectrum = spectrum.isel(time=index).sortby('freq')
    spectrum = spectrum.isel(freq=spectrum.freq.values >= minimum_frequency).load()
    if not spectrum.sizes['freq']:
        raise ValueError('The selected spectrum has no bins above the AW frequency floor')
    for name in QUALITY_VARS[:-1]:
        if name not in spectrum:
            spectrum[name] = xr.full_like(spectrum.PSD_By_prime, np.nan, dtype=float)
    vthi = float(sample.ion_thermal_speed)
    fci = float(sample.ion_cycl_freq_Hz)
    mi = float(sample.ion_mass_kg)
    ti, te = float(sample.temp_ion_eV), float(sample.temp_electron_eV)
    plasma_valid = all(np.isfinite(value) and value > 0 for value in (vthi, fci, mi, ti, te))
    rho_ratio = np.sqrt(ti * mi / (te * electron_mass_kg)) if plasma_valid else np.nan
    fit_upper_x = np.inf if plasma_valid and not apply_electron_scale_cut else rho_ratio
    rhoi = vthi / (2 * np.pi * fci) if plasma_valid else np.nan
    vx, vy = float(sample.sys_velocity_x), float(sample.sys_velocity_y)
    sx = spectrum.svd_kperp_hat_x_FAC.values.astype(float)
    sy = spectrum.svd_kperp_hat_y_FAC.values.astype(float)
    flow = np.abs(vx * sx + vy * sy)
    perpendicular = np.hypot(vx, vy)
    with np.errstate(divide='ignore', invalid='ignore'):
        alpha = np.rad2deg(np.arccos(np.clip(flow / perpendicular, 0, 1)))
        u = flow / vthi
        nu = spectrum.freq.values.astype(float) / fci
        x_t = np.divide(nu, u, out=np.full_like(nu, np.nan), where=u > 0)

    noise_floor = saved_limit(aw_fit.attrs, 'magnetic_noise_floor_nT2_Hz')
    ratio, geometry, coherence, above_noise = _eb_quality(
        spectrum, aw_fit.attrs['coherence_squared_min'],
        saved_limit(aw_fit.attrs, 'min_anisotropy'), noise_floor,
    )
    within_range = _wave_number_mask(x_t, wave_number_min, fit_upper_x)
    base_valid = geometry.values & np.isfinite(ratio.values) & np.isfinite(x_t)
    candidate_mask = within_range & base_valid & coherence.values & above_noise.values & spin_pass
    n_candidate = int(candidate_mask.sum())
    ready = n_candidate >= min_bins and plasma_valid and np.isfinite(v_a) and v_a > 0
    if not ready:
        warn(f'{target} UTC: KAW fit unavailable (candidate bins={n_candidate}, minimum={min_bins}, '
             f'v_A_use={v_a:g} km/s, valid plasma inputs={plasma_valid})', stacklevel=2)
    used = candidate_mask & ready
    masks, labels = _quality_diagnostics(
        spectrum, source.attrs, aw_fit.attrs, ratio, coherence, above_noise, flow,
        x_t, within_range, fit_upper_x, plasma_valid, v_a,
        spin_pass if spin_enabled else None, spin_status,
    )

    corrected = np.full((len(MODELS), len(nu)), np.nan)
    epsilon = np.full(len(MODELS), np.nan)
    corrected[0] = x_t
    epsilon[0] = 0.
    factor = np.sqrt((1 + te / ti) / 2) if plasma_valid else np.nan
    coeff = v_a * 1e3 / vthi if plasma_valid else np.nan
    if ready:
        epsilon[1] = _fit_doppler_epsilon(
            nu[used], u[used], ratio.values[used], v_a, factor, coeff, epsilon_max,
        )
        corrected[1] = _corrected_x(nu, u, coeff, factor, epsilon[1])

    predicted = _model_ratio(corrected, v_a if spin_pass else np.nan, factor)
    with np.errstate(invalid='ignore', divide='ignore'):
        residual = np.log10(ratio.values) - np.log10(predicted)
        shift = corrected / x_t - 1
    phase_factor = np.hypot(1, factor * corrected)
    omega = epsilon[:, None] * coeff * corrected * phase_factor
    vthe = np.sqrt(2 * te * 1.602176634e-19 / electron_mass_kg) if plasma_valid else np.nan
    xi_e = (v_a * 1e3 / vthe) * phase_factor
    fit_residual = residual[:, used]
    rmse = np.sqrt(np.mean(fit_residual**2, axis=1)) if ready else np.full(len(MODELS), np.nan)
    peak = np.max(np.abs(fit_residual), axis=1) if ready else np.full(len(MODELS), np.nan)
    omega_max = np.max(omega[:, used], axis=1) if ready else np.full(len(MODELS), np.nan)
    below = np.mean(corrected[:, used] < 3, axis=1) if ready else np.full(len(MODELS), np.nan)
    inverse = np.divide(1., epsilon, out=np.full_like(epsilon, np.inf), where=epsilon != 0)

    result = spectrum.drop_attrs(deep=True).assign_coords(model=list(MODELS))
    for name, values, units in [
        ('observed_ratio', ratio.values, 'km/s'), ('x_taylor', x_t, '1'),
        ('projected_flow', flow * 1e-3, 'km/s'), ('alpha', alpha, 'degree'),
        ('within_taylor_range', within_range, '1'), ('candidate', candidate_mask, '1'),
        ('used', used, '1'), ('reject_wave_number', base_valid & ~within_range, '1'),
        ('reject_coherence', base_valid & within_range & ~coherence.values, '1'),
        ('reject_noise', base_valid & within_range & coherence.values & ~above_noise.values, '1'),
        ('reject_other', ~base_valid, '1'),
    ]:
        result[name] = ('freq', values, {'units': units})
    result.x_taylor.attrs['definition'] = 'Projected-flow Taylor model: 2π f_sc ρ_i / |V_sys,x′|'
    for name, values, units in [
        ('corrected_x', corrected, '1'), ('predicted_ratio', predicted, 'km/s'),
        ('log_residual', residual, 'dex'), ('relative_x_shift', shift, '1'),
        ('omega_over_omega_i', omega, '1'), ('xi_e', xi_e, '1'),
    ]:
        result[name] = (('model', 'freq'), values, {'units': units})
    for name, values, units in [
        ('epsilon_fit', epsilon, '1'), ('anisotropy_fit', inverse, '1'),
        ('epsilon_search_upper', [0., epsilon_max], '1'), ('log_rmse', rmse, 'dex'),
        ('peak_log_residual', peak, 'dex'), ('omega_ratio_max', omega_max, '1'),
        ('fraction_below_3', below, '1'),
    ]:
        result[name] = ('model', values, {'units': units})
    fractions = [band.mean(axis=1) if ready else np.full(len(MODELS), np.nan)
                 for band in _wave_number_bands(corrected[:, used])]
    result = result.assign_coords(wave_number_band=list(WAVE_NUMBER_BANDS))
    result['wave_number_fraction'] = (('wave_number_band', 'model'), np.stack(fractions))
    if spin is not None:
        for name in ('spin_log_rmse', 'spin_eval_bins', 'spin_status'):
            result[name] = spin[name].reset_coords(drop=True)
        psd_name = COMPONENTS[spin_component][0]
        if psd_name in spectrum:
            result['spin_observed_psd'] = spectrum[psd_name]
            baseline = 10.**(float(spin.spin_intercept) - float(spin.spin_spectral_index) * np.log10(spectrum.freq))
            valid_band = ((spectrum.freq >= aw_fit.attrs['spin_min_frequency_hz'])
                          & (spectrum.freq <= aw_fit.attrs['spin_max_frequency_hz']))
            result['spin_power_law_psd'] = baseline.where(valid_band)
    status = np.stack(list(masks.values())).astype(np.int8)
    result = result.assign_coords(
        quality_condition=list(masks),
        quality_label=('quality_condition', labels),
    )
    result['quality_status'] = (('quality_condition', 'freq'), status, {
        'flag_values': np.array([NOT_APPLIED, MISSING, FAIL, PASS], dtype=np.int8),
        'flag_meanings': 'not_applied missing fail pass',
    })
    result['quality_n_failed'] = ('quality_condition', (status == FAIL).sum(axis=1))
    result['quality_n_missing'] = ('quality_condition', (status == MISSING).sum(axis=1))
    result['quality_n_rejected'] = result.quality_n_failed + result.quality_n_missing
    result.quality_n_rejected.attrs['definition'] = 'Independent non-pass count; rows may overlap'
    result['quality_applied'] = ('quality_condition', (status != NOT_APPLIED).any(axis=1))
    result.attrs.update(
        requested_time=str(target), v_a_obs_kms=speed_obs, v_a_fit_kms=speed_fit,
        v_a_use_kms=v_a if spin_pass else np.nan,
        aw_source=('AW fit' if use_fit else 'HFA') if spin_pass else 'spin rejected',
        spin_filter_enabled=int(spin_enabled), spin_component=spin_component or '', aw_k=float(aw_k), aw_log_ratio=float(aw_ratio),
        aw_fit_required=bool(require_aw_fit),
        aw_log_rmse=aw_rmse, aw_n_bins=aw_bins, n_fit=int(used.sum()), n_candidate=n_candidate,
        f_ci_hz=fci, rho_i_m=rhoi, rho_e_m=rhoi / rho_ratio if plasma_valid else np.nan,
        upper_x=float(rho_ratio), fit_upper_x=float(fit_upper_x), fit_lower_x=float(wave_number_min),
        electron_scale_cut_applied=bool(apply_electron_scale_cut),
        b_nt=float(sample.B_total_nT), n_e_cc=float(sample.n_e_obs),
        ti_ev=ti, te_ev=te, beta_i=float(sample.beta_i_obs), beta_e=float(sample.beta_e_obs),
        noise_floor=np.nan if noise_floor is None else noise_floor,
        coherence_min=float(aw_fit.attrs['coherence_squared_min']),
        max_qb=float(source.attrs.get('svd_max_Q_B', np.nan)),
        max_ge2=float(source.attrs.get('svd_max_noise_gain_squared', np.nan)),
        theta_spin_b_deg=float(spectrum['theta_spin_B']) if 'theta_spin_B' in spectrum else np.nan,
        doppler_model='AW–KAW transition, omega_sc = |k_xprime V_sys,xprime| + omega',
    )
    return result


def _crossings(freq, values, level):
    """All level crossings with linear interpolation in log-frequency."""
    finite = np.isfinite(values)
    levels = values - level
    crossings = list(freq[finite & (levels == 0)])
    for i in np.flatnonzero(finite[:-1] & finite[1:] & (levels[:-1] * levels[1:] < 0)):
        weight = -levels[i] / (levels[i + 1] - levels[i])
        crossings.append(np.exp(np.log(freq[i]) + weight * np.log(freq[i + 1] / freq[i])))
    return sorted(set(crossings))


def _span_bins(ax, freq, mask, **style):
    edges = _cell_edges(freq, logarithmic=True)
    changes = np.diff(np.r_[False, mask, False].astype(int))
    for start, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        ax.axvspan(edges[start], edges[stop], **style)


def _annotation(data, location):
    a = data.attrs
    electron_cut = 'on' if a.get('electron_scale_cut_applied', True) else 'off'
    orbit_label = '   '.join(f'{label} {value:.2f}' for label, value in location.items() if np.isfinite(value))
    header = [
        f'AW K={a["aw_k"]:g}  |  vA obs / fit / use = {a["v_a_obs_kms"]:.0f} / {a["v_a_fit_kms"]:.0f} / '
        f'{a["v_a_use_kms"]:.0f} km/s ({a["aw_source"]})  |  log ratio {a["aw_log_ratio"]:.3f} dex',
        f'B = {a["b_nt"]:.1f} nT   ne = {a["n_e_cc"]:.3g} cm⁻³   Ti / Te = {a["ti_ev"]:.1f} / '
        f'{a["te_ev"]:.1f} eV   βi / βe = {a["beta_i"]:.3g} / {a["beta_e"]:.3g}',
        f'fci = {a["f_ci_hz"]:.3g} Hz   ρi / ρe = {a["upper_x"]:.2f}   '
        f'Electron-scale cut {electron_cut}   '
        f'Fit bins: {a["n_fit"]} / {a["n_candidate"]} candidates   {orbit_label}',
    ]
    if 'spin_status' in data:
        mode = 'gate on' if a['spin_filter_enabled'] else 'gate off'
        header.append(f'Spin tone ({a["spin_component"]}, {mode})  |  '
                      f'{STATUS_LABELS[data.spin_status.item()]}   '
                      f'RMSE {data.spin_log_rmse.item():.2f} dex   N={data.spin_eval_bins.item()}')
    for model in MODELS:
        row = data.sel(model=model)
        if not np.isfinite(float(row.log_rmse)):
            header.append(f'{model}  |  fit unavailable')
            continue
        delta = float(data.log_rmse.sel(model='Taylor') - row.log_rmse)
        header.append(
            f'{model}  |  ${_epsilon_math()}$ = {float(row.epsilon_fit):.3g}   k⊥/|k∥| {float(row.anisotropy_fit):.3g}   '
            f'RMSE {float(row.log_rmse):.3f}   Δ {delta:+.3f}   max |r| {float(row.peak_log_residual):.3f} dex   '
            f'x<3 {float(row.fraction_below_3):.0%}   '
            r'max $\omega/\Omega_{\mathrm{i}}$ ' f'{float(row.omega_ratio_max):.3g}'
        )
    return '\n'.join(header)


def _diagnostic_paths(out_dir, time, save_pdf, include_subseconds):
    time = pd.Timestamp(time)
    basename = f'kaw_fit_diagnostic_{time:%Y%m%d_%H%M%S}'
    if include_subseconds:
        basename += f'_{time.microsecond * 1000 + time.nanosecond:09d}'
    return [Path(out_dir) / (basename + extension) for extension in (('.png', '.pdf') if save_pdf else ('.png',))]


def save_kaw_diagnostic(data, out_dir, *, location=None, spin_hz=.125, save_pdf=False,
                        include_subseconds=False):
    """Save a shared-frequency diagnostic, omitting panels with no finite data."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.ticker import LogLocator, NullFormatter, NullLocator

    freq = data.freq.values
    mask = data.used.values
    attr = data.attrs
    e, b = data.PSD_Ex_prime.values, data.PSD_By_prime.values
    flux = data.Spara_Ex_prime_By_prime.values * 1e3
    valid_flux = mask & np.isfinite(flux)
    if not valid_flux.any():
        valid_flux = np.isfinite(flux) & (flux != 0)
    representative = np.median(flux[valid_flux]) if valid_flux.any() else np.nan
    flux_description = f'Median main-pair flux {representative:+.2g} mW m⁻² Hz⁻¹'
    flux_description += ' (fit bins)' if mask.any() else ' (available spectrum)'
    available = [
        ('a', 'PSD', np.any(e > 0) or np.any(b > 0)),
        ('b', 'Coherence', np.isfinite(data.EB_coherence_primed).any().item()),
        ('c', 'Phase', np.isfinite(data.EB_phase_primed).any().item()),
        ('d', 'E/B', np.isfinite(data.observed_ratio).any().item()),
        ('e', 'Residuals', mask.any()),
        ('f', 'Poynting flux', np.isfinite(flux).any()),
        ('g', 'Wave numbers', np.isfinite(data.x_taylor).any().item()),
        ('h', 'Doppler geometry', np.isfinite(data.projected_flow).any().item()),
        ('i', 'Independent quality checks and fitting masks', True),
        ('j', 'Intrinsic frequency', mask.any()),
        ('k', 'SVD direction quality', np.isfinite(data.svd_anisotropy).any().item()),
        ('l', 'Electric-field geometry', bool(np.isfinite(data.Q_B).any() | np.isfinite(data.G_E2).any())),
    ]
    panels = [letter for letter, _, present in available if present]
    for letter, title, present in available:
        if not present:
            warn(f'Panel ({letter}) {title} omitted: no usable values', stacklevel=2)
    if not panels:
        raise ValueError('The selected sample has no usable diagnostic panels')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = pd.Timestamp(attr['requested_time'])
    sample_time = pd.Timestamp(data.time.values[()])
    paths = _diagnostic_paths(out_dir, target, save_pdf, include_subseconds)

    with plt.rc_context({'font.size': 15, 'axes.labelsize': 16, 'axes.titlesize': 17,
                         'xtick.labelsize': 15, 'ytick.labelsize': 15,
                         'legend.fontsize': 15, 'lines.linewidth': 2}):
        before = [letter for letter in panels if letter < 'i']
        after = [letter for letter in panels if letter > 'i']
        top_rows, bottom_rows = (len(before) + 1) // 2, (len(after) + 1) // 2
        quality_height = .36 * (data.sizes['quality_condition'] + 2) + 1.1
        heights = [4.4] * top_rows + [quality_height] + [4.4] * bottom_rows
        header_space = 3.15 if 'spin_status' in data else 2.8
        fig = plt.figure(figsize=(22, sum(heights) + header_space + .8))
        grid = fig.add_gridspec(len(heights), 2, height_ratios=heights,
                               top=1 - header_space / fig.get_figheight(), bottom=.06,
                               left=.155, right=.925, wspace=.37, hspace=.35)
        slots = {letter: grid[i // 2, i % 2] for i, letter in enumerate(before)}
        slots['i'] = grid[top_rows, :]
        slots.update({letter: grid[top_rows + 1 + i // 2, i % 2] for i, letter in enumerate(after)})
        axes = {}
        for letter, slot in slots.items():
            axes[letter] = fig.add_subplot(slot, sharex=next(iter(axes.values()), None))
        fig.suptitle(f'{target:%Y-%m-%d %H:%M:%S} UTC | Arase | AW–KAW transition fit',
                     fontsize=23, y=1 - .15 / fig.get_figheight())
        fig.text(.075, 1 - .65 / fig.get_figheight(),
                 f'CWT sample {sample_time:%H:%M:%S.%f} UTC  |  {flux_description}\n'
                 + _annotation(data, location or {}), va='top', fontsize=15, linespacing=1.24)
        x_projected = data.x_taylor.values
        lower = attr['fit_lower_x']
        limit_styles = [
            (x_projected, lower, 'tab:purple', '--', rf'$x_{{\mathrm{{T}}}}={lower:g}$'),
            (x_projected, 1., '0.45', '--', r'$x_\mathrm{T}=1$'),
            (x_projected, 3., '0.52', ':', r'$x_\mathrm{T}=3$'),
            (x_projected, attr['upper_x'], 'tab:brown', '--', r'$x_\mathrm{T}=\rho_i/\rho_e$'),
        ]
        boundaries = [
            (f, color, style) for values, level, color, style, _ in limit_styles if np.isfinite(level)
            for f in _crossings(freq, values, level)
        ]
        if spin_hz is not None and (not np.isfinite(spin_hz) or spin_hz <= 0):
            raise ValueError('spin_hz must be finite and positive, or None')
        spin = np.arange(max(1, int(np.ceil(freq[0] / spin_hz))), int(freq[-1] / spin_hz) + 1) * spin_hz \
            if spin_hz is not None else []
        frequency_limits = _cell_edges(freq, logarithmic=True)[[0, -1]]

        def guide(ax, y):
            ax.axhline(y, color='0.45', linestyle='--', linewidth=1.5, zorder=1)

        def curves(ax, quantity):
            for model, color, linestyle in zip(MODELS, COLORS, LINESTYLES):
                values = data[quantity].sel(model=model).values
                if np.isfinite(values).any():
                    ax.plot(freq, values, color=color, ls=linestyle, label=model)

        for letter, ax in axes.items():
            ax.set_xscale('log')
            ax.set_xlim(*frequency_limits)
            if letter != 'i' and np.any(data.within_taylor_range.values):
                _span_bins(ax, freq, data.within_taylor_range.values, color='0.87', alpha=.35, zorder=0)
            if letter != 'i' and len(spin):
                ax.vlines(spin, 0, 1, transform=ax.get_xaxis_transform(), color='0.6',
                          linestyle=':', linewidth=1.5, alpha=.13, zorder=1)
            for f, color, style in boundaries:
                ax.axvline(f, color=color, linestyle=style, linewidth=1.5, alpha=.55, zorder=1)
            _grid(ax)
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_title(f'({letter}) {next(label for key, label, _ in available if key == letter)}', loc='left')

        model_handles = [Line2D([], [], color=color, ls=linestyle, label=model)
                         for model, color, linestyle in zip(MODELS, COLORS, LINESTYLES)]
        if (ax := axes.get('a')) is not None:
            twin = ax.twinx()
            for axis, values, color, label in [
                (ax, e, 'tab:purple', r"$P_{E_{x'}}$ [(mV/m)$^2$/Hz]"),
                (twin, b, 'tab:green', r"$P_{B_{y'}}$ [nT$^2$/Hz]"),
            ]:
                axis.set_yscale('log')
                axis.plot(freq, np.where(values > 0, values, np.nan), color=color)
                axis.scatter(freq[mask], values[mask], s=23, facecolors='none', edgecolors='tab:red', zorder=5)
                axis.set_ylabel(label, color=color)
                axis.tick_params(axis='y', labelcolor=color)
            if 'spin_power_law_psd' in data:
                label = COMPONENTS[attr['spin_component']][2]
                if attr['spin_component'] == 'fac_x':
                    ax.plot(freq, data.spin_observed_psd.where(data.spin_observed_psd > 0),
                            color='tab:blue', alpha=.65, label=label)
                ax.plot(freq, data.spin_power_law_psd, color='tab:orange', ls='--',
                        label=f'{label} power law')
                ax.legend(fontsize=15)
            if np.isfinite(attr['noise_floor']):
                twin.axhline(attr['noise_floor'], color='tab:green', linestyle='--', linewidth=1.5)
        if (ax := axes.get('b')) is not None:
            ax.plot(freq, data.EB_coherence_primed, color='0.18')
            guide(ax, attr['coherence_min'])
            ax.set(ylim=(0, 1.02), ylabel=r'$R^2$')
        if (ax := axes.get('c')) is not None:
            phase = np.abs(data.EB_phase_primed.values)
            ax.plot(freq, phase, color='0.18')
            ax.scatter(freq[mask], phase[mask], color='tab:red', s=20, zorder=4)
            for angle in (60, 90, 120):
                guide(ax, angle)
            ax.set(ylim=(0, 180), ylabel=r'$|\Delta\phi|$ [deg]')
        if (ax := axes.get('d')) is not None:
            ax.plot(freq, data.observed_ratio, color='0.12', label='Observed')
            curves(ax, 'predicted_ratio')
            ax.scatter(freq[mask], data.observed_ratio.values[mask], s=26, facecolors='none',
                       edgecolors='tab:red', zorder=4, label='Fit bins')
            ax.set(yscale='log', ylabel=r"$E_{x'}/B_{y'}$ [km/s]")
            ax.legend(loc='best', ncol=2)
        if (ax := axes.get('e')) is not None:
            guide(ax, 0.)
            for model, color, linestyle in zip(MODELS, COLORS, LINESTYLES):
                ax.plot(freq, data.log_residual.sel(model=model).where(data.used), color=color,
                        ls=linestyle, marker='.', markersize=4)
            ax.set_ylabel('Log residual [dex]')
        if (ax := axes.get('f')) is not None:
            ax.set_yscale('symlog', linthresh=1e-6)
            for sign, color, label in [(1, 'tab:red', '+FAC-z'), (-1, 'tab:blue', '−FAC-z')]:
                selected = sign * flux > 0
                ax.scatter(freq[selected], flux[selected], color=color, s=16, label=label)
            if not np.any(np.isfinite(flux) & (flux != 0)):
                ax.plot(freq, flux, color='0.35')
            else:
                ax.legend(loc='best')
            guide(ax, 0.)
            ax.set_ylabel(r"$S_{E_{x'}B_{y'}}$ [mW m$^{-2}$ Hz$^{-1}$]")
        if (ax := axes.get('g')) is not None:
            curves(ax, 'corrected_x')
            ax.set(yscale='log', ylabel=r'$k_\perp\rho_i$')
            guide(ax, 3.)
            if mask.any():
                twin = ax.twinx()
                twin.plot(freq, data.relative_x_shift.sel(model=MODELS[1]).where(data.used),
                          color=COLORS[1], linestyle=':', linewidth=2)
                twin.set_ylabel(r'$x/x_\mathrm{T}-1$ (dotted)')
        if (ax := axes.get('h')) is not None:
            ax.plot(freq, data.projected_flow, color='0.2')
            ax.set_ylabel(r"$|V_{\mathrm{sys},x'}|$ [km/s]")
            twin = ax.twinx()
            twin.plot(freq, data.alpha, color='tab:purple', ls='--')
            twin.set(ylim=(0, 90), ylabel=r'$\alpha$ [deg]')
        if (ax := axes.get('k')) is not None:
            ax.plot(freq, data.svd_anisotropy, color='0.2')
            ax.set(ylim=(0, 1.03), ylabel=r'$A_B$')
            if np.isfinite(attr['noise_floor']):
                twin = ax.twinx()
                twin.set(yscale='log', ylabel=r'$\lambda_\mathrm{max}/N_B$')
                twin.plot(freq, data.svd_lambda_max / attr['noise_floor'], color='tab:green', ls='--')
        if (ax := axes.get('l')) is not None:
            ax.set_ylabel(r'$Q_B$', color='tab:blue')
            ax.plot(freq, data.Q_B, color='tab:blue')
            ax.tick_params(axis='y', labelcolor='tab:blue')
            if np.isfinite(attr['max_qb']):
                ax.axhline(attr['max_qb'], color='tab:blue', ls='--', lw=1.5)
            twin = ax.twinx()
            twin.set_ylabel(r'$G_E^2$', color='tab:orange')
            twin.plot(freq, data.G_E2, color='tab:orange')
            twin.tick_params(axis='y', labelcolor='tab:orange')
            if np.isfinite(attr['max_ge2']):
                twin.axhline(attr['max_ge2'], color='tab:orange', ls='--', lw=1.5)
        ax = axes['i']
        status_colors = ('#eceff3', '#d9ad5c', '#be5752', '#448468')
        status_labels = ('No cut', 'Missing / undefined', 'Failed', 'Passed')
        status = np.vstack([data.quality_status.values, data.candidate.values, mask])
        labels = [*data.quality_label.values, 'Combined candidates', 'Used in fit']
        ax.pcolormesh(_cell_edges(freq, logarithmic=True), np.arange(len(labels) + 1) - .5,
                      status, cmap=ListedColormap(status_colors),
                      norm=BoundaryNorm(np.arange(-2.5, 2, 1), len(status_colors)),
                      shading='flat', rasterized=True, zorder=1)
        ax.set_yticks(np.arange(len(labels)), labels)
        ax.set_ylim(len(labels) - .5, -.5)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.axhline(len(labels) - 2.5, color='0.15', lw=1.5, zorder=4)
        ax.legend(handles=[Patch(facecolor=color, label=label) for color, label in zip(status_colors, status_labels)],
                  loc='upper center', bbox_to_anchor=(.5, -.08), ncol=4)
        if np.isfinite(attr['theta_spin_b_deg']):
            ax.set_title(f'B–spin-plane elevation {attr["theta_spin_b_deg"]:.1f}°', loc='right')
        if (ax := axes.get('j')) is not None:
            curves(ax, 'omega_over_omega_i')
            ax.set(ylabel=r'$\omega/\Omega_{\mathrm{i}}$')
            ax.set_yscale('symlog', linthresh=1e-2)
            guide(ax, 1.)
        for axis in axes.values():
            axis.tick_params(labelbottom=False)
        axes['i'].tick_params(labelbottom=True)
        if not after:
            axes['i'].set_xlabel(r'$f_\mathrm{sc}$ [Hz]')
        for column in range(2):
            trailing = [axes[letter] for letter in after if slots[letter].colspan.start == column]
            if trailing:
                trailing[-1].tick_params(labelbottom=True)
                trailing[-1].set_xlabel(r'$f_\mathrm{sc}$ [Hz]')
        guides = [Line2D([], [], color=color, linestyle=style, label=label)
                  for _, _, color, style, label in limit_styles]
        if len(spin):
            guides.append(Line2D([], [], color='0.6', linestyle=':', label='Spin harmonics'))
        guides.extend(model_handles[:len(MODELS) if mask.any() else 1])
        fig.legend(handles=guides, loc='lower center', bbox_to_anchor=(.5, .009), ncol=4)
        try:
            for path in paths:
                with NamedTemporaryFile(dir=out_dir, suffix=path.suffix, delete=False) as temporary:
                    temporary_path = Path(temporary.name)
                try:
                    fig.savefig(temporary_path, dpi=150)
                    temporary_path.replace(path)
                finally:
                    temporary_path.unlink(missing_ok=True)
        finally:
            plt.close(fig)
    return paths


def kaw_location_at(orbit, time):
    """Look up each available orbit quantity without extrapolating across gaps."""
    return {
        label: float(values.reindex(time=[time], method='nearest', tolerance=pd.Timedelta(minutes=2)).item())
        for label, values in orbit.items()
    }


def _render_kaw_chunk(task, options):
    from warnings import catch_warnings

    path, indices, times, sample_times = task
    reports = []
    pending = []
    for index, time, sample_time in zip(indices, times, sample_times):
        include_subseconds = options['native_grid'] or time != time.astype('datetime64[s]')
        paths = _diagnostic_paths(options['out_dir'], time, options['save_pdf'], include_subseconds)
        row = {'time': time, 'sample_time': sample_time, 'png': str(paths[0]), 'n_fit': None, 'detail': ''}
        if options['skip_existing'] and all(p.is_file() and p.stat().st_size > 0 for p in paths):
            reports.append({**row, 'status': 'skipped'})
        else:
            pending.append((index, row, include_subseconds))
    if not pending:
        return reports

    try:
        with xr.open_dataset(path) as source:
            segment = source[_diagnostic_variables(source)].isel(time=[index for index, _, _ in pending])
            segment = segment.load()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        detail = f'{path}: {type(exc).__name__}: {exc}'
        reports.extend({**row, 'status': 'failed', 'detail': detail} for _, row, _ in pending)
        return reports
    for _, row, include_subseconds in pending:
        time = row['time']
        sample_time = row['sample_time']
        try:
            with catch_warnings(record=True) as notes:
                diagnostic = fit_kaw_diagnostic([segment], options['aw_fit'], sample_time, **options['fit_options'])
                diagnostic.attrs['requested_time'] = str(pd.Timestamp(time))
                row['n_fit'] = diagnostic.attrs['n_fit']
                save_kaw_diagnostic(
                    diagnostic, options['out_dir'],
                    location=kaw_location_at(options['orbit'], sample_time),
                    spin_hz=options['spin_hz'], save_pdf=options['save_pdf'], include_subseconds=include_subseconds,
                )
            reports.append({**row, 'status': 'saved',
                            'detail': ' | '.join(dict.fromkeys(str(note.message) for note in notes))})
        except Exception as exc:
            reports.append({**row, 'status': 'failed', 'detail': f'{type(exc).__name__}: {exc}'})
    return reports


_kaw_worker_options = None


def _initialize_kaw_worker(options):
    import matplotlib

    matplotlib.use('Agg', force=True)
    global _kaw_worker_options
    _kaw_worker_options = options


def _kaw_worker(task):
    return _render_kaw_chunk(task, _kaw_worker_options)


def save_kaw_diagnostics_over_time(paths, aw_fit, start, end, out_dir, *, fit_options,
                                  orbit=None, workers=1, stride=1, skip_existing=False,
                                  spin_hz=.125, save_pdf=False, interval_sec=None):
    """Save diagnostics on the native CWT grid or at regular UTC intervals."""
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError('workers must be a positive integer')
    if not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError('stride must be a positive integer')
    if 'ion_cycl_freq_Hz' not in aw_fit:
        raise ValueError('Run the updated AW fit to obtain the mean-ion cyclotron frequency')
    if fit_options['aw_k'] not in aw_fit.get_index('K'):
        raise ValueError('The selected AW K is absent from the AW fit')
    aw_times = aw_fit.get_index('time')
    if aw_times.empty or not aw_times.is_unique:
        raise ValueError('No unique AW/CWT timestamps in the requested plot interval')
    if interval_sec is None:
        times = aw_fit.sel(time=slice(start, end)).get_index('time')[::stride]
    else:
        if not np.isfinite(interval_sec) or interval_sec <= 0:
            raise ValueError('interval_sec must be finite and positive, or None for the native grid')
        step = pd.Timedelta(seconds=interval_sec)
        if step <= pd.Timedelta(0):
            raise ValueError('interval_sec is below the timestamp resolution')
        bounds = pd.to_datetime([start, end], utc=True).tz_localize(None)
        times = pd.date_range(bounds[0].ceil(step), bounds[1], freq=step)
    if times.empty:
        raise ValueError('No plot timestamps in the requested interval')
    paths = list(paths)
    owner = np.full(len(times), -1)
    best_gap = np.full(len(times), np.inf)
    best_index = np.full(len(times), -1)
    best_sample = np.full(len(times), np.datetime64('NaT', 'ns'))
    for i, path in enumerate(paths):
        with xr.open_dataset(path) as source:
            native = source.get_index('time')
            available = native[native.isin(aw_times)]
            if interval_sec is None:
                selected = available.get_indexer(times)
            else:
                tolerance = pd.Timedelta(seconds=.5 * source.attrs['sampling_interval_sec'])
                selected = available.get_indexer(times, method='nearest', tolerance=tolerance)
        positions = np.flatnonzero(selected >= 0)
        samples = available[selected[positions]]
        if interval_sec is None and np.any(owner[positions] >= 0):
            raise ValueError('A plotted AW timestamp occurs in more than one saved CWT segment')
        gaps = abs(samples - times[positions]).total_seconds().to_numpy()
        better = gaps < best_gap[positions]
        positions, samples = positions[better], samples[better]
        best_gap[positions] = gaps[better]
        best_index[positions] = native.get_indexer(samples)
        best_sample[positions] = samples.to_numpy(dtype='datetime64[ns]')
        owner[positions] = i
    if interval_sec is None and np.any(owner < 0):
        raise ValueError('Every plotted AW timestamp must match a saved CWT segment')
    has_sample = owner >= 0
    selected_for_plot = has_sample.copy()
    spin_rejected = np.zeros(len(times), dtype=bool)
    if has_sample.any():
        mapped = aw_fit.sel(time=best_sample[has_sample])
        spin_rejected[has_sample] = ~_spin_gate(mapped, _spin_enabled(aw_fit, fit_options.get('spin_filter'))).values
    if fit_options.get('require_aw_fit', False) and has_sample.any():
        _, _, accepted = _aw_fit_decision(
            aw_fit.sel(time=best_sample[has_sample]),
            aw_k=fit_options['aw_k'], aw_relative_dex=fit_options['aw_relative_dex'],
            aw_rmse_dex=fit_options['aw_rmse_dex'], aw_min_bins=fit_options['aw_min_bins'],
        )
        selected_for_plot[has_sample] = accepted.values
    selected_for_plot &= ~spin_rejected
    aw_fit = aw_fit.sel(time=np.unique(best_sample[selected_for_plot])).load()
    tasks = []
    chunk_size = 8
    for i, path in enumerate(paths):
        matches = np.flatnonzero((owner == i) & selected_for_plot)
        for first in range(0, matches.size, chunk_size):
            selected = matches[first:first + chunk_size]
            tasks.append((path, best_index[selected], times[selected].to_numpy(dtype='datetime64[ns]'),
                          best_sample[selected]))

    options = {
        'out_dir': Path(out_dir), 'aw_fit': aw_fit, 'fit_options': fit_options,
        'orbit': orbit or {}, 'spin_hz': spin_hz, 'save_pdf': save_pdf, 'skip_existing': skip_existing,
        'native_grid': interval_sec is None,
    }

    def collect(results):
        rows = [
            {'time': time, 'sample_time': pd.NaT, 'status': 'no_sample', 'png': None,
             'n_fit': None, 'detail': 'No AW/CWT sample within half a sampling interval'}
            for time in times[owner < 0]
        ]
        rows.extend(
            {'time': time, 'sample_time': sample, 'status': 'aw_rejected', 'png': None,
             'n_fit': None, 'detail': f'AW fit did not pass adoption criteria at K={fit_options["aw_k"]:g}'}
            for time, sample in zip(times[has_sample & ~selected_for_plot & ~spin_rejected],
                                     best_sample[has_sample & ~selected_for_plot & ~spin_rejected])
        )
        rows.extend(
            {'time': time, 'sample_time': sample, 'status': 'spin_rejected', 'png': None,
             'n_fit': None, 'detail': 'CWT sample did not pass the spin-tone time gate'}
            for time, sample in zip(times[spin_rejected], best_sample[spin_rejected])
        )
        report_at = 50
        for batch in results:
            rows.extend(batch)
            if len(rows) >= report_at or len(rows) == len(times):
                print(f'KAW diagnostics: {len(rows)}/{len(times)} timesteps processed', flush=True)
                report_at = 50 * (1 + len(rows) // 50)
        return pd.DataFrame(rows).sort_values('time').reset_index(drop=True)

    print(f'KAW diagnostics: {len(times)} times ({np.sum(selected_for_plot)} to plot), '
          f'{workers} workers → {out_dir}', flush=True)
    if workers == 1 or not tasks:
        return collect(_render_kaw_chunk(task, options) for task in tasks)
    # Each child opens its own CWT file and owns its Matplotlib state.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context('spawn'),
        initializer=_initialize_kaw_worker, initargs=(options,),
    ) as pool:
        return collect(pool.map(_kaw_worker, tasks))


def _window_inputs(segments, aw_fit, start, end, options, *, retain_cwt_times=False, spin_noise=None,
                   model_inputs=None):
    """Prepare local plasma inputs and the fixed CWT fitting mask on the native time grid."""
    aw_k = options['aw_k']
    lower = options.get('wave_number_min')
    lower = aw_k if lower is None else lower
    apply_upper = options.get('apply_electron_scale_cut', True)
    me = options['electron_mass_kg']
    spin_enabled = _spin_enabled(aw_fit, options.get('spin_filter'))
    spin_component = aw_fit.attrs.get('spin_component')
    parts = []
    for source in segments:
        times = source.get_index('time')
        if retain_cwt_times:
            times = times[(times >= start) & (times < end)]
        else:
            times = times.intersection(aw_fit.get_index('time'))
            times = times[(times >= start) & (times <= end)]
        if times.empty:
            continue
        spec = source[SPECTRAL_VARS].sel(time=times).sortby('freq')
        spec = spec.sel(freq=slice(aw_fit.attrs['min_spacecraft_frequency_hz'], None)).load()
        if not spec.sizes['freq']:
            continue
        state = aw_fit.reindex(time=times)
        vthi, fci, mi = state.ion_thermal_speed, state.ion_cycl_freq_Hz, state.ion_mass_kg
        ti, te = state.temp_ion_eV, state.temp_electron_eV
        physical_plasma = xr.ones_like(vthi, dtype=bool)
        for value in (vthi, fci, mi, ti, te):
            physical_plasma &= np.isfinite(value) & (value > 0)
        flow = abs(state.sys_velocity_x * spec.svd_kperp_hat_x_FAC
                   + state.sys_velocity_y * spec.svd_kperp_hat_y_FAC)
        ratio, geometry, coherence, above_noise = _eb_quality(
            spec, aw_fit.attrs['coherence_squared_min'], saved_limit(aw_fit.attrs, 'min_anisotropy'),
            saved_limit(aw_fit.attrs, 'magnetic_noise_floor_nT2_Hz'),
        )
        quality = geometry & coherence & above_noise
        extra = {}
        if model_inputs is None:
            aw, _, accepted = _aw_fit_decision(
                state, aw_k=aw_k, aw_relative_dex=options['aw_relative_dex'],
                aw_rmse_dex=options['aw_rmse_dex'], aw_min_bins=options['aw_min_bins'],
            )
        else:
            # Use the same arithmetic as the existing AW Taylor estimate.
            krho = (_positive(vthi) / _positive(flow)) * (_positive(spec.freq) / _positive(fci))
            aw, accepted, in_range, extra = model_inputs(state, krho, ratio.where(quality))
        v_a = xr.where(accepted, aw.v_A_fit, state.v_A_obs)
        if options.get('require_aw_fit', False):
            v_a = v_a.where(accepted)
        plasma_valid = physical_plasma & np.isfinite(v_a) & (v_a > 0)
        scale_valid = plasma_valid if model_inputs is None else physical_plasma
        def masked(value):
            return value.where(scale_valid)

        u, nu = flow.where(flow > 0) / masked(vthi), spec.freq / masked(fci)
        x_taylor = nu / u
        rho_i = masked(vthi / (2 * np.pi * fci))
        rho_ratio = np.sqrt(masked(ti * mi / (te * me)))
        upper = rho_ratio if apply_upper else np.inf
        if model_inputs is None:
            in_range = _wave_number_mask(x_taylor, lower, upper)
        before_spin = in_range & quality & plasma_valid & np.isfinite(ratio) & np.isfinite(x_taylor)
        if spin_noise is not None:
            spin_pass = (spin_noise.spin_quality_mask.reindex(time=times, fill_value=False) if spin_enabled
                         else xr.ones_like(v_a, dtype=bool))
            metrics = spin_noise.reindex(time=times)
        else:
            spin_pass = _spin_gate(state, spin_enabled)
            metrics = state
        candidate = before_spin & spin_pass
        inputs = xr.Dataset(
            dict(nu=nu, u=u, x_taylor=x_taylor, observed_ratio=ratio, candidate=candidate, v_a_use=v_a,
                 within_taylor_range=in_range, geometry_valid=geometry, coherence_valid=coherence,
                 above_magnetic_noise_floor=above_noise,
                 ion_thermal_speed=vthi, ion_cycl_freq_Hz=fci, temp_ion_eV=ti, temp_electron_eV=te,
                 rho_i_m=rho_i, rho_e_m=rho_i / rho_ratio, projected_flow_kms=flow * 1e-3,
                 factor=np.sqrt((1 + masked(te / ti)) / 2), aw_accepted=accepted & spin_pass,
                 candidate_before_spin=before_spin, spin_quality_mask=spin_pass,
                 aw_accepted_before_spin=accepted, aw_fit_valid=aw.fit_valid.fillna(False).astype(bool),
                 plasma_input_valid=physical_plasma,
                 sampling_interval_sec=xr.full_like(v_a, source.attrs['sampling_interval_sec']), **extra),
        ).transpose('time', 'freq')
        if spin_component or spin_noise is not None:
            component = spin_component if spin_noise is None else spin_noise.attrs['spin_component']
            spin = metrics[['spin_log_rmse', 'spin_status']].sel(spin_component=component, drop=True)
            inputs = inputs.merge(spin.reset_coords(drop=True), join='exact')
        parts.append(inputs)
    if not parts:
        raise ValueError('No CWT samples in the requested time windows')
    inputs = xr.concat(parts, dim='time', join='outer').sortby('time')
    if not inputs.get_index('time').is_unique:
        raise ValueError('Overlapping CWT segments contain duplicate times')
    for name in ('candidate', 'within_taylor_range', 'geometry_valid', 'coherence_valid',
                 'above_magnetic_noise_floor', 'candidate_before_spin'):
        inputs[name] = inputs[name].fillna(False).astype(bool)
    return inputs


def _window_fit_arrays(inputs):
    fields = ('observed_ratio', 'nu', 'u', 'v_a_use', 'factor', 'ion_thermal_speed')
    broadcast = xr.broadcast(*(inputs[name] for name in fields))
    observed, nu, u, v_a, factor, vthi = (item.transpose('time', 'freq').values for item in broadcast)
    return observed, nu, u, v_a, factor, v_a * 1e3 / vthi


def _add_timestep_fits(inputs, candidate, arrays, *, upper, min_bins, grid=None):
    observed, nu, u, v_a, factor, coeff = arrays
    if grid is None:
        grid = _epsilon_grid(upper)
    local_epsilon = np.full(inputs.sizes['time'], np.nan)
    local_rmse = local_epsilon.copy()
    local_objective = np.full((len(local_epsilon), len(grid)), np.nan)
    for i in np.flatnonzero(candidate.sum(axis=1) >= min_bins):
        use = candidate[i]
        args = [item[i, use] for item in (nu, u, observed, v_a, factor, coeff)]
        local_epsilon[i], _, local_objective[i] = _fit_doppler_epsilon(
            *args, upper, return_objective=True, grid=grid,
        )
        x = _corrected_x(nu[i, use], u[i, use], coeff[i, use], factor[i, use], local_epsilon[i])
        local_rmse[i] = np.sqrt(np.mean(np.log10(observed[i, use] / _model_ratio(x, v_a[i, use], factor[i, use]))**2))
    inputs = inputs.assign_coords(epsilon_trial=grid)
    inputs['epsilon_timestep'] = ('time', local_epsilon)
    inputs['anisotropy_timestep'] = ('time', np.divide(
        1., local_epsilon, out=np.full_like(local_epsilon, np.inf), where=local_epsilon != 0,
    ))
    inputs['log_rmse_timestep'] = ('time', local_rmse)
    inputs['log_rmse_objective_timestep'] = (('time', 'epsilon_trial'), local_objective)

    return inputs


def fit_kaw_windows(segments, aw_fit, center, durations, *, fit_options,
                    omega_ratio_limit=.1, xi_e_limit=.1):
    """Fit one epsilon per centered time window on the native time-frequency grid."""
    if not np.all(np.isfinite([omega_ratio_limit, xi_e_limit])) or min(omega_ratio_limit, xi_e_limit) <= 0:
        raise ValueError('Diagnostic thresholds must be finite and positive')
    durations = tuple(sorted(set(durations)))
    if not durations or any(not np.isfinite(d) or d <= 0 for d in durations):
        raise ValueError('Window durations must be finite and positive')
    center = pd.to_datetime(center, utc=True).tz_localize(None)
    largest = pd.Timedelta(seconds=max(durations) / 2)
    inputs = _window_inputs(segments, aw_fit, center - largest, center + largest, fit_options)
    arrays = _window_fit_arrays(inputs)
    candidate = inputs.candidate.values
    upper = fit_options['epsilon_max']
    min_bins = fit_options['min_bins']
    if not np.isfinite(upper) or upper <= 0 or min_bins < 1:
        raise ValueError('epsilon_max and min_bins must be positive')
    inputs = _add_timestep_fits(inputs, candidate, arrays, upper=upper, min_bins=min_bins)
    grid = inputs.epsilon_trial.values
    observed, nu, u, v_a, factor, coeff = arrays

    windows = {}
    for duration in durations:
        half = pd.Timedelta(seconds=duration / 2)
        rows = (inputs.time >= np.datetime64(center - half)) & (inputs.time <= np.datetime64(center + half))
        data = inputs.isel(time=rows).copy()
        use = candidate[rows.values]
        epsilon = np.nan
        curve = np.full_like(grid, np.nan)
        nu_w, u_w, obs_w, va_w, factor_w, coeff_w = (
            value[rows.values] for value in (nu, u, observed, v_a, factor, coeff)
        )
        if use.sum() >= min_bins:
            epsilon, _, curve = _fit_doppler_epsilon(
                *(value[use] for value in (nu_w, u_w, obs_w, va_w, factor_w, coeff_w)),
                upper, return_objective=True,
            )
        corrected = _corrected_x(nu_w, u_w, coeff_w, factor_w, epsilon)
        phase_factor = np.hypot(1, factor_w * corrected)
        te = data.temp_electron_eV
        vthe = np.sqrt(2 * te.where(te > 0) * 1.602176634e-19 / fit_options['electron_mass_kg'])
        xt = data.x_taylor.values
        predictions = np.stack([_model_ratio(xt, va_w, factor_w),
                                _model_ratio(corrected, va_w, factor_w)])
        with np.errstate(divide='ignore', invalid='ignore'):
            residual = np.where(use, np.log10(obs_w / predictions), np.nan)
        n_bins = use.sum(axis=1)
        denom = np.where(n_bins > 0, n_bins, np.nan)
        data = data.assign_coords(model=list(MODELS), wave_number_band=list(WAVE_NUMBER_BANDS))
        data['predicted_ratio'] = (('model', 'time', 'freq'), predictions)
        data['log_residual'] = (('model', 'time', 'freq'), residual)
        data['log_rmse'] = ('model', [np.sqrt(np.mean(row[use]**2)) if use.any() else np.nan for row in residual])
        data['log_rmse_by_time'] = (('model', 'time'), np.sqrt(np.nansum(residual**2, axis=2) / denom))
        if not np.isfinite(epsilon):
            data['log_rmse_by_time'].loc[dict(model=MODELS[1])] = np.nan
        data['omega_over_omega_i'] = (('time', 'freq'), epsilon * coeff_w * corrected * phase_factor)
        data['xi_e'] = (('time', 'freq'), (va_w * 1e3 / vthe.values[:, None]) * phase_factor)
        data['corrected_x'] = (('time', 'freq'), corrected)
        data['valid_bins_by_time'] = ('time', n_bins)
        before = data.candidate_before_spin.sum('freq')
        data['candidate_bins_before_spin_by_time'] = before
        data['n_candidate_bins_before_spin'] = before.sum()
        data['n_candidate_bins_after_spin'] = int(use.sum())
        data['n_candidate_times_before_spin'] = (before > 0).sum()
        data['n_candidate_times_after_spin'] = int((n_bins > 0).sum())
        data['effective_time_coverage'] = min(1., float(data.sampling_interval_sec.where(n_bins > 0).sum()) / duration)
        if 'spin_status' in data:
            data['spin_pass_fraction'] = (data.spin_status == 1).mean()
            data['spin_undefined_fraction'] = (data.spin_status == -1).mean()
            data['spin_gate_pass_fraction'] = data.spin_quality_mask.mean()
            data.attrs.update(spin_component=aw_fit.attrs['spin_component'],
                              spin_rmse_max=float(aw_fit.attrs['spin_rmse_max']),
                              spin_filter_enabled=int(_spin_enabled(aw_fit, fit_options.get('spin_filter'))))
        data['log_rmse_objective'] = ('epsilon_trial', curve)
        data['epsilon_window'] = epsilon
        data['k_perp_over_abs_k_parallel'] = np.inf if epsilon == 0 else 1 / epsilon
        data['epsilon_at_search_boundary'] = bool(epsilon == 0 or epsilon == upper)
        fitted_x = corrected[use]
        data['wave_number_fraction'] = ('wave_number_band', [
            band.mean() if np.isfinite(epsilon) else np.nan for band in _wave_number_bands(fitted_x)
        ])
        data['corrected_x_min'] = np.min(fitted_x) if np.isfinite(epsilon) else np.nan
        data['corrected_x_max'] = np.max(fitted_x) if np.isfinite(epsilon) else np.nan
        for name, limit in [('omega_over_omega_i', omega_ratio_limit), ('xi_e', xi_e_limit)]:
            passed = (data[name] < limit) & data.candidate
            data[f'{name}_pass_fraction'] = float(passed.sum()) / use.sum() if np.isfinite(epsilon) else np.nan
            data[f'{name}_limit'] = limit
        data.attrs.update(center_utc=str(center), window_seconds=float(duration), n_valid_bins=int(use.sum()),
                          n_valid_timesteps=int((n_bins > 0).sum()), min_bins=int(min_bins),
                          aw_k=float(fit_options['aw_k']), epsilon_max=float(upper),
                          electron_scale_cut=int(fit_options.get('apply_electron_scale_cut', True)),
                          require_aw_fit=int(fit_options.get('require_aw_fit', False)),
                          min_spacecraft_frequency_hz=float(aw_fit.attrs['min_spacecraft_frequency_hz']))
        for name, units in [('observed_ratio', 'km/s'), ('predicted_ratio', 'km/s'), ('v_a_use', 'km/s'),
                            ('projected_flow_kms', 'km/s'), ('ion_thermal_speed', 'm/s'),
                            ('ion_cycl_freq_Hz', 'Hz'), ('temp_ion_eV', 'eV'), ('temp_electron_eV', 'eV'),
                            ('rho_i_m', 'm'), ('rho_e_m', 'm'), ('log_residual', 'dex'), ('log_rmse', 'dex')]:
            data[name].attrs['units'] = units
        windows[duration] = data
    return windows


def save_kaw_window(data, out_dir, *, save_netcdf=True):
    """Save the window fit and its evaluation panels."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    center = pd.Timestamp(data.attrs['center_utc'])
    duration = data.attrs['window_seconds']
    stem = out_dir / f'kaw_window_{center:%Y%m%d_%H%M%S}_{duration:g}s'
    nc_file, png_file = (Path(f'{stem}{ext}') for ext in ('.nc', '.png'))
    if save_netcdf:
        data.to_netcdf(nc_file)
    times = data.time.values
    freq = data.freq.values
    used = data.get('used', data.candidate).values
    epsilon = data.epsilon_window.item()
    with plt.rc_context({'font.size': 15, 'axes.labelsize': 16, 'axes.titlesize': 17,
                         'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15}):
        fig, axes = plt.subplots(4, 2, figsize=(19, 17), layout='constrained')
        ax = axes.ravel()
        try:
            fit_info = (f'${_epsilon_math()}$ = {epsilon:.3g} | {data.attrs["n_valid_bins"]} bins across '
                        f'{data.attrs["n_valid_timesteps"]} CWT times')
            if 'status' in data.attrs:
                status = data.attrs['status'].replace('_', ' ')
                fit_info = f'{status.capitalize()} | {fit_info}' if np.isfinite(epsilon) else (
                    f'Fit unavailable | {status} | {data.attrs.get("n_cwt_times", times.size)} CWT times'
                )
            fig.suptitle(f'Arase AW–KAW window fit | {center:%Y-%m-%d %H:%M:%S} UTC | {duration:g} s\n'
                         f'{fit_info}', fontsize=20)
            if times.size and freq.size:
                t_num = mdates.date2num(times)
                step = data.sampling_interval_sec.values / 86400
                split = np.flatnonzero(np.diff(t_num) > 1.5 * np.maximum(step[:-1], step[1:])) + 1
                residual = data.log_residual.sel(model=MODELS[1]).values
                finite = abs(residual[np.isfinite(residual)])
                scale = max(.1, np.quantile(finite, .98)) if finite.size else .1
                freq_edges = _cell_edges(freq, logarithmic=True)
                for rows in np.split(np.arange(len(times)), split):
                    t = t_num[rows]
                    edges = np.r_[t[0] - step[rows[0]] / 2, (t[1:] + t[:-1]) / 2,
                                  t[-1] + step[rows[-1]] / 2]
                    mesh = ax[0].pcolormesh(edges, freq_edges, residual[rows].T, cmap='RdBu_r',
                                            vmin=-scale, vmax=scale, shading='flat')
                fig.colorbar(mesh, ax=ax[0], label='Log residual [dex]', extend='both')
            ax[0].set(title='Window fit residual', ylabel=r'$f_{\mathrm{sc}}$ [Hz]', yscale='log')
            if not times.size or not freq.size:
                ax[0].set_ylim(.01, 10.)
            local = data.epsilon_timestep.values
            anisotropy = np.divide(1, local, out=np.full_like(local, np.nan), where=local > 0)
            ax[1].plot(times, anisotropy, '.', label='Per timestep')
            if epsilon > 0:
                ax[1].axhline(1 / epsilon, color='tab:orange', label='Window')
            elif epsilon == 0:
                ax[1].plot([], [], color='tab:orange', label='Window (∞)')
            if (local == 0).any():
                ax[1].plot([], [], '.', label=f'${_epsilon_math()}=0$ (∞, omitted)')
            ax[1].set(title='Wave-number anisotropy', ylabel=r'$k_\perp/|k_\parallel|$')
            if (local > 0).any() or epsilon > 0:
                ax[1].set_yscale('log')
            ax[2].plot(times, data.log_rmse_timestep, label='Per timestep')
            for model in MODELS:
                ax[2].plot(times, data.log_rmse_by_time.sel(model=model), label=f'Window {model}')
            ax[2].set(title='Fit error by timestep', ylabel='Log RMSE [dex]')
            ax[3].step(times, data.valid_bins_by_time, where='mid', label='After gate')
            ax[3].set(title='Candidate bins in window', ylabel='Bin count', ylim=(0, None))
            if 'spin_status' in data:
                ax[3].step(times, data.candidate_bins_before_spin_by_time, where='mid',
                           ls='--', label='Before gate')
                ax[3].set_title(f'Spin pass fraction {data.spin_pass_fraction.item():.1%}')
                secondary = ax[3].twinx()
                secondary.plot(times, data.spin_log_rmse, color='tab:purple', alpha=.65)
                secondary.axhline(data.attrs['spin_rmse_max'], color='tab:purple', ls=':')
                secondary.set_ylabel('Spin Log RMSE [dex]', color='tab:purple')
                if times.size:
                    rejected = ~data.spin_quality_mask.values
                    step = data.sampling_interval_sec.values
                    indices = np.flatnonzero(rejected)
                    breaks = np.flatnonzero((np.diff(indices) > 1) | (
                        np.diff(times[indices]) / np.timedelta64(1, 's') > 1.5 * step[indices[:-1]]
                    )) + 1
                    for run in np.split(indices, breaks):
                        if run.size:
                            left = times[run[0]] - pd.Timedelta(seconds=step[run[0]] / 2)
                            right = times[run[-1]] + pd.Timedelta(seconds=step[run[-1]] / 2)
                            for panel in ax[:4]:
                                panel.axvspan(left, right, color='tab:red', alpha=.12, zorder=0)
            x = data.corrected_x.values
            norm = data.observed_ratio / data.v_a_use
            ax[4].scatter(x[used], norm.values[used], s=8, alpha=.3, label='Observed')
            model = data.predicted_ratio.sel(model=MODELS[1]) / data.v_a_use
            ax[4].scatter(x[used], model.values[used], s=8, alpha=.3, label='Window model')
            ax[4].set(title='Corrected wave number and E/B', xlabel=r'$k_\perp\rho_i$',
                      ylabel=r'$(E/B)/v_{\mathrm{A}}^{\mathrm{use}}$')
            if np.isfinite(epsilon):
                ax[4].set(xscale='log', yscale='log')
            ax[5].plot(data.epsilon_trial, data.log_rmse_objective, label='Window')
            valid = np.flatnonzero(np.isfinite(local))
            if valid.size:
                nearest = valid[np.argmin(abs(times[valid] - np.datetime64(center)))]
                ax[5].plot(data.epsilon_trial, data.log_rmse_objective_timestep.isel(time=nearest),
                           label=f'CWT {pd.Timestamp(times[nearest]):%H:%M:%S.%f}'[:-3])
            if np.isfinite(epsilon):
                ax[5].axvline(epsilon, color='tab:orange', linestyle='--')
            ax[5].set(title='Objective function', xlabel=f'${_epsilon_math()}$', ylabel='Log RMSE [dex]')
            _set_epsilon_axis(ax[5], data.epsilon_trial.values)
            for panel, name, ylabel in [(ax[6], 'omega_over_omega_i', r'$\omega/\Omega_{\mathrm{i}}$'),
                                         (ax[7], 'xi_e', r'$\xi_e$')]:
                value = data[name].values
                visible = used & np.isfinite(x) & (x > 0) & np.isfinite(value) & (value > 0)
                panel.scatter(x[visible], value[visible], s=8, alpha=.3)
                limit = data[f'{name}_limit'].item()
                panel.axhline(limit, color='tab:orange', linestyle='--')
                fraction = data[f'{name}_pass_fraction'].item()
                panel.set(title=f'Diagnostic threshold pass fraction {fraction:.1%}',
                          xlabel=r'$k_\perp\rho_i$', ylabel=ylabel, yscale='log')
                if visible.any():
                    panel.set_xscale('log')
                else:
                    panel.set_ylim(limit / 10, limit * 10)
            for panel in ax[:4]:
                panel.xaxis.set_major_locator(mdates.AutoDateLocator())
                panel.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
                panel.set_xlim(center - pd.Timedelta(seconds=duration / 2),
                               center + pd.Timedelta(seconds=duration / 2))
                panel.set_xlabel('UTC')
            for panel in ax:
                _grid(panel)
                if panel.get_legend_handles_labels()[0]:
                    panel.legend()
            fig.savefig(png_file, dpi=150)
        finally:
            plt.close(fig)
    return (nc_file, png_file) if save_netcdf else (png_file,)


def save_spin_window_comparison(unfiltered, filtered, out_dir):
    """Compare two fits at the same window, including a fixed common-bin residual test."""
    import matplotlib.pyplot as plt

    unfiltered, filtered = xr.align(unfiltered, filtered, join='exact')
    common = unfiltered.candidate & filtered.candidate
    modes = xr.IndexVariable('spin_filter', ['off', 'on'])
    summary = xr.concat([
        xr.Dataset({
            'epsilon': d.epsilon_window,
            'anisotropy': d.k_perp_over_abs_k_parallel,
            'log_rmse': d.log_rmse,
            'log_rmse_common': np.sqrt((d.log_residual.where(common)**2).mean(('time', 'freq'))),
            'n_bins': d.candidate.sum(),
            'n_timesteps': d.candidate.any('freq').sum(),
            'wave_number_fraction': d.wave_number_fraction,
            'objective': d.log_rmse_objective,
        }) for d in (unfiltered, filtered)
    ], dim=modes)
    summary['n_common_bins'] = common.sum()
    center = pd.Timestamp(filtered.attrs['center_utc'])
    duration = filtered.attrs['window_seconds']
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f'spin_comparison_{center:%Y%m%d_%H%M%S}_{duration:g}s'
    nc = Path(f'{stem}.nc')
    png = Path(f'{stem}.png')
    summary.to_netcdf(nc)

    with plt.rc_context({'font.size': 15, 'axes.titlesize': 16, 'axes.labelsize': 15,
                         'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15}):
        fig, ax = plt.subplots(2, 2, figsize=(15, 10), layout='constrained')
        try:
            fig.suptitle(f'Arase | Spin-tone gate comparison | {center:%Y-%m-%d %H:%M:%S} UTC | {duration:g} s',
                         fontsize=19)
            for mode, data, color in zip(modes.values, (unfiltered, filtered), ('tab:blue', 'tab:orange')):
                label = f'Gate {mode}'
                ax[0, 0].plot(data.epsilon_trial, data.log_rmse_objective, color=color,
                              label=f'{label}, ${_epsilon_math()}={data.epsilon_window.item():.3g}$')
                fraction = data.wave_number_fraction.values
                inset = -.16 if mode == 'off' else .16
                ax[0, 1].bar(np.arange(len(WAVE_NUMBER_BANDS)) + inset, fraction, width=.32,
                             color=color, alpha=.7, label=label)
                residual = data.log_residual.sel(model=MODELS[1])
                for panel, selected in [(ax[1, 0], residual), (ax[1, 1], residual.where(common))]:
                    finite = selected.values[np.isfinite(selected.values)]
                    if finite.size:
                        values, counts = np.unique(finite, return_counts=True)
                        panel.step(values, np.cumsum(counts) / counts.sum(), where='post',
                                   color=color, label=label)
            ax[0, 0].set(xlabel=f'${_epsilon_math()}$', ylabel='Log RMSE [dex]', title='Objective on each fit set')
            _set_epsilon_axis(ax[0, 0], filtered.epsilon_trial.values)
            ax[0, 1].set_xticks(np.arange(len(WAVE_NUMBER_BANDS)), WAVE_NUMBER_BANDS)
            ax[0, 1].set(ylabel='Bin fraction', title=r'Corrected $x=k_\perp\rho_i$')
            for panel, title in [(ax[1, 0], 'Residuals on each fit set'),
                                 (ax[1, 1], f'Residuals on common bins (N={summary.n_common_bins.item()})')]:
                panel.set(xlabel='Doppler log residual [dex]', ylabel='Cumulative fraction', title=title)
            for panel in ax.flat:
                _grid(panel)
                if panel.get_legend_handles_labels()[0]:
                    panel.legend()
            fig.savefig(png, dpi=150)
        finally:
            plt.close(fig)
    return summary, (nc, png)

"""Window-streamed diagnostics for the implicit Doppler Jacobian."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import xarray as xr

from . import arase_daw_fit as daw
from . import arase_daw_spectral as spectral
from .arase_daw_products import save_dataset

METHODS = ('taylor', 'fixed', 'total', 'numerical')
SELECTIONS = ('daw_used', 'all_valid', 'eb_matched')
RATIOS = ('fixed_over_taylor', 'total_over_fixed', 'numerical_over_total')
SLOPE_METHODS = ('frequency', *METHODS)
PERCENTILES = (10, 25, 50, 75, 90)
DENOMINATOR_RTOL = spectral.JACOBIAN_RTOL


def phase_derivative_term(regime, x, y, tau, beta):
    """Evaluate F and F + k dF/dk at fixed plasma state, with x=k rho_i and y=k d_e."""
    x, y, tau, beta = np.broadcast_arrays(x, y, tau, beta)
    phase = daw.phase_and_eb(regime, x, y, tau, beta)[0]
    if regime == daw.LOW:
        gradient = phase + ((1 + tau) / 2) * x**2 / phase
    elif regime == daw.HIGH:
        gradient = 2 * phase
    else:  # IAW, checked by phase_and_eb
        gradient = phase * (x**2 / (2 + x**2) + 1 / (1 + y**2))
    return phase, gradient


def speed_derivative(freq, speed, used, cusp_edges=None):
    """Differentiate the absolute projected speed on native adjacent bins before fold cuts."""
    speed = np.asarray(speed, float)
    valid = used & np.isfinite(speed) & (speed > 0)
    adjacent = valid[:, :-1] & valid[:, 1:]
    cusp_edges = np.zeros_like(adjacent) if cusp_edges is None else cusp_edges & adjacent
    h = np.diff(np.asarray(freq, float))
    slope = np.divide(np.diff(speed, axis=1), h, out=np.full(adjacent.shape, np.nan), where=adjacent & ~cusp_edges)
    before = np.pad(slope, ((0, 0), (1, 0)), constant_values=np.nan)
    after = np.pad(slope, ((0, 0), (0, 1)), constant_values=np.nan)
    h_prev = np.r_[np.nan, h]
    h_next = np.r_[h, np.nan]
    central = (h_next * before + h_prev * after) / (h_prev + h_next)
    derivative = np.where(np.isfinite(before) & np.isfinite(after), central,
                          np.where(np.isfinite(before), before, after))
    cusp = np.pad(cusp_edges, ((0, 0), (1, 0))) | np.pad(cusp_edges, ((0, 0), (0, 1)))
    return np.where(valid & ~cusp, derivative, np.nan), cusp


def _projection_cusps(source, time, freq, state):
    x, y = (source[name].sel(time=time, freq=freq).transpose('time', 'freq').values
            for name in ('svd_kperp_hat_x_FAC', 'svd_kperp_hat_y_FAC'))
    motion = state.sel(time=time)
    signed = motion.sys_velocity_x.values[:, None] * x + motion.sys_velocity_y.values[:, None] * y
    dot = x[:, :-1] * x[:, 1:] + y[:, :-1] * y[:, 1:]
    # Align each pair of axial directions locally to remove the arbitrary 180 degree sign change.
    aligned_next = np.where(dot < 0, -signed[:, 1:], signed[:, 1:])
    return (signed[:, :-1] == 0) | (aligned_next == 0) | (
        np.signbit(signed[:, :-1]) != np.signbit(aligned_next)
    )


def compare_window(detail, sources, state, config, prepared):
    """Return a self-contained diagnostic dataset from the existing corrected wave numbers."""
    values, _, _, _, jac, fold, unstable = prepared
    used = detail.used.values
    k = detail.k_perp_fit.values
    speed = detail.projected_flow_kms.values.astype(float) * 1e3
    derivative = np.full_like(k, np.nan)
    cusp = np.zeros_like(used)
    edge_dv = np.full_like(k, np.nan)
    edge_fold = np.zeros_like(used)
    for source in sources:
        time = detail.get_index('time').intersection(source.get_index('time'))
        freq = detail.get_index('freq').intersection(source.get_index('freq'))
        if time.empty or freq.empty:
            continue
        index = np.ix_(detail.get_index('time').get_indexer(time), detail.get_index('freq').get_indexer(freq))
        cusp_edges = _projection_cusps(source, time, freq, state)
        local_k, local_speed, local_used = k[index], speed[index], used[index]
        derivative[index], cusp[index] = speed_derivative(freq, local_speed, local_used, cusp_edges)
        adjacent = local_used[:, :-1] & local_used[:, 1:]
        lower_edge = np.ix_(index[0].ravel(), index[1].ravel()[:-1])
        secant = (local_k[:, :-1] + local_k[:, 1:]) / (4 * np.pi) * np.diff(local_speed, axis=1) / np.diff(freq)
        edge_dv[lower_edge] = np.where(adjacent, secant, np.nan)
        edge_fold[lower_edge] = adjacent & (np.diff(local_k, axis=1)
                                < -spectral.JACOBIAN_RTOL * np.maximum(local_k[:, :-1], local_k[:, 1:]))

    rhoi, de = detail.rho_i_m.values, detail.d_e_m.values
    lengths = np.stack([rhoi, de])
    tau = (detail.temp_electron_eV / detail.temp_ion_eV).values
    beta = (detail.beta_i + detail.beta_e).values
    code = detail.regime_at_time.values
    phase_term = np.full_like(k, np.nan)
    for regime in daw.MODEL_ORDER:
        select = code == regime
        _, phase_term[select] = phase_derivative_term(
            regime, detail.corrected_x.values[select], detail.corrected_y.values[select],
            tau[select, None], beta[select, None],
        )

    dva = k * derivative / (2 * np.pi)
    denominator = 1 - dva
    small = np.abs(denominator) <= DENOMINATOR_RTOL * np.maximum(1., np.abs(dva))
    taylor = speed / (2 * np.pi)
    fixed = (speed + detail.attrs['epsilon_fit'] * detail.v_a_use.values[:, None] * 1e3 * phase_term) / (2 * np.pi)
    total = np.divide(fixed, denominator, out=np.full_like(k, np.nan), where=(denominator > 0) & ~small)
    numerical = jac['rho_i'] * rhoi[:, None]
    physical = np.stack([taylor, fixed, total, numerical])
    lengths_valid = (np.isfinite(lengths) & (lengths > 0)).all(axis=0)
    normalized = physical[:, None] / lengths[None, :, :, None]
    valid = used & lengths_valid[:, None] & (np.isfinite(normalized) & (normalized > 0)).all(axis=1)
    physical = np.where(valid, physical, np.nan)
    common = valid.all(axis=0)
    kinetic, matched, _ = spectral.spectral_selection(detail, config)
    dims = ('time', 'freq')
    dataset = xr.Dataset({
        'regime_at_time': detail.regime_at_time,
        'time_support_sec': detail.time_support_sec,
        'reference_length_m': (('normalization', 'time'), lengths, {'units': 'm'}),
        'wave_number': (dims, k, {'units': 'm^-1', 'definition': "Doppler-corrected |k_x'|"}),
        'projected_speed': (dims, np.where(used, speed, np.nan), {'units': 'm s^-1'}),
        'projected_speed_derivative': (dims, derivative, {
            'units': 'm s^-1 Hz^-1', 'definition': 'Native-frequency derivative prior to numerical fold rejection',
        }),
        'D_V': (dims, dva, {'units': '1'}),
        'one_minus_D_V': (dims, denominator, {'units': '1'}),
        'near_singular': (dims, small),
        'nonpositive_denominator': (dims, denominator <= 0),
        'projection_cusp': (dims, cusp),
        'edge_D_V': (dims, edge_dv, {'units': '1', 'definition': 'Midpoint wave number times the adjacent speed secant / (2 pi); indexed by the lower native frequency'}),
        'edge_fold': (dims, edge_fold, {'definition': 'Numerical fold edge indexed by the lower native frequency'}),
        'jacobian': (('method', *dims), physical, {
            'units': 'Hz m', 'definition': 'Divide by reference_length_m to obtain the normalized Jacobian in Hz',
        }),
        'jacobian_valid': (('method', *dims), valid),
        'common_valid': (dims, common),
        'fold': (dims, fold),
        'unstable': (dims, unstable),
        'used': (dims, used),
        'kinetic_mask': (dims, kinetic),
        'eb_matched_mask': (dims, kinetic & matched),
        'doppler_relative_residual': detail.doppler_relative_residual,
        'frequency_density': (('component', *dims), np.stack([np.where(used, v, np.nan) for v in values.values()]), {
            'definition': 'Spectral regression inputs in native frequency-density units; uses absolute Poynting flux',
        }),
        'frequency_density_units': ('component', [
            '(mV/m)^2 Hz^-1', 'nT^2 Hz^-1',
            'mW m^-2 nT^-1 Hz^-1' if config.normalize_flux_b0 else 'mW m^-2 Hz^-1',
        ]),
    }, coords={
        'time': detail.time, 'freq': detail.freq, 'method': list(METHODS),
        'normalization': list(spectral.AXES['normalization']), 'component': list(spectral.AXES['component']),
    }, attrs={
        'window_start': detail.attrs['window_start'], 'window_end': detail.attrs['window_end'],
        'epsilon_fit': detail.attrs['epsilon_fit'],
        'spectral_config': json.dumps(asdict(config)),
        'denominator_rtol': DENOMINATOR_RTOL,
        'method': 'Fixed plasma and epsilon; differentiate absolute SVD-projected speed on each native CWT grid',
        'scope': 'Diagnostic comparison; primary spectral fits retain the existing numerical Jacobian',
    })
    dataset.freq.attrs['units'] = 'Hz'
    dataset.time_support_sec.attrs['units'] = 's'
    return dataset


def _coverage(mask, widths, duration):
    return widths[mask.any(axis=1)].sum() / duration


def _regression(wave, density, jacobian, mask, minimum):
    out = np.full((len(SLOPE_METHODS), len(spectral.FIT_VALUES)), np.nan)
    mask = mask & np.isfinite(density) & (density > 0) & np.isfinite(wave) & (wave > 0)
    count = int(mask.sum())
    expected = np.full(len(METHODS), np.nan)
    if count >= minimum:
        x, log_density = np.log10(wave[mask]), np.log10(density[mask])
        log_j = np.log10(jacobian[:, mask])
        dx = x - x.mean()
        variance_sum = dx @ dx
        if variance_sum > 0:
            expected = -(log_j - log_j.mean(axis=1, keepdims=True)) @ dx / variance_sum
        for i, y in enumerate([log_density, *(log_density + log_j)]):
            moments, origin = spectral._block_moments(x, y, np.zeros(count, int), 1)
            out[i] = spectral._linear_fit(moments[0], origin, minimum)
    return out, count, expected


def summarize_window(bins, duration, min_bins):
    """Compare ratios and regress each method on identical support within a component."""
    physical = bins.jacobian.values
    common = bins.common_valid.values
    widths = bins.time_support_sec.values
    lengths = bins.reference_length_m.values
    counts = np.zeros(len(SELECTIONS), dtype=int)
    coverage = np.zeros(len(SELECTIONS))
    ratio_quantiles = np.full((len(SELECTIONS), len(RATIOS), len(PERCENTILES)), np.nan)
    dimensions = (len(SELECTIONS), *bins.frequency_density.shape[:1], lengths.shape[0])
    common_counts = np.zeros(dimensions, dtype=int)
    fits = np.full((*dimensions, len(SLOPE_METHODS), len(spectral.FIT_VALUES)), np.nan)
    expected_delta = np.full((*dimensions, len(METHODS)), np.nan)
    for i, name in enumerate(('used', 'kinetic_mask', 'eb_matched_mask')):
        mask = common & bins[name].values
        counts[i] = mask.sum()
        coverage[i] = _coverage(mask, widths, duration)
        if not counts[i]:
            continue
        ratios = physical[1:, mask] / physical[:-1, mask]
        ratio_quantiles[i] = np.percentile(ratios, PERCENTILES, axis=1).T
        for c, density in enumerate(bins.frequency_density.values):
            for n, length in enumerate(lengths):
                fits[i, c, n], common_counts[i, c, n], expected_delta[i, c, n] = _regression(
                    bins.wave_number.values * length[:, None], density, physical / length[None, :, None], mask, min_bins,
                )

    # Compare the upper tail before requiring a positive theoretical denominator.
    numeric = physical[-1]
    finite = np.isfinite(numeric)
    tail = finite & (numeric >= np.percentile(numeric[finite], 99)) if finite.any() else finite
    dva = bins.D_V.values
    fold = bins.fold.values
    tail_dv = dva[tail & np.isfinite(dva)]
    finite_residual = bins.doppler_relative_residual.values
    finite_residual = finite_residual[np.isfinite(finite_residual)]
    stats = xr.Dataset({
        'ratio_quantile': (('selection', 'ratio', 'percentile'), ratio_quantiles, {'units': '1'}),
        'ratio_n_bins': ('selection', counts),
        'ratio_coverage': ('selection', coverage, {'units': '1'}),
        'slope_n_bins': (('selection', 'component', 'normalization'), common_counts),
        **{name: (('selection', 'component', 'normalization', 'slope_method'), fits[..., v])
           for v, name in enumerate(spectral.FIT_VALUES[:4])},
        'X0': (('selection', 'component', 'normalization', 'slope_method'), 10**fits[..., 0], {
            'definition': 'Fitted amplitude at normalized wave number one; units depend on component and slope method',
        }),
        'numerical_upper_tail_n_bins': int(tail.sum()),
        'numerical_upper_tail_D_V_n_bins': len(tail_dv),
        'numerical_upper_tail_D_V_median': np.median(tail_dv) if tail_dv.size else np.nan,
        'numerical_upper_tail_near_D_V_one_fraction': np.mean(np.abs(1 - tail_dv) <= .1) if tail_dv.size else np.nan,
        'fold_with_finite_D_V_n_bins': int((fold & np.isfinite(dva)).sum()),
        'fold_with_D_V_ge_one_n_bins': int((fold & (dva >= 1)).sum()),
        'n_fold_edges': int(bins.edge_fold.values.sum()),
        'n_fold_edges_D_V_ge_one': int((bins.edge_fold.values & (bins.edge_D_V.values >= 1)).sum()),
        'max_abs_doppler_relative_residual': float(np.max(np.abs(finite_residual))) if finite_residual.size else np.nan,
    }, coords={
        'selection': list(SELECTIONS), 'ratio': list(RATIOS), 'percentile': list(PERCENTILES),
        'component': bins.component, 'normalization': bins.normalization, 'slope_method': list(SLOPE_METHODS),
    }, attrs={'upper_tail_definition': 'Top 1% of finite physical numerical Jacobian within each window; near D_V=1 means |1-D_V| <= 0.1'})
    stats['expected_delta_kappa_from_log_jacobian'] = (
        ('selection', 'component', 'normalization', 'jacobian_method'), expected_delta,
        {'definition': '-Cov(log10 normalized wave number, log10 Jacobian) / Var(log10 normalized wave number)'})
    stats = stats.assign_coords(jacobian_method=list(METHODS))
    kappa = stats.kappa
    measured = kappa.sel(slope_method=list(METHODS)).rename(slope_method='jacobian_method')
    stats['delta_kappa_ols_closure'] = (measured - kappa.sel(slope_method='frequency', drop=True)
                                        - stats.expected_delta_kappa_from_log_jacobian)
    stats.delta_kappa_ols_closure.attrs['definition'] = (
        'Measured converted-minus-native slope change minus the covariance prediction on the same bins')
    for label, numerator, denominator in (
        ('dispersion', 'fixed', 'taylor'), ('direction', 'total', 'fixed'), ('numerical_method', 'numerical', 'total'),
    ):
        stats[f'delta_kappa_{label}'] = kappa.sel(slope_method=numerator, drop=True) - kappa.sel(slope_method=denominator, drop=True)
    return stats


class JacobianComparison:
    """Save one detected window at a time and retain only its summary in memory."""

    def __init__(self, directory, *, save_bins=True, plot_directory=None, wants_plot=None, defer_plot=None):
        self.directory = Path(directory)
        self.save_bins = save_bins
        self.plot_directory = plot_directory
        self.wants_plot = wants_plot
        self.defer_plot = defer_plot
        self.summaries = []

    def __call__(self, center, detail, sources, state, config, prepared, decision):
        bins = compare_window(detail, sources, state, config, prepared)
        summary = summarize_window(bins, decision.window_duration_sec.item(), config.min_bins)
        window_id = np.datetime_as_string(decision.window_start.values, unit='ns').replace('-', '').replace(':', '')
        path = None
        for name in ('window_start', 'window_end', 'window_data_end'):
            bins.attrs[name] = np.datetime_as_string(decision[name].values, unit='ns')
            summary[name] = decision[name]
        bins.attrs.update(window_id=window_id, window_center=center.isoformat(),
                          window_duration_sec=decision.window_duration_sec.item())
        summary['window_id'] = window_id
        summary['epsilon_fit'] = detail.attrs['epsilon_fit']
        summary['window_duration_sec'] = decision.window_duration_sec
        if self.save_bins:
            folder = self.directory / 'jacobian_diagnostics'
            folder.mkdir(parents=True, exist_ok=True)
            path = save_dataset(bins, folder / f'jacobian_{window_id}.nc')
        summary['diagnostic_file'] = str(path.relative_to(self.directory)) if path is not None else ''
        self.summaries.append(summary.expand_dims(window_center=[center.to_datetime64()]))
        if self.wants_plot is not None and self.wants_plot(center, True):
            from .arase_jacobian_plots import save_window
            from .arase_daw_products import window_directory

            folder = window_directory(self.plot_directory, decision.window_start.values, decision.window_duration_sec.item())
            args = (path if path is not None else bins, folder)
            if self.defer_plot is None:
                save_window(*args)
            else:
                self.defer_plot(save_window, *args)

    def save_summary(self):
        summary = (xr.concat(self.summaries, dim='window_center') if self.summaries
                   else xr.Dataset(coords={'window_center': np.empty(0, dtype='datetime64[ns]')}))
        summary.attrs['scope'] = 'All detected DAW windows, independent of detailed figure selection'
        summary.attrs['bin_archives_enabled'] = int(self.save_bins)
        self.directory.mkdir(parents=True, exist_ok=True)
        save_dataset(summary, self.directory / 'jacobian_summary.nc')
        return summary

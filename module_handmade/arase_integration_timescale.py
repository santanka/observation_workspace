"""Transit times and reference-scale Taylor cycle counts for Arase."""

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogLocator, SymmetricalLogLocator
from scipy.constants import electron_mass, elementary_charge, mu_0, proton_mass

from .arase_alfven_fit import COI_VARS, _align_plasma_time, _inside_coi, _log_norm, _positive
from .arase_daw_fit import _initial_daw_scale_mask, _plasma_regime, _sample_support
from .kaw_wavelet_plots import F_SC_LABEL, _cell_edges, _grid, _save
from .wavelet_quality import SVD_LIMITS, saved_limit

_PARAMETERS = ('proton_cycl_freq_Hz', 'ion_mass_kg', 'temp_ion_eV',
               'temp_electron_eV', 'number_density_HFA_cc')
_BETAS = {'ion_plasma_beta_HFA': 'beta_i_obs', 'electron_plasma_beta_HFA': 'beta_e_obs'}
_VELOCITIES = ('sys_velocity_x', 'sys_velocity_y', 'sys_velocity_z', 'ion_thermal_speed')
_SVD = ('svd_kperp_hat_x_FAC', 'svd_kperp_hat_y_FAC', 'svd_valid_mask', 'svd_anisotropy', *COI_VARS)
_REFERENCES = xr.IndexVariable('reference_wavenumber', [1, 3], attrs={
    'units': '1', 'definition': "Reference |k_x'| times the corresponding spatial scale",
})
_SCALES = {
    'rho_i': 'Ion gyroradius using the local mean ion mass',
    'd_e': 'Electron inertial length using HFA electron density',
    'rho_e': 'Electron gyroradius from the DAW temperature and mass ratio',
    'iaw_scale': 'Maximum of the ion gyroradius and electron inertial length',
}
_SPEEDS = {
    'sys': 'Magnitude of the FAC relative velocity V_i - V_sc',
    'perp': 'Magnitude of the FAC transverse relative velocity V_i - V_sc',
    'x_prime': "Absolute projection of the transverse relative velocity onto the magnetic SVD x' axis",
}
_QUANTILES = {'min': 0., 'p25': .25, 'median': .5, 'p75': .75, 'max': 1.}
_WINDOW_SCALES = ('rho_i', 'd_e', 'iaw_scale')
_PLOT_SCALES = {
    'rho_i': (r'\rho_{\mathrm{i}}', '', ''),
    'd_e': (r'd_{\mathrm{e}}', r' · $d_{\mathrm{e}}$', '_de'),
    'iaw_scale': (r'\ell', r' · IAW $\ell=\max(\rho_{\mathrm{i}},d_{\mathrm{e}})$', '_iaw'),
}
_SELECTIONS = {'': 'All valid SVD bins', '_daw_scale': 'DAW-scale candidate bins'}


def _with_definition(data, units, definition, **attrs):
    data.attrs = dict(units=units, definition=definition, **attrs)
    return data


def _crossing_attrs(scale, direction):
    return dict(spatial_scale=scale, relative_velocity=_SPEEDS[direction])


def _segment_diagnostics(spec, parameter, velocity, cadence, source_id, min_anisotropy,
                         electron_mass_kg, proton_mass_kg, scale_options):
    state = _align_plasma_time(parameter, spec.time, cadence)
    motion = _align_plasma_time(velocity, spec.time, cadence)
    mi = _positive(state.ion_mass_kg)
    ti, te = (_positive(state[name]) for name in ('temp_ion_eV', 'temp_electron_eV'))
    f_ci = _positive(state.proton_cycl_freq_Hz) * proton_mass_kg / mi
    rho_i = _positive(motion.ion_thermal_speed / (2 * np.pi * f_ci))
    d_e = np.sqrt(electron_mass_kg / (mu_0 * _positive(state.number_density_HFA_cc) * 1e6 * elementary_charge**2))
    rho_e = rho_i * np.sqrt(te * electron_mass_kg / (ti * mi))
    scales = dict(rho_i=rho_i, d_e=d_e, rho_e=rho_e, iaw_scale=np.maximum(rho_i, d_e))

    vx, vy, vz = (motion[name].where(np.isfinite(motion[name])) for name in _VELOCITIES[:3])
    transverse = np.hypot(vx, vy)
    # Same projection and operand order as arase_kaw_fit._window_inputs.
    projected = abs(vx * spec.svd_kperp_hat_x_FAC + vy * spec.svd_kperp_hat_y_FAC)
    geometry = spec.svd_valid_mask.fillna(False).astype(bool) & _inside_coi(spec)
    if min_anisotropy is not None:
        geometry &= spec.svd_anisotropy >= min_anisotropy
    speeds = dict(sys=np.hypot(transverse, vz), perp=transverse, x_prime=projected.where(geometry))

    result = xr.Dataset({
        'sampling_interval_sec': _with_definition(xr.full_like(vx, cadence), 's', 'Nominal CWT cadence'),
        'cwt_segment': _with_definition(xr.full_like(vx, source_id, dtype='int32'), '1', 'Input CWT segment index'),
        'svd_quality_mask': _with_definition(geometry, '1', 'SVD geometry, magnetic anisotropy and pair COI'),
        **{name + '_m': _with_definition(_positive(values), 'm', _SCALES[name])
           for name, values in scales.items()},
        **{f'v_sys_{name}_ms' if name != 'sys' else 'v_sys_ms':
           _with_definition(values, 'm/s', _SPEEDS[name]) for name, values in speeds.items()},
    })
    if scale_options is not None:
        regime = xr.DataArray(
            _plasma_regime(state.rename(_BETAS), dict(scale_options, electron_mass_kg=electron_mass_kg)),
            dims='time', coords={'time': spec.time},
        )
        xt = (_positive(motion.ion_thermal_speed) / _positive(speeds['x_prime'])) * (spec.freq / f_ci)
        zt = np.maximum(xt, xt * (d_e / rho_i))
        within = _initial_daw_scale_mask(regime, xt, zt, rho_i, rho_e, d_e, scale_options)
        result['daw_scale_candidate_mask'] = _with_definition(
            geometry & np.isfinite(xt) & within, '1',
            'SVD and pair COI quality with valid plasma scales and initial model-specific Taylor wave-number bounds',
        )
    for scale in _WINDOW_SCALES:
        length = result[f'{scale}_m']
        for direction, values in speeds.items():
            suffix = f'{scale}_{direction}'
            provenance = _crossing_attrs(scale, direction)
            tau = _positive(length / _positive(values))
            result[f'transit_time_{suffix}'] = _with_definition(
                tau, 's', 'Spatial scale divided by speed', **provenance,
            )
            if direction != 'sys':
                periods = tau * (2 * np.pi / xr.DataArray(_REFERENCES))
                result[f'taylor_period_{suffix}'] = _with_definition(
                    periods, 's', '2 pi times transit time divided by reference normalized wave number', **provenance,
                )
    return result.transpose('time', 'freq', 'reference_wavenumber', missing_dims='ignore')


def _integrate(rate, widths, duration):
    valid = np.isfinite(rate) & (widths > 0)
    support = widths.where(valid, 0.).sum('time')
    total = (rate.where(valid) * widths).sum('time', skipna=True, min_count=1)
    return total, (support / duration).clip(0., 1.)


def _store_crossing(result, suffix, rate, widths, duration_sec, scale, direction):
    provenance = _crossing_attrs(scale, direction)
    distance, coverage = _integrate(rate, widths, duration_sec)
    result[f'integration_distance_{suffix}'] = _with_definition(
        distance, '1', 'Integral of speed divided by the spatial scale over valid support', **provenance,
    )
    result[f'integration_coverage_{suffix}'] = _with_definition(
        coverage, '1', 'Valid sample support divided by the nominal window duration', **provenance,
    )
    cycles = distance * (xr.DataArray(_REFERENCES) / (2 * np.pi))
    result[f'integration_cycles_{suffix}'] = _with_definition(
        cycles, '1', 'Normalized accumulated distance times reference wave number divided by 2 pi', **provenance,
    )


def _quantiles(values, dim):
    if values.sizes[dim]:
        return values.quantile(list(_QUANTILES.values()), dim=dim, skipna=True)
    return xr.full_like(values.sum(dim), np.nan).expand_dims(quantile=list(_QUANTILES.values()))


def _summarize_frequency(windows, suffix, scale, direction, selection):
    coverage = windows[f'integration_coverage_{suffix}']
    valid = coverage > 0
    provenance = dict(_crossing_attrs(scale, direction), selection=_SELECTIONS[selection])
    windows[f'integration_n_freq_{suffix}'] = _with_definition(
        valid.sum('freq'), '1', 'Number of frequency bins with positive valid support', **provenance,
    )
    valid_windows = windows.window_center.where(valid.any('freq'), drop=True)
    for field in ('cycles', 'distance', 'coverage'):
        name = f'integration_{field}_{suffix}'
        values = windows[name].where(valid).sel(window_center=valid_windows)
        stats = _quantiles(values, 'freq').reindex(window_center=windows.window_center)
        for stat, q in _QUANTILES.items():
            windows[f'{name}_{stat}'] = _with_definition(
                stats.sel(quantile=q, drop=True), '1', f'{stat} over frequency bins with positive valid support',
                **provenance,
            )


def summarize_windows(diagnostics, start, end, *, duration_sec, step_sec):
    """Integrate saved native diagnostics over a configurable set of DAW-style windows."""
    start, end = pd.to_datetime([start, end], utc=True).tz_localize(None)
    duration, step = pd.to_timedelta([duration_sec, step_sec], unit='s')
    if (pd.isna(duration) or pd.isna(step) or min(duration, step) <= pd.Timedelta(0) or start >= end):
        raise ValueError('Integration diagnostics require a positive range, window duration and step')
    times = diagnostics.get_index('time')
    diagnostics = diagnostics.isel(time=(times >= start) & (times < end))
    # Build once on the same interval for every duration. Splitting a sample's
    # support at analysis-window boundaries makes nested windows additive.
    left, right = _sample_support(diagnostics.time.values, diagnostics.sampling_interval_sec.values,
                                  start.to_datetime64(), end.to_datetime64())
    have_candidate = 'daw_scale_candidate_mask' in diagnostics
    results = []
    for begin in pd.date_range(start, end, freq=step, inclusive='left'):
        nominal_end = begin + duration
        stop = min(nominal_end, end)
        lower = (begin - start).value * 1e-9
        upper = (stop - start).value * 1e-9
        indices = np.flatnonzero((right > lower) & (left < upper))
        piece = diagnostics.isel(time=indices)
        widths = xr.DataArray(
            np.minimum(right[indices], upper) - np.maximum(left[indices], lower),
            dims='time', coords={'time': piece.time},
        )
        result = xr.Dataset({
            'window_start': begin.to_datetime64(), 'window_end': nominal_end.to_datetime64(),
            'window_data_end': stop.to_datetime64(),
        })
        for scale in _WINDOW_SCALES:
            length = piece[f'{scale}_m']
            perp = piece.v_sys_perp_ms / length
            projected = piece.v_sys_x_prime_ms / length
            _store_crossing(result, f'{scale}_perp', perp, widths, duration_sec, scale, 'perp')
            valid = np.isfinite(projected) & np.isfinite(perp)
            for selection in ('', '_daw_scale') if have_candidate else ('',):
                mask = valid & piece.daw_scale_candidate_mask if selection else valid
                for direction, name, rate in (
                    ('x_prime', 'x_prime', projected), ('perp', 'perp_matched', perp),
                ):
                    suffix = f'{scale}_{name}{selection}'
                    _store_crossing(result, suffix, rate.where(mask), widths, duration_sec, scale, direction)
                    for field in ('distance', 'coverage', 'cycles'):
                        result[f'integration_{field}_{suffix}'].attrs.update(
                            selection=_SELECTIONS[selection], temporal_support='Matched valid projected bins',
                        )
        results.append(result.expand_dims(window_center=[(begin + duration / 2).to_datetime64()]))
    windows = xr.concat(results, dim='window_center')
    for scale in _WINDOW_SCALES:
        for selection in ('', '_daw_scale') if have_candidate else ('',):
            _summarize_frequency(windows, f'{scale}_x_prime{selection}', scale, 'x_prime', selection)
            _summarize_frequency(windows, f'{scale}_perp_matched{selection}', scale, 'perp', selection)
        # Preserve the primary summary field used by existing readers.
        windows[f'integration_n_freq_{scale}'] = windows[f'integration_n_freq_{scale}_x_prime']
    for key, label in [('window_start', 'Inclusive UTC window start'),
                       ('window_end', 'Exclusive nominal UTC window end'),
                       ('window_data_end', 'Exclusive UTC end clipped to the analysis interval'),
                       ('window_center', 'UTC midpoint of the nominal window')]:
        windows[key].attrs.update(definition=label, time_standard='UTC')
    windows.attrs.update(
        diagnostics.attrs, analysis_start_utc=start.isoformat(), analysis_end_utc=end.isoformat(),
        window_duration_sec=float(duration_sec), window_step_sec=float(step_sec),
        integration_method='Sum of rates times DAW midpoint- and cadence-limited support; shared edges clipped to each window',
        coverage_policy='Valid support / nominal window duration; no extrapolation or coverage correction',
        frequency_summary_mask='Equal frequency-bin weight; bins with positive valid support only',
    )
    windows['integration_transit_guide_seconds'] = _with_definition(
        xr.DataArray(duration_sec / (2 * np.pi * _REFERENCES.values), dims='guide_cycle_count',
                     coords={'guide_cycle_count': _REFERENCES.values}),
        's', "Transit time for the guide number of Taylor cycles at |k_x'| times the reference length equal to 1",
    )
    return windows


def compute(segments, parameter, velocity, start, end, *, duration_sec, step_sec,
            min_freq_hz=1e-2, min_anisotropy=None, electron_mass_kg=electron_mass, proton_mass_kg=proton_mass,
            scale_options=None):
    """Build native CWT-time diagnostics from saved SVD and smoothed plasma inputs."""
    start, end = pd.to_datetime([start, end], utc=True).tz_localize(None)
    if not np.isfinite(min_freq_hz) or min_freq_hz <= 0:
        raise ValueError('The integration diagnostic frequency floor must be positive and finite')
    parameter = parameter[list(_PARAMETERS) + (list(_BETAS) if scale_options is not None else [])]
    parameter = parameter.sortby('time').drop_duplicates('time')
    motion_metadata = velocity.attrs
    velocity = velocity[list(_VELOCITIES)].sortby('time').drop_duplicates('time')
    parts, thresholds = [], []
    for source_id, source in enumerate(segments):
        times = source.get_index('time')
        spec = source[list(_SVD)].sel(time=times[(times >= start) & (times < end)]).sortby('freq')
        if not spec.sizes['time']:
            continue
        spec = spec.sel(freq=slice(min_freq_hz, None)).load()
        cadence = float(source.attrs['sampling_interval_sec'])
        if not np.isfinite(cadence) or cadence <= 0:
            raise ValueError('Integration diagnostics require a positive CWT cadence')
        parts.append(_segment_diagnostics(spec, parameter, velocity, cadence, source_id,
                                          min_anisotropy, electron_mass_kg, proton_mass_kg, scale_options))
        thresholds.append({name: saved_limit(source.attrs, name) for name in SVD_LIMITS})
    if not parts:
        empty = xr.Dataset(
            {name: (('time', 'freq'), np.empty((0, 0))) for name in _SVD},
            coords={'time': np.empty(0, dtype='datetime64[ns]'), 'freq': np.empty(0)},
        )
        parts.append(_segment_diagnostics(empty, parameter, velocity, 1., 0,
                                          min_anisotropy, electron_mass_kg, proton_mass_kg, scale_options))
    data = xr.concat(parts, dim='time', join='outer',
                     fill_value={'svd_quality_mask': False, 'daw_scale_candidate_mask': False}).sortby('time')
    if not data.get_index('time').is_unique:
        raise ValueError('Overlapping CWT segments contain duplicate integration timestamps')
    _with_definition(data.freq, 'Hz', 'Native spacecraft-frame CWT frequency')
    data.attrs.update(
        analysis_start_utc=start.isoformat(), analysis_end_utc=end.isoformat(),
        window_duration_sec=float(duration_sec), window_step_sec=float(step_sec),
        frequency_min_hz=float(min_freq_hz),
        frequency_max_hz=float(data.freq.max()) if data.sizes['freq'] else np.nan,
        frequency_selection='Native CWT axis at or above frequency_min_hz; no resampling of frequencies',
        svd_quality='Saved SVD validity (including reconstruction limits), additional anisotropy cutoff and pair COI',
        svd_quality_by_segment=json.dumps(thresholds),
        min_anisotropy=np.nan if min_anisotropy is None else float(min_anisotropy),
        relative_velocity='Existing smoothed FAC V_i - V_sc',
        magnetic_field_definition='Magnitude of the running-mean magnetic field vector',
        magnetic_background_sec=parameter.attrs.get('magnetic_background_sec', np.nan),
        plasma_moment_smoothing_sec=parameter.attrs.get('smoothing_sec', np.nan),
        system_velocity_smoothing_sec=motion_metadata.get('system_velocity_smoothing_sec', np.nan),
        plasma_time_alignment='Existing DAW gap-limited interpolation onto native CWT timestamps',
        missing_policy='Invalid values remain NaN; valid zero speed yields zero rate and undefined times/periods',
        diagnostic_scope='Reference Taylor scales; independent of AW or DAW fit, coherence, spin-tone and E/B agreement',
    )
    if scale_options is not None:
        data.attrs['daw_scale_settings'] = json.dumps(scale_options)
    windows = summarize_windows(data, start, end, duration_sec=duration_sec, step_sec=step_sec)
    return data, windows


def compare_durations(diagnostics, start, end, durations_sec, *, primary=None):
    """Return the individual schedules and a single no-padding comparison product."""
    durations = tuple(sorted({float(duration) for duration in durations_sec}))
    if not durations or not np.isfinite(durations).all() or durations[0] <= 0:
        raise ValueError('Provide at least one finite positive assessment duration')
    by_duration = {}
    for duration in durations:
        if primary is not None and primary.attrs['window_duration_sec'] == primary.attrs['window_step_sec'] == duration:
            by_duration[duration] = primary
        else:
            by_duration[duration] = summarize_windows(diagnostics, start, end, duration_sec=duration, step_sec=duration)

    # Store a row per real window. Equal centers from different durations stay separate.
    rows, duration_stats = [], []
    cycle_guides = xr.IndexVariable('cycle_threshold', [1, 3, 5], attrs={'units': '1'})
    distance_guides = xr.IndexVariable('distance_threshold', [3, 5, 10], attrs={'units': '1'})
    for duration, windows in by_duration.items():
        count = windows.sizes['window_center']
        rows.append(windows.drop_vars('integration_transit_guide_seconds').rename_dims(
            window_center='assessment_window',
        ).assign_coords(
            assessment_duration_sec=('assessment_window', np.full(count, duration), {'units': 's'}),
            assessment_step_sec=('assessment_window', np.full(count, duration), {'units': 's'}),
        ))
        scopes = []
        for selection, label in _SELECTIONS.items():
            scales = []
            for scale in _WINDOW_SCALES:
                suffix = f'{scale}_x_prime{selection}'
                if f'integration_cycles_{suffix}_median' not in windows:
                    continue
                cycles = windows[f'integration_cycles_{suffix}_median']
                distance = windows[f'integration_distance_{suffix}_median']
                coverage = windows[f'integration_coverage_{suffix}_median'].dropna('window_center')
                available = coverage.sizes['window_center']
                stats = xr.Dataset({
                    'n_nominal_windows': count,
                    'n_evaluable_windows': available,
                    'n_unevaluable_windows': count - available,
                    'coverage_distribution': _quantiles(coverage, 'window_center'),
                })
                for field, series, threshold in (
                    ('cycle', cycles, cycle_guides), ('distance', distance, distance_guides),
                ):
                    passes = (series >= xr.DataArray(threshold)).sum('window_center')
                    stats[f'{field}_fraction_all'] = passes / count
                    stats[f'{field}_fraction_evaluable'] = passes / available if available else xr.full_like(passes, np.nan, dtype=float)
                scales.append(stats.expand_dims(spatial_scale=[scale]))
            if scales:
                scopes.append(xr.concat(scales, dim='spatial_scale').expand_dims(frequency_selection=[label]))
        stats = xr.concat(scopes, dim='frequency_selection')
        stats['integration_transit_guide_seconds'] = windows.integration_transit_guide_seconds
        duration_stats.append(stats.expand_dims(duration_sec=[duration]))

    row_table = xr.concat(rows, dim='assessment_window', join='exact')
    row_table = row_table.assign_coords(assessment_window=np.arange(row_table.sizes['assessment_window']))
    comparison = xr.merge([row_table, xr.concat(duration_stats, dim='duration_sec')], combine_attrs='drop_conflicts')
    comparison.duration_sec.attrs.update(units='s', definition='Nominal duration of the non-overlapping assessment schedule')
    for name in ('n_nominal_windows', 'n_evaluable_windows', 'n_unevaluable_windows'):
        comparison[name].attrs.update(units='1', definition=name.replace('_', ' '))
    comparison.coverage_distribution.attrs.update(
        units='1', definition='Quantiles of the per-window median frequency coverage over evaluable windows',
    )
    for field in ('cycle', 'distance'):
        for scope, denominator in (('all', 'all nominal windows'), ('evaluable', 'evaluable windows only')):
            comparison[f'{field}_fraction_{scope}'].attrs.update(
                units='1', definition=f'Fraction with window median {field} count at or above guide; denominator {denominator}',
            )
    comparison.attrs.pop('window_duration_sec', None)
    comparison.attrs.pop('window_step_sec', None)
    comparison.attrs['assessment_window_layout'] = 'One row per scheduled window keyed by duration and UTC center'
    return by_duration, comparison


def _continuous_slices(data):
    times = data.time.values
    if not times.size:
        return []
    cadence = data.sampling_interval_sec.values
    gaps = np.diff(times) / np.timedelta64(1, 's') > 1.5 * np.maximum(cadence[:-1], cadence[1:])
    cuts = np.flatnonzero(gaps | (np.diff(data.cwt_segment.values) != 0)) + 1
    edges = np.r_[0, cuts, len(times)]
    return [slice(left, right) for left, right in zip(edges[:-1], edges[1:])]


def _external_legend(ax, columns=3):
    return ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.02), borderaxespad=0.,
                     ncol=columns, columnspacing=1.)


def _figure_style():
    font_size = max(24., plt.rcParams['font.size'])
    style = dict.fromkeys(('font.size', 'xtick.labelsize', 'ytick.labelsize', 'legend.fontsize'), font_size)
    style.update({'axes.labelsize': max(28., font_size), 'axes.titlesize': max(28., font_size)})
    return style


def _time_panels(fig, panels, start, end, title):
    start_label, end_label = (np.datetime_as_string(t, unit='s').replace('T', ' ') for t in (start, end))
    if start_label[:10] == end_label[:10]:
        end_label = end_label[11:]
    fig.suptitle(f'{title}\n{start_label} to {end_label} UTC', fontsize=max(34., plt.rcParams['font.size']))
    axis = panels[-1, -1]
    axis.set_xlim(start, end)
    axis.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=7, tz='UTC'))
    time_format = '%H:%M:%S' if (end - start) < np.timedelta64(3, 'm') else '%H:%M'
    axis.xaxis.set_major_formatter(mdates.DateFormatter(time_format, tz='UTC'))
    for ax in panels[-1]:
        ax.set_xlabel('Time [UTC]')
    for ax in panels.ravel():
        _grid(ax)


def _window_points(ax, windows, field, *, marker, color, label, filled=True):
    median, lower, upper = (windows[f'{field}_{stat}'] for stat in ('median', 'p25', 'p75'))
    ax.errorbar(windows.window_center.values, median, yerr=[median - lower, upper - median],
                fmt=marker, capsize=4, markersize=8, color=color, label=label,
                markerfacecolor=color if filled else 'white')


def _cycle_guides(ax, *, label=None):
    for count in (1, 3):
        ax.axhline(count, color='.42', ls='--', lw=.9, label=label if count == 1 else None)
    ax.set_ylim(bottom=0.)


def _cycle_panel(ax, windows, reference, selection, reference_scale, *, legend=False):
    series = windows.sel(reference_wavenumber=reference)
    ax.scatter(windows.window_center.values, series[f'integration_cycles_{reference_scale}_perp'],
               marker='D', s=68, color='0.2', label='Perp. flow')
    _window_points(ax, series, f'integration_cycles_{reference_scale}_perp_matched{selection}',
                   marker='s', color='tab:orange', label='Matched perp.', filled=False)
    _window_points(ax, series, f'integration_cycles_{reference_scale}_x_prime{selection}',
                   marker='o', color='tab:blue', label="SVD $x'$")
    _cycle_guides(ax)
    symbol = _PLOT_SCALES[reference_scale][0]
    ax.set_ylabel('Taylor cycles\n' + rf"$|k_{{x'}}|{symbol}={reference}$")
    if legend:
        _external_legend(ax)


def save_overview(data, windows, directory, *, reference_scale='rho_i', transit_range_sec=None,
                  max_time_points=2500, dpi=None):
    """Plot time and window diagnostics for rho_i, d_e, or the local IAW scale."""
    symbol, title_suffix, file_suffix = _PLOT_SCALES[reference_scale]
    if transit_range_sec is not None:
        low, high = transit_range_sec
        if not (np.isfinite(low) and np.isfinite(high) and 0 < low < high):
            raise ValueError('Transit-time color limits must be positive, finite and increasing')
    if max_time_points < 1:
        raise ValueError('At least one plot sample is required')
    start, end = (np.datetime64(windows.attrs[f'analysis_{key}_utc']) for key in ('start', 'end'))
    duration = windows.attrs['window_duration_sec']
    selections = _continuous_slices(data)
    have_candidate = f'integration_coverage_{reference_scale}_x_prime_daw_scale_median' in windows
    with plt.rc_context(_figure_style()):
        fig, panels = plt.subplots(4, 2, figsize=(20., 14.5), sharex=True, layout='constrained',
                                   gridspec_kw={'height_ratios': [1., 1.3, 1., 1.]})
        axes = panels.ravel()
        # Reserve the same axes width for the spectrogram and the other panels in its column.
        cax = axes[3].inset_axes([1.023, 0., .023, 1.])
        third_scale = ('iaw_scale_m', r'$\ell$', 'tab:green') if reference_scale == 'iaw_scale' else (
            'rho_e_m', r'$\rho_{\mathrm{e}}$', 'tab:purple',
        )
        line_panels = (
            (0, 'Scales\n[km]', 'log', 1e-3, (
                ('rho_i_m', r'$\rho_{\mathrm{i}}$', 'tab:blue'),
                ('d_e_m', r'$d_{\mathrm{e}}$', 'tab:orange'),
                third_scale,
            )),
            (1, 'Speed\n' + r'$[\mathrm{km\,s^{-1}}]$', 'linear', 1e-3, (
                ('v_sys_ms', r'$|\mathbf{V}_{\mathrm{sys}}|$', '0.15'),
                ('v_sys_perp_ms', r'$|\mathbf{V}_{\mathrm{sys},\perp}|$', 'tab:blue'),
            )),
            (2, 'Transit time\n[s]', 'log', 1., (
                (f'transit_time_{reference_scale}_sys', rf'${symbol}/|\mathbf{{V}}_{{\mathrm{{sys}}}}|$', '0.15'),
                (f'transit_time_{reference_scale}_perp', rf'${symbol}/|\mathbf{{V}}_{{\mathrm{{sys}},\perp}}|$', 'tab:blue'),
            )),
        )
        for panel, label, scale, factor, fields in line_panels:
            ax = axes[panel]
            ax.set(ylabel=label, yscale=scale)
            for field, name, color in fields:
                for index, section in enumerate(selections):
                    part = data.isel(time=section)
                    ax.plot(part.time, factor * part[field], color=color, label=name if index == 0 else None,
                            ls='--' if field == 'iaw_scale_m' else '-',
                            marker='.' if part.sizes['time'] == 1 else None)
            if not selections:
                ax.text(.5, .5, 'No CWT timestamps in the interval', transform=ax.transAxes, ha='center')
            if panel == 2:
                for count, linestyle in ((1, '--'), (3, ':')):
                    level = float(windows.integration_transit_guide_seconds.sel(guide_cycle_count=count))
                    ax.axhline(level, color='.35', ls=linestyle, label=f'{count} cycle{"s" if count > 1 else ""} in {duration:g} s')
                _external_legend(ax, columns=2)
            elif ax.get_legend_handles_labels()[0]:
                _external_legend(ax)

        ax = axes[3]
        ax.set(ylabel=F_SC_LABEL, yscale='log')
        duration_level = float(windows.integration_transit_guide_seconds.sel(guide_cycle_count=1))
        plotted = False
        contour_drawn = False
        if data.sizes['freq'] and selections:
            frequencies = data.freq.values
            values = data[f'transit_time_{reference_scale}_x_prime'].transpose('freq', 'time').values
            norm = LogNorm(*transit_range_sec) if transit_range_sec else _log_norm([values], LogNorm)
            f_edges = _cell_edges(frequencies, logarithmic=True)
            stride = max(1, int(np.ceil(data.sizes['time'] / max_time_points)))
            for section in selections:
                part = data.isel(time=section)
                native_times = mdates.date2num(part.time.values)
                half = part.sampling_interval_sec.values / 172800.
                take = np.r_[np.arange(0, len(native_times) - 1, stride), len(native_times) - 1]
                times = native_times[take]
                edges = _cell_edges(times, half_width=half[0])
                edges[[0, -1]] = native_times[[0, -1]] + np.array([-half[0], half[-1]])
                plotted_values = values[:, section][:, take]
                mesh = ax.pcolormesh(edges, f_edges, plotted_values, cmap='turbo', norm=norm,
                                     shading='flat', rasterized=True)
                finite = plotted_values[np.isfinite(plotted_values)]
                plotted |= bool(finite.size)
                if (finite.size and min(plotted_values.shape) > 1
                        and finite.min() < duration_level < finite.max()):
                    contour = ax.contour(times, frequencies, plotted_values, levels=[duration_level],
                                         colors='black', linestyles='--', linewidths=1.1)
                    contour_drawn |= any(len(segment) for segment in contour.allsegs[0])
            colorbar = fig.colorbar(mesh, cax=cax, label=rf"${symbol}/|V_{{\mathrm{{sys}},x'}}|$ [s]")
            colorbar.minorticks_on()
            decades = 10.**np.arange(-2, 2)
            tick_min, tick_max = min(f_edges[0], decades[0]), max(f_edges[-1], decades[-1])
            ax.set(ylim=(tick_min, tick_max), yticks=decades)
        else:
            cax.set_visible(False)
        if not plotted:
            ax.text(.5, .5, 'No finite projected transit times', transform=ax.transAxes, ha='center')
        if contour_drawn:
            ax.plot([], [], 'k--', label=rf"Taylor period = window ($|k_{{x'}}|{symbol}=1$)")
            _external_legend(ax, columns=1)

        _cycle_panel(axes[4], windows, 1, '', reference_scale, legend=True)
        _cycle_panel(axes[5], windows, 3, '', reference_scale)
        axes[5].set_title(_SELECTIONS[''])
        for mask, marker, color in (('', 'o', 'tab:blue'), ('_daw_scale', 's', 'tab:orange')):
            if not mask or have_candidate:
                _window_points(axes[6], windows, f'integration_coverage_{reference_scale}_x_prime{mask}',
                               marker=marker, color=color, label=_SELECTIONS[mask], filled=not mask)
        axes[6].set(ylim=(0., 1.), ylabel='Valid-time\ncoverage')
        _external_legend(axes[6], columns=1)
        if have_candidate:
            _cycle_panel(axes[7], windows, 1, '_daw_scale', reference_scale)
            axes[7].set_title(_SELECTIONS['_daw_scale'])
        else:
            axes[7].set_visible(False)
        _time_panels(fig, panels, start, end, f'Arase | Integration-window assessment ({duration:g} s){title_suffix}')
        axes[3].yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
        return _save(fig, Path(directory), f'Arase_integration_timescale{file_suffix}.png', dpi=dpi)


def save_duration_comparison(by_duration, directory, *, reference_scale='rho_i', dpi=None):
    """Compare real window centers, projected cycles and coverage across durations."""
    first = next(iter(by_duration.values()))
    symbol, title_suffix, file_suffix = _PLOT_SCALES[reference_scale]
    start, end = (np.datetime64(first.attrs[f'analysis_{key}_utc']) for key in ('start', 'end'))
    if f'integration_coverage_{reference_scale}_x_prime_daw_scale_median' not in first:
        raise ValueError('The duration comparison figure requires DAW-scale candidate diagnostics')
    with plt.rc_context(_figure_style()):
        fig, panels = plt.subplots(3, 2, figsize=(20., 13.), sharex=True, layout='constrained')
        colors = plt.get_cmap('tab10').colors
        markers = ('o', 'D', '^', 's', 'P', 'v')
        for col, (mask, title) in enumerate(_SELECTIONS.items()):
            for row in range(3):
                ax = panels[row, col]
                for i, (duration, windows) in enumerate(by_duration.items()):
                    if row == 2:
                        field = f'integration_coverage_{reference_scale}_x_prime{mask}'
                    else:
                        windows = windows.sel(reference_wavenumber=_REFERENCES.values[row])
                        field = f'integration_cycles_{reference_scale}_x_prime{mask}'
                    _window_points(ax, windows, field, marker=markers[i % len(markers)],
                                   color=colors[i % len(colors)], label=f'{duration:g} s',
                                   filled=i % 2 == 0)
                if row == 2:
                    ax.set(ylim=(0., 1.), ylabel='DAW-scale\ncoverage' if mask else 'SVD coverage')
                    continue
                reference = _REFERENCES.values[row]
                ax.set_ylabel('Taylor cycles\n' + rf"$|k_{{x'}}|{symbol}={reference}$")
                if reference == 3:
                    # Keep zero representable while opening the region around the guides.
                    ax.set_yscale('symlog', linthresh=3.)
                _cycle_guides(ax, label='1 and 3 cycles')
            panels[0, col].set_title(title)
        for row in panels[:2]:
            upper = max(ax.get_ylim()[1] for ax in row)
            for ax in row:
                ax.set_ylim(0., upper)
        distance_axis = panels[0, 1].secondary_yaxis(
            'right', functions=(lambda cycles: cycles * (2 * np.pi), lambda distance: distance / (2 * np.pi)),
        )
        distance_axis.set_ylabel(rf"$N_{{{symbol},x'}}$")
        distance_axis.minorticks_on()
        handles, labels = panels[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=min(len(labels), 4))
        _time_panels(fig, panels, start, end, f'Arase | Comparison of integration durations{title_suffix}')
        for ax in panels[1]:
            ax.yaxis.set_minor_locator(SymmetricalLogLocator(ax.yaxis.get_transform(), subs=np.arange(2, 10)))
        return _save(fig, Path(directory), f'Arase_integration_duration_comparison{file_suffix}.png', dpi=dpi)

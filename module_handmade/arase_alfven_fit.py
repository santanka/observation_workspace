"""Evaluate the low-wave-number spacecraft-frame E/B fit for Arase."""

from .arase_performance import timed
from pathlib import Path

import numpy as np
import xarray as xr

from .kaw_wavelet_plots import _cell_edges, _grid, _save
from .wavelet_quality import saved_limit, svd_cache_signature, validate_magnetic_noise_floor


OBSERVED = {
    'v_A_obs': ('Alfven_speed_HFA', 'km/s'),
    'n_e_obs': ('number_density_HFA_cc', 'cm^-3'),
    'beta_i_obs': ('ion_plasma_beta_HFA', '1'),
    'beta_e_obs': ('electron_plasma_beta_HFA', '1'),
}
COI_VARS = [f'{field}64_fac_{axis}_coi' for field in 'EB' for axis in 'xy']
SPECTRAL_VARS = [
    'svd_kperp_hat_x_FAC', 'svd_kperp_hat_y_FAC', 'svd_valid_mask', 'svd_anisotropy',
    'EB_coherence_primed', 'PSD_Ex_prime', 'PSD_By_prime', *COI_VARS,
]
PARAMETERS = [
    'B_total_nT', 'ion_mass_kg', 'temp_ion_eV', 'temp_electron_eV', 'proton_cycl_freq_Hz',
]


def _positive(data):
    return data.where(np.isfinite(data) & (data > 0))


def _align_plasma_time(source, time, sampling_interval_sec):
    """Interpolate onto the CWT grid only within one contiguous magnetic step."""
    native = source.time.values.astype('datetime64[ns]').astype(np.int64)
    target = time.values.astype('datetime64[ns]').astype(np.int64)
    if not native.size:
        return source.reindex(time=time)
    right = np.searchsorted(native, target).clip(0, len(native) - 1)
    left = (right - 1).clip(0)
    exact = native[right] == target
    between = (native[left] < target) & (target < native[right])
    max_gap_ns = 1.5 * sampling_interval_sec * 1e9
    supported = exact | (between & (native[right] - native[left] <= max_gap_ns))
    # Use relative timestamps to preserve nanosecond differences in interpolation.
    origin = native[0]
    values = {
        name: ('time', np.where(supported, np.interp(target - origin, native - origin, da.values), np.nan))
        for name, da in source.data_vars.items()
    }
    return xr.Dataset(values, coords={'time': time})


def _inside_coi(spectrum):
    inside = spectrum.freq.notnull()
    for name in COI_VARS:
        inside = inside & (spectrum.freq >= spectrum[name])
    return inside


def _eb_quality(spectrum, coherence_min, min_anisotropy, noise_floor):
    geometry = spectrum.svd_valid_mask.fillna(False).astype(bool) & _inside_coi(spectrum)
    if min_anisotropy is not None:
        geometry = geometry & (spectrum.svd_anisotropy >= min_anisotropy)
    coherence = spectrum.EB_coherence_primed > coherence_min
    above_noise = (xr.ones_like(spectrum.PSD_By_prime, dtype=bool) if noise_floor is None
                   else spectrum.PSD_By_prime > noise_floor)
    # Convert the square root of [(mV/m)^2/Hz] / [nT^2/Hz] to km/s.
    ratio = _positive(1e3 * np.sqrt(_positive(spectrum.PSD_Ex_prime) / _positive(spectrum.PSD_By_prime)))
    return ratio, geometry, coherence, above_noise


def aw_fit_matches_quality(summary, segments, *, noise_floor, coherence_min, min_anisotropy):
    """Check whether the saved AW fit used the current spectral inputs and quality settings."""
    return (
        'ion_cycl_freq_Hz' in summary
        and saved_limit(summary.attrs, 'magnetic_noise_floor_nT2_Hz') == validate_magnetic_noise_floor(noise_floor)
        and saved_limit(summary.attrs, 'coherence_squared_min') == coherence_min
        and saved_limit(summary.attrs, 'min_anisotropy') == min_anisotropy
        and summary.attrs.get('wavelet_svd_signature') == svd_cache_signature(segments)
    )


def _constant_aw_fit(accepted, frequency, min_bins):
    n = accepted.count('freq')
    valid = n >= min_bins
    mean = accepted.sum('freq', skipna=True) / n.where(n > 0)
    rmse = np.sqrt(((accepted - mean)**2).sum('freq', skipna=True) / n.where(n > 0))
    included_freq = frequency.where(accepted.notnull())
    return xr.Dataset({
        'v_A_fit': (10**mean).where(valid),
        'log_rmse': rmse.where(valid),
        'n_valid_bins': n.astype(np.int32),
        'f_min': included_freq.min('freq', skipna=True),
        'f_max': included_freq.max('freq', skipna=True),
        'fit_valid': valid,
    })


def _fit_segment(spectrum, parameter, velocity, thresholds, min_bins, coherence_min,
                 min_anisotropy, noise_floor, mu0, elementary_charge, proton_mass_kg):
    time = spectrum.time
    # The CWT regularizes the native magnetic timestamps, so an exact match
    # between the two grids is generally unavailable.
    dt = spectrum.attrs['sampling_interval_sec']
    observed_parameters = [name for key, (name, _) in OBSERVED.items() if key != 'v_A_obs']
    state = _align_plasma_time(parameter[[*PARAMETERS, *observed_parameters]], time, dt)
    motion = _align_plasma_time(
        velocity[['sys_velocity_x', 'sys_velocity_y', 'ion_thermal_speed', 'Alfven_speed_HFA']], time, dt,
    )
    sx, sy = spectrum.svd_kperp_hat_x_FAC, spectrum.svd_kperp_hat_y_FAC
    flow = abs(motion.sys_velocity_x * sx + motion.sys_velocity_y * sy)
    ratio, valid_geometry, coherence, above_noise = _eb_quality(
        spectrum, coherence_min, min_anisotropy, noise_floor,
    )
    flow = _positive(flow).where(valid_geometry)
    fcp = _positive(state.proton_cycl_freq_Hz)
    mi = _positive(state.ion_mass_kg)
    fc = fcp * proton_mass_kg / mi
    frequency = _positive(spectrum.freq)
    krho = _positive((_positive(motion.ion_thermal_speed) / flow) * (frequency / fc))

    ratio = ratio.where(valid_geometry & coherence & above_noise)
    log_ratio = np.log10(ratio)
    fits = [_constant_aw_fit(log_ratio.where(krho <= upper_k), frequency, min_bins) for upper_k in thresholds]
    fit = xr.concat(fits, dim=xr.IndexVariable('K', thresholds))
    b_t = _positive(state.B_total_nT) * 1e-9
    va_squared = (fit.v_A_fit * 1e3)**2
    fit['n_e_fit'] = (b_t**2 / (mu0 * mi * va_squared)) * 1e-6
    fit['beta_i_fit'] = 2 * elementary_charge * _positive(state.temp_ion_eV) / (mi * va_squared)
    fit['beta_e_fit'] = 2 * elementary_charge * _positive(state.temp_electron_eV) / (mi * va_squared)
    for key, (name, _) in OBSERVED.items():
        fit[key] = _positive(motion[name]) * 1e-3 if key == 'v_A_obs' else _positive(state[name])
    fit['ion_mass_kg'] = mi
    fit['B_total_nT'] = state.B_total_nT
    fit['temp_ion_eV'] = state.temp_ion_eV
    fit['temp_electron_eV'] = state.temp_electron_eV
    fit['sys_velocity_x'] = motion.sys_velocity_x
    fit['sys_velocity_y'] = motion.sys_velocity_y
    fit['ion_thermal_speed'] = motion.ion_thermal_speed
    fit['proton_cycl_freq_Hz'] = fcp
    fit['ion_cycl_freq_Hz'] = fc
    fit['n_taylor_bins'] = krho.count('freq').astype(np.int32)
    fit['n_eb_quality_bins'] = ratio.count('freq').astype(np.int32)

    # PySPEDAS supplies nested tplot metadata on the input arrays. Define
    # metadata for this product explicitly, including its coordinates.
    fit = fit.drop_attrs(deep=True)
    for var, units in {
        'v_A_fit': 'km/s', 'n_e_fit': 'cm^-3', 'beta_i_fit': '1', 'beta_e_fit': '1',
        'log_rmse': 'dex', 'f_min': 'Hz', 'f_max': 'Hz', 'n_valid_bins': '1',
        'ion_mass_kg': 'kg', 'B_total_nT': 'nT', 'temp_ion_eV': 'eV', 'temp_electron_eV': 'eV',
        'sys_velocity_x': 'm/s', 'sys_velocity_y': 'm/s', 'ion_thermal_speed': 'm/s',
        'proton_cycl_freq_Hz': 'Hz', 'ion_cycl_freq_Hz': 'Hz',
        'n_taylor_bins': '1', 'n_eb_quality_bins': '1',
    }.items():
        fit[var].attrs['units'] = units
    for key, (name, units) in OBSERVED.items():
        fit[key].attrs.update(units=units, source_variable=name)
    fit.fit_valid.attrs['definition'] = 'at least min_valid_bins inside the Taylor wave-number limit'
    fit.f_min.attrs['definition'] = 'lowest candidate frequency, including fits below min_valid_bins'
    fit.f_max.attrs['definition'] = 'highest candidate frequency, including fits below min_valid_bins'
    # All three displayed spectra use the E/B quality mask. Invalid flow or
    # thermal inputs can remove additional points from the Taylor diagnostics.
    display_valid = ratio.notnull()
    diagnostics = xr.Dataset({
        'flow': (flow * 1e-3).where(display_valid),
        'krho': krho.where(display_valid),
        'ratio': ratio,
    }).transpose('time', 'freq')
    diagnostics.attrs['sampling_interval_sec'] = dt
    return fit, diagnostics


@timed('aw_fitting')
def fit_alfven_speed(segments, parameter, velocity, start, end, *, k_limits, min_bins,
                     coherence_min, min_anisotropy, noise_floor, mu0, elementary_charge,
                     min_freq_hz=1e-2, proton_mass_kg=1.6726219e-27):
    """Fit every native wavelet time in the analysis interval, separately by segment."""
    thresholds = np.asarray(k_limits, dtype=float)
    if (thresholds.ndim != 1 or not len(thresholds) or not np.isfinite(thresholds).all()
            or thresholds[0] <= 0 or np.any(np.diff(thresholds) <= 0)
            or 1.0 not in thresholds):
        raise ValueError('k_limits must be increasing, positive and include 1.0')
    if not isinstance(min_bins, (int, np.integer)) or min_bins < 1:
        raise ValueError('min_bins must be a positive integer')
    noise_floor = validate_magnetic_noise_floor(noise_floor)
    if not np.isfinite(min_freq_hz) or min_freq_hz <= 0:
        raise ValueError('min_freq_hz must be finite and positive')
    segments = tuple(segments)
    fit_segments, diagnostics = [], []
    parameter = parameter.sortby('time').drop_duplicates('time')
    velocity = velocity.sortby('time').drop_duplicates('time')
    for source in segments:
        spectrum = source[SPECTRAL_VARS].sel(time=slice(start, end))
        if spectrum.sizes['time'] == 0:
            continue
        spectrum = spectrum.isel(freq=spectrum.freq.values >= min_freq_hz)
        if spectrum.sizes['freq'] == 0:
            continue
        fit, diagnostic = _fit_segment(
            spectrum.load(), parameter, velocity, thresholds, min_bins, coherence_min,
            min_anisotropy, noise_floor, mu0, elementary_charge, proton_mass_kg,
        )
        fit_segments.append(fit)
        diagnostics.append(diagnostic)
    if not fit_segments:
        raise ValueError(f'No saved wavelet samples in the analysis interval at or above {min_freq_hz:g} Hz')
    summary = xr.concat(fit_segments, dim='time').sortby('time')
    if summary.get_index('time').has_duplicates:
        raise ValueError('Saved wavelet segments overlap in the analysis interval')
    summary.attrs.update(
        electric_field_frame='spacecraft; no v_sys cross delta B correction',
        fit_method='unweighted RMSE in log10(E/B); geometric mean in linear space',
        wave_number='Taylor estimate; f_ci = f_cp * proton_mass / mean_ion_mass',
        plasma_time_alignment='linear within contiguous magnetic samples (gap <= 1.5 CWT sample intervals)',
        ion_mass_policy='existing time-dependent mean ion mass held fixed across K',
        magnetic_field_source='existing B_total_nT (smoothed magnetic field magnitude)',
        min_valid_bins=int(min_bins), coherence_squared_min=float(coherence_min),
        min_spacecraft_frequency_hz=float(min_freq_hz),
        min_anisotropy=np.nan if min_anisotropy is None else float(min_anisotropy),
        magnetic_noise_floor_nT2_Hz=np.nan if noise_floor is None else noise_floor,
        wavelet_svd_signature=svd_cache_signature(segments),
    )
    summary.K.attrs.update(units='1', long_name="upper limit of Taylor |k_x'| rho_i")
    return summary, list(zip(fit_segments, diagnostics))


def _time_edges(data, mdates):
    times = mdates.date2num(data.time.values)
    half = data.attrs['sampling_interval_sec'] / 172800.
    edges = _cell_edges(times, half_width=half)
    edges[0], edges[-1] = times[0] - half, times[-1] + half
    return times, edges


def _log_norm(arrays, LogNorm):
    finite = np.concatenate([values[np.isfinite(values) & (values > 0)] for values in arrays])
    if finite.size == 0:
        return LogNorm(1, 10)
    lo, hi = np.percentile(finite, [2, 98])
    return LogNorm(lo, hi) if hi > lo else LogNorm(lo / 2., lo * 2.)


def save_alfven_fit_figures(summary, segments, start, end, out_dir,
                            *, max_time_points, relative_guide_dex=.3, rmse_guide_dex=.15):
    """Write the event and K-sensitivity views; thin only event spectrograms."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize, TwoSlopeNorm
    from matplotlib.ticker import AutoMinorLocator, FixedLocator, FuncFormatter, MaxNLocator, NullFormatter

    font_pt = max(20, plt.rcParams["font.size"])
    out_dir = Path(out_dir)
    k_limits = summary.K.values
    colors = plt.get_cmap('viridis')(np.linspace(.08, .9, len(k_limits)))
    event, event_axes = plt.subplots(8, 1, figsize=(15, 18), sharex=True, layout='constrained',
                                    height_ratios=(1, 1, 1, 1, 1, 1, 1, .55))
    axes, legend_ax = event_axes[:-1], event_axes[-1]
    legend_ax.set_axis_off()
    axes[-1].tick_params(labelbottom=True)
    event.suptitle('Arase | Low-wave-number Alfvén-speed estimate\nSpacecraft-frame E/B', fontsize=26)
    thinned = []
    for _, diagnostic in segments:
        n_time = diagnostic.sizes['time']
        stride = max(1, int(np.ceil(n_time / max_time_points)))
        indices = np.union1d(np.arange(0, n_time, stride), [n_time - 1])
        thinned.append(diagnostic.isel(time=indices))

    for ax, (var, label) in zip(axes[:3], [
        ('flow', r"$|V_{\mathrm{sys},x'}|$" + '\n' + r'$[\mathrm{km\,s^{-1}}]$'),
        ('krho', r"Taylor $|k_{x'}|\rho_{\mathrm{i}}$"),
        ('ratio', r"$E_{x'}/B_{y'}$" + '\n' + r'$[\mathrm{km\,s^{-1}}]$'),
    ]):
        norm = _log_norm([d[var].values for d in thinned], LogNorm)
        for d in thinned:
            times, edges = _time_edges(d, mdates)
            freq = d.freq.values
            ax.pcolormesh(edges, _cell_edges(freq, logarithmic=True), d[var].values.T,
                          norm=norm, cmap='magma', shading='flat', rasterized=True)
            if var == 'flow' or len(times) < 2 or len(freq) < 2:
                continue
            krho = d.krho.where(d[var].notnull()).values
            finite = krho[np.isfinite(krho)]
            for k_limit, color in zip(k_limits, colors):
                if finite.size and finite.min() < k_limit < finite.max():
                    ax.contour(times, freq, krho.T, levels=[k_limit], colors=[color],
                               linestyles='--', linewidths=.85)
        bar = event.colorbar(ScalarMappable(norm=norm, cmap='magma'), ax=ax, extend='both', pad=.02)
        bar.set_label(label, fontsize=font_pt)
        bar.ax.tick_params(which='both', labelsize=font_pt)
        bar.minorformatter = NullFormatter()
        if norm.vmax < 10 * norm.vmin:
            bar.set_ticks(np.geomspace(norm.vmin, norm.vmax, 4))
            bar.formatter = FuncFormatter(lambda value, _: f'{value:.3g}')
        bar.update_ticks()
        ax.set_yscale('log')
        ax.set_ylim(bottom=summary.attrs['min_spacecraft_frequency_hz'])
        ax.set_ylabel(r'$f_{\mathrm{sc}}$ [Hz]', fontsize=font_pt)

    speed = summary.v_A_fit
    relative_obs = np.log10(speed / _positive(summary.v_A_obs))
    relative_label = r'$\log_{10}(v_\mathrm{A}^{\mathrm{fit}}/v_\mathrm{A}^{\mathrm{obs}})$'
    series = [
        ('v_A_fit', 'v_A_obs', r'$v_\mathrm{A}$ [km/s]'),
        ('relative_obs', None, relative_label),
        ('log_rmse', None, 'Log RMSE [dex]'),
        ('n_valid_bins', None, 'Valid bins'),
    ]
    for ax, (var, reference, label) in zip(axes[3:], series):
        for index, (fit, _) in enumerate(segments):
            values = relative_obs.sel(time=fit.time) if var == 'relative_obs' else fit[var]
            for k_limit, color in zip(k_limits, colors):
                ax.plot(fit.time, values.sel(K=k_limit), color=color, lw=1,
                        label=f'K = {k_limit:g}' if index == 0 else None)
            if reference:
                ax.plot(fit.time, fit[reference], color='black', lw=1,
                        label='HFA-based reference' if index == 0 else None)
        if reference:
            ax.set_yscale('log')
        if var == 'relative_obs':
            ax.axhline(0, color='0.45', ls='--', lw=.8)
            if relative_guide_dex is not None:
                ax.axhspan(-relative_guide_dex, relative_guide_dex, color='tab:blue',
                                  alpha=.09, zorder=0, label=f'±{relative_guide_dex:g} dex')
                ax.set_title(f'Relative-speed limit ±{relative_guide_dex:g} dex', fontsize=font_pt)
        ax.set_ylabel(label, fontsize=font_pt)
        if var == 'log_rmse':
            line = ax.axhline(rmse_guide_dex, color='0.35', ls='--', lw=.9,
                              label=f'RMSE limit {rmse_guide_dex:g} dex')
            ax.set_title(line.get_label() + ' (dashed)', fontsize=font_pt)
        if var == 'n_valid_bins':
            min_bins = summary.attrs['min_valid_bins']
            line = ax.axhline(min_bins, color='0.35', ls='--', lw=.9,
                              label=f'Minimum: {min_bins}')
            ax.set_title(line.get_label() + ' (dashed)', fontsize=font_pt)
            ax.set_ylim(bottom=0, top=max(min_bins + 1, 1.05 * float(summary.n_valid_bins.max())))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    legend_ax.legend(*axes[3].get_legend_handles_labels(), loc='center', ncol=4, fontsize=font_pt,
                     title='(d) Alfvén-speed curves', title_fontsize=font_pt)

    relative_ref = np.log10(speed / _positive(speed.sel(K=1., drop=True)))
    panels = [
        (relative_obs, relative_label),
        (relative_ref, r'$\log_{10}(v_\mathrm{A}^{\mathrm{fit}}(K)/v_\mathrm{A}^{\mathrm{fit}}(1))$'),
        (summary.log_rmse, 'Log RMSE [dex]'),
        (summary.n_valid_bins, 'Valid bins'),
    ]
    show_gate = {'aw_use_before_spin', 'aw_use_after_spin'} <= set(summary.data_vars)
    sensitivity, heat_axes = plt.subplots(4 + int(show_gate), 1, figsize=(15, 12),
                                          sharex=True, layout='constrained')
    sensitivity.suptitle('Arase | Alfvén-speed sensitivity\nTaylor wave-number upper limit', fontsize=26)
    k_edges = np.arange(len(k_limits) + 1) - .5
    for index, (ax, (values, label)) in enumerate(zip(heat_axes, panels)):
        finite = values.values[np.isfinite(values.values)]
        if index < 2:
            bound = max(np.max(np.abs(finite)), .01) if finite.size else 1.
            norm, cmap = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound), 'RdBu_r'
        else:
            maximum = np.max(finite) if finite.size else 0
            norm, cmap = Normalize(0, maximum if maximum > 0 else 1), 'viridis'
        for fit, diagnostic in segments:
            _, edges = _time_edges(diagnostic, mdates)
            panel_data = values.sel(time=fit.time).transpose('K', 'time')
            ax.pcolormesh(edges, k_edges, panel_data.values, cmap=cmap, norm=norm,
                          shading='flat', rasterized=True)
        ax.set_yticks(np.arange(len(k_limits)), [f'{k:g}' for k in k_limits])
        ax.set_ylabel('K', fontsize=font_pt)
        bar = sensitivity.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=.02)
        bar.set_label(label, fontsize=font_pt)
        bar.ax.tick_params(which='both', labelsize=font_pt)
    if show_gate:
        ax = heat_axes[-1]
        status = xr.where(summary.aw_use_after_spin, 3,
                          xr.where(summary.aw_use_before_spin, 2, xr.where(summary.fit_valid, 1, 0)))
        labels = ['No valid fit', 'Failed AW criteria', 'Rejected by spin gate', 'Passed Section 9 cuts']
        cmap = ListedColormap(['0.88', '#a15723', '#9165a8', '#207d57'])
        norm = BoundaryNorm(np.arange(5) - .5, cmap.N)
        for fit, diagnostic in segments:
            _, edges = _time_edges(diagnostic, mdates)
            ax.pcolormesh(edges, k_edges, status.sel(time=fit.time).transpose('K', 'time'),
                          cmap=cmap, norm=norm, shading='flat', rasterized=True)
        ax.set_yticks(np.arange(len(k_limits)), [f'{k:g}' for k in k_limits])
        ax.set_ylabel('K', fontsize=font_pt)
        ax.set_title('Section 9 quality checks', fontsize=font_pt)
        bar = sensitivity.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=.02)
        bar.set_ticks(np.arange(4), labels=labels)
        bar.ax.tick_params(labelsize=font_pt)
    duration_min = float((np.datetime64(end) - np.datetime64(start)) / np.timedelta64(1, 'm'))
    for row in (axes, heat_axes):
        row[-1].set_xlim(mdates.date2num([start, end]))
        row[-1].set_xlabel('Time [UTC]', fontsize=font_pt)
        row[-1].xaxis.set_major_locator(
            mdates.MinuteLocator(interval=max(1, int(np.ceil(duration_min / 8))), tz='UTC')
            if duration_min >= 1 else FixedLocator([np.mean(row[-1].get_xlim())])
        )
        row[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M', tz='UTC'))
        for letter, ax in zip('abcdefghi', row):
            _grid(ax)
            ax.tick_params(axis='both', labelsize=font_pt)
            if ax.get_yscale() == 'log':
                ax.yaxis.set_minor_formatter(NullFormatter())
                low, high = ax.get_ylim()
                if high < 10 * low:
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune='both'))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.3g}'))
            ax.set_title(f'({letter})', loc='left', fontsize=font_pt)
        row[-1].xaxis.set_minor_locator(AutoMinorLocator(4))
    return [
        _save(event, out_dir, 'Arase_alfven_fit_event.png'),
        _save(sensitivity, out_dir, 'Arase_alfven_fit_sensitivity.png'),
    ]

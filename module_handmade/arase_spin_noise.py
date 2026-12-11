"""Electric PSD spin-tone diagnostics on the saved Arase CWT grid."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .arase_alfven_fit import COI_VARS
from .kaw_wavelet_plots import CAPTION_BOX, E_PSD_UNITS, FIELD_CMAPS, FIELD_COLORS, F_SC_LABEL, _cell_edges, _grid, _save, figure_output
from .wavelet_quality import saved_limit

COMPONENTS = {
    'fac_x': ('E64_fac_x_cwt', 'EB64_wco_exby', r'$E_x$ (FAC)'),
    'svd_x': ('PSD_Ex_prime', 'EB_coherence_primed', r"$E_{x'}$ (SVD)"),
}
UNDEFINED, FAILED, PASSED = -1, 0, 1
STATUS_LABELS = {UNDEFINED: 'Undefined', FAILED: 'Failed', PASSED: 'Passed'}
GEOMETRY_FIELDS = ('svd_direction_valid', 'Q_B', 'G_E2', 'svd_anisotropy')


def _svd_geometry(source):
    # Match the saved SVD axis and reconstruction cuts before the pair diagnostics.
    direction, qb, gain, anisotropy = (source[name] for name in GEOMETRY_FIELDS)
    valid = direction.fillna(False).astype(bool) & np.isfinite(qb) & np.isfinite(gain)
    lower = saved_limit(source.attrs, 'svd_min_anisotropy')
    if lower is not None:
        valid &= anisotropy >= lower
    for values, key in [(qb, 'svd_max_Q_B'), (gain, 'svd_max_noise_gain_squared')]:
        upper = saved_limit(source.attrs, key)
        if upper is not None:
            valid &= values <= upper
    return valid


def _spectral_inputs(source, component, attrs):
    psd_name, coherence_name, _ = COMPONENTS[component]
    psd, coherence = source[psd_name], source[coherence_name]
    freq = source.freq
    coi_names = ('E64_fac_x_coi',) if component == 'fac_x' else COI_VARS
    valid = np.isfinite(psd) & (psd > 0)
    for name in coi_names:
        valid = valid & np.isfinite(source[name]) & (freq >= source[name])
    if component == 'svd_x':
        valid = valid & _svd_geometry(source)
    low, high = attrs['spin_band_low_hz'], attrs['spin_band_high_hz']
    in_range = (freq >= attrs['spin_min_frequency_hz']) & (freq <= attrs['spin_max_frequency_hz'])
    lower = valid & in_range & (freq < low)
    upper = valid & in_range & (freq > high)
    evaluate = (valid & in_range & (freq >= low) & (freq <= high)
                & np.isfinite(coherence) & (coherence > attrs['spin_coherence_min']))
    if component == 'fac_x':
        magnetic_coi = source.B64_fac_y_coi
        evaluate = evaluate & np.isfinite(magnetic_coi) & (freq >= magnetic_coi)
    return psd, coherence, lower, upper, evaluate


def _statistics(source, component, attrs):
    psd, _, lower, upper, evaluate = _spectral_inputs(source, component, attrs)
    fit_bins = lower | upper
    x, y = np.log10(source.freq), np.log10(psd.where(psd > 0))
    n_fit = fit_bins.sum('freq')
    n_eval = evaluate.sum('freq')
    x_mean = x.where(fit_bins).mean('freq')
    y_mean = y.where(fit_bins).mean('freq')
    dx = (x - x_mean).where(fit_bins)
    variance = (dx**2).sum('freq')
    slope = (dx * (y - y_mean)).sum('freq') / variance.where(variance > 0)
    slope = slope.where(n_fit >= attrs['spin_min_fit_bins'])
    intercept = y_mean - slope * x_mean
    residual = (y - (intercept + slope * x)).where(evaluate)
    rmse = np.sqrt((residual**2).mean('freq')).where(n_eval >= attrs['spin_min_eval_bins'])
    evaluable = np.isfinite(rmse)
    return xr.Dataset({
        'spin_log_rmse': rmse, 'spin_spectral_index': -slope, 'spin_intercept': intercept,
        'spin_fit_bins': n_fit, 'spin_low_fit_bins': lower.sum('freq'),
        'spin_high_fit_bins': upper.sum('freq'), 'spin_eval_bins': n_eval,
        'spin_evaluable': evaluable,
        'spin_status': xr.where(evaluable, rmse <= attrs['spin_rmse_max'], UNDEFINED).astype(np.int8),
    })


def evaluate_spin_noise(segments, start, end, *, component='fac_x', enabled=True, allow_undefined=False,
                        spin_hz=.125, min_freq=.01, max_freq=3., lower_factor=.8, upper_factor=6.,
                        coherence_min=.5, rmse_max=.75, min_fit_bins=10, min_eval_bins=10):
    """Return per-time diagnostics and the selected time gate without changing CWT data."""
    if component not in COMPONENTS:
        raise ValueError(f'component must be one of {tuple(COMPONENTS)}')
    if not np.all(np.isfinite([spin_hz, min_freq, max_freq, lower_factor, upper_factor, coherence_min, rmse_max])):
        raise ValueError('Spin-noise settings must be finite')
    low, high = spin_hz * lower_factor, spin_hz * upper_factor
    if not (0 < min_freq < low < high < max_freq and 0 <= coherence_min <= 1 and rmse_max >= 0
            and min_fit_bins >= 2 and min_eval_bins >= 1):
        raise ValueError('Invalid spin bands, quality thresholds or minimum bin counts')
    attrs = dict(spin_component=component, spin_filter_enabled=int(enabled),
                 spin_allow_undefined=int(allow_undefined), spin_frequency_hz=float(spin_hz),
                 spin_band_low_hz=float(low), spin_band_high_hz=float(high),
                 spin_min_frequency_hz=float(min_freq), spin_max_frequency_hz=float(max_freq),
                 spin_coherence_min=float(coherence_min), spin_rmse_max=float(rmse_max),
                 spin_min_fit_bins=int(min_fit_bins), spin_min_eval_bins=int(min_eval_bins))
    names = [name for psd, coh, _ in COMPONENTS.values() for name in (psd, coh)]
    names += [*COI_VARS, *GEOMETRY_FIELDS]
    parts = []
    for source in segments:
        section = source.sel(time=slice(start, end)).sortby('freq').sel(freq=slice(min_freq, max_freq))
        if not section.sizes['time']:
            continue
        missing = set(names).difference(section.data_vars)
        if missing:
            raise ValueError(f'Saved CWT lacks spin-noise inputs: {", ".join(sorted(missing))}')
        for first in range(0, section.sizes['time'], 2048):
            # Copy only the PSD, coherence and geometry inputs for a bounded number of times.
            block = section[names].isel(time=slice(first, first + 2048)).load()
            parts.append(xr.concat([_statistics(block, name, attrs) for name in COMPONENTS],
                                   dim=xr.IndexVariable('spin_component', list(COMPONENTS))))
    if not parts:
        raise ValueError('No saved CWT samples in the selected spin-noise evaluation interval')
    # Never carry scalar/per-time source coordinates into an independent quality product.
    result = xr.concat(parts, dim='time').sortby('time').reset_coords(drop=True)
    if not result.get_index('time').is_unique:
        raise ValueError('Overlapping CWT samples in spin-noise evaluation')
    result.attrs.update(attrs)
    selected = result.spin_status.sel(spin_component=component, drop=True)
    passed = (selected == PASSED) | ((selected == UNDEFINED) & allow_undefined)
    result['spin_quality_mask'] = passed if enabled else xr.ones_like(passed, dtype=bool)
    result.spin_status.attrs.update(flag_values=np.array([UNDEFINED, FAILED, PASSED], dtype=np.int8),
                                    flag_meanings='undefined failed passed')
    result.spin_log_rmse.attrs['units'] = 'dex'
    return result


def attach_spin_noise(aw_fit, spin_noise, *, relative_dex, rmse_dex, min_bins):
    """Store the AW adoption mask while preserving the unfiltered AW estimates."""
    diagnostics = spin_noise.sel(time=aw_fit.time)
    base = aw_fit.drop_vars([*diagnostics.data_vars, 'spin_component', 'aw_use_before_spin',
                            'aw_use_after_spin'], errors='ignore')
    result = base.merge(diagnostics, join='exact')
    result.attrs.update(spin_noise.attrs)
    speed = result.v_A_fit.where(np.isfinite(result.v_A_fit) & (result.v_A_fit > 0))
    usable = (result.fit_valid.fillna(False).astype(bool) & speed.notnull()
              & np.isfinite(result.log_rmse) & (result.log_rmse <= rmse_dex)
              & (result.n_valid_bins >= min_bins))
    if relative_dex is not None:
        obs = result.v_A_obs.where(np.isfinite(result.v_A_obs) & (result.v_A_obs > 0))
        usable &= abs(np.log10(speed / obs)) <= relative_dex
    result['aw_use_before_spin'] = usable
    result['aw_use_after_spin'] = usable & result.spin_quality_mask
    return result


def spin_spectrum(source, sample, component):
    """Reconstruct the PSD baseline and its two bin selections for a CWT sample."""
    psd, coherence, low, high, evaluate = _spectral_inputs(source, component, sample.attrs)
    metrics = sample.sel(spin_component=component, drop=True)
    baseline = 10.**(metrics.spin_intercept - metrics.spin_spectral_index * np.log10(source.freq))
    in_range = ((source.freq >= sample.attrs['spin_min_frequency_hz'])
                & (source.freq <= sample.attrs['spin_max_frequency_hz']))
    return psd, coherence, baseline.where(in_range), low | high, evaluate


def _spin_guides(ax, attrs, *, vertical=True):
    line = ax.axvline if vertical else ax.axhline
    low, high = attrs['spin_band_low_hz'], attrs['spin_band_high_hz']
    for harmonic in np.arange(attrs['spin_frequency_hz'], attrs['spin_max_frequency_hz'],
                              attrs['spin_frequency_hz']):
        line(harmonic, color='0.45', ls=':', lw=.8, alpha=.35)
    for boundary in (low, high):
        line(boundary, color='tab:orange', ls='--', lw=1.)


def save_spin_noise_figures(segments, diagnostics, t0, out_dir, *, max_time_points=3000,
                            save_sample=True, sample_dir=None, summary_name='spin_noise_timeseries.png',
                            dpi=150, figure_format='png', overview=True, sample_output=None,
                            analysis_range=None):
    """Plot the component selected for the spin-tone gate at event and sample scales."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from warnings import warn
    from .arase_alfven_fit import _log_norm, _time_edges

    out_dir = Path(out_dir)
    attrs = diagnostics.attrs
    component = attrs['spin_component']
    psd_name, coherence_name, component_label = COMPONENTS[component]
    pair_label = r"$E_{x'}$–$B_{y'}$" if component == 'svd_x' else r'$E_x$–$B_y$'
    metrics = diagnostics.sel(spin_component=component, drop=True)
    times = diagnostics.get_index('time')
    target = pd.to_datetime(t0, utc=True).tz_localize(None)
    t = times[times.get_indexer([target], method='nearest')[0]]
    fields = [psd_name, coherence_name]
    plot_fields = (*fields, *COI_VARS, *GEOMETRY_FIELDS) if component == 'svd_x' else (
        *fields, 'E64_fac_x_coi', 'B64_fac_y_coi',
    )
    parts = []
    section_at_t = None
    stride = max(1, int(np.ceil(len(times) / max_time_points)))
    for source in segments:
        available = source.get_index('time').intersection(times)
        if available.empty:
            continue
        spectrum = source.sortby('freq').sel(freq=slice(diagnostics.attrs['spin_min_frequency_hz'],
                                                       diagnostics.attrs['spin_max_frequency_hz']))
        if overview:
            part = spectrum[fields].sel(time=available[::stride].union(available[-1:])).load()
            parts.append(part)
        if save_sample and t in available:
            section_at_t = spectrum[list(plot_fields)].sel(time=t).load()
    if save_sample and section_at_t is None:
        warn('Spin-noise diagnostics lack a matching saved spectrum', stacklevel=2)
        save_sample = False

    summary_path = (out_dir / summary_name).with_suffix(f'.{figure_format}')
    sample_path = (Path(sample_dir) if sample_dir else out_dir) / f'spin_noise_psd_{t:%Y%m%d_%H%M%S_%f}.{figure_format}'
    electric = FIELD_COLORS['electric']
    rmse_color = '#87471a'
    baseline_bins_label = 'PSD baseline bins (outside spin band)'
    coh_condition = rf"$R^2>{attrs['spin_coherence_min']:g}$"
    residual_bins_label = f'RMSE bins (inside spin band, {coh_condition})'
    band = f"{attrs['spin_band_low_hz']:g}–{attrs['spin_band_high_hz']:g} Hz"
    with plt.rc_context({'font.size': 20, 'axes.labelsize': 20, 'axes.titlesize': 22,
                         'xtick.labelsize': 19, 'ytick.labelsize': 19, 'legend.fontsize': 19}):
        if overview:
            fig, axes = plt.subplots(7, 1, figsize=(15, 14), sharex=True, layout='constrained',
                                     height_ratios=(1.3, 1.3, 1, 1, .9, .65, .62))
            fig.get_layout_engine().set(h_pad=.09, hspace=.025)
            legend_ax = axes[-1]
            legend_ax.set_axis_off()
            axes[5].tick_params(labelbottom=True)
            axes = axes[:-1]
            try:
                fig.suptitle(f'Arase | Spin-tone check for {component_label}', fontsize=26, bbox=CAPTION_BOX)
                psd_norm = _log_norm([part[psd_name].values for part in parts], LogNorm)
                for ax, name, title, units, options in (
                    (axes[0], psd_name, f'Electric PSD · Spin band {band} (dashed)', E_PSD_UNITS,
                     {'norm': psd_norm, 'cmap': FIELD_CMAPS['electric']}),
                    (axes[1], coherence_name, f'{pair_label} wavelet coherence', r'$R^2$',
                     {'vmin': 0, 'vmax': 1, 'cmap': 'viridis'}),
                ):
                    for part in parts:
                        _, edges = _time_edges(part, mdates)
                        mesh = ax.pcolormesh(edges, _cell_edges(part.freq.values, logarithmic=True),
                                             part[name].transpose('freq', 'time'), shading='flat', **options)
                    if parts:
                        fig.colorbar(mesh, ax=ax, label=units)
                    else:
                        ax.text(.5, .5, 'No usable CWT spectrum', transform=ax.transAxes,
                                ha='center', bbox=CAPTION_BOX)
                    _spin_guides(ax, attrs, vertical=False)
                    ax.set(title=title, ylabel=F_SC_LABEL, yscale='log')
                axes[2].plot(times, metrics.spin_log_rmse, color=rmse_color)
                limit = attrs['spin_rmse_max']
                axes[2].axhline(limit, color='0.3', ls='--')
                axes[2].set(ylabel='Log RMSE\n[dex]', title=f'Spin-band residual · Limit {limit:g} dex (dashed)')
                axes[3].plot(times, metrics.spin_fit_bins, color=electric, label=baseline_bins_label)
                axes[3].plot(times, metrics.spin_eval_bins, color=rmse_color, label=residual_bins_label)
                axes[3].set_ylabel('Bin count')
                legend_ax.legend(*axes[3].get_legend_handles_labels(), loc='center', ncol=2,
                                 title='(d) Bin count', title_fontsize=19)
                axes[4].plot(times, metrics.spin_spectral_index, color=electric)
                axes[4].set_ylabel(r'$\kappa_{\mathrm{E}}$')
                for state, color in ((PASSED, electric), (FAILED, rmse_color), (UNDEFINED, '0.45')):
                    valid = metrics.spin_status.values == state
                    axes[5].plot(times[valid], np.full(valid.sum(), state), '.', ms=3.5, color=color)
                axes[5].set_yticks(list(STATUS_LABELS), list(STATUS_LABELS.values()))
                axes[5].set_ylim(-1.4, 1.4)
                axes[5].set_xlabel('UTC')
                if analysis_range is not None:
                    axes[5].set_xlim(*analysis_range)
                locator = mdates.AutoDateLocator(minticks=3, maxticks=7, tz='UTC')
                axes[5].xaxis.set_major_locator(locator)
                axes[5].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz='UTC'))
                for letter, ax in zip('abcdef', axes):
                    ax.set_title(f'({letter})', loc='left', fontsize=20)
                    _grid(ax)
                summary_path = _save(fig, summary_path.parent, summary_path.name, dpi=dpi)
            finally:
                plt.close(fig)

        else:
            summary_path = None
        if not save_sample:
            return (summary_path,) if summary_path is not None else ()
        fig = plt.figure(figsize=(13, 8.5), layout='constrained')
        fig.get_layout_engine().set(h_pad=.09)
        grid = fig.add_gridspec(3, 1, height_ratios=(2, 1, .65))
        psd_ax = fig.add_subplot(grid[0])
        coherence_ax = fig.add_subplot(grid[1], sharex=psd_ax)
        legend_ax = fig.add_subplot(grid[2])
        legend_ax.set_axis_off()
        psd_ax.tick_params(labelbottom=False)
        try:
            time_label = t.isoformat(sep=' ', timespec='milliseconds')
            fig.suptitle(f'Arase | Spin-tone check for {component_label}\n{time_label} UTC',
                         fontsize=26)
            sample = diagnostics.sel(time=t)
            d = metrics.sel(time=t)
            f = section_at_t.freq.values
            psd, coherence, baseline, baseline_bins, residual_bins = spin_spectrum(section_at_t, sample, component)
            ax = psd_ax
            ax.plot(f, psd.where(psd > 0), color='0.35', alpha=.65, label='Observed PSD')
            ax.plot(f, baseline, ls='--', color=electric, label='Power-law PSD baseline')
            ax.scatter(f[baseline_bins.values], psd.values[baseline_bins.values], s=22,
                       facecolors='none', edgecolors=electric, label=baseline_bins_label)
            ax.scatter(f[residual_bins.values], psd.values[residual_bins.values], s=26,
                       color=rmse_color, marker='x', label=residual_bins_label)
            rmse = d.spin_log_rmse.item()
            result = f'Log RMSE {rmse:.2f} dex' if np.isfinite(rmse) else 'Log RMSE unavailable'
            ax.set_ylabel(f'PSD {E_PSD_UNITS}')
            if np.any(np.isfinite(psd.values) & (psd.values > 0)):
                ax.set_yscale('log')
            status = STATUS_LABELS[d.spin_status.item()]
            legend_ax.legend(*ax.get_legend_handles_labels(), loc='center', ncol=2,
                             title=f'{status} · {result} · Spin band {band} (orange dashed)',
                             title_fontsize=19)
            ax = coherence_ax
            ax.plot(f, coherence, color=electric)
            ax.axhline(attrs['spin_coherence_min'], color='0.3', ls='--')
            ax.set(ylabel=f'{pair_label}\n$R^2$', xlabel=F_SC_LABEL, ylim=(0, 1.03), xscale='log')
            for ax in (psd_ax, coherence_ax):
                _spin_guides(ax, attrs)
                ax.set_xlim(f[0], f[-1])
                _grid(ax)
            if sample_output is None:
                sample_path = _save(fig, sample_path.parent, sample_path.name, dpi=dpi)
            else:
                with figure_output(**sample_output):
                    sample_path = _save(fig, sample_path.parent, sample_path.name, dpi=dpi)
        finally:
            plt.close(fig)
    return tuple(path for path in (summary_path, sample_path) if path is not None)

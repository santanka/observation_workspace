"""Spectral regression overview and optional window diagnostics."""

import json
from contextlib import nullcontext
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter

from .arase_performance import timed
from .arase_daw_spectral import AXES, FSC_METRICS, SpectralConfig, fsc_name
from .arase_daw_products import window_directory, window_title
from .arase_daw_plots import DIAGNOSTIC_STYLE as STYLE
from .kaw_wavelet_plots import CAPTION_BOX, FIELD_COLORS, F_SC_LABEL, _grid, _save, figure_output

LABELS = ('Electric field', 'Magnetic field', 'Poynting flux')
COMPONENTS = ('electric', 'magnetic', 'poynting')
COLORS = tuple(FIELD_COLORS[name] for name in COMPONENTS)
WAVE_LABELS = {'rho_i': r"$|k_{x'}|\rho_{\mathrm{i}}$", 'd_e': r"$|k_{x'}|d_{\mathrm{e}}$"}
SUBSCRIPTS = ('E', 'B', 'S')


def _spectral_units(component, frequency, normalized_flux):
    unit = {'electric': r'(\mathrm{mV\,m^{-1}})^2', 'magnetic': r'\mathrm{nT}^{2}',
            'poynting': r'\mathrm{mW\,m^{-2}}'}[component]
    if component == 'poynting' and normalized_flux:
        unit += r'\,\mathrm{nT}^{-1}'
    if frequency:
        unit += r'\,\mathrm{Hz}^{-1}'
    return f'$[{unit}]$'


def _math_number(value):
    short = f'{value:.2g}'
    coefficient, exponent, power = short.partition('e')
    return rf'{coefficient}\times10^{{{int(power)}}}' if exponent else short


@timed('spectral_fit_curve')
def _curve(ax, wave, values, fit, mask, color, boot, *, matched):
    mask = mask & np.isfinite(wave) & (wave > 0) & np.isfinite(values) & (values > 0)
    keep = np.flatnonzero(mask)
    if not keep.size:
        return
    sample = keep[::max(1, int(np.ceil(len(keep)/4500)))]
    ax.scatter(wave.flat[sample], values.flat[sample], s=3, alpha=.2 if matched else .08,
               color=color, marker='.' if matched else 'x')
    if fit.fit_success.item():
        grid = np.geomspace(float(fit.wave_number_min), float(fit.wave_number_max), 50)
        yy = np.power(10., float(fit.log10_X0) - float(fit.kappa)*np.log10(grid))
        ax.plot(grid, yy, color=color, linestyle='-' if matched else '--',
                alpha=1. if matched else .62)
        valid_boot = np.isfinite(boot).all(axis=1)
        if valid_boot.any():
            b = boot[valid_boot]
            bounds = np.percentile(b[:,0,None]-b[:,1,None]*np.log10(grid), [16,84], axis=0)
            ax.fill_between(grid, *np.power(10., bounds), color=color, alpha=.16 if matched else .08)
    valid_wave = wave.flat[keep]
    edges = np.geomspace(valid_wave.min(), valid_wave.max(), 15)
    if edges[-1] > edges[0]:
        ids = np.searchsorted(edges, wave.flat[keep], side='right')-1
        centers, medians = [], []
        for i in np.unique(ids):
            take = keep[ids == i]
            centers.append(np.median(wave.flat[take]))
            medians.append(np.median(values.flat[take]))
        ax.scatter(centers, medians, s=15, color=color, marker='D' if matched else 'o', alpha=.85 if matched else .45)


class SpectralDiagnostics:
    """Route primary and diagnostic window figures independently."""

    def __init__(self, directory, mode='all_detected', centers=(), *, diagnostic_directory=None,
                 diagnostic_mode='all', main_output=None, diagnostic_output=None,
                 all_combinations=False, plot_frequency=True, plot_method=True, omissions=None):
        if mode not in ('all_detected', 'selected', 'none') or diagnostic_mode not in ('all', 'detected', 'selected', 'none'):
            raise ValueError('Unknown window plot mode')
        self.directory = Path(directory)
        self.diagnostic_directory = Path(diagnostic_directory or directory)
        self.mode, self.diagnostic_mode, self.centers = mode, diagnostic_mode, set(centers)
        self.main_output = main_output if main_output is not None else dict(save=True, show=False)
        self.diagnostic_output = diagnostic_output if diagnostic_output is not None else dict(save=True, show=False)
        self.all_combinations, self.plot_frequency, self.plot_method = all_combinations, plot_frequency, plot_method
        self.omissions = omissions

    def wants_main(self, center, detected):
        return detected and any(self.main_output.get(key, False) for key in ('save', 'show')) and (
            self.mode == 'all_detected' or self.mode == 'selected' and center in self.centers)

    def wants_diagnostic(self, center, detected):
        return any(self.diagnostic_output.get(key, False) for key in ('save', 'show')) and (
            self.diagnostic_mode == 'all' or self.diagnostic_mode == 'detected' and detected
            or self.diagnostic_mode == 'selected' and center in self.centers)

    def wants(self, center, detected):
        return detected and (self.wants_main(center, detected) or self.wants_diagnostic(center, detected))

    def save(self, center, fit, detail):
        if detail is None:
            return []
        start = fit.spectral_window_start.values
        duration = fit.spectral_window_duration_sec.item()
        folder = window_directory(self.directory, start, duration)
        diagnostics = window_directory(self.diagnostic_directory, start, duration)
        choices, skipped = plot_choices(fit, self.all_combinations, self.plot_frequency)
        paths = []
        with plt.rc_context(STYLE):
            if self.wants_main(center, True):
                if self.omissions is not None:
                    self.omissions.extend(dict(window=folder.name, combination=_suffix(*key), reason=reason)
                                          for key, reason in skipped.items())
                with figure_output(**self.main_output):
                    for regime, scale, kind in choices:
                        section = _section(fit, regime, scale, kind)
                        fig = _window_spectra(center, section, detail, regime, scale, kind)
                        paths.append(_save(fig, folder, f'spectral_{_suffix(regime, scale, kind)}.png'))
            if self.wants_diagnostic(center, True) and np.isfinite(detail['jac']['rho_i']).any():
                with figure_output(**self.diagnostic_output):
                    paths.append(_numerical_jacobian(center, detail, diagnostics))
                    if self.plot_method:
                        pairs = {(r, n) for r, n, k in choices if k != 'fsc'}
                        paths.extend(_density_comparison(fit.expand_dims(window_center=[center]), diagnostics, pairs=pairs))
        return paths


def _numerical_jacobian(center, detail, directory):
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), layout='constrained')
    window = window_title(detail['window_start'], detail['window_end'], detail['duration_sec'])
    fig.suptitle(f'Frequency–wave-number Jacobian\n{window}', bbox=CAPTION_BOX)
    for column, scale in enumerate(WAVE_LABELS):
        ax, mapping = axes[:, column]
        j = detail['jac'][scale]
        time, freq = np.nonzero(np.isfinite(j))
        stride = max(1, int(np.ceil(len(time)/6500)))
        ax.scatter(detail['frequency'][freq[::stride]], j[time[::stride], freq[::stride]], s=3)
        ax.set(xscale='log', yscale='log', xlabel=F_SC_LABEL,
               ylabel=r'Jacobian $[\mathrm{Hz}]$', title=WAVE_LABELS[scale])
        for mask, color, label in ((np.isfinite(j), 'tab:blue', 'Valid Jacobian'),
                                   (detail['fold'], 'tab:red', 'Fold'),
                                   (detail['used'] & ~np.isfinite(j) & ~detail['fold'], '0.55', 'Other invalid')):
            row, points = np.nonzero(mask)
            step = max(1, int(np.ceil(len(row)/5000)))
            if len(row):
                mapping.scatter(detail['frequency'][points[::step]],
                                detail['wave'][scale][row[::step], points[::step]],
                                s=4, color=color, label=label)
        mapping.set(xscale='log', yscale='log', xlabel=F_SC_LABEL, ylabel=WAVE_LABELS[scale])
        if mapping.get_legend_handles_labels()[0]:
            mapping.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2)
        for panel in (ax, mapping):
            _grid(panel)
    return _save(fig, directory, f'jacobian_{center:%Y%m%dT%H%M%S}.png')



KINDS = {'fsc': 'Observed frequency spectrum', 'frequency_psd': 'Frequency density',
         'matched_frequency_psd': 'Matched frequency density',
         'wavenumber_psd': 'Wave-number density'}
REGIMES = {'kaw': 'KAW', 'iaw': 'IAW', 'daw_all': 'Combined DAW'}
SCALES = {'rho_i': 'Ion gyroradius normalization', 'd_e': 'Electron inertial length normalization'}
SELECTION_LABELS = ('All valid', 'E/B matched')


def plot_choices(fit, all_combinations=False, plot_frequency=True):
    choices, skipped = [], {}
    supported = {r: bool(fit.fit_success.sel(regime=r).any() or fit.fsc_fit_success.sel(regime=r).any()) for r in REGIMES}
    combos = [(r, n, k) for r in REGIMES for n in WAVE_LABELS for k in ('frequency_psd', 'wavenumber_psd')]
    combos.extend((r, None, 'fsc') for r in REGIMES)
    for regime, scale, kind in combos:
        key = (regime, scale, kind)
        if kind == 'fsc' and not plot_frequency:
            reason = 'Observed frequency figures disabled'
        elif not bool(_section(fit, *key).fit_success.any()):
            reason = 'No successful regression'
        elif not all_combinations and regime == 'daw_all' and not (supported['kaw'] and supported['iaw']):
            reason = 'Combined DAW requires both KAW and IAW fits'
        elif not all_combinations and regime == 'kaw' and scale == 'd_e':
            reason = 'KAW uses the ion gyroradius'
        elif not all_combinations and regime == 'iaw' and scale == 'rho_i' and not bool(
                fit.iaw_fit_scale_order.sel(iaw_scale_order='rhoi_gt_de')):
            reason = 'Electron inertial length is at least the ion gyroradius on the IAW fit support'
        else:
            choices.append(key)
            continue
        skipped[key] = reason
    return choices, skipped


def _suffix(regime, scale, kind):
    if kind == 'fsc':
        return f'{regime}_fsc'
    norm = {'rho_i': 'rhoi', 'd_e': 'de'}[scale]
    return f"{regime}_{norm}_{kind.replace('_psd', '_density')}"


def _title(heading, regime, scale, kind):
    norm = f' · {SCALES[scale]}' if scale else ''
    return f'{heading} | {REGIMES[regime]}{norm} · {KINDS[kind]}'


def _symbols(kind):
    return ('p', 'A') if kind == 'fsc' else (r'\kappa', 'X')


def _section(ds, regime, scale, kind):
    if kind == 'fsc':
        names = (*FSC_METRICS, 'spectral_status', 'fit_success', 'bootstrap_success', 'bootstrap_low_block_count')
        view = ds[[fsc_name(key) for key in names]].rename({fsc_name(key): key for key in names})
        view['spectral_units'] = ds.fsc_units
        if 'spectral_window_duration_sec' in ds:
            view['spectral_window_duration_sec'] = ds.spectral_window_duration_sec
        return view.sel(regime=regime)
    actual = 'wavenumber_psd' if kind == 'matched_frequency_psd' else kind
    section = ds.sel(regime=regime, normalization=scale, spectrum_type=actual)
    if kind != 'matched_frequency_psd':
        return section
    section = section.copy(deep=False)
    for field in ('kappa', 'log10_X0', 'log_rmse'):
        section[field] = section.get(f'matched_jacobian_frequency_{field}', section[field]*np.nan)
    section['X0'] = 10**section.log10_X0
    section['fit_success'] = section.fit_success & np.isfinite(section.kappa)
    section['bootstrap_success'] = section.bootstrap_success & False
    return section


def _has_bins(ds):
    return bool((ds.n_bins > 0).any())


def _status(fit):
    raw = str(fit.spectral_status.item())
    count = float(fit.n_bins.item())
    if raw == 'insufficient_bins' and count == 0:
        return 'No valid bins'
    return {'insufficient_bins': 'Insufficient bins',
            'degenerate_wave_numbers': 'Nondegenerate range unavailable'}.get(raw, raw.replace('_', ' ').capitalize())


def _legend_handles():
    return [Line2D([], [], ls=ls, color='0.25', marker=marker, markerfacecolor='none' if marker == 'o' else '0.25', label=label)
            for ls, marker, label in zip(('--', '-'), ('o', 'D'), SELECTION_LABELS)]


def _window_spectra(center, section, detail, regime, scale, kind):
    fig = plt.figure(figsize=(24, 26), layout='constrained')
    grid = fig.add_gridspec(8, 6, height_ratios=[3.4, 1.45]*4)
    window = window_title(detail['window_start'], detail['window_end'], detail['duration_sec'])
    models = detail.get('kaw_models', '') if regime != 'iaw' else ''
    fig.suptitle(_title('Kinetic-scale spectra', regime, scale, kind) + models
                 + f'\n{window}')
    observed, converted = kind == 'fsc', kind == 'wavenumber_psd'
    slope, amplitude = _symbols(kind)
    wave = np.broadcast_to(detail['frequency'], detail['base'].shape) if observed else detail['wave'][scale]
    phase = detail['abs_phase']
    masks = (True, phase <= 60, phase >= 120, (phase > 60) & (phase < 120))
    axes = [[None]*3 for _ in range(4)]
    for row, (direction, direction_mask) in enumerate(zip(AXES['propagation'], masks)):
        for col, component in enumerate(COMPONENTS):
            ax = fig.add_subplot(grid[2*row, 2*col:2*col+2], sharex=axes[0][0], sharey=axes[0][col])
            axes[row][col] = ax
            base = detail['base'] & detail['group'][regime] & direction_mask
            values = detail['converted'][scale][component] if converted else detail['values'][component]
            for i, selection in enumerate(AXES['selection']):
                caption = fig.add_subplot(grid[2*row+1, 2*col+i])
                caption.axis('off')
                fit = section.sel(component=component, propagation=direction, selection=selection)
                rid = AXES['regime'].index(regime)
                pos = (rid, i, col, row) if observed else (rid, list(WAVE_LABELS).index(scale), i, int(converted), col, row)
                boot = detail['fsc_bootstrap' if observed else 'bootstrap'][pos]
                _curve(ax, wave, values, fit, base & detail['eb_match'] if i else base, COLORS[col], boot, matched=bool(i))
                lines = [SELECTION_LABELS[i]]
                n = fit.n_bins.item()
                if fit.fit_success.item():
                    sub = SUBSCRIPTS[col]
                    lines.append('$' + rf'{slope}_{{\mathrm{{{sub}}}}}={fit.kappa.item():.2f}$')
                    lines.append('$' + rf'{amplitude}_{{0,\mathrm{{{sub}}}}}={_math_number(fit.X0.item())}$')
                else:
                    lines.append(_status(fit))
                if np.isfinite(n) and n > 0:
                    lines.append(f'{n:,.0f} bins · {fit.wave_number_min.item():.3g}–{fit.wave_number_max.item():.3g}')
                if fit.fit_success.item():
                    if fit.bootstrap_low_block_count.item():
                        lines.append('Low block count')
                    if not fit.bootstrap_success.item():
                        lines.append('Bootstrap unavailable')
                caption.text(0, .98, '\n'.join(lines), va='top', color=COLORS[col])
            unit = _spectral_units(component, not converted, 'nT^-1' in section.spectral_units.sel(component=component).item())
            ax.set(title=f'{direction.capitalize()} · {LABELS[col]}', ylabel=unit,
                   xlabel=F_SC_LABEL if observed else WAVE_LABELS[scale], xscale='log', yscale='log')
            _grid(ax)
    _compact_log_xaxis(axes[0][0])
    fig.legend(handles=_legend_handles(), loc='outside lower center', ncol=2,
               title='Shading shows the conditional 16–84 percentile band')
    return fig


def _compact_log_xaxis(ax):
    lo, hi = sorted(ax.get_xlim())
    decades = np.arange(np.floor(np.log10(lo)), np.ceil(np.log10(hi)) + 1)
    ticks = (10**decades[:, None] * np.array([1., 2., 5.])).ravel()
    ticks = ticks[(lo <= ticks) & (ticks <= hi)]
    if ticks.size < 2:
        ticks = MaxNLocator(nbins=4).tick_values(lo, hi)
        ticks = ticks[(lo <= ticks) & (ticks <= hi)]
    ax.xaxis.set_major_locator(FixedLocator(ticks[::max(1, int(np.ceil(ticks.size / 6)))]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.4g}'))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _time_marker(ax, times, y, color, i, low=None, high=None):
    marker = ('o', 'D')[i]
    ax.plot(times, y, linestyle='none', marker=marker, color=color,
            markerfacecolor=color if i else 'none')
    if low is not None:
        good = np.isfinite(low) & np.isfinite(high)
        ax.vlines(times[good], low[good], high[good], color=color, alpha=.5)


def _time_format(ax):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))

    def format_tick(value, _):
        utc = mdates.num2date(value, tz='UTC')
        return utc.strftime('%H:%M' if utc.second == utc.microsecond == 0 else '%H:%M:%S')

    ax.xaxis.set_major_formatter(FuncFormatter(format_tick))
    _grid(ax)


def _parameter_overview(section, regime, scale, kind, field, analysis_range):
    fig, axes = plt.subplots(4, 3, figsize=(22, 17), sharex=True, sharey='all' if field == 'kappa' else 'col', layout='constrained')
    slope, amplitude = _symbols(kind)
    symbol = '$' + (amplitude + '_0' if field == 'X0' else slope) + '$'
    fig.suptitle(_title(symbol, regime, scale, kind))
    for row, direction in enumerate(AXES['propagation']):
        for col, component in enumerate(COMPONENTS):
            ax = axes[row, col]
            for i, mode in enumerate(AXES['selection']):
                fit = section.sel(component=component, propagation=direction, selection=mode)
                y = fit[field].values
                key = 'log10_X0' if field == 'X0' else field
                low, high = (fit[f'{key}_bootstrap_{q}'].where(fit.bootstrap_success).values for q in ('p16', 'p84'))
                if field == 'X0':
                    low, high = 10**low, 10**high
                times = fit.window_center.values
                _time_marker(ax, times, y, COLORS[col], i, low, high)
                flagged = fit.bootstrap_low_block_count.values & np.isfinite(y)
                unavailable = ~fit.bootstrap_success.values & np.isfinite(y)
                ax.scatter(times[flagged], y[flagged], marker='o', s=95, facecolors='none', edgecolors=COLORS[col])
                ax.scatter(times[unavailable], y[unavailable], marker='+', s=80, color=COLORS[col])
            ax.set_title(f'{direction.capitalize()} · {LABELS[col]}')
            if field == 'X0':
                unit = _spectral_units(component, kind != 'wavenumber_psd',
                                       'nT^-1' in fit.spectral_units.item())
                ax.set(yscale='log', ylabel='$'+rf'{amplitude}_{{0,\mathrm{{{SUBSCRIPTS[col]}}}}}$'+' '+unit)
            else:
                ax.set_ylabel('$'+rf'{slope}_{{\mathrm{{{SUBSCRIPTS[col]}}}}}$')
            if not np.isfinite(section[field].sel(component=component, propagation=direction)).any():
                ax.set_title(ax.get_title() + '\nNo valid regression')
            _time_format(ax)
    for ax in axes[-1]:
        ax.set_xlabel('UTC')
    if analysis_range is not None:
        axes[-1, 0].set_xlim(*analysis_range)
    fig.legend(handles=_legend_handles() + [
        Line2D([], [], marker='o', markerfacecolor='none', color='.25', ls='none', markersize=10, label='Low block count'),
        Line2D([], [], marker='+', color='.25', ls='none', label='Bootstrap unavailable'),
    ], loc='outside lower center', ncol=4,
               title='Vertical bars show bootstrap 16–84 percentiles where available')
    return fig


def _quality_overview(section, regime, scale, kind, config, analysis_range, *, support=False):
    heading = 'Data support and bootstrap quality' if support else 'Regression quality'
    fig, axes = plt.subplots(4, 4, figsize=(25, 17), sharex=True, sharey='col', layout='constrained')
    fig.suptitle(_title(heading, regime, scale, kind))
    labels = ('Bin count', 'Time coverage', 'Contributing blocks', 'Valid bootstrap trial fraction') if support else (
        'Log RMSE [dex]', r'$R^2$', 'Regression range', 'Logarithmic span [dex]')
    keys = ('n_bins', 'coverage', 'bootstrap_n_blocks', 'bootstrap_valid_fraction') if support else (
        'log_rmse', 'r2', 'wave_number_min', 'log_wave_number_span')
    times = section.window_center.values
    nominal_blocks = 0
    if support and 'spectral_window_duration_sec' in section:
        duration = section.spectral_window_duration_sec.values
        finite = duration[np.isfinite(duration)]
        nominal_blocks = np.ceil(finite.max(initial=0.) / config.bootstrap_block_sec)
    for row, direction in enumerate(AXES['propagation']):
        for ax, key, label in zip(axes[row], keys, labels):
            ax.set_title(f'{direction.capitalize()} · {label}')
            for i, selection in enumerate(AXES['selection']):
                subset = section.sel(propagation=direction, selection=selection)
                values = subset[key].transpose('component', 'window_center').values
                upper = (subset.wave_number_max.transpose('component', 'window_center').values
                         if key == 'wave_number_min' else None)
                shared = (all(np.array_equal(values[0], val, equal_nan=True) for val in values[1:]) and
                          (upper is None or all(np.array_equal(upper[0], up, equal_nan=True) for up in upper[1:])))
                for c in (range(1) if shared else range(3)):
                    _time_marker(ax, times, values[c], '.5' if shared else COLORS[c], i,
                                 values[c] if upper is not None else None, upper[c] if upper is not None else None)
            if key in ('coverage', 'bootstrap_valid_fraction'):
                ax.set_ylim(-.02, 1.02)
            if key == 'wave_number_min':
                ax.set_yscale('log')
                ax.set_ylabel(F_SC_LABEL if kind == 'fsc' else WAVE_LABELS[scale])
            if key == 'bootstrap_n_blocks':
                ax.yaxis.set_major_locator(MaxNLocator(integer=True))
                ax.axhline(config.bootstrap_min_blocks, ls='--', color='.4')
                ax.axhline(config.bootstrap_reference_blocks, ls=':', color='.4')
                ax.set_ylim(-.2, max(nominal_blocks + .2, ax.get_ylim()[1]))
            _time_format(ax)
    for ax in axes[-1]:
        ax.set_xlabel('UTC')
    if analysis_range is not None:
        axes[-1, 0].set_xlim(*analysis_range)
    handles = _legend_handles() + [Line2D([], [], color=color, marker='o', ls='none', label=label)
                                   for color, label in zip((*COLORS, '.5'), (*LABELS, 'Shared across components'))]
    if support:
        handles.extend([Line2D([], [], color='.4', ls=ls, label=label) for ls, label in (
            ('--', f'Minimum {config.bootstrap_min_blocks} blocks'),
            (':', f'Low count below {config.bootstrap_reference_blocks} blocks'),
        )])
    fig.legend(handles=handles, loc='outside lower center', ncol=4)
    return fig


def _density_comparison(ds, directory, stamp='', *, pairs):
    paths = []
    for regime, scale in sorted(pairs):
        subset = ds.sel(regime=regime, normalization=scale)
        if not _has_bins(subset):
            continue
        fig, axes = plt.subplots(6, 3, figsize=(23, 23), sharex=True, layout='constrained')
        title = f'Density and support comparison | {REGIMES[regime]} · {SCALES[scale]}'
        single_window = subset.sizes['window_center'] == 1 and 'spectral_window_start' in subset
        if single_window:
            window = subset.isel(window_center=0)
            bounds = window.spectral_window_start.values, window.spectral_window_end.values
            title += '\n' + window_title(*bounds, window.spectral_window_duration_sec.item())
        fig.suptitle(title + '\nAll propagation classes combined')
        colors = ('#4063a0', '#908344', '#893863')
        for i, kind in enumerate(('frequency_psd', 'matched_frequency_psd', 'wavenumber_psd')):
            section = _section(ds, regime, scale, kind).sel(propagation='all')
            for col, component in enumerate(COMPONENTS):
                for selection_id, selection in enumerate(AXES['selection']):
                    fit = section.sel(component=component, selection=selection)
                    times = fit.window_center.values
                    for row, key in ((0, 'kappa'), (1, 'n_bins'), (5, 'log_rmse'),
                                     (4 if kind == 'wavenumber_psd' else 3, 'X0')):
                        _time_marker(axes[row, col], times, fit[key].values, colors[i], selection_id)
                    low, high = fit.wave_number_min.values, fit.wave_number_max.values
                    _time_marker(axes[2, col], times, low, colors[i], selection_id, low, high)
                axes[0, col].set_title(LABELS[col])
        if single_window:
            axes[0, 0].set_xlim(*bounds)
        for col, component in enumerate(COMPONENTS):
            normalized = 'nT^-1' in ds.spectral_units.sel(component=component).values[0]
            labels = (r'$\kappa$', 'Bin count', 'Regression range',
                      r'Frequency $X_0$'+'\n'+_spectral_units(component, True, normalized),
                      r'Wave-number $X_0$'+'\n'+_spectral_units(component, False, normalized),
                      'Log RMSE [dex]')
            for row, label in enumerate(labels):
                ax = axes[row, col]
                ax.set_ylabel(label)
                if row in (2, 3, 4):
                    ax.set_yscale('log')
                _time_format(ax)
            axes[-1, col].set_xlabel('UTC')
        handles = _legend_handles() + [Line2D([], [], color=c, marker='o', ls='none', label=name)
                                      for c, name in zip(colors, [KINDS[k] for k in ('frequency_psd', 'matched_frequency_psd', 'wavenumber_psd')])]
        fig.legend(handles=handles, loc='outside lower center', ncol=3)
        paths.append(_save(fig, Path(directory), f'spectral_density_comparison{stamp}_{regime}_{scale}.png'))
    return paths


def _method_overview(section, regime, scale, analysis_range):
    fig, axes = plt.subplots(4, 3, figsize=(23, 17), sharex=True, layout='constrained')
    fig.suptitle(f'Spectral-index differences | {REGIMES[regime]} · {SCALES[scale]}')
    methods = (
        ('coordinate', 'Coordinate only'), ('jacobian_mask', 'Jacobian selection'),
        ('jacobian_multiplier', 'Jacobian multiplication'),
        ('frequency_psd', 'E/B selection · frequency density'),
        ('wavenumber_psd', 'E/B selection · wave-number density'),
        ('fsc', 'E/B selection · observed frequency'),
    )
    markers = ('o', 's', 'v', 'P', 'D', 'X')
    for row, direction in enumerate(AXES['propagation']):
        for col, component in enumerate(COMPONENTS):
            ax = axes[row, col]
            fit = section.sel(component=component, propagation=direction)
            times = fit.window_center.values
            for (kind, _), marker in zip(methods, markers):
                if kind in ('coordinate', 'jacobian_mask', 'jacobian_multiplier'):
                    val = fit.method_index_difference.sel(slope_comparison=kind)
                    pair = fit.method_index_difference_paired.sel(slope_comparison=kind)
                    points = [(val.sel(selection=mode), pair.sel(selection=mode), i)
                              for i, mode in enumerate(AXES['selection'])]
                elif kind == 'fsc':
                    points = [(fit.fsc_eb_index_difference, fit.fsc_eb_index_difference_paired, 1)]
                else:
                    points = [(fit.delta_kappa_matched_minus_all.sel(spectrum_type=kind),
                               fit.selection_paired.sel(spectrum_type=kind, parameter='kappa'), 1)]
                for value, interval, i in points:
                    ax.plot(times, value, marker=marker, ls='none', color=COLORS[col],
                            markerfacecolor=COLORS[col] if i else 'none')
                    lo, hi = (interval.sel(paired_stat=q).values for q in ('p16', 'p84'))
                    good = np.isfinite(lo) & np.isfinite(hi)
                    ax.vlines(times[good], lo[good], hi[good], color=COLORS[col], alpha=.35)
            ax.axhline(0, ls=':', color='.4')
            ax.set(title=f'{direction.capitalize()} · {LABELS[col]}', ylabel=r'$\Delta p$, $\Delta\kappa$')
            _time_format(ax)
    for ax in axes[-1]:
        ax.set_xlabel('UTC')
    if analysis_range is not None:
        axes[-1, 0].set_xlim(*analysis_range)
    fig.legend(handles=[Line2D([], [], color='.25', marker=marker, ls='none', label=label)
                       for marker, (_, label) in zip(markers, methods)], loc='outside lower center', ncol=3,
               title='Open · All valid   |   Filled · E/B matched or E/B selection difference')
    return fig


def _fraction_overview(ds, directory, analysis_range):
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True, layout='constrained')
    axes[0].set_title('E/B matched bins / kinetic candidates in each regime and phase class')
    for regime in REGIMES:
        for i, direction in enumerate(AXES['propagation']):
            values = ds.residual_selection_pass_fraction.sel(regime=regime, propagation=direction)
            if np.isfinite(values).any():
                axes[0].plot(ds.window_center, values, marker=('o','s','D','^')[i], ls='none',
                             label=f'{REGIMES[regime]} · {direction.capitalize()}')
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='outside lower center', ncol=4)
    axes[1].set_title('Valid Numerical Jacobian bins / final DAW evaluation bins')
    axes[1].plot(ds.window_center, ds.jacobian_valid_fraction, 'ko')
    for ax in axes:
        ax.set(ylim=(-.02, 1.02), ylabel='Fraction')
        _time_format(ax)
    axes[1].set_xlabel('UTC')
    if analysis_range is not None:
        axes[1].set_xlim(*analysis_range)
    return _save(fig, Path(directory), 'spectral_selection_fractions.png')


def save_overview(ds, directory, *, analysis_range=None, diagnostics_directory=None,
                  plot_overview=True, plot_qc=True, plot_method=True, all_combinations=False,
                  plot_frequency=True, omissions=None, diagnostic_output=None):
    directory = Path(directory)
    diag = Path(diagnostics_directory) if diagnostics_directory is not None else directory
    config = SpectralConfig(**json.loads(ds.attrs.get('spectral_config', '{}')))
    paths, scope = [], {}
    for index, center in enumerate(ds.window_center.values):
        choices, skipped = plot_choices(ds.isel(window_center=index), all_combinations, plot_frequency)
        for key in choices:
            scope.setdefault(key, []).append(center)
        if omissions is not None:
            omissions.extend(dict(window_center=str(center), combination=_suffix(*key), reason=reason)
                             for key, reason in skipped.items())
    with plt.rc_context(STYLE):
        for (regime, scale, kind), centers in scope.items():
            section = _section(ds.sel(window_center=centers), regime, scale, kind)
            suffix = _suffix(regime, scale, kind)
            if plot_overview:
                for field, stem in (('kappa', 'spectral_index'), ('X0', 'spectral_amplitude')):
                    figure = _parameter_overview(section, regime, scale, kind, field, analysis_range)
                    paths.append(_save(figure, directory, f'{stem}_{suffix}.png'))
            if plot_qc:
                for support, stem in ((False, 'regression_quality'), (True, 'data_support')):
                    fig = _quality_overview(section, regime, scale, kind, config, analysis_range, support=support)
                    with figure_output(**diagnostic_output) if diagnostic_output is not None else nullcontext():
                        paths.append(_save(fig, diag, f'{stem}_{suffix}.png'))
        if plot_method and scope:
            with figure_output(**diagnostic_output) if diagnostic_output is not None else nullcontext():
                pairs = {(r, n) for r, n, k in scope if k != 'fsc'}
                for regime, scale in sorted(pairs):
                    centers = np.unique([x for (r, n, _), times in scope.items()
                                         if (r, n) == (regime, scale) for x in times])
                    subset = ds.sel(window_center=centers)
                    paths.extend(_density_comparison(subset, diag, pairs={(regime, scale)}))
                    fig = _method_overview(subset.sel(regime=regime, normalization=scale), regime, scale, analysis_range)
                    paths.append(_save(fig, diag, f'spectral_method_{_suffix(regime, scale, "wavenumber_psd")}.png'))
                paths.append(_fraction_overview(ds, diag, analysis_range))
    return paths

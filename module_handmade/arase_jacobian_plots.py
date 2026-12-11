"""Plots of archived Doppler Jacobian comparisons."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import xarray as xr

from .arase_daw_plots import DIAGNOSTIC_STYLE as STYLE
from .arase_jacobian import METHODS, RATIOS, SELECTIONS
from .arase_daw_products import window_title
from .kaw_wavelet_plots import FIELD_COLORS, F_SC_LABEL, _grid, _save

PROJECTED_SPEED_DERIVATIVE_LINTHRESH = 10.  # km/s/Hz
NORMALIZATIONS = (r'$|k_{x\prime}|\rho_{\mathrm{i}}$', r'$|k_{x\prime}|d_{\mathrm{e}}$')
RATIO_LABELS = (r'$J^{\mathrm{fixed}}/J^{\mathrm{Taylor}}$',
                r'$J^{\mathrm{total}}/J^{\mathrm{fixed}}$',
                r'$J^{\mathrm{numerical}}/J^{\mathrm{total}}$')
KINDS = ('dispersion', 'direction', 'numerical_method')
SLOPE_LABELS = (r'$\kappa_{\mathrm{fixed}}-\kappa_{\mathrm{Taylor}}$',
                r'$\kappa_{\mathrm{total}}-\kappa_{\mathrm{fixed}}$',
                r'$\kappa_{\mathrm{numerical}}-\kappa_{\mathrm{total}}$')


def _scatter(ax, x, y, mask, *, max_points=8000, **kwargs):
    valid = mask & np.isfinite(x) & np.isfinite(y)
    chosen = np.flatnonzero(valid)
    if max_points is not None and chosen.size > max_points:
        # Keep both tails and the largest-magnitude abscissae visible.
        x_values = np.broadcast_to(x, valid.shape).flat[chosen]
        y_values = y.flat[chosen]
        extremes = chosen[[x_values.argmin(), x_values.argmax(), y_values.argmin(), y_values.argmax()]]
        chosen = np.unique(np.r_[chosen[::int(np.ceil(chosen.size / max_points))], extremes])
    ax.scatter(np.broadcast_to(x, valid.shape).flat[chosen], y.flat[chosen], s=4,
               alpha=.4, rasterized=True, **kwargs)


def save_window(bins_or_path, directory):
    """Render from an in-memory window or its saved diagnostic NetCDF."""
    bins = bins_or_path if isinstance(bins_or_path, xr.Dataset) else xr.load_dataset(bins_or_path)
    directory = Path(directory)
    freq = bins.freq.values[None, :]
    physical = bins.jacobian.values
    used, common = bins.used.values, bins.common_valid.values
    dv = bins.D_V.values
    stamp = bins.attrs['window_id']
    title = window_title(bins.attrs['window_start'], bins.attrs['window_end'], bins.attrs['window_duration_sec'])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(21, 7), layout='constrained')
        fig.suptitle(f'SVD projected speed\n{title}', fontsize=22)
        for ax, name, label in zip(axes, ('projected_speed', 'projected_speed_derivative', 'D_V'), (
            r"$|V_{\mathrm{sys},x'}|$ $[\mathrm{km\,s^{-1}}]$",
            r"$\partial|V_{\mathrm{sys},x'}|/\partial f_{\mathrm{sc}}$ $[\mathrm{km\,s^{-1}\,Hz^{-1}}]$",
            r'$D_V$',
        )):
            values = bins[name].values / (1 if name == 'D_V' else 1000)
            if name == 'projected_speed_derivative':
                ax.set_yscale('symlog', linthresh=PROJECTED_SPEED_DERIVATIVE_LINTHRESH)
                ax.set_title(f'Symlog · linear within ±{PROJECTED_SPEED_DERIVATIVE_LINTHRESH:g} km/s/Hz')
            _scatter(ax, freq, values, used, color='0.45')
            _scatter(ax, freq, values, bins.fold.values, max_points=None, color='tab:red', label='Numerical fold')
            ax.set(xscale='log', xlabel=F_SC_LABEL, ylabel=label)
            _grid(ax)
        axes[2].axhline(0, color='.3', ls=':')
        axes[2].axhline(1, color='.3', ls='--')
        fig.legend(handles=[Line2D([], [], color='tab:red', marker='o', ls='none', label='Numerical fold')],
                   loc='outside lower center')
        speed_path = _save(fig, directory, f'jacobian_projected_speed_{stamp}.png')

        fig = plt.figure(figsize=(23, 17), layout='constrained')
        grid = fig.add_gridspec(3, 3)
        axes = [fig.add_subplot(grid[row, col]) for row in range(2) for col in range(3)]
        axes.append(fig.add_subplot(grid[2, :]))
        fig.suptitle(f'Doppler Jacobian comparison\n{title}', fontsize=22)
        colors = ('tab:gray', 'tab:green', 'tab:orange', 'tab:blue')
        for i, length in enumerate(bins.reference_length_m.values):
            for method, color, data in zip(METHODS, colors, physical):
                _scatter(axes[i], freq, data / length[:, None], used, color=color)
            axes[i].set(xscale='log', yscale='log', xlabel=F_SC_LABEL, ylabel='Jacobian [Hz]',
                        title=NORMALIZATIONS[i])
        by_rhoi = physical / bins.reference_length_m.values[0, :, None]
        _scatter(axes[2], by_rhoi[2], by_rhoi[3], common, color='tab:blue')
        axes[2].set(xscale='log', yscale='log', xlabel=r'$J^{\mathrm{total}}$ [Hz]',
                    ylabel=r'$J^{\mathrm{numerical}}$ [Hz]', title=NORMALIZATIONS[0])
        if common.any():
            limits = (min(axes[2].get_xlim()[0], axes[2].get_ylim()[0]),
                      max(axes[2].get_xlim()[1], axes[2].get_ylim()[1]))
            axes[2].set(xlim=limits, ylim=limits, aspect='equal')
            axes[2].plot(limits, limits, color='.35', ls='--')
        for ax, label, top, bottom in zip(axes[3:6], RATIO_LABELS, physical[1:], physical[:-1]):
            _scatter(ax, freq, top / bottom, used, color='tab:blue')
            ax.set(xscale='log', yscale='log', xlabel=F_SC_LABEL, ylabel=label)
            ax.axhline(1, color='.35', ls='--')
        ratio = physical[3] / physical[1]
        _scatter(axes[6], dv, ratio, common, color='tab:blue')
        if common.any():
            limits = np.array([dv[common].min(), dv[common].max()])
            guide = 1 - np.geomspace(max(1., 1 - limits[0]), min(1., 1 - limits[1]), 400)
            axes[6].plot(guide, 1 / (1 - guide), color='tab:orange', label=r'$1/(1-D_V)$')
        axes[6].set(yscale='log', xlabel=r'$D_V$', ylabel=r'$J^{\mathrm{numerical}}/J^{\mathrm{fixed}}$')
        axes[6].axhline(1, color='.35', ls='--')
        for ax in axes[:7]:
            _grid(ax)
        handles = [Line2D([], [], marker='o', ls='none', color=c, label=m.capitalize())
                   for m, c in zip(METHODS, colors)]
        handles.append(Line2D([], [], color='tab:orange', label=r'$1/(1-D_V)$'))
        fig.legend(handles=handles, loc='outside lower center', ncol=5)
        comparison_path = _save(fig, directory, f'jacobian_comparison_{stamp}.png')
        fig, panels = plt.subplots(4, 2, figsize=(19, 19), sharex='col', layout='constrained')
        fig.suptitle(f'Jacobian wave-number dependence\n{title}')
        kinetic = (bins.kinetic_mask.values & bins.jacobian_valid.sel({'method': 'numerical'}).values
                   & (bins.frequency_density.values > 0).any(axis=0))
        for col, length in enumerate(bins.reference_length_m.values):
            wave = bins.wave_number.values * length[:, None]
            for row, (values, label) in enumerate(zip(
                    [*(physical[1:] / physical[:-1]), dv], (*RATIO_LABELS, r'$D_V$'))):
                ax = panels[row, col]
                _scatter(ax, wave, values, used & (wave > 0), color='.65')
                _scatter(ax, wave, values, kinetic & (wave > 0), color='tab:blue')
                ax.set(xscale='log', yscale='log' if row < 3 else 'linear', ylabel=label)
                ax.axhline(1, color='.35', ls='--')
                if row == 3:
                    ax.axhline(0, color='.35', ls=':')
                    _scatter(ax, wave, values, bins.fold.values & (wave > 0), max_points=None, color='tab:red')
                _grid(ax)
            panels[-1, col].set_xlabel(NORMALIZATIONS[col])
        fig.legend(handles=[Line2D([], [], color=color, marker='o', ls='none', label=label)
                           for color, label in (('.65', 'Final DAW bins'), ('tab:blue', 'Eligible for wave-number regression'),
                                                ('tab:red', 'Numerical fold'))], loc='outside lower center', ncol=3)
        scale_path = _save(fig, directory, f'jacobian_wave_number_{stamp}.png')
        return speed_path, comparison_path, scale_path


def save_overview(summary, directory):
    """Plot all detected-window ratios and common-bin changes in spectral index."""
    if not summary.sizes['window_center']:
        return None
    selection_labels = ('Final DAW bins', 'Kinetic all valid', 'Kinetic E/B matched')
    colors = ('0.25', 'tab:blue', 'tab:orange')
    times = summary.window_center.values
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 3, figsize=(23, 15), sharex=True, layout='constrained')
        fig.suptitle('Doppler Jacobian comparison | Detected DAW windows', fontsize=23)
        for i, ratio in enumerate(RATIOS):
            for selection, label, color, marker in zip(SELECTIONS, selection_labels, colors, ('o', 's', '^')):
                q = summary.ratio_quantile.sel(selection=selection, ratio=ratio)
                low, mid, high = [q.sel(percentile=p).values for p in (25, 50, 75)]
                axes[i, 0].errorbar(times, mid, yerr=[mid - low, high - mid], fmt=marker,
                                    color=color, capsize=3, label=label)
            axes[i, 0].set(yscale='log', ylabel=RATIO_LABELS[i])
            axes[i, 0].axhline(1, color='.4', ls='--')
            for j, normalization in enumerate(summary.normalization.values, start=1):
                ax = axes[i, j]
                values = summary[f'delta_kappa_{KINDS[i]}'].sel(normalization=normalization)
                for (component, color), size in zip(FIELD_COLORS.items(), (76, 49, 23)):
                    for selection, marker, facecolor in (('all_valid', 'o', color), ('eb_matched', 'D', 'none')):
                        ax.scatter(times, values.sel(component=component, selection=selection),
                                   marker=marker, facecolors=facecolor, edgecolors=color, s=size)
                ax.set_ylabel(SLOPE_LABELS[i])
                ax.axhline(0, color='.4', ls='--')
        for j, title in enumerate(('Jacobian ratios', *NORMALIZATIONS)):
            axes[0, j].set_title(title)
        ratio_handles, ratio_labels = axes[0, 0].get_legend_handles_labels()
        handles = [Line2D([], [], marker='o', color=c, ls='none', label=k.capitalize())
                   for k, c in FIELD_COLORS.items()]
        handles += [Line2D([], [], marker=m, color='.25', markerfacecolor=f, ls='none', label=label)
                    for m, f, label in (('o', '.25', 'Kinetic all valid'), ('D', 'none', 'Kinetic E/B matched'))]
        fig.legend(handles=ratio_handles + handles,
                   labels=ratio_labels + [handle.get_label() for handle in handles],
                   loc='outside lower center', ncol=4)
        for ax in axes.ravel():
            _grid(ax)
        for ax in axes[:, 0]:
            low, high = ax.get_ylim()
            if .5 < low and high < 2.:
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.5g}'))
                ax.yaxis.set_minor_formatter(FuncFormatter(lambda value, _: f'{value:.5g}'))
        axes[-1, 0].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=7))
        axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
        for ax in axes[-1]:
            ax.set_xlabel('UTC')
        overview = _save(fig, Path(directory), 'Arase_jacobian_comparison_overview.png')
        fig, axes = plt.subplots(3, 2, figsize=(21, 15), sharex=True, layout='constrained')
        fig.suptitle('Common-bin spectral indices | Detected DAW windows')
        methods = ('frequency', *METHODS)
        for ax, (component, scale) in zip(axes.flat, (
                (c, n) for c in summary.component.values for n in summary.normalization.values)):
            sel = summary.kappa.sel(component=component, normalization=scale)
            for i, method in enumerate(methods):
                for selection, marker in (('all_valid', 'o'), ('eb_matched', 'D')):
                    values = sel.sel(slope_method=method, selection=selection)
                    ax.plot(times, values, marker=marker, ls='none', color=f'C{i}',
                            markerfacecolor=f'C{i}' if selection == 'eb_matched' else 'none')
            ax.set(title=f'{component.capitalize()} · {NORMALIZATIONS[list(summary.normalization.values).index(scale)]}',
                   ylabel=r'$\kappa$')
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
            _grid(ax)
        for ax in axes[-1]:
            ax.set_xlabel('UTC')
        fig.legend(handles=[Line2D([], [], color=f'C{i}', marker='o', ls='none', label=m.capitalize())
                           for i, m in enumerate(methods)], title='Open circle · All valid   |   Filled diamond · E/B matched',
                   loc='outside lower center', ncol=5)
        index = _save(fig, Path(directory), 'Arase_jacobian_spectral_indices.png')
        return overview, index

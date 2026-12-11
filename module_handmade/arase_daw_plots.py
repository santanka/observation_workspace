"""Diagnostics for time-dependent DAW fits."""

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

from . import arase_daw_fit as daw
from .arase_alfven_fit import COI_VARS, _eb_quality, _log_norm, _time_edges
from .arase_kaw_detection import _segments_for_plot
from .arase_kaw_fit import _set_epsilon_axis
from .kaw_wavelet_plots import (
    B_PSD_UNITS, CAPTION_BOX, E_PSD_UNITS, FIELD_CMAPS, FIELD_COLORS, FLUX_PSD_UNITS,
    F_SC_LABEL, _cell_edges, _epsilon_math, _grid, _save,
)
from .wavelet_quality import saved_limit

STYLE = dict.fromkeys(('font.size', 'axes.labelsize', 'xtick.labelsize', 'ytick.labelsize', 'legend.fontsize'), 15)
DIAGNOSTIC_STYLE = {**STYLE, 'font.size': 17, 'axes.labelsize': 19, 'axes.titlesize': 20,
                    'xtick.labelsize': 17, 'ytick.labelsize': 17, 'legend.fontsize': 16,
                    'figure.titlesize': 24}
LABELS = ('Low-beta KAW', 'High-beta KAW', 'FLR-affected IAW', 'Unsupported', 'Invalid')


def _time_axis(ax, start, end, seconds=False):
    ax.set_xlim(start, end)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S' if seconds else '%H:%M'))


def _legend(ax, loc='upper right', **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc=loc, **kwargs)


def _regime_strip(ax, times, codes):
    for i, code in enumerate(daw.REGIME_ORDER):
        selected = codes == code
        if selected.any():
            ax.scatter(times[selected], np.full(selected.sum(), i), marker='|', s=42, color=daw.COLORS[code])
    ax.set_yticks(range(len(LABELS)), [LABELS[code] for code in daw.REGIME_ORDER])
    ax.set_ylim(4.5, -.5)


def _mesh(ax, detail, values, **kwargs):
    times, dt = detail.time.values, detail.sampling_interval_sec.values
    breaks = np.flatnonzero(np.diff(times) / np.timedelta64(1, 's') > 1.5 * np.maximum(dt[1:], dt[:-1])) + 1
    edge_f = _cell_edges(detail.freq.values, logarithmic=True)
    for i in np.split(np.arange(len(times)), breaks):
        t = mdates.date2num(times[i])
        edge_t = _cell_edges(t, half_width=dt[i[0]] / 172800.)
        edge_t[[0, -1]] = t[[0, -1]] + dt[i[[0, -1]]] * np.array([-1., 1.]) / 172800.
        mesh = ax.pcolormesh(edge_t, edge_f, values[i].T, shading='flat', **kwargs)
    return mesh


def _scatter_selection(ax, x, y, selections):
    for (label, mask), color, marker in zip(selections, ('0.65', 'tab:blue', 'tab:orange'), ('o', '+', 'x')):
        good = mask & np.isfinite(x) & (x > 0) & np.isfinite(y) & (y > 0)
        keep = np.flatnonzero(good)
        if not keep.size:
            continue
        if keep.size > 11000:
            xv, yv = x.flat[keep], y.flat[keep]
            extreme = keep[[xv.argmin(), xv.argmax(), yv.argmin(), yv.argmax()]]
            keep = np.unique(np.r_[keep[::int(np.ceil(keep.size / 11000))], extreme])
        ax.scatter(x.flat[keep], y.flat[keep], s=6, marker=marker, alpha=.45, color=color,
                   label=label, rasterized=True)


def _diagnostic_summary(ax, heading, lines):
    ax.axis('off')
    ax.set_title(heading, loc='left')
    ax.text(.02, .95, '\n'.join(lines), transform=ax.transAxes, va='top', linespacing=1.45)


def save_window(detail, row, codes, times, state, directory, spectral_config=None):
    """Plot a solved window and its bin-wise model applicability diagnostics."""
    from .arase_daw_spectral import SpectralConfig, spectral_selection

    config = spectral_config or SpectralConfig()
    directory = Path(directory)
    start, end = row['window_start'], row['window_end']
    timestamp = np.datetime_as_string(start, unit='ms').replace(':', '').replace('-', '')
    eps_symbol = _epsilon_math()
    start_text, end_text = (np.datetime_as_string(x, unit='s').replace('T', ' ') for x in (start, end))
    if start_text[:10] == end_text[:10]:
        end_text = end_text[11:]
    stamp_text = f'{start_text}–{end_text} UTC | {row["window_duration_sec"]:g} s'
    fit_text = f'${eps_symbol}$ = {row["epsilon_fit"]:.4g}' if np.isfinite(row['epsilon_fit']) else 'No fitted anisotropy'
    title = (f'Arase DAW window | {stamp_text}\n'
             f'{row["detection_status"].replace("_", " ").capitalize()} · {fit_text} · '
             f'{row["n_bins_eval"]:,}/{row["n_bins_initial"]:,} final/initial bins')
    with plt.rc_context(DIAGNOSTIC_STYLE):
        fig, ax = plt.subplots(3, 2, figsize=(20, 14), layout='constrained')
        fig.suptitle(title)
        regime, count, residual_plot, objective, regimes, decision = ax.ravel()
        _regime_strip(regime, times, codes)
        regime.set_title('Dispersion regime')
        count.set(title='Time-dependent bin support', ylabel='Bin count')
        residual_plot.set(title='Doppler DAW log residual', ylabel=F_SC_LABEL, yscale='log')
        for panel in (regime, count, residual_plot, objective):
            _grid(panel)
        regime.yaxis.set_minor_locator(NullLocator())
        for panel in (regime, count, residual_plot):
            _time_axis(panel, start, end, seconds=True)
            panel.set_xlabel('UTC')
        objective.set(title='Objective on the initial candidate bins', xlabel=f'${eps_symbol}$',
                      ylabel=r'$\mathrm{RMSE}_{\mathrm{DAW}}^{\mathrm{initial}}$ [dex]')
        if detail is not None:
            candidate, used = detail.candidate.values, detail.used.values
            initial_count, final_count = candidate.sum(axis=1), used.sum(axis=1)
            count.plot(times, initial_count, ls='--', label='Initial and final coincide'
                       if np.array_equal(initial_count, final_count) else 'Initial')
            if not np.array_equal(initial_count, final_count):
                count.plot(times, final_count, label='Final')
            count.set_title('')
            _overview_legend(count, ncol=2, title='Time-dependent bin support')
            mesh = _mesh(residual_plot, detail, detail.log_residual.isel(model=2).values,
                         cmap='RdBu_r', vmin=-.75, vmax=.75)
            fig.colorbar(mesh, ax=residual_plot, label='Log residual [dex]')
            bad_t, bad_f = np.where(detail.high_beta_outside_domain.values)
            if len(bad_t):
                residual_plot.scatter(times[bad_t], detail.freq.values[bad_f], color='0.4', s=1,
                                      label='Outside high-beta domain')
                residual_plot.set_title('')
                _overview_legend(residual_plot, title='Doppler DAW log residual')
            trials = detail.epsilon_trial.values
            objective.plot(trials, detail.log_rmse_objective)
            _set_epsilon_axis(objective, trials)
            _grid(objective)
            objective.axvline(0, color='.3', ls=':', label=f'${eps_symbol}=0$')
            objective.axvline(trials.max(), color='.45', ls='-.', label=f'Search upper limit {trials.max():g}')
            if np.isfinite(row['epsilon_fit']):
                objective.axvline(row['epsilon_fit'], color='tab:orange', ls='--', label='Optimum')
            objective.margins(x=.05)
            objective.set_title('')
            _overview_legend(objective, ncol=3, title='Objective on the initial candidate bins')
        else:
            residual_plot.text(.5, .5, 'No CWT spectrum available for fitting', ha='center',
                               transform=residual_plot.transAxes)
        lines = [r'$\mathrm{RMSE}_{\mathrm{AW}}$ / $\mathrm{RMSE}_{\mathrm{Taylor}}$ / $\mathrm{RMSE}_{\mathrm{DAW}}$ [dex]']
        for code in daw.MODEL_ORDER:
            model = state[code]
            if not model['n_bins_eval']:
                status = 'No final evaluation bins' if model['n_bins_initial'] else 'Not applicable'
                lines.append(f'{LABELS[code]} · {status}')
            else:
                rms = ' / '.join(f'{model[name]:.3f}' for name in ('log_rmse_aw', 'log_rmse_taylor', 'log_rmse_daw'))
                lines += [f'{LABELS[code]} · {rms}',
                          f'    Kinetic match {model["kinetic_match_fraction_03"]:.1%} · Coverage {model["nominal_coverage"]:.1%}']
        _diagnostic_summary(regimes, 'Regime diagnostics', lines)
        checks = (('fit_success', 'Anisotropy optimization'), ('log_rmse', r'$\mathrm{RMSE}_{\mathrm{DAW}}$'),
                  ('delta_rmse_aw', r'$\Delta\mathrm{RMSE}_{\mathrm{AW}}$'),
                  ('kinetic_match', 'Kinetic match'), ('nominal_coverage', 'Nominal coverage'),
                  ('epsilon_bound', f'${eps_symbol}$ below upper bound'))
        lines = []
        for key, label in checks:
            outcome = ('Pass' if row[f'daw_pass_{key}'] else 'Fail') if row['daw_fit_success'] else 'Unevaluable'
            lines.append(f'{label} · {outcome}')
        if row['daw_fit_success']:
            lines.append(f'Kinetic match {row["kinetic_match_fraction_03"]:.1%} · Coverage {row["f_coverage_nominal"]:.1%}')
        if not row['daw_fit_success'] and row.get('rejection_reason'):
            lines.append('Reason · ' + row['rejection_reason'].replace('_', ' '))
        _diagnostic_summary(decision, 'Window detection conditions', lines)
        path = _save(fig, directory, f'Arase_daw_window_{timestamp}.png')
        if detail is None or not used.any():
            return path

        base, matched, _ = spectral_selection(detail, config)
        selections = (('Final DAW bins', used), ('Spectral candidates', base), ('Spectral E/B matched', base & matched))
        wave = np.where(codes[:, None] == daw.IAW, detail.corrected_z.values, detail.corrected_x.values)
        wave_label = (r"KAW $|k_{x'}|\rho_{\mathrm{i}}$" + '\n' +
                      r"IAW $|k_{x'}|\max(\rho_{\mathrm{i}},d_{\mathrm{e}})$")
        va = detail.v_a_use.values[:, None]
        observed = detail.observed_ratio.values / va
        theoretical = detail.predicted_ratio.isel(model=2).values / va
        fig, (normalized, comparison) = plt.subplots(1, 2, figsize=(19, 9), layout='constrained')
        fig.suptitle(f'Observed and theoretical E/B | {stamp_text}')
        _scatter_selection(normalized, wave, observed, selections)
        # Summarize the time-varying model within wave-number intervals for each regime.
        for code in daw.MODEL_ORDER:
            good = used & (codes[:, None] == code) & (wave > 0) & np.isfinite(theoretical)
            k, y = wave[good], theoretical[good]
            if k.size and k.max() > k.min():
                edges = np.geomspace(k.min(), k.max(), 24)
                groups = np.clip(np.searchsorted(edges, k, side='right')-1, 0, len(edges)-2)
                stats = np.array([(np.median(k[groups == g]), *np.percentile(y[groups == g], (16, 50, 84)))
                                  for g in np.unique(groups)]).T
                normalized.plot(stats[0], stats[2], lw=2, color=daw.COLORS[code], label=f'{LABELS[code]} theory')
                normalized.fill_between(stats[0], stats[1], stats[3], color=daw.COLORS[code], alpha=.2)
        normalized.set(xlabel=wave_label, ylabel=r"Observed $(E_{x'}/B_{y'})/v_{\mathrm{A}}^{\mathrm{fit}}$",
                       title='Observed bins and DAW theory (median and 16–84%)')
        _scatter_selection(comparison, theoretical, observed, selections)
        comparison.set(title='E/B agreement', xlabel=r"Theoretical $(E_{x'}/B_{y'})/v_{\mathrm{A}}^{\mathrm{fit}}$",
                       ylabel=normalized.get_ylabel())
        for panel in (normalized, comparison):
            panel.set(xscale='log', yscale='log')
            _grid(panel)
        extent = (min(*comparison.get_xlim(), *comparison.get_ylim()),
                  max(*comparison.get_xlim(), *comparison.get_ylim()))
        guide = np.array(extent)
        factor = 10**config.eb_residual_max_dex
        comparison.plot(guide, guide, ls=':', color='.25', label='1:1')
        comparison.fill_between(guide, guide/factor, guide*factor, color='tab:orange', alpha=.1,
                                label=f'±{config.eb_residual_max_dex:g} dex')
        for shift in (factor, 1/factor):
            comparison.plot(guide, guide*shift, ls='--', color='tab:orange')
        comparison.set(xlim=extent, ylim=extent, aspect='equal')
        handles, labels = normalized.get_legend_handles_labels()
        extra, names = comparison.get_legend_handles_labels()
        fig.legend(handles+extra[-2:], labels+names[-2:], loc='outside lower center', ncol=4)
        _save(fig, directory, f'Arase_daw_window_{timestamp}_eb.png')

        fig, panels = plt.subplots(2, 2, figsize=(18, 13), layout='constrained')
        fig.suptitle(f'DAW approximation diagnostics | {stamp_text}')
        freq = np.broadcast_to(detail.freq.values, wave.shape)
        for plot_row, (values, label) in enumerate(((detail.omega_over_omega_i.values, r'$\omega/\Omega_{\mathrm{i}}$'),
                                                  (detail.xi_e.values, r'$\xi_{\mathrm{e}}$'))):
            for panel, x, xlabel in zip(panels[plot_row], (freq, wave), (F_SC_LABEL, wave_label)):
                _scatter_selection(panel, x, values, selections)
                panel.set(xscale='log', yscale='log', xlabel=xlabel, ylabel=label)
                for value in (.1, 1):
                    panel.axhline(value, ls='--' if value == .1 else ':', color='.4')
                _grid(panel)
        handles, labels = panels[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=3)
        _save(fig, directory, f'Arase_daw_window_{timestamp}_applicability.png')
        return path


def _overview_legend(ax, **kwargs):
    _legend(ax, loc='lower center', bbox_to_anchor=(.5, 1), borderaxespad=.25, **kwargs)


def _overview_guide(ax, limit, label, *, color='0.32'):
    ax.axhline(limit, color=color, ls='--', lw=1.15, label=label)


def _overview_ylim(ax, *values, bottom=None):
    finite = np.concatenate([np.asarray(v, dtype=float).ravel() for v in values])
    finite = finite[np.isfinite(finite)]
    low, high = finite.min(), finite.max()
    margin = .08 * max(high - low, abs(high) * .1, 1e-6)
    ax.set_ylim(low - margin if bottom is None else bottom, high + margin)


def _overview_log_axis(ax, values, *guides):
    from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

    positive = np.ravel(values)
    positive = positive[np.isfinite(positive) & (positive > 0)]
    limits = np.r_[positive, [g for g in guides if g > 0]]
    ax.set_yscale('log')
    if limits.size:
        low, high = limits.min(), limits.max()
        factor = max(1.025, (high / low)**.06)
        ax.set_ylim(low / factor, high * factor)
        if high / low < 8:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune='both'))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.4g}'))
            ax.yaxis.set_minor_formatter(NullFormatter())


def _overview_status(ax, centers, rows, states, title):
    for code, (label, color, marker) in enumerate(states):
        for row, (_, flags) in enumerate(rows):
            valid = flags == code
            ax.scatter(centers[valid], np.full(valid.sum(), row), color=color, marker=marker,
                       s=55, label=label if row == 0 else None)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.set_ylim(len(rows) - .55, -.45)
    _overview_legend(ax, ncol=len(states), title=title, title_fontsize=23)


def save_overview(summary, segments, directory, *, noise_floor=None, max_time_points=2500, standard_names=False):
    """Plot existing time and window diagnostics with their saved analysis thresholds."""
    from matplotlib.ticker import LogLocator, NullLocator

    directory = Path(directory)
    eps_symbol = _epsilon_math()
    start, end = (np.datetime64(summary.attrs[f'analysis_{key}_utc']) for key in ('start', 'end'))
    times, centers = summary.time.values, summary.window_center.values
    options = json.loads(summary.attrs['daw_fit_settings'])
    thresholds = json.loads(summary.attrs['daw_detection_thresholds'])
    spectral_settings = json.loads(summary.attrs['aw_spectral_settings'])
    saved_noise_floor = saved_limit(spectral_settings, 'magnetic_noise_floor_nT2_Hz')
    if noise_floor is not None and noise_floor != saved_noise_floor:
        raise ValueError('The plot noise floor must match the saved analysis setting.')
    noise_floor = saved_noise_floor
    min_freq = spectral_settings['min_spacecraft_frequency_hz']
    fit_available = summary.daw_fit_success.fillna(False).astype(bool).values
    psds = ('PSD_Ex_prime', 'PSD_By_prime')
    quality = ('svd_valid_mask', 'svd_anisotropy', 'EB_coherence_primed', *COI_VARS)
    pieces = []
    for piece in _segments_for_plot(segments, summary, max_time_points, variables=(*psds, *quality)):
        piece = piece.sel(freq=slice(min_freq, None))
        if not piece.sizes['freq']:
            continue
        ratio, geometry, coherence, above_noise = _eb_quality(
            piece, spectral_settings['coherence_squared_min'],
            saved_limit(spectral_settings, 'min_anisotropy'), noise_floor,
        )
        spin_pass = (summary.spin_quality_mask.reindex(time=piece.time, fill_value=False).fillna(False).astype(bool)
                     if len(times) else False)
        valid = ratio.notnull() & geometry & coherence & above_noise & spin_pass
        pieces.append(piece[list(psds)].where(valid))
    rmse_unit = r'$[\mathrm{dex}]$'
    ratio_label = r'$v_{\mathrm{A}}^{\mathrm{fit}}/v_{\mathrm{A}}^{\mathrm{obs}}$' + '\n' + r'($\log_{10}$)'
    fontsize = {**{key: max(value, 23) for key, value in STYLE.items()},
                'axes.titlesize': 25, 'axes.labelsize': 25}
    paths = []
    with plt.rc_context(fontsize):
        fig, axes = plt.subplots(11, 1, figsize=(17.5, 26), sharex=True, layout='constrained')
        fig.suptitle('Arase | Model-dependent Alfvén-speed fitting', fontsize=30)
        for ax, quantity, title, units in zip(axes[:2], psds,
                (r"Quality-screened SVD electric PSD $P_{E_{x'}}$",
                 r"Quality-screened SVD magnetic PSD $P_{B_{y'}}$"),
                (E_PSD_UNITS, B_PSD_UNITS)):
            ax.set(title=title, yscale='log', ylabel=F_SC_LABEL)
            if not pieces:
                ax.text(.5, .5, 'No CWT spectra', ha='center', va='center', transform=ax.transAxes)
                continue
            norm = _log_norm([piece[quantity].values for piece in pieces], LogNorm)
            for piece in pieces:
                _, edges = _time_edges(piece, mdates)
                values = piece[quantity].transpose('freq', 'time').values
                mesh = ax.pcolormesh(edges, _cell_edges(piece.freq.values, logarithmic=True), values,
                                     cmap='turbo', norm=norm, shading='flat', rasterized=True)
            fig.colorbar(mesh, ax=ax, label=units)
            if not any(piece[quantity].count().item() for piece in pieces):
                ax.text(.5, .5, 'No bins pass the quality cuts', ha='center', va='center', transform=ax.transAxes)

        _regime_strip(axes[5], times, summary.regime_at_time.values)
        axes[5].set_title('Dispersion model at each CWT time')
        if len(times):
            beta_names = ('beta_i_obs', 'beta_e_obs', 'beta_total')
            for name, label in zip(beta_names, (r'$\beta_{\mathrm{i}}$', r'$\beta_{\mathrm{e}}$', r'$\beta$')):
                axes[2].plot(times, summary[name], label=label)
            beta_high = options['beta_high']
            beta_total = summary.beta_total.values
            show_boundary = np.any(np.isfinite(beta_total) & (beta_total > beta_high / 2))
            if show_boundary:
                _overview_guide(axes[2], beta_high, f'Classification threshold {beta_high:g}')
            _overview_legend(axes[2], ncol=4 if show_boundary else 3)
            _overview_log_axis(axes[2], np.stack([summary[name] for name in beta_names]),
                               *([beta_high] if show_boundary else []))
            axes[2].set_ylabel(r'$\beta$')
            electron_ratio = summary.beta_e_obs / summary.mass_ratio
            scale_ratio = summary.rho_i_m / summary.d_e_m
            for ax, values, label, guide in (
                (axes[3], electron_ratio, r'$\beta_{\mathrm{e}}/(m_{\mathrm{e}}/m_{\mathrm{i}})$',
                 options['electron_beta_factor']),
                (axes[4], scale_ratio, r'$\rho_{\mathrm{i}}/d_{\mathrm{e}}$', 1.),
            ):
                ax.plot(times, values)
                _overview_guide(ax, 1., 'Unity')
                if guide != 1.:
                    _overview_guide(ax, guide, f'Classification threshold {guide:g}', color='tab:red')
                    _overview_legend(ax, ncol=2)
                _overview_log_axis(ax, values, 1., guide)
                ax.set_ylabel(label)
            axes[6].plot(times, summary.v_A_obs, label=r'$v_{\mathrm{A}}^{\mathrm{obs}}$ (HFA)', color='0.15')
            for adopted, label, color in ((False, 'unadopted', '0.60'), (True, 'adopted', 'tab:green')):
                axes[6].plot(times, summary.aw_speed.where(summary.aw_adopted == adopted), color=color,
                             label=r'$v_{\mathrm{A}}^{\mathrm{fit}}$' + f' ({label})')
            _overview_legend(axes[6], ncol=3)
            axes[7].plot(times, summary.aw_log_rmse, color='tab:brown')
            axes[8].plot(times, summary.log_va_ratio, color='tab:blue')
            axes[9].plot(times, summary.aw_n_bins)
        axes[6].set_ylabel(r'$v_{\mathrm{A}}$' + '\n' + r'$[\mathrm{km\,s^{-1}}]$')
        axes[7].set_ylabel(r'$\mathrm{RMSE}_{\mathrm{AW,fit}}$' + '\n' + rmse_unit)
        axes[8].set_ylabel(ratio_label)
        axes[9].set_ylabel('AW fit bins')
        for ax, name, key, label, unit in (
            (axes[7], 'aw_log_rmse', 'aw_rmse_dex', 'AW fit limit', ' dex'),
            (axes[9], 'aw_n_bins', 'aw_min_bins', 'Minimum bin count', ''),
        ):
            limit = options[key]
            _overview_guide(ax, limit, f'{label} {limit:g}')
            ax.set_title(f'{label} {limit:g}{unit} (dashed)')
            _overview_ylim(ax, summary[name] if name in summary else [], limit, 0, bottom=0)
        _overview_guide(axes[8], 0., 'Equal speeds')
        _overview_ylim(axes[8], summary.log_va_ratio if 'log_va_ratio' in summary else [], 0)

        ax = axes[10]
        bounds = options['aw_limits']
        for code in daw.MODEL_ORDER:
            mask = summary.regime_at_time.values == code
            scale = (r"$|k_{x'}|\max(\rho_{\mathrm{i}},d_{\mathrm{e}})$" if code == daw.IAW
                     else r"$|k_{x'}|\rho_{\mathrm{i}}$")
            ax.plot(times[mask], summary.aw_limit.values[mask] if mask.any() else [], '|',
                    color=daw.COLORS[code], label=f'{LABELS[code]}\n{scale}')
        ax.set(ylabel='Taylor cutoff', ylim=(0, 1.15 * max(bounds)))
        ticks = sorted({0., *bounds})
        ax.set_yticks(ticks, ['1/3' if np.isclose(x, 1 / 3) else f'{x:g}' for x in ticks])
        _overview_legend(ax, ncol=3)
        for ax in axes:
            _time_axis(ax, start, end)
            _grid(ax)
        for ax in axes[:2]:
            ax.set_yticks([1e-2, 1e-1, 1., 10.])
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
        axes[-1].set_xlabel('UTC')
        paths.append(_save(fig, directory, '07_alfven_speed.png' if standard_names else 'Arase_daw_observations.png'))

        fig, axes = plt.subplots(10, 1, figsize=(17.5, 25), sharex=True, layout='constrained',
                                 height_ratios=[1] * 7 + [1.45, .8, .55])
        fig.suptitle('Arase DAW | Window evaluation', fontsize=30)
        model_bars = [(daw.MODEL_NAMES[code], LABELS[code], daw.COLORS[code]) for code in daw.MODEL_ORDER]
        all_bars = model_bars + [(daw.MODEL_NAMES[code], LABELS[code], daw.COLORS[code])
                                for code in (daw.UNSUPPORTED, daw.INVALID)]
        all_bars.append(('missing_cwt', 'Missing CWT', 'white'))
        left = summary.window_start.values
        width = np.minimum(summary.window_step_sec.values, summary.window_duration_sec.values)/86400
        for ax, suffix, bars, ylabel, title in zip(
            axes[:3], ('fraction_all', 'fraction_fit', 'nominal_coverage'), (all_bars, model_bars, model_bars),
            ('Window\nfraction', 'Fit-time\nfraction', 'Coverage\nfraction'),
            ('',
             'Model composition over time contributing final evaluation bins',
             'Time contributing final evaluation bins / nominal window duration'),
        ):
            bottom = np.zeros(len(centers))
            for name, label, color in bars:
                value = summary[f'{name}_{suffix}'].values
                known = np.isfinite(value)
                ax.bar(left[known], value[known], width=width[known], bottom=bottom[known], align='edge',
                       color=color, edgecolor='0.45', label=label)
                bottom[known] += value[known]
            ax.set(ylabel=ylabel, title=title, ylim=(0, 1))
        _overview_legend(axes[0], ncol=3, title='Model composition over the nominal window', title_fontsize=23)
        known_fit = np.isfinite(summary[f'{model_bars[0][0]}_fraction_fit'].values)
        axes[1].plot(centers[~known_fit], np.full((~known_fit).sum(), .5), 'x', color='0.35', ms=8,
                     label='No contributing fit time')
        if (~known_fit).any():
            axes[1].set_title('Model composition over fit time (× shows no contributing fit time)')
        limit = thresholds['nominal_coverage_min']
        _overview_guide(axes[2], limit, 'Detection threshold')
        axes[2].set_title(f'Fit time / nominal window duration · ≥ {limit:g} (dashed)')

        for name, label in [('log_rmse_aw', r'$\mathrm{RMSE}_{\mathrm{AW}}$'),
                            ('log_rmse_taylor', r'$\mathrm{RMSE}_{\mathrm{Taylor}}$'),
                            ('log_rmse_daw', r'$\mathrm{RMSE}_{\mathrm{DAW}}$')]:
            axes[3].plot(centers, summary[name], 'o', label=label)
        rmse_limit = thresholds['log_rmse_max']
        _overview_guide(axes[3], rmse_limit, rf'$\mathrm{{RMSE}}_{{\mathrm{{DAW}}}}\leq {rmse_limit:g}$')
        _overview_legend(axes[3], ncol=4)
        axes[3].set_ylabel('Model RMSE\n' + rmse_unit)
        _overview_ylim(axes[3], summary.log_rmse_aw, summary.log_rmse_taylor, summary.log_rmse_daw,
                       rmse_limit, 0., bottom=0.)

        improvement = thresholds['delta_rmse_aw_min']
        ax = axes[4]
        ax.plot(centers, summary.delta_rmse_aw, 'o')
        ax.axhline(0., color='0.55', ls=':', lw=1.)
        _overview_guide(ax, improvement, 'Detection threshold')
        ax.set(ylabel=r'$\Delta\mathrm{RMSE}_{\mathrm{AW}}$' + '\n' + rmse_unit,
               title=rf'$\mathrm{{RMSE}}_{{\mathrm{{AW}}}}-\mathrm{{RMSE}}_{{\mathrm{{DAW}}}}\geq {improvement:g}$ dex (dashed)')
        _overview_ylim(ax, summary.delta_rmse_aw, improvement, 0.)

        limit = thresholds['kinetic_match_fraction_min']
        ax = axes[5]
        ax.plot(centers, summary.kinetic_match_fraction_03, 'o', clip_on=False)
        _overview_guide(ax, limit, 'Detection threshold')
        ax.set(ylabel='Kinetic-match\nfraction', ylim=(0, 1),
               title=f'Kinetic-scale matches within 0.3 dex / initial bins\n≥ {limit:g} (dashed)')

        limit = options['epsilon_max']
        ax = axes[6]
        epsilon = summary.epsilon_fit.values
        positive = np.isfinite(epsilon) & (epsilon > 0)
        log_epsilon = np.log10(epsilon[positive])
        log_limit = np.log10(limit)
        ax.plot(centers[positive], log_epsilon, 'o')
        _overview_guide(ax, log_limit, 'Upper bound')
        ax.set(ylabel=rf"$\log_{{10}}{eps_symbol}$",
               title=rf"${eps_symbol}=|k_{{\parallel}}|/|k_{{x'}}|$ · Upper bound {limit:g} (dashed)")
        _overview_ylim(ax, log_epsilon, log_limit - 1., log_limit)
        zero = epsilon == 0
        if zero.any():
            ax.plot(centers[zero], np.full(zero.sum(), .035), 'v', color='0.25',
                    transform=ax.get_xaxis_transform())
            ax.set_title(ax.get_title() + '\n' + f'▼ ${eps_symbol}=0$ (no logarithm)')

        criteria = [('log_rmse', r'$\mathrm{RMSE}_{\mathrm{DAW}}$'),
                    ('delta_rmse_aw', r'$\Delta\mathrm{RMSE}_{\mathrm{AW}}$'),
                    ('kinetic_match', 'Kinetic match'), ('nominal_coverage', 'Coverage'),
                    ('epsilon_bound', f'${eps_symbol}$ below bound')]
        _overview_status(axes[7], centers, [
            (label, np.where(fit_available, summary[f'daw_pass_{key}'].fillna(False).astype(bool), 2))
            for key, label in criteria
        ], [('Fail', '#ab4533', 'x'), ('Pass', '#19734f', 'o'), ('Unevaluable', '0.55', 's')],
           'DAW detection criteria')

        # Timestamp support is clipped at each window boundary. Do not infer a
        # negative mixed flag across missing or invalid data beyond one cadence.
        cadence = (float(np.nanmedian(summary.sampling_interval_sec))
                   if 'sampling_interval_sec' in summary and len(times) else 0.)
        unknown = ((summary.missing_cwt_fraction_all * summary.window_duration_sec > cadence + 1e-8)
                   | (summary.invalid_fraction_all > 0)).values
        _overview_status(axes[8], centers, [
            (label, np.where(summary[name].fillna(False).astype(bool), 1, np.where(unknown, 2, 0)))
            for name, label in (('high_low_beta_transition_all', 'High/Low-beta KAW'),
                                ('kaw_iaw_transition_all', 'KAW/IAW'))
        ], [('Not mixed', '#337fb5', 'o'), ('Mixed', '#8451a4', 'D'), ('Unknown', '#be882a', '^')],
           'Model mixture over the nominal window')

        final = np.where(fit_available, summary.daw_detected.fillna(False).astype(bool), 2)
        _overview_status(axes[9], centers, [('DAW detection', final)],
                         [('Not detected', '0.32', 'x'), ('Detected', '#19734f', '*'),
                          ('Unevaluable', '0.55', 's')], 'Window outcome')
        for ax in axes:
            _time_axis(ax, start, end)
            _grid(ax)
        for ax in axes[7:]:
            ax.yaxis.set_minor_locator(NullLocator())
        axes[-1].set_xlabel('UTC')
        paths.append(_save(fig, directory, '08_daw_detection.png' if standard_names else 'Arase_daw_windows.png'))
    return paths


def save_model_comparison(directory, *, ion_mass_kg, epsilon=.001, v_a_over_vthi=10., flow_over_vthi=.1,
                          beta_high=.5, electron_beta_factor=1., observed=None):
    """Illustrate the three relations and pure IAW limit on representative inputs."""
    from scipy.constants import electron_mass

    directory = Path(directory)
    eta = electron_mass / ion_mass_kg
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(17, 10), layout='constrained')
        ax = axes.ravel()
        x = np.geomspace(.02, 200, 400)
        for code, beta_i, beta_e in ((daw.HIGH, .7, .21), (daw.LOW, .05, .015),
                                     (daw.IAW, eta*.8, eta*.25), (3, eta*.8, eta*.25)):
            tau, beta = beta_e / beta_i, beta_i + beta_e
            a = np.sqrt(eta / beta_i)
            phase, eb = (daw.phase_and_eb(code, x, x*a, tau, beta) if code < 3
                         else (1/np.hypot(1, x*a), np.hypot(1, x*a)))
            if code == daw.HIGH:
                phase = np.where(x <= 1/3, 1., np.where(x >= 3, phase, np.nan))
                eb = np.where(x <= 1/3, 1., np.where(x >= 3, eb, np.nan))
            omega = epsilon * v_a_over_vthi * x * phase
            xt = x + omega / flow_over_vthi
            xi = v_a_over_vthi * np.sqrt(eta / tau) * phase
            for panel, values in zip(ax, (phase, eb, omega, xi, xt, x/xt)):
                panel.plot(x, values, label=LABELS[code] if code < 3 else 'Pure IAW limit',
                           color=daw.COLORS[code], ls='--' if code == 3 else '-')
                panel.set(xscale='log', yscale='log', xlabel=r"$|k_{x'}|\rho_{\mathrm{i}}$")
                _grid(panel)
        for panel, title in zip(ax, ('Phase speed factor F', 'E/B factor G', r'$\omega/\Omega_{\mathrm{i}}$', r'$\xi_{\mathrm{e}}$',
                                      r"Taylor $|k_{x'}^{\mathrm{T}}|\rho_{\mathrm{i}}$",
                                      r"$|k_{x'}^{\mathrm{fit}}|/|k_{x'}^{\mathrm{T}}|$")):
            panel.set_title(title)
        ax[0].legend()
        fig.suptitle(f'DAW dispersion and polarization | ${_epsilon_math()}$ = {epsilon:g}\n'
                     rf'Representative inputs | $v_\mathrm{{A}}/v_{{\mathrm{{th}},\mathrm{{i}}}}$ = {v_a_over_vthi:g}, '
                     rf'$U/v_{{\mathrm{{th}},\mathrm{{i}}}}$ = {flow_over_vthi:g}', fontsize=18, bbox=CAPTION_BOX)
        comparison = _save(fig, directory, 'Arase_daw_model_comparison.png')

    with plt.rc_context({key: max(size, 20) for key, size in STYLE.items()}):
        classification = _save_beta_regimes(directory, eta, beta_high, electron_beta_factor, observed)
    return comparison, classification


def _save_beta_regimes(directory, mass_ratio, beta_high, electron_beta_factor, observed):
    """Show the representative classification and the measured beta trajectory."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

    tracks = []
    if observed is not None:
        observed = observed.sortby('time')
        times = observed.time.values
        bi, be = observed.beta_i_obs.values, observed.beta_e_obs.values
        valid = np.isfinite(bi) & np.isfinite(be) & (bi > 0) & (be > 0)
        indices = np.flatnonzero(valid)
        if indices.size:
            intervals = np.diff(times) / np.timedelta64(1, 's')
            if 'sampling_interval_sec' in observed:
                cadence = observed.sampling_interval_sec.values
                gaps = intervals > 1.5 * np.maximum(cadence[1:], cadence[:-1])
            else:
                positive = intervals[intervals > 0]
                gaps = intervals > 1.5 * np.median(positive) if positive.size else np.zeros_like(intervals, bool)
            boundaries = np.flatnonzero(np.diff(valid) | gaps) + 1
            tracks = [idx for idx in np.split(np.arange(len(times)), boundaries) if valid[idx[0]]]
            offsets = mdates.date2num(times[indices])
    has_track = bool(tracks)
    differing_models = {}
    if has_track and 'regime_at_time' in observed:
        saved_models = observed.regime_at_time.values[indices]
        background_models = daw.classify_regime(bi[indices], be[indices], mass_ratio,
                                                beta_high=beta_high, electron_beta_factor=electron_beta_factor)
        differing_models = {
            code: indices[(saved_models == code) & (background_models != code)]
            for code in daw.REGIME_ORDER if np.any((saved_models == code) & (background_models != code))
        }
    lowest, highest = mass_ratio / 100, max(beta_high, mass_ratio) * 10
    electron_factor_label = '' if electron_beta_factor == 1 else rf'{electron_beta_factor:g}\,'
    electron_boundary_label = rf'$\beta_{{\mathrm{{e}}}}={electron_factor_label}m_{{\mathrm{{e}}}}/m_{{\mathrm{{i}}}}$'

    def zoom_limits(values):
        low, high = np.log10([values.min(), values.max()])
        margin = max(.05, .18 * (high - low))
        return (10**(low - margin), 10**(high + margin))

    fig, panels = plt.subplots(1, 2 if has_track else 1, squeeze=False,
                                figsize=(19, 10) if has_track else (12, 10), layout='constrained')
    panels = panels[0]
    fig.suptitle(rf'DAW regimes | Representative $m_{{\mathrm{{i}}}}/m_{{\mathrm{{e}}}}={1/mass_ratio:.0f}$',
                 fontsize=25)
    if has_track:
        ranges = [
            ((min(lowest, bi[indices].min()), max(highest, bi[indices].max())),
             (min(lowest, be[indices].min()), max(highest, be[indices].max()))),
            (zoom_limits(bi[indices]), zoom_limits(be[indices])),
        ]
    else:
        ranges = [((lowest, highest), (lowest, highest))]
    boundary_handles = []
    for i, (ax, (xlim, ylim)) in enumerate(zip(panels, ranges)):
        x, y = np.geomspace(*xlim, 420), np.geomspace(*ylim, 420)
        categories = daw.classify_regime(x[None, :], y[:, None], mass_ratio,
                                         beta_high=beta_high, electron_beta_factor=electron_beta_factor)
        ax.pcolormesh(x, y, categories, cmap=ListedColormap(daw.COLORS),
                      norm=BoundaryNorm(np.arange(-.5, len(daw.COLORS)+.5), len(daw.COLORS)),
                      shading='auto', alpha=.46, rasterized=True)
        low, high = max(xlim[0], beta_high - ylim[1]), min(xlim[1], beta_high - ylim[0])
        x_boundary = np.linspace(low, high, 300) if high > low else np.empty(0)
        boundary, = ax.plot(x_boundary, beta_high - x_boundary, color='black',
                            label=rf'$\beta_{{\mathrm{{i}}}}+\beta_{{\mathrm{{e}}}}={beta_high:g}$')
        electron_boundary = ax.axhline(mass_ratio*electron_beta_factor, color='black', ls='--',
                                       label=electron_boundary_label)
        reference = ax.axvline(mass_ratio, color='black', ls=':', label=r'$\beta_{\mathrm{i}}=m_{\mathrm{e}}/m_{\mathrm{i}}$ (reference)')
        boundary_handles = [boundary, electron_boundary, reference]
        if has_track:
            for track in tracks:
                ax.plot(bi[track], be[track], lw=1.55, color='0.20', zorder=5)
            mesh = ax.scatter(bi[indices], be[indices], c=offsets, cmap='viridis', s=12, zorder=6, rasterized=True)
            ax.scatter(bi[indices[0]], be[indices[0]], s=96, facecolor='white', edgecolor='black', zorder=7)
            ax.scatter(bi[indices[-1]], be[indices[-1]], s=160, marker='*', color='black', zorder=7)
            for code, marked in differing_models.items():
                ax.scatter(bi[marked], be[marked], s=130, marker='s', facecolors='none',
                           edgecolors=daw.COLORS[code], linewidths=1.8, zorder=8)
        ax.set(xscale='log', yscale='log', xlabel=r'$\beta_{\mathrm{i}}$', ylabel=r'$\beta_{\mathrm{e}}$',
               xlim=xlim, ylim=ylim)
        ax.set_title(('Full classification' if i == 0 else 'Event detail'), fontsize=20)
        _grid(ax)
        if i == 1:
            for axis, (lo, hi) in zip((ax.xaxis, ax.yaxis), (xlim, ylim)):
                if hi / lo < 8:
                    axis.set_major_locator(MaxNLocator(nbins=5, prune='both'))
                    axis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.3g}'))
                    axis.set_minor_formatter(NullFormatter())
    handles = boundary_handles + [Patch(color=daw.COLORS[code], alpha=.46, label=LABELS[code])
                                  for code in daw.REGIME_ORDER if code != daw.INVALID or code in differing_models]
    if has_track:
        from matplotlib.lines import Line2D

        colorbar = fig.colorbar(mesh, ax=panels.tolist(), label='Trajectory time [UTC]', pad=.02)
        if offsets[-1] > offsets[0]:
            locator = mdates.AutoDateLocator(minticks=3, maxticks=5, tz='UTC')
            colorbar.locator = locator
            colorbar.formatter = mdates.DateFormatter('%H:%M:%S', tz='UTC')
            colorbar.update_ticks()
        else:
            colorbar.set_ticks([offsets[0]], labels=[str(times[indices[0]])[11:19]])
        handles += [
            Line2D([], [], color='black', marker='o', markerfacecolor='white', linestyle='none', label='First valid sample'),
            Line2D([], [], color='black', marker='*', linestyle='none', label='Last valid sample'),
        ]
        if differing_models:
            handles.append(Line2D([], [], color='0.3', marker='s', markerfacecolor='none', linestyle='none',
                                  label='Outline shows actual model where it differs'))
        if 'regime_at_time' in observed:
            regimes = observed.regime_at_time.values[indices]
            visited = [LABELS[code] for code in daw.REGIME_ORDER if np.any(regimes == code)]
            panels[-1].set_title('Event detail\nSaved models: ' + ', '.join(visited), fontsize=19)
    fig.legend(handles=handles, loc='outside lower center', ncol=3 if has_track else 2, fontsize=18)
    return _save(fig, directory, 'Arase_daw_beta_regimes.png')


SAMPLE_FLUX_LINTHRESH = 1e-7  # mW m^-2 Hz^-1


def save_time_diagnostic(detail, segments, target, directory, spectral_config=None, coherence_min=None, min_anisotropy=None):
    """Draw the selected CWT sample using the fitted window anisotropy."""
    from .arase_daw_spectral import SpectralConfig

    config = spectral_config or SpectralConfig()
    stamp = np.datetime64(target, 'ns')
    i = np.argmin(np.abs(detail.time.values - stamp))
    sample = detail.isel(time=i)
    timestamp = sample.time.values
    if abs(timestamp-stamp)/np.timedelta64(1, 's') > sample.sampling_interval_sec.item()/2:
        raise ValueError(f'No CWT sample near {target} UTC')
    source = next(ds for ds in segments if timestamp in ds.get_index('time'))
    names = ('svd_anisotropy', 'Q_B', 'G_E2', 'EB_coherence_primed', 'EB_phase_primed', 'Spara_Ex_prime_By_prime')
    spectrum = source[[name for name in names if name in source]].sel(time=timestamp).reindex(freq=sample.freq).load()
    code = sample.regime_at_time.item()
    with plt.rc_context(DIAGNOSTIC_STYLE):
        fig, axes = plt.subplots(4, 3, figsize=(22, 17), sharex=True, layout='constrained')
        ax = axes.ravel()
        mass = sample.mass_ratio.item()
        window = f'{detail.attrs["window_start"].replace("T", " ")}–{detail.attrs["window_end"].split("T")[-1]} UTC'
        fig.suptitle(f'Arase DAW sample | {str(timestamp)[:23]} UTC | {LABELS[code]}\n'
                     f'Window {window}\n'
                     + rf'$\beta_{{\mathrm{{i}}}}={sample.beta_i.item():.3g}$ · '
                     + rf'$\beta_{{\mathrm{{e}}}}={sample.beta_e.item():.3g}$ · '
                     + rf'$m_{{\mathrm{{e}}}}/m_{{\mathrm{{i}}}}={mass:.3g}$')
        x = sample.x_taylor
        y = x * sample.d_e_m/sample.rho_i_m
        wave = ((x, sample.corrected_x, r"$|k_{x'}|\rho_{\mathrm{i}}$", config.kinetic_min_kaw if code != daw.IAW else None),
                (y, sample.corrected_y, r"$|k_{x'}|d_{\mathrm{e}}$", None),
                (x*sample.rho_e_m/sample.rho_i_m, sample.k_perp_rho_e, r"$|k_{x'}|\rho_{\mathrm{e}}$", config.electron_scale_max),
                (np.maximum(x,y), sample.corrected_z, r"$|k_{x'}|\max(\rho_{\mathrm{i}},d_{\mathrm{e}})$",
                 config.kinetic_min_iaw if code == daw.IAW else None))
        daw_min = saved_limit(detail.attrs, 'daw_initial_taylor_min')
        high_beta_min = saved_limit(detail.attrs, 'high_beta_taylor_and_corrected_min')
        daw_limits = (high_beta_min if code == daw.HIGH else daw_min if code == daw.LOW else None,
                      None, saved_limit(detail.attrs, 'daw_taylor_electron_scale_max'),
                      daw_min if code == daw.IAW else None)
        for panel, (taylor, corrected, label, guide), daw_guide in zip(ax, wave, daw_limits):
            panel.plot(sample.freq, taylor, label='Taylor', color='tab:blue', ls='--')
            panel.plot(sample.freq, corrected, label='Doppler corrected', color='tab:orange')
            if guide is not None:
                text = 'DAW and spectral selection' if guide == daw_guide else 'Spectral selection'
                panel.axhline(guide, color='.4', ls=':', label=f'{text} {guide:g}')
            if daw_guide is not None and daw_guide != guide:
                panel.axhline(daw_guide, color='.5', ls='-.', label=f'DAW selection {daw_guide:g}')
            panel.set(yscale='log', ylabel=label)
            _overview_legend(panel, ncol=2)
        anisotropy_gates = [value for value in (saved_limit(source.attrs, 'svd_min_anisotropy'), min_anisotropy)
                            if value is not None]
        settings = (
            (r'$A_{\mathrm{B}}$', max(anisotropy_gates, default=None), (0, 1)),
            (r'$Q_{\mathrm{B}}$', saved_limit(source.attrs, 'svd_max_Q_B'), None),
            (r'$G_{\mathrm{E}}^2$', saved_limit(source.attrs, 'svd_max_noise_gain_squared'), None),
            (r'$R^2$', coherence_min, (0, 1)),
            (r'$|\Delta\phi_{\mathrm{EB}}|$ [deg]', None, (0, 180)),
            (r"$S_\parallel^{x'y'}$"+'\n'+FLUX_PSD_UNITS, None, None),
        )
        for panel, name, (label, guide, limits) in zip(ax[4:], names, settings):
            if name in spectrum:
                values = spectrum[name]
                if name == 'EB_phase_primed':
                    values = abs(values)
                    for boundary in (60, 120):
                        panel.axhline(boundary, ls='--', color='.4')
                if name == 'Spara_Ex_prime_By_prime':
                    values = values*1e3
                    panel.set_yscale('symlog', linthresh=SAMPLE_FLUX_LINTHRESH)
                    panel.set_title(r'Symlog · linear within $\pm10^{-7}$')
                panel.plot(sample.freq, values, color=FIELD_COLORS['poynting'] if name.startswith('Spara') else None)
            if guide is not None:
                panel.axhline(guide, color='.4', ls='--')
                panel.set_title(f'Quality threshold {guide:g}')
            if name in ('Q_B', 'G_E2'):
                reference = 3 if name == 'Q_B' else 10
                if guide != reference:
                    panel.axhline(reference, ls=':', color='.5')
                    panel.set_title((f'Limit {guide:g} · ' if guide is not None else '') + f'Reference {reference:g}')
            panel.set_ylabel(label)
            if limits:
                panel.set_ylim(*limits)
        ax[10].plot(sample.freq, sample.observed_ratio, label='Observed', color='0.2')
        for name in sample.model.values:
            ax[10].plot(sample.freq, sample.predicted_ratio.sel(model=name), label=name)
        ax[10].set(yscale='log', ylabel=r"$E_{x'}/B_{y'}$ $[\mathrm{km\,s^{-1}}]$")
        _overview_legend(ax[10], ncol=2)
        ax[11].plot(sample.freq, sample.omega_over_omega_i, label=r'$\omega/\Omega_{\mathrm{i}}$')
        ax[11].plot(sample.freq, sample.xi_e, label=r'$\xi_{\mathrm{e}}$')
        ax[11].set(yscale='log', ylabel='Approximation diagnostics')
        for value in (.1, 1):
            ax[11].axhline(value, color='.4', ls='--' if value == .1 else ':')
        _overview_legend(ax[11], ncol=2)
        bad = sample.freq.values[sample.high_beta_outside_domain.values]
        for panel in ax:
            panel.set_xscale('log')
            if bad.size:
                panel.scatter(bad, np.full(bad.size, .04), marker='|', transform=panel.get_xaxis_transform(), color='.4')
            _grid(panel)
        if bad.size:
            fig.supxlabel('Gray marks indicate bins outside the high-beta model domain')
        for panel in axes[-1]:
            panel.set_xlabel(F_SC_LABEL)
        return _save(fig, Path(directory), f'Arase_daw_sample_{str(timestamp)[:19].replace(":", "")}.png')


def save_context(start, end, parameter, velocity, orbit, geomag, observed, segments, directory,
                 *, ion_velocity=None, spacecraft_velocity=None, dpi=150, include_plasma=True):
    """Draw context and velocity, with an optional plasma parameter figure."""
    import xarray as xr
    from scipy.constants import elementary_charge, electron_mass, mu_0

    directory = Path(directory)
    paths = []
    context_style = {key: max(size, 20) for key, size in STYLE.items()}

    def panel(ax, series, ylabel, *, log=False):
        for label, data in series:
            data = data.sel(time=slice(start, end))
            if data.size:
                ax.plot(data.time, data.where(data > 0) if log else data, label=label,
                        marker='.' if int(np.isfinite(data).sum()) == 1 else None)
        if log and any(np.any(np.asarray(line.get_ydata()) > 0) for line in ax.lines):
            ax.set_yscale('log')
        ax.set_ylabel(ylabel)
        _time_axis(ax, start, end)
        _grid(ax)
        if len(ax.lines) > 1:
            _legend(ax, loc='lower center', bbox_to_anchor=(.5, 1), ncol=3, borderaxespad=.25)
        if not any(np.isfinite(np.asarray(line.get_ydata(), dtype=float)).any() for line in ax.lines):
            ax.text(.5, .5, 'No valid observations in this interval', transform=ax.transAxes,
                    ha='center', va='center', bbox=CAPTION_BOX)

    def write(series, title, filename):
        fig, axes = plt.subplots(len(series), 1, figsize=(15, 2.9*len(series)), sharex=True,
                                 squeeze=False, layout='constrained')
        fig.get_layout_engine().set(h_pad=.10, hspace=.025)
        axes = axes[:, 0]
        fig.suptitle(title, fontsize=max(26, context_style['font.size']))
        for ax, (signals, ylabel, log) in zip(axes, series):
            panel(ax, signals, ylabel, log=log)
        axes[-1].set_xlabel('UTC')
        paths.append(_save(fig, directory, filename, dpi=dpi))

    with plt.rc_context(context_style):
        location = [(name, data) for name, data in orbit.items()]
        indices = {name.removeprefix('geomag_').removesuffix('_nT'): data.dropna('time')
                   for name, data in geomag.data_vars.items()}
        if 'geomag_Dst_nT' in parameter:
            indices['Dst'] = parameter.geomag_Dst_nT
        context = [([(label, data)], label.replace(' (90°)', '\n(90°)'), False) for label, data in location]
        for names, label in (({'AE', 'AL', 'AO', 'AU'}, 'Auroral indices'), ({'Dst', 'SYM_H'}, 'Dst and SYM-H')):
            context.append(([(name.replace('SYM_H', 'SYM-H'), data) for name, data in indices.items() if name in names],
                            label + '\n' + r'$[\mathrm{nT}]$', False))
        write(context, 'Arase observation context', '01_observation_context.png')

        if include_plasma:
            omega = 2*np.pi*observed.ion_cycl_freq_Hz
            rhoi = observed.ion_thermal_speed / omega
            rhoe = np.sqrt(2*elementary_charge*observed.temp_electron_eV/electron_mass) / (
                elementary_charge*observed.B_total_nT*1e-9/electron_mass
            )
            de = np.sqrt(electron_mass/(mu_0*observed.n_e_obs*1e6*elementary_charge**2))
            write([
                ([('Background', parameter.B_total_nT)], r'$B_0$ $[\mathrm{nT}]$', False),
                ([('HFA', observed.n_e_obs)], r'$n_{\mathrm{e}}$ [cm$^{-3}$]', True),
                ([('Ion', observed.temp_ion_eV), ('Electron', observed.temp_electron_eV)], r'Temperature $[\mathrm{eV}]$', True),
                ([('Ion / electron', observed.temp_ion_eV/observed.temp_electron_eV)], r'$T_{\mathrm{i}}/T_{\mathrm{e}}$', True),
                ([(r'$\beta_{\mathrm{i}}$', observed.beta_i_obs), (r'$\beta_{\mathrm{e}}$', observed.beta_e_obs),
                  (r'$\beta$', observed.beta_i_obs+observed.beta_e_obs)], r'$\beta$', True),
                ([(r'$\rho_{\mathrm{i}}$', rhoi*1e-3), (r'$\rho_{\mathrm{e}}$', rhoe*1e-3),
                  (r'$d_{\mathrm{e}}$', de*1e-3)], r'Characteristic scale $[\mathrm{km}]$', True),
                ([(r'$\rho_{\mathrm{i}}/d_{\mathrm{e}}$', rhoi/de),
                  (r'$\rho_{\mathrm{e}}/d_{\mathrm{e}}$', rhoe/de),
                  (r'$\rho_{\mathrm{e}}/\rho_{\mathrm{i}}$', rhoe/rhoi)], 'Scale ratio', True),
                ([(label, velocity[name]*1e-3) for name, label in (
                    ('Alfven_speed_HFA', r'$v_{\mathrm{A}}^{\mathrm{obs}}$'),
                    ('ion_thermal_speed', r'$v_{\mathrm{th},\mathrm{i}}$'),
                    ('electron_thermal_speed', r'$v_{\mathrm{th},\mathrm{e}}$'),
                    ('ion_acoustic_speed', r'$c_{\mathrm{s}}$'),
                ) if name in velocity], r'Characteristic speed $[\mathrm{km\,s^{-1}}]$', True),
            ], 'Arase plasma parameters', '02_plasma_parameters.png')

        def vector_series(vector):
            if vector is None:
                return []
            axis = next(dim for dim in vector.dims if dim != 'time')
            return [(label, vector.isel({axis: i}, drop=True)*1e-3) for i, label in enumerate(('x', 'y', 'z'))]

        vx, vy = observed.sys_velocity_x, observed.sys_velocity_y
        flow_parts = []
        for source in segments:
            time = source.get_index('time').intersection(observed.get_index('time'))
            if time.empty:
                continue
            stride = max(1, int(np.ceil(len(time)/1500)))
            axes = source[['svd_kperp_hat_x_FAC', 'svd_kperp_hat_y_FAC']].sel(time=time[::stride]).load()
            projection = abs(vx.sel(time=axes.time)*axes.svd_kperp_hat_x_FAC
                             + vy.sel(time=axes.time)*axes.svd_kperp_hat_y_FAC)
            flow_parts.append(projection.median('freq', skipna=True))
        flow = [('Median over frequency', xr.concat(flow_parts, dim='time').sortby('time')*1e-3)] if flow_parts else []
        speed_unit = '\n' + r'$[\mathrm{km\,s^{-1}}]$'
        write([
            (vector_series(ion_velocity), r'$\mathbf{V}_{\mathrm{i}}$' + speed_unit, False),
            (vector_series(spacecraft_velocity), r'$\mathbf{V}_{\mathrm{sc}}$' + speed_unit, False),
            ([(label, velocity[f'sys_velocity_{label}']*1e-3) for label in ('x', 'y', 'z')
              if f'sys_velocity_{label}' in velocity], r'$\mathbf{V}_{\mathrm{sys}}$' + speed_unit, False),
            ([('Perpendicular', np.hypot(vx, vy)*1e-3), *flow], 'Projected speed' + speed_unit, False),
        ], 'Arase FAC velocities', '03_velocity.png')
    return paths

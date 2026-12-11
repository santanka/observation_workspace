"""Figures for local Arase wave-number orientation diagnostics."""

from pathlib import Path

import pandas as pd

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
import numpy as np

from .arase_daw_products import window_title
from .arase_polarization import STAGES
from .kaw_wavelet_plots import F_SC_LABEL, _grid, _save, figure_output

STYLE = {'font.size': 15, 'axes.titlesize': 19, 'axes.labelsize': 18,
         'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15,
         'legend.title_fontsize': 15, 'figure.titlesize': 20, 'mathtext.fontset': 'cm'}
PHI = r'$\varphi_k$ [$^\circ$]'
THETA = r'$\theta_k$ [$^\circ$]'
PK = r'$\mathcal{P}_k$'
GAIN = r'$G_{\mathrm{E}}^2$'
CV = r'$C_V$'
STAGE_LABELS = ('Magnetic SVD', 'Electric-field geometry', 'SVD and spin quality',
                'Initial DAW candidates', 'Final DAW evaluation', 'Kinetic-scale all valid', 'Kinetic-scale E/B matched')
SELECT = (('kinetic_all', 'All valid', '--', 'o'), ('kinetic_eb_matched', 'E/B matched', '-', 'D'))
REGIMES = {'kaw': 'KAW', 'iaw': 'FLR-affected IAW', 'daw_all': 'Combined DAW'}
SCALE_LABELS = {'frequency': F_SC_LABEL, 'rho_i': r"$|k_{x'}|\rho_{\mathrm{i}}$",
                'd_e': r"$|k_{x'}|d_{\mathrm{e}}$",
                'iaw_scale': r"$|k_{x'}|\max(\rho_{\mathrm{i}},d_{\mathrm{e}})$"}


def _time(ax):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))

    def label(value, _):
        stamp = mdates.num2date(value, tz='UTC')
        return stamp.strftime('%H:%M' if stamp.second == stamp.microsecond == 0 else '%H:%M:%S')

    ax.xaxis.set_major_formatter(FuncFormatter(label))
    _grid(ax)


def _legend(fig, ax, ncol=3):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='outside lower center', ncol=ncol)


def _stairs(ax, data, field, **kwargs):
    low, high = data[f'{field}_lower'].values, data[f'{field}_upper'].values
    ax.stairs(data.values / (high-low), np.r_[low, high[-1]], **kwargs)


def plot_window(row, preview, folder, detected):
    title = window_title(row.window_start.values, row.window_end.values, row.window_duration_sec.item())
    if np.isfinite(preview.theta_k).any():
        fields = (
            ('phi_k', PHI, 'twilight_shifted', 0., 180.),
            ('theta_k', THETA, 'viridis', 0., 90.),
            ('polarization_index', PK, 'RdBu_r', -1., 1.),
            ('G_E2', GAIN, 'magma', 1., None),
            ('C_V', CV, 'viridis', 0., 1.),
        )
        # The existing event-scale SVD figure already shows the axial angle.
        # The window supplement uses the folded angle and adds the other diagnostics.
        with plt.rc_context(STYLE):
            fig, axs = plt.subplots(4, 1, figsize=(15, 13), sharex=True, layout='constrained')
            fig.suptitle(f'Wave-number orientation and quality | {title}')
            for ax, (name, label, cmap, low, high) in zip(axs, fields[1:]):
                values = preview[name].values
                norm = None
                if high is None:
                    valid = values[np.isfinite(values)]
                    high = max(2., float(np.percentile(valid, 99))) if len(valid) else 2.
                    norm = LogNorm(low, high) if high > 10 else None
                limits = dict(norm=norm) if norm is not None else dict(vmin=low, vmax=high)
                mesh = ax.pcolormesh(preview.time.values, preview.freq.values, values.T, cmap=cmap,
                                     shading='nearest', **limits)
                fig.colorbar(mesh, ax=ax, label=label)
                ax.set(yscale='log', ylabel=F_SC_LABEL)
                _time(ax)
            axs[-1].set_xlim(row.window_start.values, row.window_end.values)
            axs[-1].set_xlabel('UTC')
            _save(fig, Path(folder), 'polarization_orientation_spectrogram.png')
    if detected:
        with plt.rc_context(STYLE):
            for regime in _window_regimes(row):
                _window_distribution(row, title, Path(folder), regime)
    else:
        with plt.rc_context(STYLE):
            data = row.sel(regime='all_plasma', propagation='all', weighting='time')
            if data.n_bins.sel(stage='magnetic_svd').item():
                _stage_plot(data, Path(folder), f'Magnetic SVD and quality screening | {title}',
                            stages=STAGES[:3], filename='polarization_quality_screening.png')


def _window_regimes(row):
    count = row.n_bins.sel(stage='kinetic_all', propagation='all')
    return [regime for regime in REGIMES if row.get(f'plot_{regime}', count.sel(regime=regime) > 0).item()
            and count.sel(regime=regime).item() > 0]


def _window_distribution(row, title, folder, regime):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, layout='constrained')
    fig.suptitle(f'{REGIMES[regime]} | Kinetic-scale wave-number orientation\n{title}')
    for ax, phase in zip(axes.flat, row.propagation.values):
        view = row.sel(regime=regime, propagation=phase, weighting='time')
        notes = []
        for stage, label, ls, marker in SELECT:
            data = view.sel(stage=stage)
            n = int(data.n_bins.item())
            if n:
                _stairs(ax, data.phi_fraction, 'phi', linestyle=ls, color='tab:blue' if marker == 'o' else 'tab:orange',
                        label=label)
                notes.append(rf'{label} · $\langle\mathcal{{P}}_k\rangle={data.mean_polarization_index.item():.2f}$'
                             rf' · $R_k={data.R_k.item():.2f}$ · {n:,} bins')
        ax.axhline(1/180, color='.35', ls=':', label='Isotropic axial distribution')
        ax.set(title=str(phase).capitalize() + '\n' + ('\n'.join(notes) if notes else 'No kinetic-scale bins'),
               xlim=(0, 180), xlabel=PHI, ylabel='Probability density [degree⁻¹]')
        _grid(ax)
    _legend(fig, axes.flat[0])
    _save(fig, folder, f'polarization_propagation_{regime}.png')


def _stage_plot(data, folder, title, *, stages=STAGES, filename='polarization_stage_distributions.png'):
    fig, axes = plt.subplots(1, 3, figsize=(23, 7.5), layout='constrained')
    fig.suptitle(title)
    for ax, name, label, bounds in zip(axes, ('phi', 'theta', 'pk'), (PHI, THETA, PK),
                                      ((0, 180), (0, 90), (-1, 1))):
        for stage, text in zip(STAGES, STAGE_LABELS):
            if stage in stages and (n := int(data.n_bins.sel(stage=stage).item())):
                _stairs(ax, data[f'{name}_fraction'].sel(stage=stage), name, label=f'{text} · {n:,}')
        if name == 'pk':
            low, high = data.pk_lower.values, data.pk_upper.values
            mass = (np.arcsin(high)-np.arcsin(low))/np.pi
            ax.stairs(mass/(high-low), np.r_[low, high[-1]], color='.3', ls=':', label='Isotropic axes')
        else:
            ax.axhline(1/(bounds[1]-bounds[0]), color='.3', ls=':', label='Isotropic axes')
        ax.set(xlabel=label, xlim=bounds, ylabel='Probability density')
        _grid(ax)
    _legend(fig, axes[0], ncol=3)
    _save(fig, folder, filename)



def _orientation_distribution(data, path, regime, title=None):
    period = title is None
    prefix = 'period_' if period else ''
    weight = {'period_weighting': 'equal_window'} if period else {'weighting': 'time'}
    data = data.sel(regime=regime, propagation='all', **weight)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), layout='constrained')
    heading = f'{REGIMES[regime]} | Kinetic-scale wave-number orientation'
    fig.suptitle(heading + (' across detected windows' if period else f'\n{title}'))
    matched_count = data[f'{prefix}n_bins'].sel(stage='kinetic_eb_matched').item()
    for ax, field, label, bound in zip(axes, ('phi', 'theta', 'pk'), (PHI, THETA, PK),
                                       ((0, 180), (0, 90), (-1, 1))):
        for i, (stage, text, ls, _) in enumerate(SELECT):
            item = data.sel(stage=stage)
            n = int(item[f'{prefix}n_bins'].item())
            if n:
                _stairs(ax, item[f'{prefix}{field}_fraction'], field, linestyle=ls,
                        color=('tab:blue', 'tab:orange')[i], label=f'{text} · {n:,} bins')
        if field == 'pk':
            low, high = data.pk_lower.values, data.pk_upper.values
            ax.stairs((np.arcsin(high)-np.arcsin(low))/(np.pi*(high-low)),
                      np.r_[low, high[-1]], color='.4', ls=':', label='Isotropic axes')
        else:
            ax.axhline(1/bound[1], color='.4', ls=':', label='Isotropic axes')
        density_label = 'Probability density' if field == 'pk' else r'Probability density [$\mathrm{deg}^{-1}$]'
        ax.set(xlim=bound, xlabel=label, ylabel=density_label)
        _grid(ax)
    if not matched_count:
        axes[0].text(.03, .96, 'No E/B-matched kinetic-scale bins', transform=axes[0].transAxes,
                     va='top', color='tab:orange', bbox=dict(facecolor='white', alpha=.95, edgecolor='none'))
    _legend(fig, axes[0])
    _save(fig, path, f'polarization_distribution_{regime}.png')


def _geometry_plot(data, path, title=None):
    prefix = 'period_' if title is None else ''
    p = data.sel(scope='all_windows') if title is None else data
    if not np.isfinite(p[f'{prefix}acceptance']).any():
        return
    fig, ax = plt.subplots(2, 3, figsize=(23, 12), layout='constrained')
    heading = 'Electric-field geometry and inclination sensitivity'
    fig.suptitle(heading if title is None else f'{heading}\n{title}')
    gain, acceptance, phi, theta, classes, support = ax.flat
    for i, (cut, minimum) in enumerate(zip(p.inclination_cut.values, p.inclination_min_deg.values)):
        part = p.sel(inclination_cut=cut)
        label = 'All inclinations' if i == 0 else rf'$|\theta_{{\mathrm{{spin}},0}}|\geq {minimum:.2f}^\circ$'
        for target, field in ((gain, f'{prefix}virtual_gain_mean'), (acceptance, f'{prefix}acceptance')):
            target.plot(data.virtual_phi, part[field], label=label)
        counts = part[f'{prefix}inclination_phi_time_mass'].sel(inclination_stage='electric_geometry')
        if counts.sum() > 0:
            observed_density = counts / counts.sum() / np.diff(p.virtual_phi.values)[0]
            phi.plot(p.virtual_phi, observed_density, label=label)
        support.plot(i, part[f'{prefix}geometry_support_sec'], 'o')
        if 'inclination_MLAT_mean' in part:
            latitude = data.inclination_MLAT_mean.sel(inclination_cut=cut)
            finite = latitude.values[np.isfinite(latitude.values)]
            if finite.size:
                support.annotate(f'{np.median(finite):.1f}° MLAT', (i, part[f'{prefix}geometry_support_sec']), xytext=(0, 8),
                                 textcoords='offset points', ha='center')
    base = p.isel(inclination_cut=0)
    phi.plot(p.virtual_phi, base[f'{prefix}expected_phi_density'], 'k--', label=r'Expected after $Q_{\mathrm{B}}$')
    phi.axhline(1/180, color='.4', ls=':', label='Isotropic')
    theta.plot(p.virtual_theta, base[f'{prefix}expected_theta_density'], 'k--', label=r'Expected after $Q_{\mathrm{B}}$')
    axial = base[f'{prefix}inclination_phi_time_mass'].sel(inclination_stage='electric_geometry').values
    half = len(axial)//2
    if axial.sum():
        theta.plot(p.virtual_theta, (axial[:half]+axial[half:][::-1]) / axial.sum() / np.diff(p.virtual_phi.values)[0],
                   label='Observed geometry accepted')
    theta.axhline(1/90, color='.4', ls=':', label='Isotropic')
    expected = base[f'{prefix}expected_polarization_fraction'].values
    index = np.arange(len(expected))
    classes.plot(index, expected, 'kD', label=r'Expected after $Q_{\mathrm{B}}$')
    for stage, stage_label in zip(('magnetic_svd', 'electric_geometry', 'final_daw'),
                            ('Magnetic SVD', 'Geometry accepted', 'Final DAW evaluation')):
        n = base[f'{prefix}inclination_class_time_mass'].sel(inclination_stage=stage).values
        if n.sum():
            classes.plot(index, n/n.sum(), 'o', label=stage_label)
    classes.set_xticks(index, ['Toroidal', 'Intermediate', 'Poloidal'])
    ticks = [f'{v:.2f}°' if i else 'All' for i, v in enumerate(data.inclination_min_deg.values)]
    support.set_xticks(np.arange(len(ticks)), ticks)
    support.set(ylabel='Time support [s]', xlabel='Minimum inclination')
    gain.set(xlim=(0, 180), xlabel=PHI, ylabel=rf'Mean virtual {GAIN}', yscale='log')
    acceptance.set(xlim=(0, 180), xlabel=PHI, ylabel=r'$\mathcal{A}_Q$', ylim=(0, 1.05))
    phi.set(xlim=(0, 180), xlabel=PHI, ylabel='Probability density [degree⁻¹]')
    theta.set(xlim=(0, 90), xlabel=THETA, ylabel='Probability density [degree⁻¹]')
    classes.set(ylabel='Polarization fraction', ylim=(0, 1.05))
    parts = [gain, phi, theta, classes]
    for panel in parts:
        handles, labels = panel.get_legend_handles_labels()
        if handles:
            panel.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, 1), ncol=2)
    for panel in ax.flat:
        _grid(panel)
    _save(fig, path, 'polarization_geometrical_acceptance.png')


def _scale_plot(data, path, regime, scales, title=None):
    fig, axs = plt.subplots(3, len(scales), figsize=(6*len(scales)+2, 12), squeeze=False, layout='constrained')
    heading = f'{REGIMES[regime]} | Scale-dependent wave-number orientation\nFinal DAW evaluation'
    fig.suptitle(heading if title is None else f'{heading}\n{title}')
    variable = 'period_scale_theta_count' if title is None else 'scale_theta_count'
    centers = data.theta_bin.values
    edges = np.r_[0., (centers[1:] + centers[:-1])/2, 90.]
    color_mesh = None
    for i, scale in enumerate(scales):
        panel = data.sel(regime=regime, scale=scale, propagation='all')
        valid_edge = (panel.scale_lower.values > 0) & np.isfinite(panel.scale_upper.values)
        lo, hi = panel.scale_lower.values[valid_edge], panel.scale_upper.values[valid_edge]
        if not len(lo):
            continue
        for j, selection in enumerate(('all_valid', 'eb_matched')):
            saved = panel[variable].sel(selection=selection).values
            counts = saved[valid_edge]
            total = counts.sum(axis=-1)
            density = counts / np.where(total > 0, total, np.nan)[:, None]
            ax = axs[j, i]
            color_mesh = ax.pcolormesh(np.r_[lo, hi[-1]], edges, density.T, vmin=0, vmax=1,
                                       cmap='viridis', shading='flat')
            ax.set(title=SELECT[j][1] if title is None else f'{SELECT[j][1]} · {int(saved.sum()):,} bins',
                   ylabel=THETA, xscale='log', ylim=(0, 90))
            if title is not None and not saved.any():
                ax.text(.5, .5, 'No bins', ha='center', va='center', transform=ax.transAxes)
            outside = int(saved[~valid_edge].sum())
            if title is not None and outside:
                ax.text(.03, .96, f'{outside:,} bins outside plotted range', va='top', transform=ax.transAxes)
            _grid(ax)
            axs[-1, i].plot(np.sqrt(lo*hi), np.where(total > 0, total, np.nan), SELECT[j][2],
                            marker=SELECT[j][3], markersize=4,
                            color='tab:blue' if j == 0 else 'tab:orange', label=SELECT[j][1])
        axs[-1, i].set(xscale='log', yscale='log', xlabel=SCALE_LABELS[scale], ylabel='Bin count')
        for ax in axs[:, i]:
            ax.set_xlim(lo[0], hi[-1])
            _grid(ax)
    if color_mesh is not None:
        colorbar = fig.colorbar(color_mesh, ax=list(axs[:2].flat), label='Fraction in angle bin at fixed scale')
        colorbar.minorticks_on()
    _legend(fig, axs[-1, 0], ncol=2)
    _save(fig, path, f'polarization_scale_dependence_{regime}.png')


def _window_overview(data, path):
    fig, axes = plt.subplots(4, 2, figsize=(19, 15), sharex=True, layout='constrained')
    fig.suptitle('Kinetic-scale polarization | Window overview')
    series = (('theta_quartile', THETA, (0, 90)), ('mean_polarization_index', PK, (-1, 1)),
              ('R_k', r'$R_k$', (0, 1.05)), ('class_fraction', 'Polarization fraction', (0, 1.05)),
              ('gain_quartile', GAIN, None), ('cv_quartile', CV, (0, 1.05)),
              ('time_coverage', 'Time coverage', (0, 1.05)), ('n_bins', 'Valid bin count', None))
    time = data.window_center.values
    for ax, (name, label, limits) in zip(axes.flat, series):
        for i, (stage, text, _, marker) in enumerate(SELECT):
            values = data[name].sel(stage=stage).where(data.daw_detected)
            color = ('tab:blue', 'tab:orange')[i]
            if 'quartile' in values.dims:
                ax.plot(time, values.sel(quartile=50), marker, color=color, label=text)
                ax.vlines(time, values.sel(quartile=25), values.sel(quartile=75), color=color)
            elif name == 'class_fraction':
                for j, (c, class_label) in enumerate(zip(('tab:green', '.5', 'tab:purple'),
                                                         ('Toroidal', 'Intermediate', 'Poloidal'))):
                    ax.plot(time, values.isel(polarization_class=j), marker, color=c,
                            markerfacecolor=c if i else 'none', label=f'{class_label} · {text}')
                ax.legend(loc='lower center', bbox_to_anchor=(.5, 1), ncol=2)
            else:
                ax.plot(time, values, marker, color=color, label=text)
        ax.set(ylabel=label, ylim=limits)
        _time(ax)
    for ax in axes[-1]:
        ax.set_xlabel('UTC')
    _legend(fig, axes[0, 0], ncol=2)
    _save(fig, path, 'polarization_window_overview.png')


def _doppler_plot(data, path):
    fig, axs = plt.subplots(2, 3, figsize=(21, 11), layout='constrained')
    fig.suptitle('Direction-dependent projection and screening')
    labels = (CV, r"$|V_{\mathrm{sys},x'}|$ [$\mathrm{m\,s^{-1}}$]", GAIN, r'$A_{\mathrm{B}}$', 'Log E/B residual [dex]')
    x = data.theta_bin.values
    for ax, label, name in zip(axs.flat, labels, data.quality_metric.values):
        values = data.quality_by_theta.sel(quality_metric=name)
        for i in range(data.sizes['window_center']):
            row = values.isel(window_center=i)
            ax.plot(x, row.sel(quartile=50), '.', alpha=.8)
            ax.vlines(x, row.sel(quartile=25), row.sel(quartile=75), lw=.5, alpha=.4)
        ax.set(xlim=(0, 90), xlabel=THETA, ylabel=label)
        if name in ('A_B', 'C_V'):
            ax.set_ylim(0, 1.05)
        _grid(ax)
    ax = axs.flat[-1]
    rates = data.period_gate_pass_rate.sel(scope='all_windows')
    for gate in ('quality → taylor_range', 'quality → electron_taylor_pass',
                 'initial_daw → doppler_solution', 'final_daw → kinetic_electron_pass'):
        ax.plot(data.phi_bin, rates.sel(gate=gate), label=gate.replace('_', ' '))
    ax.set(xlim=(0, 180), xlabel=PHI, ylabel='Pass fraction', ylim=(0, 1.05))
    _grid(ax)
    _legend(fig, ax, ncol=2)
    _save(fig, path, 'polarization_projection_and_wave_number_selection.png')



def _gate_plot(data, path):
    rates = data.period_gate_pass_rate
    if not np.isfinite(rates).any():
        return
    scopes = [('all_windows', 'All windows')]
    if data.daw_detected.any().item() and not data.daw_detected.all().item():
        scopes.append(('detected_windows', 'Detected windows'))
    fig, axes = plt.subplots(2, len(scopes), figsize=(10*len(scopes)+2, 12), sharex=True, sharey=True,
                             squeeze=False, layout='constrained')
    fig.suptitle('Observed angular pass fractions')
    colors = plt.get_cmap('tab10').colors
    for col, (scope, label) in enumerate(scopes):
        part = rates.sel(scope=scope)
        for i, (stage, title) in enumerate(zip(STAGES[1:], STAGE_LABELS[1:])):
            axes[0, col].plot(part.phi_bin, part.sel(gate=f'magnetic_parent → {stage}'),
                              color=colors[i], label=title)
            axes[1, col].plot(part.phi_bin, part.sel(gate=f'{STAGES[i]} → {stage}'),
                              color=colors[i], label=title)
        axes[0, col].set_title(f'{label} · Common magnetic parent')
        axes[1, col].set_title(f'{label} · Previous stage as parent')
    for ax in axes.flat:
        ax.set(xlim=(0, 180), ylim=(0, 1.05), xlabel=PHI, ylabel='Pass fraction')
        _grid(ax)
    _legend(fig, axes[0, 0], ncol=3)
    _save(fig, path, 'polarization_angular_pass_fractions.png')

def _fit_quality(data, path):
    if 'linked_spectral_fsc_r2' not in data:
        return
    r2 = data.linked_spectral_fsc_r2.sel(spectral_regime='daw_all', spectral_propagation='all')
    if not np.isfinite(r2).any():
        return
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), layout='constrained')
    fig.suptitle('Kinetic-scale orientation and observed-frequency regression quality')
    for ax, component in zip(axes, r2.spectral_component.values):
        for j, (stage, text, _, marker) in enumerate(SELECT):
            x = data.theta_quartile.sel(regime='daw_all', propagation='all', weighting='time', stage=stage, quartile=50)
            ax.plot(x, r2.sel(spectral_component=component).isel(spectral_selection=j), marker, label=text)
        ax.set(xlabel=f'Window median {THETA}', ylabel=r'$R^2$', title=str(component).capitalize(), xlim=(0, 90))
        _grid(ax)
    _legend(fig, axes[0], ncol=2)
    _save(fig, path, 'polarization_spectral_regression_quality.png')


def save_overviews(data, main_dir, diagnostic_dir, *, main_output, diagnostic_output,
                   window_distributions=True, period_distributions=False, window_diagnostic_dir=None,
                   wants_window_diagnostic=None, omissions=None):
    with plt.rc_context(STYLE):
        if any(main_output.get(k) for k in ('save', 'show')):
            with figure_output(**main_output):
                display = data.sel(regime='daw_all', propagation='all', weighting='time')
                total = display.n_bins.sel(stage='kinetic_all').where(data.daw_detected).sum()
                if total.item() > 0:
                    _window_overview(display, Path(main_dir))
                if window_distributions:
                    for i in np.flatnonzero(data.daw_detected.values):
                        _plot_window_products(data.isel(window_center=i), Path(main_dir), omissions)
                if period_distributions and total.item() > 0:
                    part = data.sel(scope='detected_windows')
                    has_kaw = part.period_n_bins.sel(stage='kinetic_all', regime='kaw', propagation='all').item() > 0
                    has_iaw = part.period_n_bins.sel(stage='kinetic_all', regime='iaw', propagation='all').item() > 0
                    mixed = data.sel(scope='mixed_detected_windows')
                    if 'plot_kaw' in data:
                        has_kaw = has_kaw and bool((data.daw_detected & data.plot_kaw).any())
                        has_iaw = has_iaw and bool((data.daw_detected & data.plot_iaw).any())
                    has_mixed = mixed.period_n_bins.sel(stage='kinetic_all', regime='daw_all', propagation='all') > 0
                    for regime, show in zip(REGIMES, (has_kaw, has_iaw, has_mixed)):
                        if not show:
                            continue
                        scales = ['frequency', 'rho_i'] if regime == 'kaw' else ['frequency', 'd_e']
                        if regime == 'iaw':
                            if data.iaw_has_rho_i_gt_d_e.where(data.daw_detected, False).any():
                                scales.insert(1, 'rho_i')
                                scales.append('iaw_scale')
                        if regime == 'daw_all':
                            scales.insert(1, 'rho_i')
                        subset = mixed if regime == 'daw_all' else part
                        _orientation_distribution(subset, Path(main_dir), regime)
                        _scale_plot(subset, Path(main_dir), regime, scales)
        if any(diagnostic_output.get(k) for k in ('save', 'show')):
            with figure_output(**diagnostic_output):
                scopes = ['all_windows']
                if data.daw_detected.any().item() and not data.daw_detected.all().item():
                    scopes.append('detected_windows')
                for scope in scopes:
                    part = data.sel(scope=scope, regime='all_plasma', propagation='all', period_weighting='time')
                    if part.period_n_bins.sel(stage='magnetic_svd') > 0:
                        names = ('period_n_bins', 'period_phi_fraction', 'period_theta_fraction', 'period_pk_fraction')
                        view = part[list(names)].rename({name: name.removeprefix('period_') for name in names})
                        _stage_plot(view, Path(diagnostic_dir), f'Selection-stage orientation | {str(scope).replace("_", " ")}',
                                    filename=f'polarization_stage_distributions_{scope}.png')
                _geometry_plot(data, Path(diagnostic_dir))
                _gate_plot(data, Path(diagnostic_dir))
                if data.n_bins.sel(stage='magnetic_svd').sum() > 0:
                    _doppler_plot(data, Path(diagnostic_dir))
                _fit_quality(data, Path(diagnostic_dir))
                if window_diagnostic_dir is not None:
                    for i in range(data.sizes['window_center']):
                        row = data.isel(window_center=i)
                        if wants_window_diagnostic is not None and not wants_window_diagnostic(
                                pd.Timestamp(row.window_center.values),
                                bool(row.daw_detected.item())):
                            continue
                        _window_bias(row, Path(window_diagnostic_dir) / str(row.window_id.item()))


def _plot_window_products(row, main_dir, omissions):
    window_id = str(row.window_id.item())
    folder = main_dir / window_id
    title = window_title(row.window_start.values, row.window_end.values, row.window_duration_sec.item())

    def supported(stage):
        n = row.n_bins.sel(stage=stage, propagation='all')
        kaw, iaw = (n.sel(regime=regime).item() > 0 for regime in ('kaw', 'iaw'))
        return dict(kaw=kaw, iaw=iaw, daw_all=kaw and iaw)

    angle_support = supported('kinetic_all')
    scale_support = supported('final_daw')
    scales = {'kaw': ['frequency', 'rho_i'],
              'iaw': ['frequency', 'rho_i', 'd_e', 'iaw_scale'],
              'daw_all': ['frequency', 'rho_i', 'd_e']}
    for regime, normalization in scales.items():
        if angle_support[regime]:
            _orientation_distribution(row, folder, regime, title)
        missing = []
        if not angle_support[regime]:
            missing.append(('distribution', 'kinetic-scale'))
        count = row.scale_theta_count.sel(regime=regime, propagation='all', selection='all_valid')
        usable_scales = [scale for scale in normalization if count.sel(scale=scale).sum().item() > 0]
        if scale_support[regime] and usable_scales:
            _scale_plot(row, folder, regime, usable_scales, title)
        else:
            missing.append(('scale_dependence', 'final-evaluation'))
        if omissions is not None:
            for kind, stage in missing:
                support = angle_support if kind == 'distribution' else scale_support
                reason = (f'Combined DAW requires both KAW and IAW {stage} bins'
                          if regime == 'daw_all' and not support[regime]
                          else f'No eligible {stage} bins for {REGIMES[regime]}')
                omissions.append({'window': window_id, 'figure': f'polarization_{kind}_{regime}', 'reason': reason})


def _window_bias(row, folder):
    title = window_title(row.window_start.values, row.window_end.values, row.window_duration_sec.item())
    _geometry_plot(row, folder, title)
    # Undetected windows already have a magnetic/geometry screening figure in plot_window.
    data = row.sel(regime='all_plasma', propagation='all', weighting='time')
    if row.daw_detected.item() and data.n_bins.sel(stage='magnetic_svd').item():
        _stage_plot(data, folder, f'Selection-stage orientation | {title}')

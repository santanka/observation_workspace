"""Figures for diagnostic-only DAW fitting comparisons."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import arase_daw_fit as daw
from .arase_daw_products import window_title
from .arase_daw_spectral_plots import (_section, _spectral_units, plot_choices,
                                      REGIMES, LABELS, COMPONENTS, KINDS, WAVE_LABELS)
from .arase_kaw_fit import _set_epsilon_axis
from .arase_main_component import METHODS, SUBSETS, PEAK_STATUS
from .arase_polarization_plots import STYLE, CV, GAIN, THETA, PK, _time
from .kaw_wavelet_plots import F_SC_LABEL, _grid, _save

METHOD_LABELS = ('Conventional', 'Central 70%', 'Dominant population', 'Robust')
COLORS = ('tab:blue', 'tab:orange', 'tab:green', 'tab:purple')
MARKERS = ('o', 's', '^', 'D')
SUBSET_LABELS = ('All candidates', 'Central 70%', 'Dominant population')
FIT_STAGES = ('Fit selection', 'Kinetic-scale selection', 'E/B matched')
REGIME_NAMES = ('Low-beta KAW', 'High-beta KAW', 'FLR-affected IAW')
Y_EB = r"$\log_{10}[(E_{x'}/B_{y'})_{\mathrm{obs}}/v_{\mathrm{A}}^{\mathrm{fit}}]$"
OBS_EB = r"Observed $(E_{x'}/B_{y'})/v_{\mathrm{A}}^{\mathrm{fit}}$"
THEORY_EB = r"Theoretical $(E_{x'}/B_{y'})/v_{\mathrm{A}}^{\mathrm{fit}}$"
EPS = r'$\epsilon$'
K = r"Taylor $|k_{x'}|\ell$"
K_CORR = r"Corrected $|k_{x'}|\ell$"
RESIDUAL = 'Log E/B residual [dex]'


def _window(summary):
    return window_title(summary.window_start.values, summary.window_end.values, summary.window_duration_sec.item())


def _finish(fig, axes, folder, filename):
    for ax in axes.flat:
        if ax.axison:
            _grid(ax)
    _save(fig, Path(folder), filename)


def _shared_legend(fig, ax, *, ncol=4):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, ncol=ncol, loc='outside lower center')


def _markers(ax, x, y, method, **kwargs):
    ax.plot(x, y, linestyle='none', color=COLORS[method], marker=MARKERS[method],
            label=METHOD_LABELS[method], **kwargs)


def _scatter(ax, x, y, mask, *, color='.5', alpha=.28, label=None, size=6, marker='o'):
    valid = np.flatnonzero(mask & np.isfinite(x) & np.isfinite(y))
    if valid.size:
        ax.scatter(x[valid], y[valid], s=size, color=color, alpha=alpha, label=label, marker=marker, rasterized=True)


def _conditional(ax, x_edges, y_edges, counts, *, cmap='Blues', vmax=None):
    total = counts.sum(axis=1, keepdims=True)
    normalized = counts / np.where(total > 0, total, np.nan)
    return ax.pcolormesh(x_edges, y_edges, normalized.T, cmap=cmap, vmin=0, vmax=vmax, shading='flat')


def population_figure(row, bins, folder, regime):
    code = daw.REGIMES.index(regime)
    pop = bins.sel(population_regime=regime)
    occupied = pop.population_bin_count.sel(subset='all_candidates').values > 0
    positions = np.flatnonzero(occupied)
    span = slice(positions[0], positions[-1]+1)
    pop = pop.isel(taylor_bin=span)
    wave_edges = 10**np.r_[pop.taylor_lower.values, pop.taylor_upper.values[-1]]
    wave = np.sqrt(wave_edges[:-1] * wave_edges[1:])
    eb_edges = np.r_[pop.eb_lower.values, pop.eb_upper.values[-1]]
    use = bins.initial_candidate.values & (bins.regime_at_time.values[:, None] == code)
    y = bins.log_normalized_observed_eb.values[use]
    k = bins.taylor_normalized_wave.values[use]
    freq = np.broadcast_to(bins.freq.values, use.shape)[use]
    sub = bins.population_mask.values[:,use]
    fig, axes = plt.subplots(3, 2, figsize=(18, 16), layout='constrained')
    fig.suptitle(f'Observed E/B populations | {REGIME_NAMES[code]}\n{_window(row)}')
    left, right, central, dominant, support, fraction = axes.flat
    mesh = _conditional(left, wave_edges, eb_edges, pop.eb_histogram_count.values)
    fe = np.geomspace(freq.min()*.999, freq.max()*1.001, 51)
    hist, _, _ = np.histogram2d(freq, y, (fe, eb_edges))
    mesh_freq = _conditional(right, fe, eb_edges, hist)
    for ax, artist in ((left, mesh), (right, mesh_freq)):
        bar = fig.colorbar(artist, ax=ax, label='Conditional bin fraction')
        bar.minorticks_on()
    pct = pop.eb_percentile.values
    for j, percent in enumerate((15, 50, 85)):
        left.plot(wave, pct[:,j], lw=1.1, ls='-' if j==1 else '--', label=f'{percent}th percentile')
    left.plot(wave, pop.eb_mode, '.', color='tab:red', label='Histogram mode')
    peaks = np.nonzero(pop.local_peak.values)
    left.scatter(wave[peaks[0]], pop.eb_bin.values[peaks[1]], s=16, marker='+', color='k', label='Local peaks')
    left.fill_between(wave, *pop.dominant_bounds.values.T, color='tab:green', alpha=.18, label='Dominant bounds')
    left.legend(ncol=2, loc='best')
    for ax, i, bounds in ((central,1,pct[:,[0,2]]), (dominant,2,pop.dominant_bounds.values)):
        _scatter(ax, k, y, ~sub[i], label='Excluded', size=4, alpha=.12)
        _scatter(ax, k, y, sub[i], color=COLORS[i], label='Selected', size=4, alpha=.22)
        ax.plot(wave, bounds[:,0], '--', color=COLORS[i], lw=1.2)
        ax.plot(wave, bounds[:,1], '--', color=COLORS[i], lw=1.2)
        ax.legend(loc='best')
    states = pop.peak_status.values
    for name, marker in (('insufficient_support','v'), ('unresolved','x'), ('ambiguous','+')):
        bad = states == PEAK_STATUS.index(name)
        if bad.any():
            dominant.plot(wave[bad], np.full(bad.sum(), .04), marker, linestyle='none',
                          transform=dominant.get_xaxis_transform(), label=name.replace('_',' '))
    dominant.legend(loc='best', ncol=2)
    for i, name in enumerate(SUBSET_LABELS):
        n = pop.population_bin_count.values[:,i]
        support.plot(wave, np.where(n > 0,n,np.nan), color=COLORS[i], label=name)
        if i:
            fraction.plot(wave, pop.population_fraction.values[:,i], color=COLORS[i], label=name)
    support.legend(loc='best')
    fraction.legend(loc='best')
    blocks = fraction.twinx()
    blocks.step(wave, pop.population_n_blocks, color='.45', ls=':', where='mid')
    blocks.set_ylabel('Contributing time blocks', color='.35')
    _grid(blocks)
    left.set_title('Taylor wave-number distribution')
    right.set_title('Spacecraft-frame frequency distribution')
    central.set_title('Central 70% selection')
    dominant.set_title('Dominant population selection')
    support.set(yscale='log', ylabel='CWT bin count')
    fraction.set(ylim=(0,1), ylabel='Selected fraction')
    for ax in (left,right,central,dominant):
        ax.set_ylabel(Y_EB)
    for ax in axes.flat:
        ax.set(xscale='log',xlabel=F_SC_LABEL if ax is right else K)
    fig_name = f'eb_population_distribution_{regime}.png'
    _finish(fig, axes, folder, fig_name)


def objective_figure(row, folder):
    fig, axes = plt.subplots(2, 2, figsize=(20, 13), layout='constrained')
    fig.suptitle(f'DAW fitting objectives and cross-evaluation\n{_window(row)}')
    rmse, robust, score, matrix = axes.flat
    grid = row.epsilon_trial.values
    for i, value in enumerate(row.epsilon.values):
        ax = robust if i == 3 else rmse
        objective = row.objective.isel(method=i).values
        if not np.isfinite(objective).any():
            continue
        ax.plot(grid, objective, color=COLORS[i], label=METHOD_LABELS[i])
        if np.isfinite(value):
            best = row.objective_min.isel(method=i).item()
            bound = ' · upper bound' if row.epsilon_at_upper_bound.isel(method=i) else ' · zero' if value == 0 else ''
            ax.plot(value, best, MARKERS[i], color=COLORS[i],
                    label=rf'{value:.3g}, minimum {best:.3g}{bound} · {int(row.fit_bin_count.isel(method=i)):,} bins')
    for ax in (rmse,robust):
        _set_epsilon_axis(ax, grid)
        ax.set(xlabel=EPS, xlim=(0,grid[-1]))
        if ax.get_legend_handles_labels()[0]:
            ax.legend(ncol=1, loc='best')
    rmse.set(ylabel='Log RMSE [dex]', title='Fixed fitting masks')
    robust.set(ylabel=r'Mean Huber loss [$\mathrm{dex}^2$]', title='Full-candidate robust fitting')
    for i in range(4):
        _markers(score, row.epsilon.values[i], row.log_rmse_daw.values[i], i)
    _set_epsilon_axis(score,grid)
    score.set(xlim=(0,grid[-1]), xlabel=EPS,ylabel='Log RMSE [dex]',title='Method-specific final bins from all candidates')
    score.legend(loc='best',ncol=2)
    data = row.cross_log_rmse.values
    limits = data[np.isfinite(data)]
    image = matrix.imshow(data.reshape(4,6), aspect='auto', cmap='Blues',
                          vmin=limits.min() if len(limits) else 0, vmax=limits.max() if len(limits) else 1)
    fig.colorbar(image, ax=matrix, label='Log RMSE [dex]').minorticks_on()
    for i, mode in enumerate(data):
        for j, value in enumerate(mode.ravel()):
            n = row.cross_bin_count.values.reshape(4,6)[i,j]
            if np.isfinite(value):
                mid = (limits.min()+limits.max())/2
                matrix.text(j,i,f'{value:.3f}\n{n:,}',ha='center',va='center',
                            color='white' if value > mid else 'black')
            else:
                matrix.text(j,i,'—',ha='center',va='center')
    matrix.axvline(2.5,color='.25')
    matrix.set_xticks(range(6),['All','Central','Dominant']*2)
    matrix.set_yticks(range(4),METHOD_LABELS)
    matrix.set_title('Method-specific final bins (left) and common final bins (right)')
    _finish(fig, axes, folder, 'fitting_objective_comparison.png')


def eb_figure(row, bins, folder, *, method_labels=METHOD_LABELS, cutoff=None):
    fig, axes = plt.subplots(4, 2, figsize=(20,21), sharex='col',sharey='col',layout='constrained')
    fig.suptitle(f'Observed and theoretical E/B\n{_window(row)}')
    base = bins.initial_candidate.values
    obs = 10**bins.log_normalized_observed_eb.values[base]
    fine_colors = ('0.51','tab:blue','tab:orange','tab:green')
    for i,(ax, comp) in enumerate(axes):
        view = bins.isel(method=i)
        k = view.corrected_normalized_wave.values[base]
        theory = view.theoretical_eb_normalized.values[base]
        final = view.final_evaluation.values[base]
        solved = view.doppler_solution.values[base]
        fit = view.fit_mask.values[base]
        kinetic = view.kinetic_mask.values[base]
        match = view.eb_matched_mask.values[base]
        outside_cut = cutoff[base] & ~fit if cutoff is not None and i else np.zeros_like(fit)
        for target, x in ((ax,k),(comp,theory)):
            for mask, label, color in zip((solved & final & ~fit & ~outside_cut,final & fit,kinetic,match),
                                          ('Final · outside fitting subset','Final · inside fitting subset',
                                           'Kinetic-scale candidates','E/B matched'),fine_colors):
                _scatter(target,x,obs,mask,color=color,label=label,alpha=.18,size=4)
            if outside_cut.any():
                _scatter(target,x,obs,solved & outside_cut,color='tab:red',alpha=.22,size=5,label='High reference-wave bins excluded from fitting')
            _scatter(target,x,obs,solved & ~final,color='.3',label='Solution outside final mask',marker='x',size=6)
        z = np.geomspace(k[final].min(),k[final].max(),22) if final.any() and k[final].max()>k[final].min() else []
        if len(z):
            regimes = np.broadcast_to(bins.regime_at_time.values[:,None],base.shape)[base]
            for regime in np.unique(regimes[final]):
                keep=final & (regimes==regime)
                ids=np.clip(np.searchsorted(z,k[keep],side='right')-1,0,len(z)-2)
                stats=np.array([(np.median(k[keep][ids==j]),*np.percentile(theory[keep][ids==j],[16,50,84]))
                                for j in np.unique(ids)])
                ax.plot(stats[:,0],stats[:,2],color=daw.COLORS[regime],lw=2,label=REGIME_NAMES[regime]+' theory')
                ax.fill_between(stats[:,0],stats[:,1],stats[:,3],color=daw.COLORS[regime],alpha=.18)
        for target in (ax,comp):
            target.set(xscale='log',yscale='log',ylabel=OBS_EB)
        val=row.epsilon.values[i]
        text=(rf'$\epsilon={val:.3g}$ · final RMSE {row.log_rmse_daw.values[i]:.3f} dex · '
              f'{int(row.fit_bin_count.values[i]):,} fitting bins') if np.isfinite(val) else str(row.fit_status.values[i]).replace('_',' ')
        ax.set_title(f'{method_labels[i]}\n{text}', color=COLORS[i])
        comp.set_title(method_labels[i],color=COLORS[i])
    cx=axes[:,1]
    xlim=np.asarray([ax.get_xlim() for ax in cx])
    ylim=np.asarray([ax.get_ylim() for ax in cx])
    limit=(min(xlim[:,0].min(),ylim[:,0].min()),max(xlim[:,1].max(),ylim[:,1].max()))
    z=np.array(limit)
    for ax in cx:
        ax.plot(z,z,':',color='.25',label='1:1')
        ax.fill_between(z,z/10**.3,z*10**.3,color='.4',alpha=.14,label='±0.3 dex')
        ax.set(xlim=limit,ylim=limit)
    axes[-1,0].set_xlabel(K_CORR)
    axes[-1,1].set_xlabel(THEORY_EB)
    handles={}
    for ax in axes.flat:
        handles.update(dict(zip(*ax.get_legend_handles_labels()[::-1])))
    if handles:
        fig.legend(handles.values(),handles.keys(),loc='outside lower center',ncol=4)
    _finish(fig, axes, folder, 'eb_fitting_comparison.png')


def doppler_figure(row, bins, folder, *, method_labels=METHOD_LABELS, reference_cut=None):
    fig, axes = plt.subplots(3,2,figsize=(19,16),layout='constrained')
    fig.suptitle(f'Doppler correction and selection\n{_window(row)}')
    correction, ratio, resid, distribution, kinetic, matched = axes.flat
    mask = bins.initial_candidate.values
    x = bins.taylor_normalized_wave.values[mask]
    wave_edges = 10**np.r_[bins.taylor_lower.values,bins.taylor_upper.values[-1]]
    k = bins.corrected_normalized_wave.values[:,mask]
    r = bins.eb_residual.values[:,mask]
    solved = bins.doppler_solution.values[:,mask]
    xt_center=np.sqrt(wave_edges[:-1]*wave_edges[1:])
    den=np.histogram(x,bins=wave_edges)[0]
    corrected = k[solved & np.isfinite(k) & (k > 0)]
    corrected_edges = np.geomspace(corrected.min()*.999,corrected.max()*1.001,25) if corrected.size else wave_edges
    corrected_center = np.sqrt(corrected_edges[:-1]*corrected_edges[1:])
    for i in range(4):
        _scatter(correction,x,k[i],solved[i],color=COLORS[i],alpha=.13,size=3,label=method_labels[i])
        valid=solved[i] & solved[0]
        kr=np.divide(k[i],k[0],out=np.full_like(k[0],np.nan),where=valid)
        _scatter(ratio,x,kr,valid,color=COLORS[i],alpha=.13,size=3)
        _scatter(resid,k[i],r[i],solved[i],color=COLORS[i],alpha=.12,size=3)
        ids=np.searchsorted(corrected_edges,k[i],side='right')-1
        quantiles=np.full((3,len(corrected_center)),np.nan)
        for j in np.unique(ids[solved[i]]):
            values=r[i,solved[i] & (ids==j)]
            if 0 <= j < len(corrected_center) and len(values):
                quantiles[:,j]=np.percentile(values,[15,50,85])
        distribution.plot(corrected_center,quantiles[1],color=COLORS[i],label=method_labels[i])
        distribution.fill_between(corrected_center,quantiles[0],quantiles[2],color=COLORS[i],alpha=.18)
        for ax, name in ((kinetic,'kinetic_mask'),(matched,'eb_matched_mask')):
            membership=bins[name].values[i,mask]
            num=np.histogram(x[membership],bins=wave_edges)[0]
            ax.plot(xt_center,num/np.where(den>0,den,np.nan),color=COLORS[i],marker=MARKERS[i],ms=4)
    correction.plot([x.min(),x.max()],[x.min(),x.max()],':',color='.3')
    correction.set(xscale='log',yscale='log',xlabel=K,ylabel=K_CORR)
    ratio.axhline(1,color='.4',ls=':')
    ratio.set(xscale='log',yscale='log',xlabel=K,ylabel=r'$|k_{x\prime,\mathrm{method}}|/|k_{x\prime,\mathrm{all}}|$')
    for value in (-.3,0,.3):
        resid.axhline(value,color='.35',ls=':' if value==0 else '--')
        distribution.axhline(value,color='.35',ls=':' if value==0 else '--')
    resid.set(xscale='log',xlabel=K_CORR,ylabel=RESIDUAL)
    distribution.set(xscale='log',xlabel=K_CORR,ylabel=RESIDUAL,
                     title='Conditional residual median and 15–85 percentiles')
    for ax,label in ((kinetic,'Kinetic candidate fraction'),(matched,'E/B matched fraction')):
        ax.set(xscale='log',xlabel=K,ylabel=label,ylim=(0,1))
    if reference_cut is not None:
        wave = bins.reference_normalized_wave.values[mask]
        valid = bins.reference_valid.values[mask]
        total = np.histogram(wave[valid],bins=wave_edges)[0]
        retained = np.histogram(wave[valid & reference_cut[mask]],bins=wave_edges)[0]
        ax = matched.twiny()
        ax.plot(xt_center,retained/np.where(total>0,total,np.nan),'k:',label='Retained fraction on reference axis')
        ax.set(xscale='log',xlabel=r'Reference $K^{(0)}$', xlim=(wave_edges[0],wave_edges[-1]))
        ax.legend(loc='lower right')
    _shared_legend(fig,correction)
    _finish(fig,axes,folder,'doppler_selection_comparison.png')


def window_figures(row, bins, folder):
    with plt.rc_context(STYLE):
        for regime in bins.population_regime.values:
            if bins.population_bin_count.sel(population_regime=regime,subset='all_candidates').sum().item():
                population_figure(row,bins,folder,regime)
        if row.objective.notnull().any():
            objective_figure(row,folder)
        if row.epsilon.notnull().any():
            eb_figure(row,bins,folder)
            doppler_figure(row,bins,folder)


def _detection_thresholds(summary):
    import json
    return json.loads(summary.attrs['daw_detection_thresholds'])


def fitting_overview(summary, folder):
    if 'log_rmse_fit_subset' not in summary:
        return
    fig, axes=plt.subplots(4,2,figsize=(19,16),sharex=True,layout='constrained')
    fig.suptitle('Population-based and robust DAW fitting')
    thresholds=_detection_thresholds(summary)
    time=summary.window_center.values
    fields=('epsilon','log_rmse_fit_subset','cross_log_rmse','delta_rmse_aw','fit_fraction',
            'match_kinetic_fraction_03','f_coverage_nominal','daw_detected')
    labels=(EPS,'Fitting subset log RMSE [dex]','Common final log RMSE [dex]',
            r'$\Delta\mathrm{RMSE}_{\mathrm{AW}}$ [dex]','Fitting bin fraction','Kinetic match fraction',
            'Time coverage','Detection status')
    for ax,field,label in zip(axes.flat,fields,labels):
        values=summary[field]
        if field=='cross_log_rmse':
            values=values.sel(evaluation_mask='common_final',subset='all_candidates')
        for i in range(4):
            y=values.isel(method=i)
            if field=='daw_detected':
                statuses=summary.fit_status.isel(method=i)
                y=np.where(y.fillna(False),3,
                           np.where(statuses=='fitted',2,np.where(statuses=='population_unresolved',0,1)))
            _markers(ax,time,y,i,alpha=.85)
        if field=='daw_detected':
            ax.set_yticks([0,1,2,3],['Population unresolved','Fit unavailable','Undetected','Detected'])
        elif field=='epsilon':
            ax.axhline(summary.attrs['epsilon_max'],color='.4',ls=':')
            ax.set_ylim(bottom=0)
        elif field in ('fit_fraction','match_kinetic_fraction_03','f_coverage_nominal'):
            ax.set_ylim(0,1.05)
        guide={'delta_rmse_aw':'delta_rmse_aw_min','match_kinetic_fraction_03':'kinetic_match_fraction_min',
               'f_coverage_nominal':'nominal_coverage_min'}.get(field)
        if guide:
            ax.axhline(thresholds[guide],color='.4',ls='--')
        ax.set_ylabel(label)
        _time(ax)
    for ax in axes[-1]: ax.set_xlabel('UTC')
    _shared_legend(fig,axes[0,0])
    _finish(fig,axes,folder,'fitting_overview.png')


def polarization_overview(summary, folder):
    if 'orientation_statistics' not in summary:
        return
    data=summary.orientation_statistics.sel(orientation_regime='daw_all',orientation_weighting='time')
    fig, axes=plt.subplots(4,2,figsize=(21,17),sharex=True,layout='constrained')
    fig.suptitle('Axial polarization across fitting and spectral selections')
    fields=('theta_median','mean_pk','R_k','toroidal','intermediate','poloidal','gain_median','cv_median')
    labels=(f'Median {THETA}',PK,r'$R_k$','Toroidal fraction','Intermediate fraction','Poloidal fraction',GAIN,CV)
    fills=('none','full','bottom')
    for ax,name,label in zip(axes.flat,fields,labels):
        for i in range(4):
            for j in range(3):
                y=data.sel(orientation_metric=name).isel(method=i,orientation_stage=j)
                ax.plot(y.window_center,y,color=COLORS[i],marker=MARKERS[i],fillstyle=fills[j],ls='none',
                        label=METHOD_LABELS[i] if j==0 else None)
        ax.set_ylabel(label)
        if name=='theta_median':
            ax.set_ylim(0,90)
        elif name=='mean_pk':
            ax.set_ylim(-1,1)
        elif name not in ('gain_median',):
            ax.set_ylim(0,1.05)
        _time(ax)
    for ax in axes[-1]: ax.set_xlabel('UTC')
    from matplotlib.lines import Line2D
    handles, names=axes[0,0].get_legend_handles_labels()
    handles.extend(Line2D([],[],color='.4',marker='o',ls='none',fillstyle=f) for f in fills)
    fig.legend(handles,names+list(FIT_STAGES),loc='outside lower center',ncol=4)
    _finish(fig,axes,folder,'polarization_comparison.png')


def _spectral_value(ax, data, metric, i, selection, color=None):
    values=data[metric].values
    time=data.window_center.values
    col=COLORS[i] if color is None else color
    ax.plot(time,values,color=col,marker=MARKERS[i],markerfacecolor=col if selection else 'none',
            label=METHOD_LABELS[i] if not selection else None,ls='none')
    if metric in ('kappa','X0'):
        key='kappa' if metric=='kappa' else 'log10_X0'
        low=data[f'{key}_bootstrap_p16'].where(data.bootstrap_success).values
        high=data[f'{key}_bootstrap_p84'].where(data.bootstrap_success).values
        if metric=='X0':
            low,high=10**low,10**high
        ax.vlines(time,low,high,color=col,alpha=.4)


def _spectral_overview(section, regime, scale, kind, folder):
    suffix='_'.join(z for z in (regime,scale,kind) if z)
    heading=' · '.join(z for z in (REGIMES[regime],scale,KINDS[kind]) if z)
    for metric,stem in (('kappa','index'),('X0','amplitude')):
        fig,axes=plt.subplots(4,3,figsize=(22,16),sharex=True,sharey=True if metric=='kappa' else 'col',layout='constrained')
        fig.suptitle(f'Spectral {stem} comparison | {heading}\nOpen markers · All valid   |   Filled markers · E/B matched')
        for i,prop in enumerate(section.propagation.values):
            for j,component in enumerate(COMPONENTS):
                ax=axes[i,j]
                base=section.sel(propagation=prop,component=component)
                for m in range(4):
                    for b in range(2):
                        _spectral_value(ax,base.isel(method=m,selection=b),metric,m,b)
                ax.set_title(f'{str(prop).capitalize()} · {LABELS[j]}')
                if metric=='X0':
                    normalized='nT^-1' in str(base.spectral_units.values)
                    ax.set(yscale='log',ylabel=_spectral_units(component,kind!='wavenumber_psd',normalized))
                else:
                    ax.set_ylabel(r'$p$' if kind=='fsc' else r'$\kappa$')
                _time(ax)
        for ax in axes[-1]: ax.set_xlabel('UTC')
        _shared_legend(fig,axes[0,0])
        _finish(fig,axes,folder,f'spectral_{stem}_comparison_{suffix}.png')
    _spectral_support(section,kind,heading,suffix,folder)


def _spectral_support(section,kind,heading,suffix,folder):
    fig,axes=plt.subplots(4,3,figsize=(22,17),sharex=True,layout='constrained')
    fig.suptitle(f'Spectral range and data support | {heading}\nOpen markers · All valid   |   Filled markers · E/B matched')
    for i,prop in enumerate(section.propagation.values):
        for j,(key,name) in enumerate((('n_bins','Bin count'),('coverage','Time coverage'),('wave_number_min','Regression range'))):
            ax=axes[i,j]
            for m in range(4):
                for b in range(2):
                    data=section.sel(propagation=prop).isel(method=m,selection=b)
                    array=data[key].transpose('component','window_center').values
                    n_comp=1 if np.allclose(array,array[0:1],equal_nan=True) else len(COMPONENTS)
                    for c in range(n_comp):
                        d=data.isel(component=c)
                        if key=='wave_number_min':
                            ax.vlines(d.window_center,d.wave_number_min,d.wave_number_max,
                                      color=COLORS[m],alpha=(.8,.52,.28)[c])
                        _spectral_value(ax,d,key,m,b)
            if key=='coverage':
                ax.set_ylim(0,1.05)
            elif key=='wave_number_min':
                ax.set_yscale('log')
                ax.set_ylabel(F_SC_LABEL if kind=='fsc' else WAVE_LABELS[section.normalization.item()])
            ax.set_title(f'{str(prop).capitalize()} · {name}')
            _time(ax)
    for ax in axes[-1]: ax.set_xlabel('UTC')
    handles,labels=axes[0,0].get_legend_handles_labels()
    entries=dict(zip(labels,handles))
    fig.legend(entries.values(),entries.keys(),loc='outside lower center',ncol=4)
    _finish(fig,axes,folder,f'spectral_support_comparison_{suffix}.png')


def save_overviews(summary, folder):
    with plt.rc_context(STYLE):
        fitting_overview(summary,folder)
        polarization_overview(summary,folder)
        if 'fsc_fit_success' not in summary:
            return
        scope={}
        for t in summary.window_center.values:
            sub=summary.sel(window_center=t)
            for m in METHODS:
                fit=sub.sel({"method": m},drop=True)
                if any(fit[name].fillna(False).any().item() for name in ('fit_success','fsc_fit_success')):
                    for key in plot_choices(fit)[0]:
                        scope.setdefault(key,set()).add(t)
        for key, times in scope.items():
            valid = np.isin(summary.window_center.values,list(times))
            data = summary.isel(window_center=valid)
            _spectral_overview(_section(data,*key),*key,folder)

"""Plots for the fixed-reference turnover comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.lines import Line2D

from . import arase_main_component_plots as main
from . import arase_turnover as turnover, arase_daw_spectral as spectral
from .arase_daw_spectral_plots import _section, _spectral_units, plot_choices, COMPONENTS, LABELS, KINDS, REGIMES, WAVE_LABELS
from .arase_kaw_fit import _set_epsilon_axis
from .arase_polarization_plots import STYLE, _time
from .kaw_wavelet_plots import _grid, F_SC_LABEL

LABEL = (*main.METHOD_LABELS, 'Turnover-limited', 'Turnover-limited Central', 'Turnover-limited Dominant')
SHORT = (*main.METHOD_LABELS, 'Turnover', 'Turnover Central', 'Turnover Dominant')
COLORS = (*main.COLORS, 'tab:red','tab:cyan','tab:brown')
MARKERS = (*main.MARKERS, 'v','P','X')
CUT_COLORS = ('tab:orange','tab:purple','tab:red')
CUT_LABELS = ('Global cutoff','Smoothed cutoff','Sustained cutoff')
WAVE = r'Reference $K^{(0)}$'
LOGK = r'$dY_{\mathrm{EB}}/d\log_{10}K^{(0)}$'


def _lines(ax, view):
    for r,color,label in zip(turnover.RULES,CUT_COLORS,CUT_LABELS):
        value=view.cutoff_wave.sel(cutoff_rule=r).item()
        if np.isfinite(value):
            ax.axvline(value,color=color,ls='--',lw=1.1,label=f'{label} {value:.3g}')


def _quantile(ax,wave,view,what,color):
    values=view.eb_quantile.sel(eb_quantity=what).values
    ax.plot(wave,values[:,1],color=color,label=f'{what.capitalize()} median')
    ax.fill_between(wave,values[:,0],values[:,2],color=color,alpha=.16)


def diagnostics(row,bins,folder,regime):
    code=turnover.MODEL.index(regime)
    part=bins.sel(regime_code=regime)
    ref=part.sel(wave_domain='reference')
    cuts=ref.cutoff_wave.values
    fig,axes=plt.subplots(3,2,figsize=(20,17),layout='constrained')
    cut_text=f'Sustained cutoff {cuts[2]:.3g}' if np.isfinite(cuts[2]) else 'No sustained cutoff'
    status=ref.turnover_status.item().replace('_',' ')
    fig.suptitle(f'E/B turnover | {main.REGIME_NAMES[code]}\n{main._window(row)}\n{status.capitalize()} · {cut_text}')
    for ax,label,domain in zip(axes[0],(main.K,WAVE),('taylor','reference')):
        d=part.sel(wave_domain=domain)
        keep=np.flatnonzero(d.bin_support.sel(support_metric='bins').values>0)
        if not keep.size:
            continue
        d=d.isel(log_wave_bin=slice(keep[0],keep[-1]+1))
        edge=10**np.r_[d.log_wave_lower.values,d.log_wave_upper.values[-1]]
        ye=np.r_[d.eb_lower.values,d.eb_upper.values[-1]]
        x=np.sqrt(edge[:-1]*edge[1:])
        art=main._conditional(ax,edge,ye,d.eb_histogram.values)
        fig.colorbar(art,ax=ax,label='Conditional bin fraction').minorticks_on()
        _quantile(ax,x,d,'observed','tab:blue')
        ax.plot(x,d.eb_mode,'.',color='.35',label='Histogram mode')
        ax.plot(x,d.smoothed_median,color='tab:orange',label='Smoothed median')
        if domain=='reference':
            for index,peak in enumerate(d.peak_wave.values):
                if np.isfinite(peak):
                    ax.axvline(peak,color=CUT_COLORS[index],ls=':',label=('Global peak','Smoothed peak')[index])
            _lines(ax,d)
            if np.isfinite(cuts[2]) and cuts[2]<edge[-1]:
                ax.axvspan(cuts[2],edge[-1],color='tab:red',alpha=.10)
        ax.set(xscale='log',xlabel=label,ylabel=main.Y_EB,xlim=(edge[0],edge[-1]))
        ax.legend(ncol=2,loc='best')
    x= 10**((ref.log_wave_lower.values+ref.log_wave_upper.values)/2)
    stat,slope,support,retained=axes[1,0],axes[1,1],axes[2,0],axes[2,1]
    _quantile(stat,x,ref,'observed','tab:blue')
    _quantile(stat,x,ref,'theoretical','tab:green')
    stat.plot(x,ref.smoothed_median,color='tab:orange',label='Smoothed observed median')
    for i,what in enumerate(ref.derivative.values):
        slope.plot(x,ref.median_derivative.sel(derivative=what),label=str(what).capitalize(),color=main.COLORS[i])
    slope.axhline(0,ls=':',color='.4')
    high=ref.decrease_end_wave.item()
    peak=ref.peak_wave.sel(peak_kind='smoothed').item()
    if np.isfinite(high) and np.isfinite(peak) and high>peak:
        slope.axvspan(peak,high,alpha=.14,color='tab:red',label='Contiguous fall after peak')
    group=bins.reference_valid.values & (bins.regime_at_time.values[:,None]==code)
    wave=bins.reference_normalized_wave.values[group]
    y=bins.log_normalized_observed_eb.values[group]
    keep=bins.cutoff_mask.sel(cutoff_rule='sustained').values[group]
    subset=bins.population_mask.values[:,group]
    edge=10**np.r_[ref.log_wave_lower.values,ref.log_wave_upper.values[-1]]
    n=ref.bin_support.sel(support_metric='bins').values
    for name,mask,col in (('Retained',keep,'tab:blue'),('Excluded high reference wave',~keep,'tab:red')):
        h=np.histogram(wave[mask],bins=edge)[0]
        support.plot(x,np.where(h>0,h,np.nan),color=col,label=name)
        main._scatter(retained,wave,y,mask,color=col,label=name,size=4,alpha=.14)
    for i,name in ((1,'Central 70%'),(2,'Dominant population')):
        main._scatter(retained,wave,y,subset[i]&keep,color=main.COLORS[i],label=name,size=5,alpha=.16)
    support.plot(x,np.where(n>0,n,np.nan),ls='--',color='.4',label='Reference valid')
    bad=(n>0)&~ref.bin_supported.values
    support.plot(x[bad],n[bad],'kx',label='Insufficient support')
    twin=support.twinx()
    twin.plot(x,ref.bin_support.sel(support_metric='blocks'),':',color='.45')
    twin.set_ylabel('Contributing time blocks')
    _grid(twin)
    support.set(yscale='log',ylabel='Bin count')
    slope.set_ylabel(LOGK);stat.set_ylabel(main.Y_EB);retained.set_ylabel(main.Y_EB)
    for ax in (stat,slope,support,retained):
        _lines(ax,ref)
        ax.set(xscale='log',xlabel=WAVE,xlim=(wave.min()*.96,wave.max()*1.04))
        ax.legend(ncol=2,loc='best')
    if 'spectral_electron_limit_reference' in row:
        limits = row.sel(regime_code=regime)
        axis = axes[0,1]
        lo, hi = axis.get_xlim()
        lower = float(limits.kinetic_reference_min)
        if lo <= lower <= hi:
            axis.axvline(lower,ls='-.',color='.3',label='Kinetic lower bound')
        p15, p50, p85 = limits.spectral_electron_limit_reference.values
        if p85 >= lo and p15 <= hi:
            axis.axvspan(max(lo,p15),min(hi,p85),color='.4',alpha=.13,label='Spectral electron limit (15–85%)')
        if lo <= p50 <= hi:
            axis.axvline(p50,ls='-.',color='.45')
        axis.legend(ncol=2,loc='best')
    main._finish(fig,axes,folder,f'eb_turnover_diagnostics_{regime}.png')


def sensitivity(row,folder,regime):
    if 'scan_regime' not in row:
        return
    sub=row.isel(sensitivity=(row.scan_regime==regime).values)
    if not sub.sizes['sensitivity']:
        return
    fields=('epsilon','log_rmse_fit_subset','common_log_rmse','delta_rmse_aw','fit_fraction',
            'match_kinetic_fraction_03','f_coverage_nominal','corrected_kinetic_min','daw_detected')
    labels=(main.EPS,'Fitting-subset RMSE [dex]','Fixed common RMSE [dex]',r'$\Delta\mathrm{RMSE}_{\mathrm{AW}}$ [dex]',
            'Retained fraction','Kinetic match fraction','Time coverage','Corrected kinetic range','Detected')
    baseline_keys=dict(common_log_rmse='common_log_rmse',corrected_kinetic_min=None,fit_fraction='fit_fraction')
    fig,axes=plt.subplots(3,3,figsize=(23,15),sharex=True,layout='constrained')
    fig.suptitle(f'Cutoff sensitivity | {main.REGIME_NAMES[turnover.MODEL.index(regime)]}\n{main._window(row)}')
    for ax,name,label in zip(axes.flat,fields,labels):
        for i,pop in enumerate(main.SUBSETS):
            q=sub.isel(sensitivity=(sub.scan_population==pop).values)
            x=q.scan_cutoff.values
            y=q[f'scan_{name}'].values
            ax.plot(x,y,color=COLORS[4+i],marker=MARKERS[4+i],label=LABEL[4+i])
            key=baseline_keys.get(name,name)
            if key is not None and name!='common_log_rmse':
                val=row[key].isel(method=i)
                if np.isfinite(val).all():
                    ax.axhline(float(val),ls=':',color=COLORS[4+i],alpha=.65)
            elif name=='common_log_rmse' and 'scan_common_reference_rmse' in row:
                val=row.scan_common_reference_rmse.isel(population_comparison=i)
                if np.isfinite(val):
                    ax.axhline(float(val),ls=':',color=COLORS[4+i],alpha=.65)
            if name=='corrected_kinetic_min':
                ax.vlines(x,y,q.scan_corrected_kinetic_max,color=COLORS[4+i],alpha=.65)
        _lines(ax,row.sel(wave_domain='reference',regime_code=regime))
        ax.set(xscale='log',xlabel='Trial reference cutoff',ylabel=label)
        if name in ('fit_fraction','match_kinetic_fraction_03','f_coverage_nominal','daw_detected'):
            ax.set_ylim(0,1.05)
        if name=='corrected_kinetic_min':
            ax.set_yscale('log')
    main._shared_legend(fig,axes[0,0],ncol=3)
    main._finish(fig,axes,folder,f'cutoff_sensitivity_{regime}.png')


def objective(row,folder):
    fig,axes=plt.subplots(2,2,figsize=(22,13),layout='constrained')
    fig.suptitle(f'Fitting objectives on fixed selections\n{main._window(row)}')
    trials=row.epsilon_trial.values
    for n,group in enumerate(((0,1,2),(4,5,6),(3,))):
        ax=axes.flat[n]
        for i in group:
            q=row.isel(method=i)
            val=q.epsilon.item()
            if not np.isfinite(val):
                continue
            score=q.objective_min.item()
            bound=' · upper bound' if q.get('epsilon_at_upper_bound',False) else ' · zero' if val==0 else ''
            ax.plot(trials,q.objective,color=COLORS[i],
                    label=f'{SHORT[i]} · {val:.4g} · {score:.3g}\n{int(q.fit_bin_count):,} bins{bound}')
            ax.plot(val,score,MARKERS[i],color=COLORS[i])
        _set_epsilon_axis(ax,trials)
        ax.set(xlim=(0,trials[-1]),xlabel=main.EPS,ylabel='Huber loss [dex²]' if n==2 else 'Log RMSE [dex]')
        ax.legend()
    comparison=axes.flat[-1]
    for i in range(7):
        comparison.plot([0,1],row.common_log_rmse.isel(method=i),ls='none',marker=MARKERS[i],
                        color=COLORS[i],label=SHORT[i])
    comparison.set_xticks([0,1],[f'Common final\n{int(row.common_bin_count[0]):,} bins',
                                 f'Common final below cutoff\n{int(row.common_bin_count[1]):,} bins'])
    comparison.set(ylabel='Log RMSE [dex]',title='Cross-evaluation on fixed common masks')
    comparison.legend(ncol=2)
    main._finish(fig,axes,folder,'fitting_objective_comparison.png')


def window_figures(row,bins,folder):
    with plt.rc_context(STYLE):
        for regime in turnover.MODEL:
            if (bins.bin_support.sel(wave_domain='reference',regime_code=regime,support_metric='bins')>0).any():
                diagnostics(row,bins,folder,regime)
                sensitivity(row,folder,regime)
        if row.objective.notnull().any():
            objective(row,folder)
        labels = tuple(LABEL[i] for i in (0,4,5,6))
        selected = row.isel(method=[0,4,5,6])
        view = bins.isel(method=[0,4,5,6])
        edge = bins.assign(taylor_lower=10**bins.log_wave_lower,taylor_upper=10**bins.log_wave_upper)
        main.eb_figure(selected,view,folder,method_labels=labels,
                       cutoff=bins.excluded_high_wave.sel(cutoff_rule='sustained').values)
        main.doppler_figure(selected,edge.isel(method=[0,4,5,6]),folder,method_labels=labels,
                            reference_cut=bins.cutoff_mask.sel(cutoff_rule='sustained').values)


def _overview_window(fig,row):
    window=main.window_title(row.window_start.values[0],row.window_end.values[-1],row.window_duration_sec.values[0])
    fig.suptitle(fig.get_suptitle() + '\n' + window.replace(' | ',' | windows '))


def turnover_overview(row,folder):
    if 'turnover_status' not in row:
        return
    data=row.sel(wave_domain='reference',drop=True)
    fields=('cutoff_wave','turnover_status','median','cumulative_decrease',
            'retained_fraction','blocks','time_coverage','retained_kinetic_fraction')
    labels=(WAVE,'Turnover status','Peak median [dex]','Cumulative decrease [dex]',
            'Retained fraction','Contributing blocks at peak','Time coverage','Retained kinetic fraction')
    fig,axes=plt.subplots(4,2,figsize=(20,17),sharex=True,layout='constrained')
    fig.suptitle('Observed E/B turnover across DAW windows')
    _overview_window(fig,row)
    for ax,key,label in zip(axes.flat,fields,labels):
        for i,regime in enumerate(turnover.MODEL):
            d=data.sel(regime_code=regime)
            if not (d.turnover_status.fillna('no_data')!='no_data').any():
                continue
            if key=='cutoff_wave':
                # Display reference and observed normalized ranges close to sustained cutoff separately.
                for j,r in enumerate(turnover.RULES):
                    ax.plot(d.window_center,d.cutoff_wave.sel(cutoff_rule=r),marker=('s','^','o')[j],
                            color=main.COLORS[i],ls='none',mfc='none' if j<2 else main.COLORS[i])
                ranges=d.peak_normalization_quantiles
                for norm,marker in zip(('rho_i','d_e','rho_e'),('x','+','v')):
                    q=ranges.sel(reference_normalization=norm)
                    ax.plot(d.window_center,q.sel(percentile=50),marker,ls='none',color=main.COLORS[i],alpha=.55)
                    ax.vlines(d.window_center,q.sel(percentile=15),q.sel(percentile=85),color=main.COLORS[i],alpha=.28)
            else:
                if key=='turnover_status':
                    v=np.array([turnover.STATUSES.index(k) if k in turnover.STATUSES else 0 for k in d[key].values])
                elif key in ('median','blocks'):
                    v=d.peak_support.sel(peak_metric=key)
                elif key in ('retained_fraction','time_coverage','retained_kinetic_fraction'):
                    v=d.cutoff_support.sel(cutoff_rule='sustained',cutoff_metric=key)
                else:
                    v=d[key]
                ax.plot(d.window_center,v,'o',ls='none',color=main.COLORS[i],label=main.REGIME_NAMES[i])
        ax.set_ylabel(label)
        if key=='turnover_status':
            ax.set_yticks(range(len(turnover.STATUSES)),[k.replace('_',' ') for k in turnover.STATUSES])
        elif key=='cutoff_wave' and any(np.isfinite(line.get_ydata()).any() for line in ax.lines):
            ax.set_yscale('log')
        elif key in ('retained_fraction','time_coverage','retained_kinetic_fraction'):
            ax.set_ylim(0,1.05)
        _time(ax)
    axes[0,0].legend(handles=[Line2D([],[],marker=m,ls='none',color='.32',label=l) for m,l in
                    zip(('s','^','o','x','+','v'),('Global','Smoothed','Sustained','Near cutoff · ion gyroradius',
                                                  'Near cutoff · electron inertial length','Near cutoff · electron gyroradius'))],
                    loc='best',ncol=2)
    for ax in axes[-1]: ax.set_xlabel('UTC')
    main._shared_legend(fig,axes[0,1],ncol=3)
    main._finish(fig,axes,folder,'turnover_overview.png')


def fitting_overview(summary,folder):
    if 'log_rmse_fit_subset' not in summary:
        return
    fig,axes=plt.subplots(4,2,figsize=(21,17),sharex=True,layout='constrained')
    fig.suptitle('DAW fitting with and without a turnover cutoff')
    _overview_window(fig,summary)
    rules=main._detection_thresholds(summary)
    fields=('epsilon','log_rmse_fit_subset','log_rmse_daw','common_log_rmse','delta_rmse_aw',
            'match_kinetic_fraction_03','f_coverage_nominal','daw_detected')
    labels=(main.EPS,'Fitting-subset RMSE [dex]','Method final RMSE [dex]','Common final RMSE [dex]',
            r'$\Delta\mathrm{RMSE}_{\mathrm{AW}}$ [dex]','Kinetic match fraction','Time coverage','Detection')
    for ax,name,label in zip(axes.flat,fields,labels):
        for i in range(7):
            v=summary[name].isel(method=i)
            if name=='common_log_rmse':
                v=v.sel(comparison_scope='all')
            if name=='daw_detected':
                finite=np.isfinite(summary.epsilon.isel(method=i))
                v=np.where(finite,np.where(v.fillna(False),2,1),0)
            ax.plot(summary.window_center,v,marker=MARKERS[i],ls='none',color=COLORS[i],label=SHORT[i])
        ax.set_ylabel(label)
        if name=='daw_detected':
            ax.set_yticks([0,1,2],['Unavailable','Undetected','Detected'])
        elif name=='epsilon':
            ax.axhline(summary.attrs['epsilon_max'],ls='--',color='.35')
            positive = summary.epsilon_trial.values[summary.epsilon_trial.values>0]
            if positive.size:
                ax.set_yscale('symlog',linthresh=positive[0])
                ax.set_ylim(bottom=0.)
        if name in ('match_kinetic_fraction_03','f_coverage_nominal'):
            ax.set_ylim(0,1.05)
        limit={'delta_rmse_aw':'delta_rmse_aw_min','match_kinetic_fraction_03':'kinetic_match_fraction_min',
               'f_coverage_nominal':'nominal_coverage_min'}.get(name)
        if limit:
            ax.axhline(rules[limit],ls='--',color='.35')
        _time(ax)
    for ax in axes[-1]: ax.set_xlabel('UTC')
    main._shared_legend(fig,axes[0,0],ncol=4)
    main._finish(fig,axes,folder,'turnover_fitting_overview.png')


def polarization_overview(summary,folder):
    if 'fit_and_standard_orientation_statistics' not in summary:
        return
    standard=summary.fit_and_standard_orientation_statistics.sel(orientation_regime='daw_all',orientation_weighting='time')
    restricted=summary.restricted_orientation_statistics.sel(orientation_regime='daw_all',orientation_weighting='time')
    datasets=(standard.isel(turnover_method_all=0,orientation_stage=1),
              standard.isel(turnover_method_all=1,orientation_stage=1),
              restricted.isel(turnover_method_all=1,orientation_stage=0),
              restricted.isel(turnover_method_all=3,orientation_stage=2))
    labels=('Conventional','Turnover fit','Cutoff in spectrum','Cutoff and dominant population in spectrum')
    fig,axes=plt.subplots(4,2,figsize=(20,17),sharex=True,layout='constrained')
    fig.suptitle('Polarization under turnover and population selection')
    _overview_window(fig,summary)
    for ax,k,text in zip(axes.flat,('theta_median','mean_pk','R_k','toroidal','intermediate','poloidal','gain_median','cv_median'),
                          (main.THETA,r'$\langle\mathcal{P}_k\rangle$',r'$R_k$','Toroidal fraction',
                           'Intermediate fraction','Poloidal fraction',main.GAIN,main.CV)):
        for i,(data,label) in enumerate(zip(datasets,labels)):
            ax.plot(summary.window_center,data.sel(orientation_metric=k),main.MARKERS[i],ls='none',
                    color=main.COLORS[i],label=label)
        ax.set_ylabel(text)
        if k=='theta_median': ax.set_ylim(0,90)
        elif k=='mean_pk': ax.set_ylim(-1,1)
        elif k!='gain_median': ax.set_ylim(0,1.05)
        _time(ax)
    for ax in axes[-1]: ax.set_xlabel('UTC')
    main._shared_legend(fig,axes[0,0],ncol=2)
    main._finish(fig,axes,folder,'polarization_comparison.png')


def _spectral_comparisons(summary,main_summary):
    normal=summary.sel(turnover_method='turnover',spectral_scope='standard',drop=True)
    cut=summary.sel(turnover_method='turnover',spectral_scope='cutoff',drop=True)
    both=summary.sel(turnover_method='turnover_dominant',spectral_scope='cutoff_population',drop=True)
    baseline=main_summary.sel({'method':'conventional'},drop=True)
    schema=spectral._empty(spectral.SpectralConfig(),'insufficient_bins')
    keys=[name for name in schema.data_vars if name in normal and name in baseline]
    fits=xr.concat([d[keys].reset_coords(drop=True) for d in (baseline,normal,cut,both)],
                   dim=xr.IndexVariable('series',['conventional','fitting_only','cutoff','cutoff_population']))
    scope={}
    for i in range(fits.sizes['window_center']):
        for series in fits.series.values:
            view=fits.sel(series=series,drop=True).isel(window_center=i)
            if 'fsc_fit_success' in view and (view.fit_success.fillna(False).any() or view.fsc_fit_success.fillna(False).any()):
                for key in plot_choices(view)[0]:
                    scope.setdefault(key,set()).add(i)
    return fits,scope


def _spectral_period(section,key,folder,windows):
    regime,scale,kind=key
    suffix='_'.join(filter(None,key))
    labels=('Conventional','Turnover fit','Turnover fit + spectral cutoff','Dominant fit + cutoff + population')
    plotted=section.rename(series='method')
    for metric,stem in (('kappa','index'),('X0','amplitude')):
        fig,axes=plt.subplots(4,3,figsize=(22,17),sharex=True,sharey=True if metric=='kappa' else 'col',layout='constrained')
        fig.suptitle(f'Spectral {stem} comparison | {REGIMES[regime]} · {KINDS[kind]}\n'
                     'Open markers · All valid   |   Filled markers · E/B matched')
        _overview_window(fig,windows)
        for i,prop in enumerate(plotted.propagation.values):
            for j,component in enumerate(COMPONENTS):
                ax=axes[i,j]
                fit=plotted.sel(propagation=prop,component=component)
                for m in range(4):
                    for b in range(2):
                        item=fit.isel(method=m,selection=b)
                        main._spectral_value(ax,item,metric,m,b)
                ax.set_title(f'{str(prop).capitalize()} · {LABELS[j]}')
                if metric=='kappa':
                    ax.set_ylabel(r'$p$' if kind=='fsc' else r'$\kappa$')
                elif metric=='X0':
                    ax.set(yscale='log',ylabel=_spectral_units(component,kind!='wavenumber_psd',
                           'nT^-1' in str(fit.spectral_units.values)))
                _time(ax)
        for ax in axes[-1]: ax.set_xlabel('UTC')
        handles=axes[0,0].get_legend_handles_labels()[0]
        fig.legend(handles,labels,ncol=4,loc='outside lower center')
        main._finish(fig,axes,folder,f'spectral_{stem}_comparison_{suffix}.png')
    _spectral_support(plotted,key,folder,labels,windows)


def _spectral_support(data,key,folder,labels,windows):
    regime,scale,kind=key
    suffix='_'.join(filter(None,key))
    fig,axes=plt.subplots(4,3,figsize=(22,17),sharex=True,layout='constrained')
    fig.suptitle(f'Spectral regression range and support | {REGIMES[regime]} · {KINDS[kind]} '
                 '\nOpen markers · All valid   |   Filled markers · E/B matched')
    _overview_window(fig,windows)
    for i,direction in enumerate(data.propagation.values):
        for ax,metric,label in zip(axes[i],('wave_number_min','n_bins','coverage'),
                                   ('Regression range','Valid bin count','Time coverage')):
            group=data.sel(propagation=direction)
            for m in range(4):
                for b in range(2):
                    selected=group.isel(method=m,selection=b)
                    values=selected[metric].transpose('component','window_center').values
                    n_comp=1 if np.allclose(values,values[0:1],equal_nan=True) else len(COMPONENTS)
                    for c in range(n_comp):
                        item=selected.isel(component=c)
                        color=main.COLORS[m]
                        alpha=(.9,.6,.35)[c]
                        if metric=='wave_number_min':
                            ax.vlines(item.window_center,item.wave_number_min,item.wave_number_max,
                                      color=color,alpha=alpha)
                        ax.plot(item.window_center,item[metric],ls='none',marker=main.MARKERS[m],
                                mfc=color if b else 'none',color=color,alpha=alpha)
            ax.set_title(f'{str(direction).capitalize()} · {label}')
            if metric=='wave_number_min':
                ax.set(yscale='log',ylabel=F_SC_LABEL if kind=='fsc' else WAVE_LABELS[scale])
            elif metric=='coverage':
                ax.set_ylim(0,1.05)
            _time(ax)
    for ax in axes[-1]: ax.set_xlabel('UTC')
    handles=[Line2D([],[],ls='none',marker=main.MARKERS[i],color=main.COLORS[i],label=l)
             for i,l in enumerate(labels)]
    fig.legend(handles=handles,ncol=4,loc='outside lower center')
    main._finish(fig,axes,folder,f'spectral_support_comparison_{suffix}.png')


def _spectral_window(row,section,key,folder):
    if not (section.fit_success.sel(series='cutoff').fillna(False).any()
            or section.fit_success.sel(series='fitting_only').fillna(False).any()):
        return
    regime,scale,kind=key
    fig,axes=plt.subplots(4,3,figsize=(20,16),sharex=True,sharey='col',layout='constrained')
    fig.suptitle(f'Fitted spectra | {REGIMES[regime]} · {KINDS[kind]}\n{main._window(row)}')
    for i,direction in enumerate(section.propagation.values):
        for j,component in enumerate(COMPONENTS):
            ax=axes[i,j]
            item=section.sel(propagation=direction,component=component)
            for c,series in enumerate(('conventional','fitting_only','cutoff')):
                for b,selection in enumerate(('all_valid','eb_matched')):
                    fit=item.sel(series=series,selection=selection)
                    if not fit.fit_success.fillna(False).item(): continue
                    lo,hi=fit.wave_number_min.item(),fit.wave_number_max.item()
                    x=np.geomspace(lo,hi,40)
                    ax.plot(x,fit.X0.item()*x**(-fit.kappa.item()),ls='-' if b else '--',color=main.COLORS[c])
            ax.set(xscale='log',yscale='log',title=f'{str(direction).capitalize()} · {LABELS[j]}',
                   ylabel=_spectral_units(component,kind!='wavenumber_psd','nT^-1' in str(item.spectral_units.values)),
                   xlabel=F_SC_LABEL if kind=='fsc' else WAVE_LABELS[scale])
    handles=[Line2D([],[],color=main.COLORS[i],label=l) for i,l in enumerate(('Conventional','Turnover fit','Turnover fit + spectral cutoff'))]
    handles.extend(Line2D([],[],color='.4',ls=ls,label=l) for ls,l in (('--','All valid'),('-','E/B matched')))
    fig.legend(handles=handles,loc='outside lower center',ncol=3)
    main._finish(fig,axes,folder,f'spectral_comparison_{"_".join(filter(None,key))}.png')


def save_overviews(summary,main_summary,folder,*,spectral_only=False, spectrum_regime=None):
    with plt.rc_context(STYLE):
        if not spectral_only:
            turnover_overview(summary,folder)
            fitting_overview(summary,folder)
            polarization_overview(summary,folder)
        if 'fsc_fit_success' not in summary:
            return
        ds,scope=_spectral_comparisons(summary,main_summary)
        for key,indices in scope.items():
            if spectrum_regime is not None and key[0]!=spectrum_regime:
                continue
            selected=sorted(indices)
            view=_section(ds.isel(window_center=selected),*key)
            _spectral_period(view,key,folder,summary.isel(window_center=selected))
            # Window detail is limited to calibrated wave-number density on each regime's preferred scale.
            if key[2]!='wavenumber_psd' or key[1]!=('d_e' if key[0]=='iaw' else 'rho_i'):
                continue
            for i in selected:
                w=summary.isel(window_center=i)
                if np.isfinite(w.cutoff_wave.sel(wave_domain='reference',cutoff_rule='sustained')).any():
                    _spectral_window(w,_section(ds.isel(window_center=i),*key),key,
                                     Path(folder)/w.window_id.item())

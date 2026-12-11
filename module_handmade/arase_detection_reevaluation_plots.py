"""Plots for DAW detection and spectral-quality reevaluation."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np

from . import arase_main_component_plots as main, arase_turnover_plots as turn
from .arase_detection_reevaluation import DOMAINS, STATUS
from .arase_daw_spectral_plots import COMPONENTS, KINDS, LABELS, REGIMES, _section, plot_choices
from .arase_polarization_plots import STYLE, _time
from .kaw_wavelet_plots import figure_output

METHODS=(0,4,5,6)
TITLES=('Full population','Restricted range')
CRITERIA=('log_rmse_kaw','delta_rmse_aw','f_match_abs','f_coverage_nominal')
CHECK_LABELS=(r'$\mathrm{RMSE}_{\mathrm{DAW}}$ [dex]',r'$\Delta\mathrm{RMSE}_{\mathrm{AW}}$ [dex]',
              r'$F_{\mathrm{match,abs}}$','Time coverage')


def _points(ax,d,name,indices=METHODS):
    for i in indices:
        y=d[name].isel(method=i)
        ax.plot(d.window_center,y,ls='none',marker=turn.MARKERS[i],color=turn.COLORS[i],label=turn.LABEL[i])
    _time(ax)


def _metrics(d,folder):
    import json
    thresholds=json.loads(d.attrs['daw_detection_thresholds'])
    limit=[thresholds[k] for k in ('log_rmse_max','delta_rmse_aw_min','kinetic_match_fraction_min','nominal_coverage_min')]
    fig,axes=plt.subplots(4,2,figsize=(20,17),sharex=True,sharey='row',layout='constrained')
    fig.suptitle('DAW detection criteria')
    turn._overview_window(fig,d)
    for j,(domain,title) in enumerate(zip(DOMAINS,TITLES)):
        axes[0,j].set_title(title)
        for i,(name,label) in enumerate(zip(CRITERIA,CHECK_LABELS)):
            ax=axes[i,j]
            _points(ax,d.sel(evaluation_domain=domain),name)
            ax.axhline(limit[i],color='.4',ls='--')
            ax.set_ylabel(label)
            if i>=2:
                ax.set_ylim(0,1)
        axes[-1,j].set_xlabel('Window center [UTC]')
    main._shared_legend(fig,axes[0,0],ncol=2)
    main._finish(fig,axes,folder,'detection_criteria_comparison.png')
    fig,axes=plt.subplots(4,2,figsize=(20,17),sharex=True,layout='constrained')
    fig.suptitle('Kinetic match fraction decomposition | Restricted range')
    turn._overview_window(fig,d)
    data=d.sel(evaluation_domain='restricted')
    fields=('f_turn','f_retained','f_kinetic','f_match_given_kinetic','f_match_abs','f_coverage_nominal',
            'evaluation_bin_count','kinetic_matched_bin_count')
    labels=(r'$F_{\mathrm{turn}}$',r'$F_{\mathrm{retained}}$',r'$F_{\mathrm{kinetic}}$',
            r'$F_{\mathrm{match|kinetic}}$',CHECK_LABELS[2],CHECK_LABELS[3],'Retained bins','Kinetic matched bins')
    for i,(ax,name,label) in enumerate(zip(axes.flat,fields,labels)):
        if i==0:
            ax.plot(data.window_center,data.f_turn,ls='none',marker='o',color='.25')
            _time(ax)
        else:
            if i>=6:
                data=data.assign({name:data[name].where(data[name]>=0)})
            _points(ax,data,name)
        ax.set_ylabel(label)
        if i<6:
            ax.set_ylim(0,1)
        if i==4:
            ax.axhline(limit[2],color='.4',ls='--')
    for ax in axes[-1]:
        ax.set_xlabel('Window center [UTC]')
    main._shared_legend(fig,axes[0,1],ncol=2)
    main._finish(fig,axes,folder,'kinetic_match_fraction_decomposition.png')


def _matrix(d,folder):
    fig,axes=plt.subplots(1,2,figsize=(21,8),layout='constrained')
    fig.suptitle('DAW detection status')
    turn._overview_window(fig,d)
    colors=('#dfe4e7','#f4cd88','#aa91b7','#ca7465','#2a8b73')
    cmap=ListedColormap(colors)
    norm=BoundaryNorm(np.arange(6)-.5,cmap.N)
    times=d.window_center.dt.strftime('%H:%M:%S').values
    for ax,dom,title in zip(axes,DOMAINS,TITLES):
        values=d.detection_status.sel(evaluation_domain=dom).transpose('method','window_center')
        ax.imshow(values,aspect='auto',cmap=cmap,norm=norm,interpolation='none')
        ax.set_title(title)
        ax.set(xlabel='Window center [UTC]',xticks=np.arange(len(times)),xticklabels=times,
               yticks=np.arange(len(turn.LABEL)),yticklabels=turn.LABEL)
        ax.tick_params(axis='x',labelrotation=30)
    colorbar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axes,shrink=.85,ticks=np.arange(5))
    colorbar.set_ticklabels([s.replace('_',' ').capitalize() for s in STATUS])
    colorbar.minorticks_on()
    main._finish(fig,axes,folder,'detection_status_matrix.png')


def _window(w,folder):
    if not (w.evaluation_bin_count>0).any():
        return
    fig,axes=plt.subplots(2,2,figsize=(22,13),layout='constrained')
    fig.suptitle('DAW detection diagnostics\n'+main._window(w))
    palette=('tab:blue','tab:orange','tab:green','tab:purple')
    x=np.arange(len(METHODS))
    counters=w.evaluation_bin_count.isel(method=list(METHODS)).values
    labels=[f'{turn.LABEL[i]}\n{v[0]:,} / {v[1]:,} bins' for i,v in zip(METHODS,counters)]
    for j,(dom,mark) in enumerate(zip(DOMAINS,('o','D'))):
        view=w.sel(evaluation_domain=dom).isel(method=list(METHODS))
        offset=(j-.5)*.16
        for k,theory in enumerate(view.theory.values):
            axes[0,0].plot(x+offset,view.log_rmse.sel(theory=theory),ls='none',marker=mark,color=palette[k],
                           mfc=palette[k] if j else 'none',label=theory if not j else None)
        for k,key in enumerate(('delta_rmse_aw','delta_rmse_taylor')):
            axes[0,1].plot(x+offset,view[key],ls='none',marker=mark,color=palette[k],mfc=palette[k] if j else 'none',
                           label=('AW','Taylor')[k] if not j else None)
        for k,key in enumerate(('f_retained','f_kinetic','f_match_given_kinetic','f_match_abs')):
            axes[1,0].plot(x+offset,view[key],ls='none',marker=mark,color=palette[k],mfc=palette[k] if j else 'none',
                           label=('Retained','Kinetic','Conditional match','Absolute match')[k] if not j else None)
        axes[1,1].plot(x+offset,view.f_coverage_nominal,ls='none',marker=mark,color=palette[j])
        for i,(coverage,status) in enumerate(zip(view.f_coverage_nominal.values,view.detection_status.values)):
            if np.isfinite(coverage):
                axes[1,1].annotate(STATUS[int(status)].replace('_',' '),(i+offset,coverage),
                                   xytext=(0,10 if j else -18),textcoords='offset points',ha='center',fontsize=15)
    for ax,title,label in zip(axes.flat,('AW, Taylor and DAW','Improvement over AW and Taylor','Kinetic match fractions','Coverage and outcome'),
                              ('Log RMSE [dex]','Log RMSE difference [dex]','Fraction','Time coverage')):
        ax.set(title=title,ylabel=label,xticks=x,xticklabels=labels)
        ax.tick_params(axis='x',labelrotation=10)
    axes[0,1].axhline(0,color='.5',ls=':')
    for ax in axes[1]:
        ax.set_ylim(0,1)
    for ax in axes.flat[:3]:
        ax.legend(ncol=2)
    fig.legend(handles=[Line2D([],[],ls='none',color='.35',marker=m,mfc='.35' if i else 'none',label=name)
                         for i,(m,name) in enumerate(zip(('o','D'),TITLES))],loc='outside lower center',ncol=2)
    main._finish(fig,axes,folder,'window_detection_comparison.png')


def _spectral(quality, detection,folder):
    if 'fit_success' not in quality:
        return
    series=(('conventional','standard','Conventional'),
            ('turnover','standard','Turnover fit'),('turnover','cutoff','Turnover fit + spectral cutoff'))
    choices=set()
    baseline=quality.sel(spectral_scope='standard',drop=True)
    for idx in range(baseline.sizes['window_center']):
        for method in ('conventional','turnover'):
            choices.update(plot_choices(baseline.isel(window_center=idx).sel({'method':method},drop=True))[0])
    for key in sorted(choices,key=lambda item:tuple(value or '' for value in item)):
        regime,scale,kind=key
        selected=_section(quality,*key)
        if not selected.fit_success.fillna(False).any():
            continue
        for metric,stem,label in (('log_wave_number_span','spectral_span_overview','Span [dex]'),
                                  ('kappa','spectral_index_quality',r'$p$' if kind=='fsc' else r'$\kappa$')):
            fig,axes=plt.subplots(4,3,figsize=(22,17),sharex=True,sharey='row',layout='constrained')
            fig.suptitle(f'{label if metric=="log_wave_number_span" else "Spectral index and span quality"} | '
                         f'{REGIMES[regime]} · {KINDS[kind]}'+(f' · {scale}' if scale else '')+
                         '\nOpen markers · All valid   |   Filled markers · E/B matched')
            turn._overview_window(fig,detection)
            for i,prop in enumerate(selected.propagation.values):
                for j,component in enumerate(COMPONENTS):
                    ax=axes[i,j]
                    src=selected.sel(propagation=prop,component=component)
                    for k,(method,scope,name) in enumerate(series):
                        for b in range(2):
                            view=src.sel({'method':method,'spectral_scope':scope},drop=True).isel(selection=b)
                            values=view[metric].where(view.fit_success.fillna(False).astype(bool))
                            color=turn.COLORS[(0,4,5)[k]]
                            if metric=='kappa':
                                span=view.log_wave_number_span
                                for mask,alpha in ((span<.3,.28),((span>=.3)&(span<.5),.6),(span>=.5,1.)):
                                    ax.plot(view.window_center,values.where(mask),ls='none',marker=turn.MARKERS[(0,4,5)[k]],
                                            color=color,mfc=color if b else 'none',alpha=alpha)
                            else:
                                ax.plot(view.window_center,values,ls='none',marker=turn.MARKERS[(0,4,5)[k]],
                                        color=color,mfc=color if b else 'none')
                    if metric!='kappa':
                        for value in (.3,.5):
                            ax.axhline(value,color='.45',ls='--')
                    ax.set_title(f'{str(prop).capitalize()} · {LABELS[j]}')
                    ax.set_ylabel(label)
                    _time(ax)
            handles=[Line2D([],[],ls='none',marker=turn.MARKERS[i],color=turn.COLORS[i],label=item[2])
                     for i,item in zip((0,4,5),series)]
            if metric=='kappa':
                handles.extend(Line2D([],[],ls='none',marker='o',color='.2',alpha=alpha,label=name)
                               for name,alpha in zip(('Span < 0.3','Span 0.3–0.5','Span ≥ 0.5'),(.28,.6,1.)))
            fig.legend(handles=handles,loc='outside lower center',ncol=3)
            for ax in axes[-1]:
                ax.set_xlabel('Window center [UTC]')
            main._finish(fig,axes,folder,f'{stem}_{"_".join(filter(None,key))}.png')


def _availability(quality,detection,folder):
    if 'regression_window_count' not in quality:
        return
    series=(('conventional','standard'),('turnover','standard'),('turnover','cutoff'))
    datasets=(
        (quality.sel(regime='kaw',propagation='all',selection='all_valid'),'fsc_','Observed frequency'),
        (quality.sel(regime='kaw',normalization='rho_i',spectrum_type='frequency_psd',propagation='all',
                     selection='all_valid'),'','Frequency density'),
        (quality.sel(regime='kaw',normalization='rho_i',spectrum_type='wavenumber_psd',propagation='all',
                     selection='all_valid'),'','Wave-number density'),
    )
    fig,axes=plt.subplots(2,3,figsize=(22,12),sharey=True,layout='constrained')
    fig.suptitle('Spectral regression availability | KAW · All directions · All valid')
    turn._overview_window(fig,detection)
    for i,domain in enumerate(DOMAINS):
        for j,(data,prefix,heading) in enumerate(datasets):
            ax=axes[i,j]
            for k,(method,scope) in enumerate(series):
                v=data.sel({'method':method,'spectral_scope':scope,'evaluation_domain':domain})
                x=v.min_span_dex.values
                color=turn.COLORS[(0,4,5)[k]]
                ax.plot(x,v[prefix+'span_pass_window_count'].sum('component'),color=color,marker='o')
                ax.plot(x,v[prefix+'span_and_bootstrap_window_count'].sum('component'),color=color,ls='--',marker='o',mfc='none')
            ax.set(title=f'{TITLES[i]} · {heading}',ylabel='Successful component regressions',
                   xlabel='Minimum span [dex]',xticks=quality.min_span_dex)
    handles=[Line2D([],[],color=turn.COLORS[i],label=label) for i,label in
             zip((0,4,5),('Conventional','Turnover fit','Turnover fit + spectral cutoff'))]
    handles.extend((Line2D([],[],color='.35',label='Span criterion'),
                    Line2D([],[],color='.35',ls='--',label='Span and bootstrap')))
    fig.legend(handles=handles,loc='outside lower center',ncol=3)
    main._finish(fig,axes,folder,'spectral_regression_availability_kaw.png')


def render(detection,quality,folder,*,save=True,show=False,dpi=None,figure_format=None,record=None):
    settings=STYLE.copy()
    if dpi is not None:
        settings['savefig.dpi']=dpi
    if figure_format is not None:
        settings['savefig.format']=figure_format
    folder=Path(folder)
    with plt.rc_context(settings),figure_output(save=save,show=show,record=record):
        _metrics(detection,folder)
        _matrix(detection,folder)
        for i in range(detection.sizes['window_center']):
            row=detection.isel(window_center=i)
            _window(row,folder/row.window_id.item())
        _spectral(quality,detection,folder)
        _availability(quality,detection,folder)

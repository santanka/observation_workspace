"""Plots from the independently saved AW–DAW comparison."""
from pathlib import Path
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from .arase_aw_population_plots import COLORS, LABELS, MARKERS, _finish
from .arase_polarization_plots import STYLE


def _pick(d, mode, fit='turnover'):
    return d.sel(case=[c for c in d.case.values if c.startswith(mode+'/') and c.endswith('/'+fit)])


def _points(ax,d,values):
    for i in range(4):
        ax.plot(d.window_center.values,values.isel(case=i),ls='none',marker=MARKERS[i],
                color=COLORS[i],label=LABELS[i])


def render(data,folder,*,reuse=True,eb_only=False):
    data,folder=Path(data),Path(folder)
    inputs=[data/'aw_daw_comparison_summary.nc',Path(__file__),
            *sorted((data/'aw_daw_comparison_diagnostics').glob('aw_daw_*.nc'))]
    signature=[[str(p),p.stat().st_mtime_ns,p.stat().st_size] for p in inputs]
    signature.append([plt.rcParams['savefig.format'],plt.rcParams['savefig.dpi']])
    cache=folder/'plot_inputs.json'
    if reuse and not eb_only and cache.is_file():
        previous=json.loads(cache.read_text())
        if previous['signature']==signature and all((folder/p).is_file() for p in previous['files']):
            return
    s=xr.load_dataset(inputs[0])
    thresholds=json.loads(s.attrs['detection_thresholds'])
    with plt.rc_context(STYLE):
        for mode in (() if eb_only else ('fixed_turnover','independent_turnover')):
            out=folder/mode
            d=_pick(s,mode)
            r=d.sel(evaluation_domain='restricted')
            fig,ax=plt.subplots(4,2,figsize=(19,16),layout='constrained',sharex=True)
            fig.suptitle(mode.replace('_',' ').capitalize()+' | Restricted range')
            fields=[r.speed,r.speed_hfa_ratio,r.epsilon,r.epsilon_speed,r.log_rmse_kaw,r.delta_rmse_aw,
                    r.match_kinetic_fraction_03,r.f_coverage_nominal]
            labels=['AW speed [km/s]','AW / HFA speed',r'$\epsilon$',r'$\epsilon v_{\mathrm{A}}^{\mathrm{fit}}$ [km/s]',
                    'DAW RMSE [dex]','Improvement over AW [dex]','Absolute kinetic match','Coverage']
            keys=[None]*4+['log_rmse_max','delta_rmse_aw_min','kinetic_match_fraction_min','nominal_coverage_min']
            for a,v,label,key in zip(ax.flat,fields,labels,keys):
                if 'quartile' in v.dims:
                    for i in range(4):
                        q=v.isel(case=i)
                        a.vlines(r.window_center.values,q.sel(quartile=25),q.sel(quartile=75),color=COLORS[i])
                    v=v.sel(quartile=50)
                _points(a,r,v)
                a.set_ylabel(label)
                if key:
                    a.axhline(thresholds[key],color='.4',ls='--')
            for a in ax[-1]:
                a.set_ylim(0,1)
            ax[0,0].legend(ncol=2)
            _finish(fig,ax,out,'aw_daw_fitting_overview',time_axes=True)
            for scope in ('full','restricted'):
                q=d.sel(evaluation_domain=scope)
                fig,ax=plt.subplots(3,3,figsize=(22,13),layout='constrained',sharex=True,sharey='row')
                for i,metric in enumerate(('mean','sd','rmse')):
                    for j,theory in enumerate(q.theory.values):
                        _points(ax[i,j],q,q.residual.sel(metric=metric,theory=theory))
                        ax[i,j].set(title=theory if i==0 else '',ylabel=['Mean residual [dex]','Residual SD [dex]','RMSE [dex]'][i])
                        if i==0:
                            ax[i,j].axhline(0,color='.5',ls='--')
                ax[0,0].legend(ncol=2)
                fig.suptitle(f'{mode.replace("_"," ").capitalize()} | {scope.capitalize()} population')
                _finish(fig,ax,out,f'residual_decomposition_{scope}',time_axes=True)
            fig,ax=plt.subplots(1,2,figsize=(21,7),layout='constrained')
            picks=s.sel(case=[c for c in s.case.values if c.startswith(mode+'/')])
            for a,scope in zip(ax,('full','restricted')):
                a.imshow(picks.daw_detected.sel(evaluation_domain=scope).transpose('case','window_center'),
                         cmap='RdYlGn',vmin=0,vmax=1,aspect='auto')
                a.set(title=scope.capitalize(),xticks=np.arange(len(d.window_center)),
                      xticklabels=d.window_center.dt.strftime('%H:%M:%S').values,
                      yticks=np.arange(len(picks.case)),yticklabels=[c.split('/',1)[1] for c in picks.case.values])
            _finish(fig,ax,out,'detection_status_matrix')
            fig,ax=plt.subplots(2,2,figsize=(18,11),layout='constrained',sharex=True)
            for a,key in zip(ax.flat,('spectral_count','spectral_span','spectral_coverage','spectral_blocks')):
                _points(a,r,r[key])
                a.set_ylabel(key.replace('_',' ').capitalize())
            ax[0,0].legend()
            _finish(fig,ax,out,'spectral_candidate_overview',time_axes=True)
            fig,ax=plt.subplots(2,3,figsize=(22,11),layout='constrained',sharex=True)
            for a,key in zip(ax.flat,('cutoff_wave','turnover_fraction','cumulative_decrease','mask_jaccard','kinetic_fraction','aw_coverage')):
                if key in r:
                    v=r[key]
                    if 'cutoff_rule' in v.dims:
                        v=v.sel(cutoff_rule='sustained')
                    if 'regime' in v.dims:
                        for j,regime in enumerate(v.regime.values):
                            for i in range(4):
                                a.plot(r.window_center.values,v.isel(case=i,regime=j),ls='none',
                                       marker=('o','s','^')[j],color=COLORS[i],label=str(regime) if i==0 else None)
                        if key=='cutoff_wave':
                            a.set_yscale('log')
                            a.legend(fontsize=15)
                    else:
                        _points(a,r,v)
                a.set_ylabel(key.replace('_',' ').capitalize())
            _finish(fig,ax,out,'turnover_comparison_overview',time_axes=True)
            fig,ax=plt.subplots(2,3,figsize=(21,10),layout='constrained',sharex=True,sharey=True)
            for i,a in enumerate(ax.flat):
                if i>=d.sizes['window_center']:
                    a.set_visible(False)
                    continue
                for j in range(4):
                    row=d.isel(window_center=i,case=j)
                    a.plot(d.epsilon_trial,row.objective,color=COLORS[j],label=LABELS[j])
                    a.axvline(float(row.epsilon),color=COLORS[j],ls=':')
                a.set(title=str(d.window_id.values[i]),xlabel=r'$\epsilon$',ylabel='Fitting RMSE [dex]')
            ax.flat[0].legend()
            _finish(fig,ax,out,'fitting_objective_comparison')
        for name in s.window_id.values:
            with xr.open_dataset(data/'aw_daw_comparison_diagnostics'/f'aw_daw_{name}.nc') as b:
                b=_pick(b,'independent_turnover').load()
            out=folder/'independent_turnover'/name
            if not b.final.any():
                continue
            fig,ax=plt.subplots(4,2,figsize=(18,19),layout='constrained',sharex='col',sharey='col')
            fig.suptitle(f'{name} UTC | Observed and theoretical E/B')
            for i,(a,c) in enumerate(ax):
                q=b.isel(case=i)
                m=q.final.values
                k=q.corrected_wave.values[m]
                observed=(q.observed_eb/q.aw_speed).values[m]
                theory=(q.theory_eb/q.aw_speed).values[m]
                keep=q.turnover_mask.values[m]
                a.scatter(k[~keep],observed[~keep],s=2,alpha=.2,color='tab:red',label='Excluded')
                a.scatter(k[keep],observed[keep],s=2,alpha=.2,color=COLORS[i],label='Retained')
                kinetic=q.kinetic.values[m]&keep
                matched=q.matched.values[m]&kinetic
                a.scatter(k[kinetic][::20],observed[kinetic][::20],s=7,facecolors='none',
                          edgecolors='.35',alpha=.45,label='Kinetic')
                a.scatter(k[matched][::20],observed[matched][::20],s=7,color='black',
                          alpha=.45,label='E/B matched')
                if len(k) and k.max()>k.min():
                    edges=np.geomspace(k.min(),k.max(),28)
                    bins=np.searchsorted(edges,k,side='left')-1
                    cx=np.sqrt(edges[:-1]*edges[1:])
                    pr=np.array([np.percentile(theory[bins==j],[15,50,85]) if (bins==j).any() else [np.nan]*3
                                 for j in range(len(cx))])
                    a.plot(cx,pr[:,1],color='.2',lw=2,label='Theory median')
                    a.fill_between(cx,pr[:,0],pr[:,2],color='.3',alpha=.2,label='Theory 15–85%')
                c.scatter(theory,observed,s=2,alpha=.2,color=COLORS[i])
                if len(theory):
                    x=np.array([theory.min(),theory.max()])
                    for e in (-.3,0,.3):
                        c.plot(x,x*10**e,color='.35',ls='--')
                a.set(title=LABELS[i],xscale='log',yscale='log',ylabel=r'$(E/B)_{\mathrm{obs}}/v_{\mathrm{A}}^{\mathrm{fit}}$')
                c.set(xscale='log',yscale='log')
                if i==0:
                    a.legend(ncol=2,loc='upper left')
            ax[-1,0].set_xlabel(r"Corrected $|k_{x'}|\rho_{\mathrm{i}}$ or IAW $|k_{x'}|\max(\rho_{\mathrm{i}},d_{\mathrm{e}})$")
            ax[-1,1].set_xlabel('Theoretical E/B divided by AW speed')
            _finish(fig,ax,out,'eb_comparison')
            if eb_only:
                continue
            fig,ax=plt.subplots(2,2,figsize=(18,13),layout='constrained',sharex=True,sharey=True)
            fig.suptitle(f'{name} UTC | E/B residual by wave number')
            for i,a in enumerate(ax.flat):
                q=b.isel(case=i)
                m=q.final.values
                x=q.corrected_wave.values[m]
                y=q.residual.sel(theory='DAW').values[m]
                keep=q.turnover_mask.values[m]
                a.scatter(x[~keep],y[~keep],s=2,alpha=.2,color='tab:red')
                a.scatter(x[keep],y[keep],s=2,alpha=.2,color=COLORS[i])
                if len(x) and x.max()>x.min():
                    edges=np.geomspace(x.min(),x.max(),21)
                    centers=np.sqrt(edges[:-1]*edges[1:])
                    h=np.searchsorted(edges,x,side='left')-1
                    pct=np.array([np.percentile(y[h==j],[15,50,85]) if np.any(h==j) else [np.nan]*3
                                  for j in range(len(centers))])
                    a.plot(centers,pct[:,1],color='.1')
                    a.fill_between(centers,pct[:,0],pct[:,2],alpha=.2,color='.2')
                for v in (-.3,0,.3):
                    a.axhline(v,color='.4',ls='--')
                a.set(title=LABELS[i],xscale='log',xlabel='Model-normalized corrected wave number',ylabel='Log residual [dex]')
            _finish(fig,ax,out,'residual_vs_wave')
            fig,ax=plt.subplots(2,2,figsize=(18,12),layout='constrained')
            fig.suptitle(f'{name} UTC | Doppler wave-number comparison')
            for i in range(4):
                q=b.isel(case=i)
                m=q.final.values
                xt=q.taylor_k_rho_i.values[m]
                x=q.k_rho_i.values[m]
                ax[0,0].scatter(xt,x,s=2,alpha=.2,color=COLORS[i],label=LABELS[i])
                ax[0,1].scatter(x,q.wave_ratio_to_conventional.values[m],s=2,alpha=.2,color=COLORS[i])
                with np.errstate(invalid='ignore',divide='ignore'):
                    ax[1,0].scatter(x,1-x/xt,s=2,alpha=.2,color=COLORS[i])
                total=int(m.sum())
                if total:
                    ax[1,1].plot(i,(q.kinetic.values&m).sum()/total,marker=MARKERS[i],color=COLORS[i])
            ax[0,0].set(xscale='log',yscale='log',xlabel=r'Taylor $|k_{x\prime}|\rho_{\mathrm{i}}$',
                        ylabel=r'Corrected $|k_{x\prime}|\rho_{\mathrm{i}}$')
            ax[0,1].set(xscale='log',yscale='log',ylabel='Wave number / Conventional')
            ax[1,0].set(xscale='log',ylabel='Intrinsic frequency fraction')
            ax[1,1].set(xticks=np.arange(4),xticklabels=LABELS[:4],ylim=(0,1),ylabel='Kinetic fraction')
            ax[0,0].legend(ncol=2)
            _finish(fig,ax,out,'wave_number_comparison')
    folder.mkdir(parents=True,exist_ok=True)
    images=[str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and p!=cache]
    cache.write_text(json.dumps(dict(signature=signature,files=sorted(images)),indent=2))



if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data'); p.add_argument('folder')
    p.add_argument('--eb-only',action='store_true')
    a=p.parse_args()
    render(a.data,a.folder,eb_only=a.eb_only)

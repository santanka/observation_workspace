"""Figures from the saved Phase 1-A AW datasets."""

from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import xarray as xr

from . import arase_aw_population as pop, arase_daw_fit as daw
from .arase_daw_products import window_title
from .arase_polarization_plots import STYLE, _time
from .kaw_wavelet_plots import _grid, _save, figure_output

LABELS=('Conventional','Median','Central 70%','Dominant','Huber')
COLORS=('tab:blue','tab:orange','tab:green','tab:purple','tab:brown')
MARKERS=('o','s','^','d','v')
KRHO=r"$|k_{x',\mathrm{Taylor}}|\rho_{\mathrm{i}}$"
KIAW=r"$|k_{x',\mathrm{Taylor}}|\max(\rho_{\mathrm{i}},d_{\mathrm{e}})$"
FREQ=r'$f_{\mathrm{sc}}$ [Hz]'
RATIO=r"$\log_{10}[(E_{x'}/B_{y'})_{\mathrm{obs}}/v_{\mathrm{A}}^{\mathrm{obs}}]$"
ABS=r'$\log_{10}[(E/B)_{\mathrm{obs}}/(\mathrm{km\,s^{-1}})]$'
VA=r'$v_{\mathrm{A}}$ [km s$^{-1}$]'
VA_RATIO=r'$\log_{10}(v_{\mathrm{A}}^{\mathrm{fit}}/v_{\mathrm{A}}^{\mathrm{obs}})$'
MODEL_TITLE='Model-dependent AW range | Section 10'


def _finish(fig,axes,folder,name,*,time_axes=False):
    for ax in np.ravel(axes):
        _grid(ax)
        if time_axes:
            _time(ax)
    if time_axes:
        for ax in np.atleast_1d(axes[-1]):
            ax.set_xlabel('UTC')
    _save(fig,folder,name+'.png')


def _line(ax,time,value,c,label,*,cadence=None,marker=None):
    time=np.asarray(time)
    value=np.asarray(value,dtype=float)
    if cadence is not None and len(time)>1:
        gap=np.flatnonzero(np.diff(time)/np.timedelta64(1,'s')>1.5*np.asarray(cadence)[1:])+1
        for i,ix in enumerate(np.split(np.arange(len(time)),gap)):
            ax.plot(time[ix],value[ix],color=c,label=label if i==0 else None,marker=marker)
    else:
        ax.plot(time,value,color=c,label=label,marker=marker)


def _methods(ax,d,key,*,value=None):
    for i,(label,c) in enumerate(zip(LABELS,COLORS)):
        q=d[key].isel(method=i) if value is None else value.isel(method=i)
        _line(ax,d.time,q,c,label,cadence=d.cadence_sec)


def _hist(ax,x,y,xedge,yedge,*,time=False,colorbar=True):
    valid=np.isfinite(x)&np.isfinite(y)
    hist,_,_=np.histogram2d(x[valid],y[valid],bins=(xedge,yedge))
    probability=hist/np.where(hist.sum(axis=1,keepdims=True)>0,hist.sum(axis=1,keepdims=True),np.nan)
    mesh=ax.pcolormesh(xedge,yedge,probability.T,shading='auto',cmap='Blues',vmin=0,vmax=1)
    if colorbar:
        ax.figure.colorbar(mesh,ax=ax,label='Conditional fraction').minorticks_on()
    if time:
        index=np.searchsorted(xedge,x,side='right')-1
        for i in (0,1,2):
            color=('tab:blue','black','tab:blue')[i]
            centers=(xedge[:-1]+xedge[1:])/2
            vals=np.full(len(centers),np.nan)
            for j in np.unique(index[valid]):
                if 0<=j<len(vals):
                    vals[j]=np.percentile(y[(index==j)&valid],(15,50,85)[i])
            ax.plot(centers,vals,color=color,lw=1,zorder=4)
    else:
        mid=np.sqrt(xedge[:-1]*xedge[1:])
        idx=np.searchsorted(xedge,x,side='right')-1
        q=np.full((len(mid),3),np.nan)
        for i in np.unique(idx[valid]):
            if 0<=i<len(mid):
                q[i]=np.percentile(y[(idx==i)&valid],[15,50,85])
        mode=(yedge[:-1]+yedge[1:])/2
        ax.fill_between(mid,q[:,0],q[:,2],color='tab:cyan',alpha=.24,label='15th–85th percentile')
        ax.plot(mid,q[:,1],color='black',lw=1.2,label='Median')
        ax.plot(mid,np.where(hist.sum(axis=1)>0,mode[hist.argmax(axis=1)],np.nan),'.',color='tab:orange',label='Mode')
    return hist


def _edges(y,step=.05):
    valid=y[np.isfinite(y)]
    if len(valid)==0:
        return np.array([-1.,0.,1.])
    lo,hi=np.floor(valid.min()/step),np.ceil(valid.max()/step)
    return np.arange(lo,hi+2)*step


def _time_edges(t,dt):
    return np.r_[t[0]-dt/172800,(t[:-1]+t[1:])/2,t[-1]+dt/172800]


def _summary_title(fig,title,windows):
    fig.suptitle(title+'\n'+window_title(windows.window_start.values[0],windows.window_end.values[-1],
                                          float(windows.window_duration_sec[0])))


def overview(summary,windows,raws,folder):
    d=summary.sel(aw_range='model',drop=True)
    if not (d.candidate_count>0).any():
        return
    fig,ax=plt.subplots(5,1,figsize=(20,20),sharex=True,layout='constrained')
    _summary_title(fig,'AW population overview | '+MODEL_TITLE,windows)
    raws=list(raws)
    for i,raw in enumerate(raws):
        parent=raw.parent_mask.sel(aw_range='model').values
        y=raw.log_eb.values
        ref=raw.log_eb_over_observed.values
        time=mdates.date2num(raw.time.values)
        dt=float(d.cadence_sec.sel(time=raw.time.values[0]))
        edge=_time_edges(time,dt)
        mesh=ax[0].pcolormesh(time,raw.freq,10**y.T,shading='nearest',norm=LogNorm(),cmap='viridis')
        ax[0].contour(time,raw.freq,parent.T,levels=[.5],colors='.15',linewidths=.6)
        fig.colorbar(mesh,ax=ax[0],label='E/B [km s$^{-1}$]').minorticks_on()
        for a,z in zip(ax[1:3],(y,ref)):
            yedge=_edges(np.where(parent,z,np.nan))
            bins=np.searchsorted(yedge,z,side='right')-1
            ti,fi=np.nonzero(parent & np.isfinite(z))
            h=np.bincount(ti*(len(yedge)-1)+bins[ti,fi],minlength=len(time)*(len(yedge)-1)).reshape(len(time),-1)
            prob=h/np.where(h.sum(1,keepdims=True)>0,h.sum(1,keepdims=True),np.nan)
            mesh=a.pcolormesh(edge,yedge,prob.T,cmap='Blues',vmin=0,vmax=1,shading='flat')
            fig.colorbar(mesh,ax=a,label='Conditional fraction').minorticks_on()
            q=pop._quantiles(z,parent&np.isfinite(z),[.15,.5,.85])
            for j in range(3):
                a.plot(time,q[:,j],color='black' if j==1 else 'tab:cyan',lw=1)
    ax[0].set(yscale='log',ylabel=FREQ,title='Quality-screened E/B and AW candidate boundary')
    ax[1].set_ylabel(ABS)
    ax[2].set_ylabel(RATIO)
    _methods(ax[3],d,'v_A_fit')
    _line(ax[3],d.time,d.v_A_obs,'.2','HFA reference',cadence=d.cadence_sec)
    ax[3].set(yscale='log',ylabel=VA)
    ax[3].legend(ncol=3)
    _methods(ax[4],d,'fit_count')
    _line(ax[4],d.time,d.candidate_count,'.2','Before spin',cadence=d.cadence_sec)
    _line(ax[4],d.time,d.candidate_count.where(d.spin_pass,0),'tab:red','After spin',cadence=d.cadence_sec)
    ax[4].set_ylabel('Frequency bins')
    ax[4].legend(ncol=4)
    _finish(fig,ax,folder,'aw_population_overview',time_axes=True)


def fitting(summary,windows,folder):
    d=summary.sel(aw_range='model',drop=True)
    fig,axs=plt.subplots(4,2,figsize=(22,17),sharex=True,layout='constrained')
    _summary_title(fig,'AW fitting comparison | '+MODEL_TITLE,windows)
    fields=('v_A_fit','log_speed_ratio','fit_rmse','full_rmse','fit_count','selection_fraction','fit_status','quality')
    labels=(VA,VA_RATIO,'Subset RMSE [dex]','Full RMSE [dex]','Fitting bins','Selected fraction','Fitting status','Quality status')
    for ax,key,label in zip(axs.flat,fields,labels):
        ax.set_ylabel(label)
        if key=='quality':
            status=xr.where(d.fit_status!=5,0,xr.where(~d.pass_full_rmse,1,xr.where(~d.spin_pass,2,3)))
            _methods(ax,d,key,value=status)
            ax.set_yticks(range(4),['Unavailable','RMSE exceeds limit','Spin rejected','Pass'])
            ax.set_title('Full-candidate RMSE and spin gate')
        else:
            _methods(ax,d,key)
        if key in ('fit_rmse','full_rmse'):
            ax.axhline(summary.attrs['rmse_limit_dex'],color='.45',ls='--')
        elif key=='v_A_fit':
            _line(ax,d.time,d.v_A_obs,'.2','HFA reference',cadence=d.cadence_sec)
            ax.set_yscale('log')
        elif key=='fit_status':
            ax.set_yticks(range(len(pop.STATUS)),[s.replace('_',' ').capitalize() for s in pop.STATUS])
        elif key=='selection_fraction':
            ax.set_ylim(0,1)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='outside lower center')
    _finish(fig,axs,folder,'aw_fitting_comparison',time_axes=True)


def sensitivity(summary,windows,folder):
    fig,axs=plt.subplots(5,2,figsize=(20,18),sharex=True,layout='constrained')
    _summary_title(fig,r'AW fitting sensitivity | Section 9 · '+KRHO,windows)
    for i,(l,color) in enumerate(zip(LABELS,COLORS)):
        for j,key in enumerate(('log_speed_vs_rho_i_1','log_speed_vs_conventional')):
            ax=axs[i,j]
            ax.set_title(l)
            ax.set_ylabel(r'$\log_{10}(v_{\mathrm{A}}^{\mathrm{fit}}/v_{\mathrm{A}}^{\mathrm{ref}})$')
            for k,(limit,shade) in enumerate(zip((.5,.8,1.0),COLORS)):
                q=summary[key].isel(aw_range=k,method=i)
                _line(ax,summary.time,q,shade,f'{limit:g}',cadence=summary.cadence_sec)
            ax.axhline(0,color='.5',ls=':')
    for j,l in enumerate(('Reference: same method, upper limit 1','Reference: Conventional, same upper limit')):
        axs[0,j].set_title(f'Conventional\n{l}')
    h,l=axs[0,0].get_legend_handles_labels()
    fig.legend(h,l,ncol=3,loc='outside lower center',title=KRHO+' upper limit')
    _finish(fig,axs,folder,'aw_fitting_sensitivity',time_axes=True)


def window_plot(windows,folder):
    d=windows.sel(aw_range='model',time_scope='method',drop=True)
    fig,axs=plt.subplots(4,2,figsize=(20,16),sharex=True,layout='constrained')
    _summary_title(fig,'AW window statistics | '+MODEL_TITLE,windows)
    labs=(VA,VA_RATIO,'Subset RMSE [dex]','Full RMSE [dex]','Candidate bins','Fitting bins','Selected fraction','Time coverage')
    for ax,quantity,label in zip(axs.flat,(*pop.STATS,'coverage'),labs):
        for i,(c,marker,l) in enumerate(zip(COLORS,MARKERS,LABELS)):
            if quantity=='coverage':
                y=d.coverage.isel(method=i)
                ax.plot(mdates.date2num(d.window_center.values),y,ls='none',color=c,marker=marker,label=l)
            else:
                q=d.statistics.sel(quantity=quantity).isel(method=i).values
                ax.errorbar(mdates.date2num(d.window_center.values),q[:,1],yerr=np.stack([q[:,1]-q[:,0],q[:,2]-q[:,1]]),
                            ls='none',color=c,marker=marker,capsize=3,label=l)
        ax.set_ylabel(label)
        if quantity in ('selection_fraction','coverage'):
            ax.set_ylim(0,1)
        if quantity=='v_A_fit':
            ax.set_yscale('log')
            q=d.v_A_obs_quartiles.values
            ax.errorbar(mdates.date2num(d.window_center.values),q[:,1],
                        yerr=np.stack([q[:,1]-q[:,0],q[:,2]-q[:,1]]),
                        ls='none',color='.2',marker='x',capsize=3,label='HFA reference')
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='outside lower center')
    _finish(fig,axs,folder,'aw_window_summary',time_axes=True)


def conditionals(summary,windows,raws,folder,omissions):
    for window in (windows.isel(window_center=i) for i in range(windows.sizes['window_center'])):
        bin_fields=[[] for _ in range(3)]
        for raw in raws:
            mask=(raw.time>=window.window_start)&(raw.time<window.window_end)
            if not mask.any():
                continue
            cut=raw.isel(time=mask.values).sel(aw_range='model')
            info=summary.sel(time=cut.time,aw_range='model')
            for code in range(3):
                use=cut.parent_mask.values&(info.regime.values[:,None]==code)
                y=cut.log_eb_over_observed.values
                selected=cut.population_mask.values
                f=np.broadcast_to(cut.freq.values,use.shape)
                if use.any():
                    bin_fields[code].append((f[use],cut.k_model.values[use],y[use],selected[:,use]))
        plotted=False
        for code,blocks in enumerate(bin_fields):
            if not blocks:
                continue
            f,k,y,gate=[np.concatenate(a,axis=-1) for a in zip(*blocks)]
            if not np.isfinite(y).any():
                continue
            plotted=True
            fig,ax=plt.subplots(3,2,figsize=(21,16),layout='constrained')
            title=window_title(window.window_start.values,window.window_end.values,float(window.window_duration_sec))
            fig.suptitle(f'AW conditional distributions | {daw.REGIMES[code].replace("_"," ")}\n{title}')
            upper=float(summary.wave_upper.sel(aw_range='model').where(summary.regime==code).max())
            wave=KIAW if code==daw.IAW else KRHO
            kb=np.geomspace(k.min()*.98,upper*1.0001,30)
            fb=np.geomspace(f.min()*.98,f.max()*1.02,30)
            yedge=_edges(y)
            _hist(ax[0,0],f,y,fb,yedge)
            _hist(ax[0,1],k,y,kb,yedge)
            ax[0,1].axvline(upper,color='tab:red',ls='--',label=f'AW upper limit {upper:g}')
            for a in ax[0]:
                a.set_ylabel(RATIO)
                a.legend()
            density=y[np.isfinite(y)]
            ax[1,0].hist(density,bins=yedge,density=True,histtype='step',color='.2',label=f'Candidates · {len(density):,}')
            for name,bins,c in zip(('Parent','Central','Dominant'),(np.ones(len(y),bool),*gate),('.2','tab:green','tab:purple')):
                z=y[bins&np.isfinite(y)]
                if len(z):
                    ax[1,1].hist(z,bins=yedge,histtype='step',weights=np.full(len(z),1./len(z)),
                                 color=c,label=f'{name} · {len(z):,} · {len(z)/len(density):.1%}')
            for a in ax[1]:
                a.set(xlabel=RATIO,ylabel='Density' if a is ax[1,0] else 'Bin fraction')
                a.legend()
            for j,(x,edge,label) in enumerate(((f,fb,FREQ),(k,kb,wave))):
                ax[2,j].stairs(np.histogram(x,bins=edge)[0],edge,color='.2')
                for selected,c in zip(gate,('tab:green','tab:purple')):
                    ax[2,j].stairs(np.histogram(x[selected],bins=edge)[0],edge,color=c)
                ax[2,j].set(xscale='log',xlabel=label,ylabel='Candidate bins')
                ax[0,j].set(xscale='log',xlabel=label)
            if upper>kb[0]:
                ax[2,1].axvline(upper,color='tab:red',ls='--')
            _finish(fig,ax,folder/window.window_id.item(),f'aw_conditional_distribution_{daw.REGIMES[code]}')
        if not plotted:
            omissions.append({'window':window.window_id.item(),'figure':'aw_conditional_distribution',
                              'reason':'No AW candidates with a finite HFA reference in supported models'})


def _render_window(data_dir,folder,settings,index):
    # Spawned workers reopen the native diagnostic segments read-only.
    plt.switch_backend('Agg')
    paths=[]
    omissions=[]
    with ExitStack() as stack:
        summary=stack.enter_context(xr.open_dataset(data_dir/'alfven_fit_comparison.nc'))
        windows=stack.enter_context(xr.open_dataset(data_dir/'alfven_fit_window_summary.nc')).isel(window_center=[index]).load()
        raw=[stack.enter_context(xr.open_dataset(data_dir/path)) for path in json.loads(summary.attrs['diagnostic_paths'])]
        with plt.rc_context(settings),figure_output(save=True,show=False,record=paths):
            conditionals(summary,windows,raw,folder,omissions)
    return paths,omissions


def render_saved(data_dir,folder,*,save=True,show=False,dpi=None,figure_format=None,record=None,
                 omissions=None,workers=1,reuse=False):
    data_dir,folder=Path(data_dir),Path(folder)
    omissions=[] if omissions is None else omissions
    paths=[]
    with ExitStack() as stack:
        summary=stack.enter_context(xr.open_dataset(data_dir/'alfven_fit_comparison.nc')).load()
        windows=stack.enter_context(xr.open_dataset(data_dir/'alfven_fit_window_summary.nc')).load()
        raw=[stack.enter_context(xr.open_dataset(data_dir/path)) for path in json.loads(summary.attrs['diagnostic_paths'])]
        settings=STYLE.copy()
        if dpi is not None:
            settings['savefig.dpi']=dpi
        if figure_format is not None:
            settings['savefig.format']=figure_format
        source_paths=[data_dir/'alfven_fit_comparison.nc',data_dir/'alfven_fit_window_summary.nc',
                      *(data_dir/path for path in json.loads(summary.attrs['diagnostic_paths']))]
        identity={'settings':settings,'inputs':[[str(p),p.stat().st_mtime_ns,p.stat().st_size] for p in source_paths],
                  'plot_source_mtime_ns':Path(__file__).stat().st_mtime_ns,
                  'dpi':plt.rcParams['savefig.dpi'],'format':plt.rcParams['savefig.format']}
        manifest=folder/'aw_figure_manifest.json'
        if reuse and save and not show and manifest.is_file():
            cached=json.loads(manifest.read_text())
            if cached['identity']==identity and all((folder/name).is_file() for name in cached['figures']):
                if record is not None:
                    record.extend(folder/name for name in cached['figures'])
                omissions.extend(cached['omissions'])
                return omissions
        with plt.rc_context(settings),figure_output(save=save,show=show,record=paths):
            if not (summary.candidate_count>0).any():
                omissions.append({'figure':'aw_population','reason':'No AW candidates in event'})
                return omissions
            overview(summary,windows,raw,folder)
            fitting(summary,windows,folder)
            sensitivity(summary,windows,folder)
            window_plot(windows,folder)
            available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
            effective=min(max(1,int(workers)),available,windows.sizes['window_center'])
            if save and not show and effective>1:
                from .arase_detection_reevaluation import _single_thread_children
                with _single_thread_children(),ProcessPoolExecutor(effective,mp_context=get_context('spawn')) as pool:
                    tasks=[pool.submit(_render_window,data_dir,folder,settings,i)
                           for i in range(windows.sizes['window_center'])]
                    for task in tasks:
                        files,missing=task.result()
                        paths.extend(files)
                        omissions.extend(missing)
            else:
                conditionals(summary,windows,raw,folder,omissions)
    if record is not None:
        record.extend(paths)
    if save and paths:
        manifest.write_text(json.dumps(dict(identity=identity,figures=[str(p.relative_to(folder)) for p in paths],
                                            omissions=omissions),indent=2)+'\n')
    return omissions

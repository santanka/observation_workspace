"""Figures from the saved Phase 1-B/C replay products."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import xarray as xr

from .arase_psd_floor_report import LABELS, finish, panels


def draw(output):
    root = output.parent/'diagnostics'
    epsilon_root = root/'epsilon_uncertainty'
    with xr.open_dataset(output/'epsilon_uncertainty_summary.nc') as e:
        e = e.load()
    with xr.open_dataset(output/'magnetic_noise_floor_spectral_summary.nc') as s:
        s = s.load()
    clocks = [str(x)[11:16] for x in e.window_center.values]
    for wi,name in enumerate(e.window_id.values):
        with xr.open_dataset(output/'epsilon_uncertainty_diagnostics'/f'{name}.nc') as detail:
            for ci,tag in enumerate(e.case.values):
                d = detail.sel(floor_index=3,case=tag)
                fig, axs = panels(['Objective profile','Conditional epsilon bootstrap',
                                   'Relative objective','Leave-one-block-out'])
                x = d.trial_epsilon.values
                obj = d.objective.values
                attempted = ~np.isnan(obj)
                x,obj = x[attempted],obj[attempted]
                minimum = np.min(obj)
                for i,y in ((0,obj),(2,obj-minimum)):
                    ax = axs[i]
                    ax.plot(x,np.where(np.isfinite(y),y,np.nan))
                    ax.axvline(float(d.original_epsilon),color='tab:orange',linestyle='--')
                    ax.set(xscale='symlog',xlabel=r'$\epsilon$',ylabel='RMSE [dex]')
                    ax.set_xscale('symlog',linthresh=1e-5)
                for tolerance in (.005,.01,.02):
                    axs[2].axhline(tolerance,linestyle=':',color='.4')
                fit = d.bootstrap_solution.values
                probability = d.probability.values
                positive = np.isfinite(fit)&(fit>0)
                if positive.any():
                    axs[1].hist(fit[positive],weights=probability[positive],
                                bins=np.geomspace(fit[positive].min()*.95,fit[positive].max()*1.05,25))
                axs[1].set(xscale='symlog',xlabel=r'$\epsilon$',ylabel='Probability mass')
                if float(d.zero_probability)>0:
                    axs[1].scatter([0],[float(d.zero_probability)],marker='D')
                for pct in (16,50,84):
                    val = float(d.bootstrap_epsilon.sel(percentile=pct))
                    if np.isfinite(val):
                        axs[1].axvline(val,linestyle=':',color='.4')
                axs[3].plot(d.block_start_sec,d.loo_epsilon,'o')
                axs[3].axhline(float(d.original_epsilon),color='tab:orange',linestyle='--')
                axs[3].set(xlabel='Excluded block start [s]',ylabel=r'$\epsilon$',yscale='symlog')
                fig.suptitle(f'{name} UTC · {tag.split("/")[-1]}')
                finish(fig,epsilon_root/'window_diagnostics',f'{name}_epsilon_{ci}')

                wave_path=output/'epsilon_uncertainty_diagnostics'/f'{name}_wave_{ci}.nc'
                if not wave_path.exists():
                    continue
                with xr.open_dataset(wave_path) as w:
                    w=w.load()
                fig, axs = panels(['Perpendicular wave number','Parallel wave number','Ion-normalized wave number',
                                   'Conditional perpendicular width','Local epsilon sensitivity','Intrinsic frequency fraction'])
                freq, inv = np.unique(w.bin_frequency.values,return_inverse=True)
                arr=w['values'].values
                for qi,ax in enumerate(axs):
                    if qi==3:
                        values=w.perpendicular_log_width.values[None,:]
                    else:
                        pos=[0,1,2,0,6,5][qi]
                        values=arr[:,pos,:]
                    for i,y in enumerate(values):
                        med=[np.nanmedian(y[inv==j]) if np.isfinite(y[inv==j]).any() else np.nan
                             for j in range(len(freq))]
                        ax.plot(freq,med,label=['p16 epsilon','Optimum','p84 epsilon'][i] if qi!=3 else None)
                    ax.set(xscale='log',xlabel=r'$f_{\mathrm{sc}}$ [Hz]')
                    if qi<3 and np.any(values>0):
                        ax.set_yscale('log')
                axs[0].set_ylabel(r'$|k_{x^\prime}|$ [m$^{-1}$]')
                axs[1].set_ylabel(r'$|k_\parallel|$ [m$^{-1}$]')
                axs[0].legend()
                finish(fig,epsilon_root/'window_diagnostics',f'{name}_wave_{ci}')

    d=e.sel(floor_index=3)
    quantities=[('Optimum','original_epsilon'),('Bootstrap range width [dex]','bootstrap_log_width'),
                ('Boundary probability at zero','zero_probability'),('Boundary probability at upper limit','upper_probability'),
                ('Valid probability','valid_probability'),('Contributing blocks','contributing_blocks'),
                ('Perpendicular wave-number width [dex]','median_k_perp_log_width'),
                ('Intrinsic frequency fraction','median_intrinsic_fraction')]
    fig,axs=panels([x[0] for x in quantities])
    for ax,(_,key) in zip(axs,quantities):
        if key not in d:
            continue
        for ci,tag in enumerate(d.case.values):
            v=d[key].isel(case=ci)
            ax.plot(clocks,v,'o-',label=tag.split('/')[-1])
            if key=='original_epsilon':
                lo,hi=[d.bootstrap_epsilon.isel(case=ci).sel(percentile=p).values for p in (16,84)]
                ax.fill_between(clocks,lo,hi,alpha=.17)
                ax.set_yscale('symlog',linthresh=1e-5)
            if 'probability' in key or key=='median_intrinsic_fraction':
                ax.set_ylim(0,1.05)
    axs[0].legend()
    finish(fig,epsilon_root/'overview','epsilon_uncertainty')
    ranges = output/'epsilon_admissible_ranges.nc'
    systematics = output/'epsilon_systematic_sensitivity.nc'
    if ranges.exists() and systematics.exists():
        with xr.open_dataset(ranges) as a, xr.open_dataset(systematics) as systematic:
            fig, axs = panels(['Objective admissible components · 0.01 dex', 'Leave-one-block-out range',
                               'PSD setting sensitivity', 'AW method sensitivity'])
            for ci,tag in enumerate(d.case.values):
                selection = (a.floor_index==3)&(a.case==tag)&(a.delta_rmse_dex==.01)
                lo,hi = [a[key].where(selection,drop=True).values for key in ('lower','upper')]
                names = a.window_id.where(selection,drop=True).values
                positions = np.array([list(d.window_id.values).index(name) for name in names])+.12*ci
                style = str(tag).split('/')[-1]
                axs[0].vlines(positions,lo,hi,color=f'C{ci}',label=style)
                axs[1].vlines(np.arange(len(clocks))+.12*ci,d.loo_min.isel(case=ci),d.loo_max.isel(case=ci),
                              color=f'C{ci}')
                for ax,prefix in ((axs[2],'floor'),(axs[3],'independent_aw')):
                    subset = systematic.sel(fit_method=style,evaluation_domain='restricted' if ci else 'full')
                    for j,name in enumerate(('numerical_fit','detected')):
                        bounds = subset.sel(subset=name)
                        ax.vlines(np.arange(len(clocks))+.15*ci+.04*j,bounds[f'{prefix}_lower'],
                                  bounds[f'{prefix}_upper'],color=f'C{ci}',linestyle='-' if j==0 else '--')
            for ax in axs:
                ax.set_yscale('symlog',linthresh=1e-5)
                ax.set_xticks(range(len(clocks)),clocks)
            axs[0].legend()
            finish(fig,epsilon_root/'overview','epsilon_admissibility_and_systematics')

    folder=root/'magnetic_noise_floor'/'spectral_sensitivity'
    for analysis in s.analysis.values:
        d=s.sel(analysis=analysis,regime='kaw',normalization='rho_i',density='wave_number_density')
        for wi,name in enumerate(d.window_id.values):
            fig,axs=panels(['Electric field','Magnetic field','Poynting flux'],3)
            for ax,c in zip(axs,d.component.values):
                z=d.isel(window_center=wi).sel(component=c)
                for si,selection in enumerate(z.selection.values):
                    for ri,kind in enumerate(z.range_type.values):
                        fit=z.sel(selection=selection,range_type=kind)
                        offset=(2*si+ri-1.5)*.12
                        xpos=np.arange(len(fit.floor_index))+offset
                        y=fit.kappa.values
                        ax.plot(xpos,y,'o' if kind=='native' else 's',
                                label=f'{selection.replace("_"," ")} · {kind}')
                        lo,hi=[fit.bootstrap_fit_percentile.sel(parameter='kappa',quantile=p).values for p in (.16,.84)]
                        ax.vlines(xpos,lo,hi)
                ax.set_xticks(range(3),[LABELS[int(i)] for i in d.floor_index.values])
                ax.set_ylabel(r'$\kappa$')
            axs[0].legend(fontsize=15)
            fig.suptitle(f'{name} UTC · {analysis.replace("_"," ")}')
            finish(fig,folder/analysis,f'{name}_spectral_indices')
            fig, axs = panels(['Electric field','Magnetic field','Poynting flux'],3)
            for ax,c in zip(axs,d.component.values):
                z = d.isel(window_center=wi).sel(component=c)
                for j in z.floor_index.values:
                    for selection in z.selection.values:
                        for scope in z.range_type.values:
                            f = z.sel(floor_index=j,selection=selection,range_type=scope)
                            if f.regression_status.item()!='success':
                                continue
                            wave = np.geomspace(float(f.wave_number_min),float(f.wave_number_max),40)
                            ax.plot(wave,float(f.X0)*wave**(-float(f.kappa)),color=f'C{list(z.floor_index.values).index(j)}',
                                    linestyle='-' if scope=='native' else '--',
                                    alpha=1 if selection=='all_valid' else .42)
                ax.set(xscale='log',yscale='log',xlabel=r'$|k_{x^\prime}|\rho_{\mathrm{i}}$',
                       ylabel={'electric':'(mV/m)²','magnetic':'nT²','poynting':'mW m⁻² nT⁻¹'}[c])
            handles = [Line2D([],[],color=f'C{i}',label=LABELS[int(j)]) for i,j in enumerate(d.floor_index.values)]
            handles.extend([Line2D([],[],color='.3',linestyle='--',label='Common range'),
                            Line2D([],[],color='.3',alpha=.42,label='E/B matched')])
            axs[0].legend(handles=handles,ncol=2)
            fig.suptitle(f'{name} UTC · {analysis.replace("_"," ")}')
            finish(fig,folder/analysis,f'{name}_fitted_spectra')
        d=d.sel(selection='all_valid',range_type='native')
        ecomp,bcomp,pcomp=[d.kappa.sel(component=c) for c in ('electric','magnetic','poynting')]
        quantities=[ecomp,bcomp,pcomp,bcomp-ecomp,pcomp-(ecomp+bcomp)/2]
        fig,axs=panels(['Electric index','Magnetic index','Poynting index',
                        'Magnetic − electric','Poynting − electric/magnetic mean'])
        for qi,(ax,quantity) in enumerate(zip(axs,quantities)):
            for floor in d.floor_index.values:
                value=quantity.sel(floor_index=floor)
                ax.plot(clocks,value,'o-',label=LABELS[int(floor)])
                interval=(d.bootstrap_fit_percentile.sel(floor_index=floor,parameter='kappa',component=d.component.values[qi])
                          if qi<3 else d.component_contrast_bootstrap.sel(floor_index=floor,contrast=d.contrast.values[qi-3]))
                ax.fill_between(clocks,interval.sel(quantile=.16),interval.sel(quantile=.84),alpha=.15)
        axs[0].legend()
        finish(fig,folder/analysis,'spectral_index_overview')
        metrics=['log_wave_number_span','n_bins','coverage','bootstrap_n_blocks',
                 'log_rmse','r2','bootstrap_valid_fraction']
        metrics=[k for k in metrics if k in d]
        fig,axs=panels([k.replace('_',' ') for k in metrics])
        for ax,k in zip(axs,metrics):
            for floor in d.floor_index.values:
                ax.plot(clocks,d[k].sel(floor_index=floor,component='magnetic'),'o-',label=LABELS[int(floor)])
        axs[0].legend()
        finish(fig,folder/analysis,'magnetic_regression_quality')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--dpi',type=int,default=150)
    parser.add_argument('--format',choices=('png','pdf','svg'),default='png')
    args=parser.parse_args()
    with plt.rc_context({'font.size':15,'axes.labelsize':18,'axes.titlesize':18,'figure.titlesize':20,
                         'savefig.dpi':args.dpi,'savefig.format':args.format,'mathtext.fontset':'cm'}):
        draw(args.output)

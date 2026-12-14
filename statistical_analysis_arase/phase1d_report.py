"""Phase 1-D machine-readable aggregates and compact event figures."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from module_handmade.arase_daw_products import save_dataset
from run_phase1d import STARTS

FLOORS=('none','reference','high')
SERIES=[(f,c,'full' if c=='conventional' else 'restricted')
        for f in FLOORS for c in ('conventional','turnover')]


def main_scores(d):
    return xr.concat([d.sel(floor=f,case=c,evaluation_domain=a,drop=True)
                      for f,c,a in SERIES],dim=xr.IndexVariable('comparison',[f'{f}/{c}' for f,c,a in SERIES]))


def window_support(output,d):
    counts=np.full((d.sizes['window_center'],len(FLOORS),2,2),np.nan)
    labels=('full','restricted')
    for wi,(event,begin) in enumerate(zip(d.event_id.values,d.window_start.values)):
        index=int((pd.Timestamp(begin)-pd.Timestamp(STARTS[event])).total_seconds()//60)
        folder=output/'events'/event/'data'/f'window_{index:02}_bins'
        for f,floor in enumerate(FLOORS):
            for ci,case in enumerate(('conventional','turnover')):
                with xr.open_dataset(folder/f'{floor}_{case}.nc') as raw:
                    elapsed=(raw.time.values-begin)/np.timedelta64(1,'s')
                    blocks=np.floor(elapsed/10).astype(int)
                    completed=raw.final.values
                    for si,mask in enumerate((completed,completed & raw.turnover_mask.values)):
                        counts[wi,f,ci,si]=np.unique(blocks[mask.any(axis=1)]).size
    return xr.DataArray(counts,dims=('window_center','floor','case','evaluation_domain'),
                        coords={'window_center':d.window_center,'floor':list(FLOORS),
                                'case':['conventional','turnover'],'evaluation_domain':list(labels)})


def finish(fig,folder,name):
    folder.mkdir(exist_ok=True,parents=True)
    for ax in fig.axes:
        ax.minorticks_on()
        ax.grid(True,which='both',alpha=.22)
    fig.savefig(folder/f'{name}.png',dpi=150,bbox_inches='tight')
    plt.close(fig)


def event_figures(output,d):
    for name in dict.fromkeys(d.event_id.values):
        z=d.isel(window_center=np.flatnonzero(d.event_id.values==name))
        folder=output/'events'/str(name)/'diagnostics'
        labels=[str(t)[11:16] for t in z.window_center.values]
        score=main_scores(z)
        for file,fields in (
            ('detection',[('DAW RMSE [dex]','log_rmse_kaw'),('Improvement over AW [dex]','delta_rmse_aw'),
                ('Absolute kinetic match','match_kinetic_fraction_03'),('Coverage','f_coverage_nominal'),
                ('Initial candidates','initial_count'),('DAW detection','daw_detected')]),
            ('epsilon_turnover',[('Epsilon','epsilon'),('Intrinsic frequency fraction','omega_over_omega_sc_median'),
                ('Turnover retained fraction','turnover_fraction'),('Turnover blocks','turnover_blocks')])):
            fig,axs=plt.subplots((len(fields)+1)//2,2,figsize=(14,3.4*((len(fields)+1)//2)),layout='constrained')
            for ax,(label,key) in zip(axs.flat,fields):
                for i,tag in enumerate(score.comparison.values):
                    ax.plot(labels,score[key].sel(comparison=tag).astype(float),'o',linestyle='-' if i%2==0 else '--',
                            color=f'C{i//2}',label=tag)
                ax.set_title(label)
                if key=='epsilon':
                    ax.set_yscale('symlog',linthresh=1e-5)
            axs.flat[0].legend(ncol=2,fontsize=15)
            fig.suptitle(f'{name} · window center UTC')
            finish(fig,folder,file)
        fig,axs=plt.subplots(3,2,figsize=(14,11),layout='constrained')
        context_fields=('B_total_nT','n_e_obs','temp_ion_eV','temp_electron_eV','beta_i','beta_e',
                        'sys_velocity_x','sys_velocity_y','sys_velocity_z')
        parts=[]
        for t in z.window_center.values:
            index=int((pd.Timestamp(t)-pd.Timestamp(STARTS[name])).total_seconds()//60)
            with xr.open_dataset(output/'events'/name/'data'/f'window_{index:02}_bins'/'common.nc') as source:
                parts.append(source[[k for k in context_fields if k in source]].load())
        state=xr.concat(parts,dim='time',data_vars='all',coords='minimal')
        for ax,(title,key) in zip(axs.flat,[('Magnetic field [nT]','B_total_nT'),('Density [cm⁻³]','n_e_obs'),
              ('Ion / electron temperatures [eV]','temperature'),('Observed beta','beta'),
              ('FAC relative speed [km/s]','velocity'),('Classification time fraction','regime')]):
            if key=='regime':
                data=z.nominal_regime_fraction.isel(floor=1)
                for rg in data.observed_regime.values:
                    ax.plot(labels,data.sel(observed_regime=rg),marker='o',label=rg)
                ax.legend(fontsize=15)
            else:
                series={'temperature':['temp_ion_eV','temp_electron_eV'],'beta':['beta_i','beta_e'],
                        'velocity':['sys_velocity_x','sys_velocity_y','sys_velocity_z']}.get(key,[key])
                for variable in series:
                    if variable in state:
                        ax.plot(state.time,state[variable]/(1000 if key=='velocity' else 1),label=variable)
                if len(series)>1 and ax.lines:
                    ax.legend(fontsize=15)
                for x in pd.date_range(STARTS[name],periods=6,freq='min'):
                    ax.axvline(x,color='.5',lw=.7,alpha=.5)
                import matplotlib.dates as mdates
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
            ax.set_title(title)
        fig.suptitle(f'{name} · UTC')
        finish(fig,folder,'observation_context')
        orbit_path=output/'events'/str(name)/'data'/'orbit_context.nc'
        if orbit_path.exists():
            with xr.open_dataset(orbit_path) as orbit:
                fig,axs=plt.subplots(3,1,figsize=(14,9),sharex=True,layout='constrained')
                for ax,(key,title) in zip(axs, (('l_shell','L-shell'),('mlt_hour','MLT [h]'),
                                                ('mlat_deg','MLAT [deg]'))):
                    if key in orbit:
                        ax.plot(orbit.time,orbit[key],'o')
                    ax.set_ylabel(title)
                    for x in pd.date_range(STARTS[name],periods=6,freq='min'):
                        ax.axvline(x,color='.5',lw=.7,alpha=.5)
                fig.suptitle(f'{name} · Orbit context UTC')
                finish(fig,folder,'orbit_context')
        for regime in z.spectral_regime.values:
            norm='d_e' if regime=='iaw' else 'rho_i'
            g=z.sel(spectral_regime=regime,selection='all_valid',normalization=norm,density='wave_number_density')
            valid=g.regression_status=='success'
            if not bool(valid.any()):
                continue
            fig,axs=plt.subplots(3,2,figsize=(16,12),layout='constrained')
            x=np.arange(len(labels))
            for ax,(key,label) in zip(axs.flat,[('kappa','Spectral index'),('log_wave_number_span','Regression span [dex]'),
                ('n_bins','Regression bins'),('bootstrap_n_blocks','Contributing blocks'),('log_rmse','Log RMSE [dex]'),('r2','R²')]):
                for j,component in enumerate(('electric','magnetic','poynting')):
                    for i,(floor,fit,_) in enumerate(SERIES):
                        item=g.sel(floor=floor,case=fit,component=component)
                        y=item[key].where(item.regression_status=='success').values
                        loc=x+(i-2.5)*.10+(j-1)*.029
                        ax.plot(loc,y,'o' if i%2==0 else '^',color=f'C{j}',alpha=(.35,.66,1.)[i//2],
                                ms=6,label=component if i==0 else None)
                        if key=='kappa':
                            ax.vlines(loc,item.kappa_bootstrap_p16,item.kappa_bootstrap_p84,
                                      color=f'C{j}',alpha=.4,linewidth=.8)
                ax.set(title=label,xticks=x,xticklabels=labels)
            axs.flat[0].legend()
            fig.suptitle(f'{name} · {regime.upper()} native wave-number density · circles Full, triangles Restricted')
            finish(fig,folder,f'spectral_overview_{regime}')



def report(output,records,status):
    folder=output/'summary'
    execution=pd.DataFrame(status,columns=['event_id','window_index','status','reason']).sort_values(['event_id','window_index'])
    execution['window_start_utc']=[pd.Timestamp(STARTS[n],tz='UTC')+pd.Timedelta(minutes=i)
                                  for n,i in zip(execution.event_id,execution.window_index)]
    execution['window_end_utc']=execution.window_start_utc+pd.Timedelta(minutes=1)
    execution.to_csv(folder/'phase_1d_execution_status.csv',index=False)
    lines=['# Phase 1-D-1','', '各窓は60秒半開区間。主比較はConventional FullとTurnover Restricted。','',
           '## 実行記録','']
    for name,g in execution.groupby('event_id'):
        lines.append(f'- {name} · {g.status.eq("complete").sum()}/5 完了')
        for reason in g.reason.unique():
            if reason:
                lines.append(f'  - {reason}')
    if records:
        d=xr.concat(records,dim='window_center',join='outer',data_vars='all',coords='minimal',compat='no_conflicts').sortby('window_center')
        d['evaluation_contributing_blocks']=window_support(output,d)
        d['diagnostic_evaluation_status']=xr.where(
            d.daw_fit_success,d.detection_status,
            xr.where(d.initial_count>0,'fitting_failed_with_candidates',
                     xr.where(d.aw_adoption_coverage<=0,'no_accepted_aw_times','no_initial_daw_candidates')))
        spec=[key for key,value in d.data_vars.items() if 'density' in value.dims or key=='spectrum_from_detected_daw']
        aw=[k for k in d if k.startswith('aw_')]
        eps=[k for k in d if ('epsilon' in k or 'objective' in k or 'omega' in k or 'cutoff' in k or 'turnover' in k)]
        common=['event_id','window_start','window_end']
        groups={'spectral':spec,'alfven':aw,'epsilon':eps,
                'detection':[k for k in d if k not in spec+aw+eps+common]}
        for name,variables in groups.items():
            save_dataset(d[list(dict.fromkeys(common+variables))],folder/f'phase_1d_{name}_summary.nc')
        m=main_scores(d)
        cols=['daw_detected','detection_status','epsilon','aw_coverage','log_rmse_kaw','delta_rmse_aw',
              'match_kinetic_fraction_03','f_coverage_nominal','initial_count','valid_count',
              'evaluation_contributing_blocks','diagnostic_evaluation_status']
        table=m[cols+common].to_dataframe().reset_index()
        table.to_csv(folder/'phase_1d_window_summary.csv',index=False)
        result=table.groupby(['event_id','comparison']).agg(windows=('daw_detected','size'),
                  detections=('daw_detected','sum'),median_epsilon=('epsilon','median')).reset_index()
        result.to_csv(folder/'phase_1d_event_summary.csv',index=False)
        eps=d.epsilon.where(d.epsilon>0)
        with np.errstate(divide='ignore',invalid='ignore'):
            log=np.log10(eps)
            width=(log.max('floor')-log.min('floor')).where(eps.count('floor')>=2)
            accepted=main_scores(d).daw_detected
            accepted_by_fit=xr.concat([accepted.isel(comparison=slice(i,None,2)).
                rename(comparison='floor').assign_coords(floor=list(FLOORS)).expand_dims(case=[case])
                for i,case in enumerate(('conventional','turnover'))],dim='case')
            detection_log=log.where(accepted_by_fit)
            detected_width=(detection_log.max('floor')-detection_log.min('floor')).where(
                detection_log.count('floor')>=2)
        paired=xr.Dataset(dict(psd_epsilon_log_width=width,psd_detected_epsilon_log_width=detected_width,
            psd_positive_estimates=eps.count('floor'),detected_positive_estimates=eps.where(accepted_by_fit).count('floor'),
            event_id=d.event_id,window_start=d.window_start))
        summary=folder/'phase_1d_epsilon_summary.nc'
        with xr.open_dataset(summary) as saved:
            merged=saved.load().merge(paired)
        save_dataset(merged,summary)
        native=d.sel(selection='all_valid',normalization='rho_i',density='wave_number_density',component='magnetic')
        deltas=native[['kappa','log_wave_number_span','kappa_bootstrap_p16','kappa_bootstrap_p84']].where(
            native.regression_status=='success')
        deltas=deltas.sel(case='turnover',drop=True)-deltas.sel(case='conventional',drop=True)
        deltas['event_id']=d.event_id
        deltas['window_start']=d.window_start
        deltas.to_dataframe().reset_index().to_csv(folder/'turnover_spectral_differences.csv',index=False)
        lines+=['','## 検出結果','']
        for name,g in result.groupby('event_id'):
            lines.append(f'- {name} · '+', '.join(f'{r.comparison} {r.detections}/{r.windows}'
                                               for r in g.itertuples()))
        lines+=['','## 条件差と次段階の確認候補','']
        legacy=pd.read_csv(output/'configuration'/'phase_1d_candidate_events.csv').set_index('candidate_id')
        for name in dict.fromkeys(d.event_id.values):
            iz=np.flatnonzero(d.event_id.values==name)
            selected=accepted.isel(window_center=iz)
            conv=selected.isel(comparison=slice(0,None,2)).values
            turnover=selected.isel(comparison=slice(1,None,2)).values
            c=np.count_nonzero(conv!=conv[0:1],axis=1).tolist()
            t=np.count_nonzero(turnover!=turnover[0:1],axis=1).tolist()
            lines.append(f'- {name} · PSD NoneからReference/Highへ移したときの検出変化 '
                         f'Conventional {c[1]}/{c[2]}窓、Turnover {t[1]}/{t[2]}窓。'
                         f'Turnover側のみ成立 {np.count_nonzero(turnover&~conv)} 組、'
                         f'Conventional側のみ成立 {np.count_nonzero(conv&~turnover)} 組。')
            regime=d.nominal_regime_fraction.sel(floor='reference').isel(window_center=iz)
            present=regime.sel(observed_regime=['low_beta_kaw','high_beta_kaw','flr_affected_iaw','unsupported_regime'])
            regime_counts=(present>0).sum('window_center')
            counts=', '.join(f'{r} {int(regime_counts.sel(observed_regime=r))}窓'
                            for r in regime_counts.observed_regime.values)
            mixed=int(((present>0).sum('observed_regime')>1).sum())
            purpose=legacy.loc[name,'selection_reason']
            lines.append(f'  - 選定理由は{purpose}。現行分類の出現は {counts}、混在 {mixed}窓。')
        impacts=(width.sel(case='conventional')-width.sel(case='turnover')).values
        for idx in np.argsort(-np.nan_to_num(abs(impacts),nan=-1))[:5]:
            if np.isfinite(impacts[idx]):
                lines.append(f'- {d.event_id.values[idx]} {str(d.window_start.values[idx])[:19]} UTC · '
                             f'ConventionalとTurnoverのPSD間epsilon対数幅の差 {impacts[idx]:+.3f} dex。')
        paired_span=deltas.log_wave_number_span.values
        finite=paired_span[np.isfinite(paired_span)]
        if finite.size:
            lines.append(f'- 磁場波数密度の両回帰が成立した {finite.size} 組中、'
                         f'{np.count_nonzero(finite< -1e-8)} 組でTurnover側の回帰spanが狭くなった。'
                         f'差の中央値 {np.median(finite):+.3f} dex。')
        reference=folder/'baseline_20220901_saved_reference.csv'
        if reference.exists():
            baseline=pd.read_csv(reference)
            for method in ('conventional_full','turnover_restricted'):
                base=baseline.query('analysis==@method and floor_index==3')
                lines.append(f'- 基準事例の保存結果 · Referenceの {method} は '
                             f'検出 {int(base.detected.sum())}/{len(base)}窓、磁場回帰span中央値 '
                             f'{base.magnetic_span_dex.median():.3f} dex。')
        with plt.rc_context({'font.size':15,'axes.labelsize':18,'figure.titlesize':20,'mathtext.fontset':'cm'}):
            event_figures(output,d)
            fig,ax=plt.subplots(figsize=(19,6),layout='constrained')
            labels=[f'{n}\n{str(t)[11:16]}' for n,t in zip(m.event_id.values,m.window_center.values)]
            state=np.where(m.daw_detected.values,2,np.where(m.daw_fit_success.values,1,0))
            im=ax.imshow(state,aspect='auto',vmin=0,vmax=2,cmap='RdYlGn')
            ax.set_xticks(range(len(labels)),labels,rotation=60,ha='right')
            ax.set_yticks(range(6),m.comparison.values)
            cb=fig.colorbar(im,ax=ax,ticks=(0,1,2))
            cb.ax.set_yticklabels(['Unevaluable','Undetected','Detected'])
            finish(fig,output/'diagnostics','detection_matrix')
            fig,axs=plt.subplots(2,2,figsize=(15,11),layout='constrained')
            for j,name in enumerate(dict.fromkeys(d.event_id.values)):
                i=np.flatnonzero(d.event_id.values==name)
                z=width.isel(window_center=i)
                axs[0,0].scatter(z.sel(case='conventional'),z.sel(case='turnover'),label=name)
                k=native.isel(window_center=i).sel(floor='reference')
                for case,marker in [('conventional','o'),('turnover','^')]:
                    g=k.sel(case=case)
                    axs[0,1].scatter(g.log_wave_number_span,g.kappa,color=f'C{j}',marker=marker,
                                     label=name if case=='conventional' else None)
                sd=deltas.isel(window_center=i).sel(floor='reference')
                axs[1,0].scatter(sd.log_wave_number_span,sd.kappa,color=f'C{j}')
                z=d.nominal_regime_fraction.isel(window_center=i).sel(floor='reference').mean('window_center')
                for q,regime in enumerate(z.observed_regime.values):
                    axs[1,1].scatter(q,float(z.sel(observed_regime=regime)),color=f'C{j}')
            axs[0,0].set(xlabel='Conventional epsilon width [dex]',ylabel='Turnover epsilon width [dex]')
            axs[0,1].set(xlabel='Magnetic regression span [dex]',ylabel='Magnetic spectral index',
                         title='Reference · Conventional circles / Turnover triangles')
            axs[1,0].set(xlabel='Turnover − Conventional span [dex]',ylabel='Turnover − Conventional magnetic index')
            axs[1,1].set(ylabel='Mean nominal fraction',xticks=range(d.sizes['observed_regime']),
                         xticklabels=['Low KAW','High KAW','IAW','Unsupported','Invalid'])
            axs[0,0].legend(ncol=2)
            finish(fig,output/'diagnostics','epsilon_spectral_and_regime_comparison')
    lines+=['','## 解釈','',
            '旧KAW選定は参照情報であり、現行DAWの正解ラベルとして使わない。'
            '各窓の回帰スパンは条件別の実際の有効範囲を表す。非検出解のスペクトルには別フラグを付けた。','']
    (folder/'phase_1d_review.md').write_text('\n'.join(lines),encoding='utf-8')

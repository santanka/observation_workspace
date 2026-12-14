"""Rebuild the six-panel population figures on aligned observation bins."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import xarray as xr

from . import arase_daw_fit as daw
from .arase_psd_floor import FLOORS
from .arase_psd_floor_report import LABELS, finish


def population(archive, previous, output):
    output.mkdir(parents=True,exist_ok=True)
    root = output.parent/'diagnostics'/'magnetic_noise_floor'/'corrected_population'
    path = previous/'magnetic_noise_floor_diagnostics'
    records, coherence = [], []
    with xr.open_dataset(archive/'alfven_fit.nc') as state, xr.open_dataset(
            archive/'daw_summary.nc') as config, xr.open_dataset(
            previous/'magnetic_noise_floor_summary.nc') as summary:
        opts = json.loads(config.attrs['daw_fit_settings'])
        for wi,name in enumerate(summary.window_id.values):
            with xr.open_dataset(path/f'{name}_quality.nc') as q:
                q = q.transpose('time','freq',...,missing_dims='ignore').load()
            codes = daw._plasma_regime(state.sel(time=q.time),opts)
            window_start = config.window_start.values[wi]
            block = np.floor((q.time.values-window_start)/np.timedelta64(10,'s')).astype(int)
            b = q.PSD_By_prime.transpose('time','freq').values
            e = q.PSD_Ex_prime.transpose('time','freq').values
            with np.errstate(divide='ignore',invalid='ignore'):
                eb = 1e3*np.sqrt(e/b)
            np.testing.assert_allclose(eb,np.where(np.isfinite(eb),q.observed_ratio,eb),rtol=2e-7,equal_nan=True)
            r2 = q.EB_coherence_primed.transpose('time','freq').values
            anis = q.svd_anisotropy.transpose('time','freq').values
            for pop in q.population.values:
                m = q.quality_population.sel(population=pop).transpose('time','freq').values
                for fi,f in enumerate(q.freq.values):
                    mask = m[:,fi]
                    if mask.any():
                        coherence.append((name,str(pop),f,int(mask.sum()),
                            float(np.median((r2*b)[mask,fi])),float(np.median(((1-r2)*b)[mask,fi]))))
            rows = []
            for j in range(5):
                with xr.open_dataset(path/f'{name}_B1_{j}.nc') as d:
                    d = d.isel(case=0).transpose('time','freq',...,missing_dims='ignore')
                    rows.append((d.candidate.values,d.reference_wave.values,
                                 eb/d.aw_speed.values[:,None]))
            for rg, symbol in enumerate(daw.REGIMES[:3]):
                regime = codes[:,None]==rg
                if not any(np.any(row[0]&regime) for row in rows):
                    continue
                for coordinate in ('spacecraft_frequency','independent_wave_number','fixed_wave_number'):
                    waves = [np.broadcast_to(q.freq.values,b.shape)]*5 if coordinate=='spacecraft_frequency' else (
                             [row[1] for row in rows] if coordinate=='independent_wave_number' else [rows[0][1]]*5)
                    selections = [row[0]&regime&np.isfinite(wave)&(wave>0) for row,wave in zip(rows,waves)]
                    samples = [wave[m] for wave,m in zip(waves,selections) if m.any()]
                    if not samples:
                        continue
                    lo,hi = min(x.min() for x in samples),max(x.max() for x in samples)
                    if lo==hi:
                        lo,hi = lo/1.1,hi*1.1
                    edges = np.geomspace(lo,np.nextafter(hi,np.inf),26)
                    centers = np.sqrt(edges[:-1]*edges[1:])
                    fig, axes = plt.subplots(6,1,sharex=True,figsize=(13,18),layout='constrained')
                    fig.suptitle(f'{name} UTC · {symbol.replace("_"," ")}')
                    for j,(wave,mask,row) in enumerate(zip(waves,selections,rows)):
                        t,f = np.nonzero(mask)
                        ids = np.searchsorted(edges,wave[t,f],side='right')-1
                        series = np.full((5,len(centers),3),np.nan)
                        counts, blocks = np.zeros(len(centers),int),np.zeros(len(centers),int)
                        for k in np.unique(ids):
                            select = ids==k
                            ti,fi = t[select],f[select]
                            counts[k],blocks[k] = len(ti),len(np.unique(block[ti]))
                            for m,v in enumerate((row[2],e,b,r2,anis)):
                                values = v[ti,fi]
                                if np.isfinite(values).any():
                                    series[m,k] = np.nanpercentile(values,[15,50,85])
                            records.append((name,symbol,coordinate,j,edges[k],edges[k+1],
                                            counts[k],blocks[k],*series[:,k,:].ravel()))
                        for panel,m in enumerate((0,1,2,3,4)):
                            ax = axes[min(panel,3)]
                            ax.plot(centers,series[m,:,1],color=f'C{j}',ls='--' if m==4 else '-',
                                    label=LABELS[j] if panel==0 else None)
                            ax.fill_between(centers,series[m,:,0],series[m,:,2],color=f'C{j}',alpha=.1)
                        axes[4].plot(centers,np.where(counts>0,counts,np.nan),color=f'C{j}')
                        axes[5].plot(centers,np.where(counts>0,blocks,np.nan),color=f'C{j}')
                        if FLOORS[j] is not None:
                            axes[2].axhline(FLOORS[j],linestyle=':',color=f'C{j}',alpha=.6)
                        if coordinate=='independent_wave_number':
                            cut = summary.cutoff_wave.sel(condition=f'B1_{j}',regime=symbol,cutoff_rule='sustained'
                                                          ).isel(window_center=wi,case=0)
                            if np.isfinite(float(cut)):
                                for ax in axes:
                                    ax.axvline(float(cut),color=f'C{j}',linestyle=':',alpha=.7)
                    labels = [r'$(E_{x^\prime}/B_{y^\prime})_{\mathrm{obs}}/v_{\mathrm{A}}^{\mathrm{fit}}$',
                              'Electric PSD\n[(mV/m)²/Hz]','Magnetic PSD\n[nT²/Hz]',
                              r'$R^2$ (solid), $A_{\mathrm{B}}$ (dashed)','Candidate bins','Contributing blocks']
                    for i,ax in enumerate(axes):
                        ax.set_ylabel(labels[i])
                        if i in (0,1,2,4):
                            ax.set_yscale('log')
                    axes[3].set_ylim(0,1)
                    axes[5].set_ylim(0,6.3)
                    axes[5].yaxis.set_major_locator(MaxNLocator(integer=True))
                    axes[0].legend(ncol=3)
                    axes[-1].set(xscale='log',xlim=(lo,hi),xlabel={'spacecraft_frequency':r'$f_{\mathrm{sc}}$ [Hz]'}
                                 .get(coordinate,r'$|k_{x^\prime}|\max(\rho_{\mathrm{i}},d_{\mathrm{e}})$' if rg==daw.IAW
                                      else r'$|k_{x^\prime}|\rho_{\mathrm{i}}$'))
                    finish(fig,root/coordinate,f'{name}_{symbol}')
    pd.DataFrame(records,columns=['window_id','regime','coordinate','floor_index','lower','upper',
        'count','blocks',*(f'{name}_p{p}' for name in ('normalized_eb','electric_psd','magnetic_psd',
        'coherence','anisotropy') for p in (15,50,85))]).to_csv(output/'corrected_population.csv',index=False)
    pd.DataFrame(coherence,columns=['window_id','population','frequency_hz','count','coherent_magnetic_psd_median',
        'incoherent_magnetic_psd_median']).to_csv(output/'coherence_psd_partition.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive','previous','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--dpi',type=int,default=150)
    parser.add_argument('--format',choices=('png','pdf','svg'),default='png')
    args = parser.parse_args()
    with plt.rc_context({'font.size':15,'axes.labelsize':18,'figure.titlesize':20,
                         'savefig.dpi':args.dpi,'savefig.format':args.format,'mathtext.fontset':'cm'}):
        population(args.archive,args.previous,args.output)

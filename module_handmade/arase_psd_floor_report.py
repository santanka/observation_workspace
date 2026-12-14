"""Phase 1-B figures and summaries from saved wavelet-grid diagnostics."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from .arase_daw_products import save_dataset
from .arase_psd_floor import FLOORS, REFERENCE

LABELS = ['No floor', '1e−5', '3e−5', '1e−4', '3e−4']
TOLERANCES = (.005, .01, .02)


def intervals(x, y, minimum, tolerance):
    """Return disjoint sampled ranges with interpolated finite crossings."""
    finite = np.isfinite(y)
    x, y = x[finite | np.isinf(y)], y[finite | np.isinf(y)]
    inside = y <= minimum + tolerance
    starts = np.flatnonzero(inside & ~np.r_[False, inside[:-1]])
    ends = np.flatnonzero(inside & ~np.r_[inside[1:], False])
    target = minimum + tolerance

    def edge(i, j):
        if j < 0 or j == len(x) or not np.isfinite(y[j]):
            return x[i]
        return x[i] + (x[j] - x[i]) * (target - y[i]) / (y[j] - y[i])

    return [(edge(i, i-1), edge(j, j+1), i == 0, j == len(x)-1)
            for i, j in zip(starts, ends)]


def finish(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        ax.minorticks_on()
        ax.grid(True, which='both', alpha=.22)
    fig.savefig(folder / f'{name}.{plt.rcParams["savefig.format"]}', bbox_inches='tight')
    plt.close(fig)


def panels(labels, columns=2):
    fig, axes = plt.subplots(int(np.ceil(len(labels)/columns)), columns, squeeze=False,
                             figsize=(8*columns, 4.1*np.ceil(len(labels)/columns)), layout='constrained')
    for ax, label in zip(axes.flat, labels):
        ax.set_title(label)
    for ax in list(axes.flat)[len(labels):]:
        ax.set_visible(False)
    return fig, axes.flat


def overview(data, items, folder, name, guides=None):
    fig, axes = panels([label for label, _ in items])
    clocks = [str(value)[11:16] for value in data.window_center.values]
    for ax, (label_title, values) in zip(axes, items):
        for j, label in enumerate(LABELS):
            selected = values.isel(condition=j)
            ax.plot(clocks, selected, marker='o', label=label)
        ax.set_xlabel('Window center [UTC]')
        if guides and label_title in guides:
            ax.axhline(guides[label_title],color='.3',linestyle='--')
    fig.axes[0].legend(ncol=3)
    finish(fig, folder, name)


def fitting_overview(data, full, folder):
    keys = {'DAW RMSE [dex]':'log_rmse_max','Improvement over AW [dex]':'delta_rmse_aw_min',
            'Absolute kinetic match fraction':'kinetic_match_fraction_min','Final time coverage':'nominal_coverage_min'}
    thresholds = json.loads(data.attrs.get('daw_detection_thresholds','{}'))
    overview(data,[('Fitted Alfvén speed [km/s]',full.speed.sel(quartile=50)),
                   ('AW adoption coverage',full.aw_coverage),('Epsilon',full.epsilon),
                   ('Epsilon × fitted Alfvén speed [km/s]',full.epsilon_speed.sel(quartile=50)),
                   ('DAW RMSE [dex]',full.log_rmse_kaw),('Improvement over AW [dex]',full.delta_rmse_aw),
                   ('Absolute kinetic match fraction',full.match_kinetic_fraction_03),
                   ('Final time coverage',full.f_coverage_nominal)],folder,'fitting_overview',
             guides={label:thresholds[key] for label,key in keys.items() if key in thresholds})


def epsilon_overview(summary, mode_index, folder):
    mode = ('B1','B2')[mode_index]
    data = summary.isel(condition=slice(mode_index*5,(mode_index+1)*5))
    fig, axes = panels(['Conventional epsilon', 'Turnover epsilon',
                        'Positive epsilon span across floors [dex]', 'Blocks at the optimum'])
    clocks = [str(t)[11:16] for t in data.window_center.values]
    for ci, method in enumerate(('Conventional','Turnover')):
        ax = axes[ci]
        for j,label in enumerate(LABELS):
            centers = np.arange(len(clocks)) + (j-2)*.13
            value = data.epsilon.isel(case=ci,condition=j)
            line, = ax.plot(centers,value,'o',label=label)
            edge = data.epsilon_at_upper_bound.isel(case=ci,condition=j).any('evaluation_domain').values
            ax.plot(centers[edge],value.values[edge],'x',color='black')
            subset = ((summary.interval_condition_index==mode_index*5+j) &
                      (summary.interval_case_index==ci) & (summary.interval_tolerance_dex==.01))
            windows = summary.interval_window_index.where(subset,drop=True).values.astype(int)
            lower = summary.interval_lower.where(subset,drop=True).values
            upper = summary.interval_upper.where(subset,drop=True).values
            ax.vlines(centers[windows],lower,upper,color=line.get_color())
            axes[3].plot(clocks,data.objective_contributing_blocks.isel(case=ci,condition=j),
                         marker='o',linestyle='-' if ci==0 else ':',color=f'C{j}')
        ax.set_yscale('symlog',linthresh=1e-5)
        ax.set(ylabel='Admissible range at 0.01 dex',xticks=range(len(clocks)),xticklabels=clocks)
        axes[2].plot(clocks,data.epsilon_positive_log_span.sel(sensitivity_mode=mode).isel(case=ci),
                     'o-',label=method)
    axes[0].legend(ncol=3)
    axes[2].legend()
    finish(fig,folder,f'{mode}_overview')


def b0(q, folder, name):
    fields = [('EB_coherence_primed', 'Squared coherence'), ('svd_anisotropy', 'Magnetic anisotropy'),
              ('observed_ratio', 'Observed E/B'), ('G_E2', 'Electric noise gain'),
              ('frequency', 'Spacecraft frequency [Hz]'), ('svd_phi_k', 'Wave-number orientation [deg]')]
    fig, axes = panels([label for _, label in fields])
    b = q.PSD_By_prime.values
    base = q.quality_population.sel(population='before_floor').values
    excluded = q.quality_population.sel(population='floor_only_excluded').values
    eligible = np.isfinite(b) & (b > 0) & np.isfinite(q.PSD_Ex_prime.values)
    for ax, (key, label) in zip(axes, fields):
        if key != 'frequency' and key not in q:
            continue
        y = np.broadcast_to(q.freq.values, b.shape) if key == 'frequency' else q[key].broadcast_like(q.PSD_By_prime).values
        valid = eligible & np.isfinite(y)
        if valid.any():
            x = np.log10(b[valid])
            counts, xe, ye = np.histogram2d(x, y[valid], bins=45)
            probabilities = counts/np.maximum(1, counts.sum(axis=1, keepdims=True))
            mesh = ax.pcolormesh(xe, ye, np.ma.masked_equal(probabilities.T, 0), cmap='Blues')
            fig.colorbar(mesh, ax=ax, label='Conditional fraction')
            for mask, color in [(base, 'tab:blue'), (excluded, 'tab:orange')]:
                i = np.flatnonzero(valid & mask)
                i = i[::max(1, len(i)//3000)]
                ax.scatter(np.log10(b.flat[i]), y.flat[i], s=2, alpha=.22, color=color)
        ax.axvline(-4, color='black', linestyle='--')
        guide = {'EB_coherence_primed':'coherence_squared_min',
                 'svd_anisotropy':'anisotropy_min','G_E2':'G_E2_max'}.get(key)
        if guide in q.attrs:
            ax.axhline(q.attrs[guide], color='black', linestyle=':')
        ax.set(xlabel=r'$\log_{10} P_{B_{y^\prime}}$ [nT²/Hz]', ylabel=label)
    finish(fig, folder, name)


def report(output):
    root = output.parent/'diagnostics'/'magnetic_noise_floor'
    paths = output/'magnetic_noise_floor_diagnostics'
    objectives = output/'epsilon_objective_profiles'
    with xr.open_dataset(output/'magnetic_noise_floor_summary.nc') as ds:
        summary = ds.load()

    bounds = []
    selection = np.zeros((summary.sizes['window_center'], 5, 2))
    wave_metrics = []
    quality_metrics = []
    blocks = np.full_like(summary.epsilon.values, np.nan)
    overlap = np.full((summary.sizes['window_center'], 10, summary.sizes['case']), np.nan)
    for wi, name in enumerate(summary.window_id.values):
        with xr.open_dataset(paths/f'{name}_quality.nc') as ds:
            quality = ds.load()
        precut = quality.quality_population.sel(population='before_floor')
        for j, floor in enumerate(FLOORS):
            selected = precut if floor is None else precut & (quality.PSD_By_prime > floor)
            selection[wi,j] = int(selected.sum()), float((selected.any('freq')*quality.time_support_sec).sum())/quality.attrs.get('window_duration_sec',60)
        for population in quality.population.values:
            m = quality.quality_population.sel(population=population)
            for key in ('PSD_By_prime','EB_coherence_primed','svd_anisotropy','projected_flow_kms','observed_ratio'):
                y = quality[key].broadcast_like(m).values[m.values]
                y = y[np.isfinite(y)]
                q = np.percentile(y,[15,50,85]) if y.size else [np.nan]*3
                quality_metrics.append((name,population,key,int(m.sum()),*q))
        b0(quality, root/'quality_distributions', str(name))
        for mi, mode in enumerate(('B1', 'B2')):
            folder = root/('fixed_aw' if mi == 0 else 'refitted_aw')
            same_population = mi == 1
            fig, axes = panels(['Conventional objective', 'Conventional ΔRMSE',
                                'Turnover objective', 'Turnover ΔRMSE'])
            fig_wave, wave_axes = panels(['Corrected wave number', 'Same-bin ratio to reference',
                                          'Intrinsic-frequency contribution', 'Kinetic fraction'])
            fig_pop, pop_axes = panels(['Normalized E/B', 'Magnetic PSD', 'Squared coherence / magnetic anisotropy',
                                            'Candidate count / contributing blocks'], 1)
            with xr.open_dataset(paths/f'{name}_B1_{REFERENCE}.nc') as ds:
                ref = ds[['turnover_mask','candidate','corrected_k','final']].load()
            for j, floor in enumerate(FLOORS):
                file_mode = 'B1' if j == REFERENCE else mode
                row = summary.isel(window_center=wi, condition=mi*5+j)
                with xr.open_dataset(paths/f'{name}_{file_mode}_{j}.nc') as ds:
                    bins = ds[['turnover_mask','candidate','corrected_k','final','reference_wave','aw_speed','kinetic']].load()
                if same_population and file_mode != 'B1':
                    keys = ['candidate','reference_wave','aw_speed']
                    with xr.open_dataset(paths/f'{name}_B1_{j}.nc') as fixed:
                        same_population = bins[keys].equals(fixed[keys])
                common = bins.candidate & ref.candidate
                a, b = bins.turnover_mask & common, ref.turnover_mask & common
                union = (a | b).sum(('time','freq')).values
                overlap[wi, mi*5+j] = np.divide((a&b).sum(('time','freq')).values, union,
                                               out=np.full(union.shape,np.nan), where=union>0)
                raw = bins.isel(case=0)
                ref_raw = ref.isel(case=0)
                k = raw.corrected_k.where(raw.final)
                kr = ref_raw.corrected_k.where(ref_raw.final)
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = k/kr
                    intrinsic = 1 - k*quality.projected_flow_kms*1000/(2*np.pi*quality.freq)
                for ax, arr in zip(wave_axes, (k, ratio, intrinsic.where(raw.final))):
                    values = arr.values
                    values = np.sort(values[np.isfinite(values)])
                    if len(values):
                        at = np.linspace(0, len(values)-1, min(len(values), 1000)).astype(int)
                        ax.plot(values[at], (at+1)/len(values), label=LABELS[j])
                        ax.set_ylabel('Empirical CDF')
                wave_axes[3].bar(j, float(row.kinetic_fraction.isel(case=0).sel(evaluation_domain='full')))
                x = raw.reference_wave.values
                valid = raw.candidate.values & np.isfinite(x) & (x>0)
                edges = np.geomspace(np.nanmin(x[valid]), np.nanmax(x[valid]), 26) if valid.any() else []
                block = (raw.time.values-raw.time.values[0])/np.timedelta64(10,'s')
                fields = (quality.observed_ratio/raw.aw_speed, quality.PSD_By_prime,
                          quality.EB_coherence_primed, quality.svd_anisotropy, quality.PSD_Ex_prime)
                totals = []
                for left, right in zip(edges, edges[1:]):
                    pick = valid & (x>=left) & (x<right)
                    nt = pick.any(axis=1)
                    count_blocks = len(np.unique(np.floor(block[nt])))
                    moments = []
                    for field in fields:
                        y = field.values[pick]
                        y = y[np.isfinite(y)]
                        moments.extend(np.percentile(y,[15,50,85]) if y.size else [np.nan]*3)
                    totals.append(count_blocks)
                    wave_metrics.append((name,mode,j,left,right,int(pick.sum()),
                                         float(quality.time_support_sec.values[nt].sum()),count_blocks,*moments))
                for ax, value in zip(pop_axes, (*fields[:3], None)):
                    centers, lo, middle, hi = [], [], [], []
                    for left, right in zip(edges, edges[1:]):
                        mask = valid & (x>=left) & (x<right)
                        y = value.values[mask] if value is not None else None
                        if y is None or np.isfinite(y).any():
                            centers.append(np.sqrt(left*right))
                            l, m, h = np.nanpercentile(y,[15,50,85]) if y is not None else [mask.sum()]*3
                            lo.append(l); middle.append(m); hi.append(h)
                    line, = ax.plot(centers, middle, label=LABELS[j])
                    if value is not None:
                        ax.fill_between(centers, lo, hi, alpha=.09, color=line.get_color())
                    if value is None:
                        ax.plot(centers, np.asarray(totals), color=line.get_color(), linestyle=':')
                    if ax is pop_axes[2]:
                        a = fields[3].values
                        med = []
                        for left,right in zip(edges, edges[1:]):
                            y = a[valid & (x>=left) & (x<right)]
                            med.append(np.nanmedian(y) if np.isfinite(y).any() else np.nan)
                        ax.plot(centers,med,color=line.get_color(),linestyle=':')
                    ax.set(xscale='log', xlabel='Reference normalized wave number')
                cut = row.cutoff_wave.sel(regime='low_beta_kaw',cutoff_rule='sustained').isel(case=0)
                if np.isfinite(float(cut)):
                    for ax in pop_axes:
                        ax.axvline(float(cut),color=line.get_color(),alpha=.45,linestyle='--')
                path = objectives/f'{name}_{file_mode}_{j}.nc'
                if not path.exists():
                    continue
                with xr.open_dataset(path) as ds:
                    profile = ds.load()
                for ci, case in enumerate(summary.case.values):
                    y = profile.objective_profile.sel(case=case).values
                    x = profile.profile_epsilon.values
                    n = profile.block_valid_count.sel(case=case).values
                    counts = n.sum(axis=1)
                    y = np.where(np.isfinite(counts) & (counts != float(row.fit_count.sel(case=case))), np.inf, y)
                    minimum = float(row.objective_min.sel(case=case))
                    if not np.isfinite(minimum):
                        continue
                    optimum = float(row.epsilon.sel(case=case))
                    optimum_at = np.searchsorted(x,optimum)
                    if optimum_at < len(x) and x[optimum_at] == optimum:
                        blocks[wi,mi*5+j,ci] = np.count_nonzero(n[optimum_at] > 0)
                    for di, values in enumerate((y,y-minimum)):
                        ax = axes[2*ci+di]
                        line, = ax.plot(x, values, label=LABELS[j])
                        ax.axvline(optimum, color=line.get_color(), alpha=.35)
                        ax.set(xscale='symlog', xlabel=r'$\epsilon$', ylabel='RMSE [dex]', xlim=(0, x.max()))
                        ax.set_xscale('symlog', linthresh=1e-5)
                    for tol in TOLERANCES:
                        for ii, (lo, hi, low_edge, high_edge) in enumerate(intervals(x,y,minimum,tol)):
                            bounds.append((wi, mi*5+j, ci, tol, ii, lo, hi, low_edge, high_edge))
            for ax in [axes[1],axes[3]]:
                for tol in TOLERANCES:
                    ax.axhline(tol, color='.5', linestyle=':', linewidth=.8)
            for fig_, ax_ in [(fig,axes[0]),(fig_wave,wave_axes[0]),(fig_pop,pop_axes[0])]:
                ax_.legend(ncol=3)
            pop_axes[1].set(yscale='log')
            pop_axes[1].axhline(FLOORS[REFERENCE], color='black', linestyle='--')
            wave_axes[3].set_xticks(range(5),LABELS)
            finish(fig, root/'epsilon_sensitivity', f'{name}_{mode}_objective')
            finish(fig_wave, folder, f'{name}_corrected_wave')
            if same_population:
                plt.close(fig_pop)
            else:
                finish(fig_pop, folder, f'{name}_eb_population')

    for i, name in enumerate(('quality_bin_count','quality_time_coverage')):
        summary[name] = (('window_center','condition'),np.tile(selection[:,:,i],(1,2)))
    summary['quality_retained_fraction'] = summary.quality_bin_count / summary.quality_bin_count.isel(condition=0,drop=True)
    epsilon = summary.epsilon.assign_coords(
        sensitivity_mode=('condition', ['B1']*5+['B2']*5))
    positive = np.log10(epsilon.where(epsilon>0))
    summary['epsilon_floor_min'] = epsilon.groupby('sensitivity_mode').min('condition')
    summary['epsilon_floor_max'] = epsilon.groupby('sensitivity_mode').max('condition')
    summary['epsilon_positive_log_span'] = (positive.groupby('sensitivity_mode').max('condition') -
                                            positive.groupby('sensitivity_mode').min('condition'))
    summary['objective_contributing_blocks'] = (('window_center','condition','case'),blocks)
    variables = ('eb','magnetic_psd','coherence','anisotropy','electric_psd')
    pd.DataFrame(wave_metrics, columns=['window_id','mode','floor_index','wave_left','wave_right',
        'bin_count','time_support_sec','blocks',*(f'{v}_p{q}' for v in variables for q in (15,50,85))
        ]).to_csv(output/'magnetic_noise_floor_wave_population.csv',index=False)
    pd.DataFrame(quality_metrics,columns=['window_id','population','field','bin_count','p15','median','p85']
                 ).to_csv(output/'magnetic_noise_floor_quality_summary.csv',index=False)
    summary['reference_turnover_jaccard']=(('window_center','condition','case'),overlap)
    for name, values in zip(('interval_window_index','interval_condition_index','interval_case_index',
                             'interval_tolerance_dex','interval_component','interval_lower','interval_upper',
                             'interval_at_lower_boundary','interval_at_upper_boundary'),
                            zip(*bounds) if bounds else [()]*9):
        summary[name]=('admissible_interval',np.asarray(values))
    summary.attrs['admissible_interval_method']='Disjoint sampled components; finite crossings linearly interpolated'
    save_dataset(summary,output/'magnetic_noise_floor_comparison.nc')

    for mi, mode in enumerate(('B1','B2')):
        data=summary.isel(condition=slice(mi*5,(mi+1)*5))
        full=data.isel(case=0).sel(evaluation_domain='full')
        folder=root/('fixed_aw' if mi == 0 else 'refitted_aw')
        overview(data,[('Bins after PSD selection',full.quality_bin_count),('Retained fraction',full.quality_retained_fraction),
                       ('Selected time coverage',full.quality_time_coverage),
                       ('DAW initial candidates',full.initial_count),('AW adoption coverage',full.aw_coverage),
                       ('Candidate intersection with no floor',full.intersection_with_no_floor),
                       ('Final time coverage',full.f_coverage_nominal)],folder,'selection_overview')
        fitting_overview(data,full,folder)
        turn=data.isel(case=1).sel(evaluation_domain='restricted')
        overview(data,[('Turnover retained fraction',turn.turnover_fraction),
                       ('Reference turnover-mask Jaccard',turn.reference_turnover_jaccard),
                       ('Kinetic fraction',turn.kinetic_fraction),
                       ('Low-beta KAW sustained cutoff',turn.cutoff_wave.sel(regime='low_beta_kaw',cutoff_rule='sustained')),
                       ('Conditional kinetic match',turn.conditional_match)],folder,'turnover_overview')
        overview(data,[('Spectral candidates',full.spectral_count),('E/B matched',full.spectral_match_count),
                       ('Wave-number span [dex]',full.spectral_span),('Spectral coverage',full.spectral_coverage),
                       ('Contributing blocks',full.spectral_blocks)],folder,'spectral_overview')
        epsilon_overview(summary, mi, root/'epsilon_sensitivity')
        fig, axes=panels([f'{method} / {scope}' for method in ['Conventional','Turnover']
                         for scope in ['Full','Restricted']])
        for i, ax in enumerate(axes):
            d=data.isel(case=i//2,evaluation_domain=i%2)
            states=d.detection_status.transpose('condition','window_center').values
            ax.imshow(np.where(states=='detected',2,np.where(states=='not_detected',1,0)),
                      origin='upper',vmin=0,vmax=2,cmap='RdYlGn',aspect='auto')
            for y,x in np.ndindex(states.shape):
                ax.text(x,y,str(states[y,x]).replace('not_detected','no DAW').replace('_','\n'),ha='center',va='center')
            ax.set_yticks(range(5),LABELS)
            ax.set_xticks(range(len(d.window_center)),[str(t)[11:16] for t in d.window_center.values])
        finish(fig,folder,'detection_matrix')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--dpi', type=int, default=150)
    parser.add_argument('--format', choices=('png','pdf','svg'), default='png')
    args=parser.parse_args()
    with plt.rc_context({'font.size':15,'axes.titlesize':18,'figure.titlesize':20,'mathtext.fontset':'cm','savefig.dpi':args.dpi,'savefig.format':args.format}):
        report(args.output)

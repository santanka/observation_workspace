"""Summarize the independently varied analysis choices from Phase 1-A and 1-B."""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from .arase_daw_products import save_dataset
from .arase_psd_floor_report import TOLERANCES, intervals


def admissible_ranges(output):
    rows, minima = [], []
    for path in sorted((output/'epsilon_uncertainty_diagnostics').glob('*_60s.nc')):
        with xr.open_dataset(path) as data:
            for floor in data.floor_index.values:
                for case in data.case.values:
                    d = data.sel(floor_index=floor,case=case)
                    y = d.objective.values
                    attempted = ~np.isnan(y)
                    if not np.isfinite(y).any():
                        continue
                    x,y = d.trial_epsilon.values[attempted],y[attempted]
                    minimum = y.min()
                    p = np.r_[np.inf,y,np.inf]
                    local = np.isfinite(y) & (y<=p[:-2]) & (y<=p[2:])
                    for i in np.flatnonzero(local & ~np.r_[False,local[:-1] & (y[:-1]==y[1:])]):
                        minima.append((path.stem,int(floor),str(case),x[i],y[i]))
                    for delta in TOLERANCES:
                        for j,(lo,hi,left,right) in enumerate(intervals(x,y,minimum,delta)):
                            rows.append((path.stem,int(floor),str(case),delta,j,lo,hi,left and lo==0,right,
                                         np.log10(hi/lo) if lo>0 else np.nan))
    for filename,dim,values,fields in (
        ('epsilon_admissible_ranges','interval',rows,
         ('window_id','floor_index','case','delta_rmse_dex','component','lower','upper',
          'includes_zero','at_upper_boundary','positive_log_width')),
        ('epsilon_objective_minima','minimum',minima,('window_id','floor_index','case','epsilon','rmse'))):
        save_dataset(xr.Dataset({k:(dim,np.asarray(v)) for k,v in zip(fields,zip(*values))}),output/f'{filename}.nc')


def spread(ds, axis):
    rows = []
    for subset, valid in [('numerical_fit',ds.daw_fit_success),('detected',ds.daw_detected)]:
        valid = valid == True
        estimate = ds.epsilon.where(valid)
        positive = np.log10(estimate.where(estimate>0))
        values = xr.Dataset(dict(
            lower=estimate.min(axis),upper=estimate.max(axis),
            positive_log_width=positive.max(axis)-positive.min(axis),
            setting_count=estimate.count(axis),
            includes_zero=(estimate==0).any(axis),
            includes_upper_boundary=(valid & (ds.epsilon_at_upper_bound == True)).any(axis)))
        rows.append(values.expand_dims(subset=[subset]))
    return xr.concat(rows,dim='subset')


def summarize(phase_a, phase_b, output):
    with xr.open_dataset(phase_a) as a, xr.open_dataset(phase_b) as b:
        independent = a.where(a.comparison_mode=='independent_turnover',drop=True)
        shared = a.where(a.comparison_mode=='fixed_turnover',drop=True)
        outputs = {
            'shared_aw':spread(shared,'case'),
            'independent_aw':xr.concat([spread(independent.where(independent.daw_method==style,drop=True),'case')
                                         .expand_dims(fit_method=[style]) for style in ('conventional','turnover')],
                                        dim='fit_method'),
            'floor':spread(b.isel(condition=slice(0,5)).swap_dims({'case':'daw_method'}),'condition')
                     .rename(daw_method='fit_method'),
            'turnover':spread(b.sel(condition='B1_3',drop=True),'case'),
        }
        summary = xr.merge([d.rename({key:f'{prefix}_{key}' for key in d.data_vars})
                            for prefix,d in outputs.items()],compat='no_conflicts')
        summary.attrs['definition']='Within-family setting sensitivity; AW and PSD interactions are unevaluated.'
        save_dataset(summary,output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('phase_a','phase_b','output'):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    summarize(args.phase_a,args.phase_b,args.output)
    admissible_ranges(args.output.parent)

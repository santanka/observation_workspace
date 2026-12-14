"""Replay spectral regressions with fixed or condition-specific DAW solutions."""
from itertools import product

import numpy as np
import xarray as xr

from . import arase_daw_spectral as sp
from . import arase_daw_fit as daw
from .arase_psd_floor import FLOORS

FLOOR_INDEX = (0, 3, 4)
PATHS = ('direct', 'conventional_full', 'turnover_restricted')


def prepare(raw, quality, inputs, codes, sources, state, config, start, restricted=False):
    domain = raw.turnover_mask if restricted else True
    used = raw.final
    detail = xr.Dataset(dict(used=used,k_perp_fit=raw.corrected_k,
                             rho_i_m=inputs.rho_i_m,d_e_m=inputs.d_e_m),
                        attrs={'window_start':str(start)})
    spectra = sp.prepare_spectra(detail,sources,state,config)
    return spectra, (raw.spectral & domain).values


def regress_window(raws, quality, inputs, codes, sources, state, config, start, duration, detection):
    widths = quality.time_support_sec.values
    elapsed = (quality.time.values-np.datetime64(start))/np.timedelta64(1,'s')
    n = int(np.ceil(duration/config.bootstrap_block_sec))
    blocks = np.minimum(np.floor(elapsed/config.bootstrap_block_sec).astype(int), n-1)
    draws = sp._block_draws(n,config.bootstrap_n if config.bootstrap_enabled else 0,config.bootstrap_seed)
    frequency = np.broadcast_to(quality.freq.values,quality.PSD_By_prime.shape)
    fixed_spectra, fixed_mask = prepare(raws[0].isel(case=0),quality,inputs,codes,sources,state,config,start)
    prepared = {}
    records = []
    for path in PATHS:
        ci = int(path=='turnover_restricted')
        for family, scale in [('kaw','rho_i'),('kaw','d_e'),('iaw','rho_i'),('iaw','d_e')]:
            regime = (codes==daw.IAW) if family=='iaw' else np.isin(codes,[daw.HIGH,daw.LOW])
            if not regime.any():
                continue
            for selection, density, component in product(
                      ('all_valid','eb_matched'),('fsc','frequency_density','matched_frequency_density','wave_number_density'),
                      sp.AXES['component']):
                entries = []
                for j in FLOOR_INDEX:
                    raw = raws[0 if path=='direct' else j].isel(case=ci)
                    if path=='direct':
                        obs, mapped, phase, flux, jac, _, _ = fixed_spectra
                        floor = FLOORS[j]
                        mask = fixed_mask if floor is None else fixed_mask & (quality.PSD_By_prime.values>floor)
                    else:
                        key = (ci,j)
                        if key not in prepared:
                            prepared[key] = prepare(raw,quality,inputs,codes,sources,state,config,start,ci==1)
                        (obs,mapped,phase,flux,jac,_,_),mask = prepared[key]
                    mask = mask & regime[:,None]
                    if selection=='eb_matched':
                        residual = raw.residual.sel(theory='DAW').values
                        mask = mask & (np.abs(residual)<=config.eb_residual_max_dex)
                    wave = raw['k_rho_i' if scale=='rho_i' else 'k_d_e'].values
                    ordinate = mapped[scale][component] if density=='wave_number_density' else obs[component]
                    if density in ('wave_number_density','matched_frequency_density'):
                        mask = mask & np.isfinite(jac[scale])
                    axis = frequency if density=='fsc' else wave
                    valid = mask & np.isfinite(ordinate) & (ordinate>0) & np.isfinite(wave) & (wave>0)
                    limits = (wave[valid].min(),wave[valid].max()) if valid.any() else (np.nan,np.nan)
                    entries.append((axis,ordinate,valid,wave,limits))
                limits = np.array([e[-1] for e in entries])
                common_lo,common_hi = limits[:,0].max(),limits[:,1].min()
                for domain in ('native','common'):
                    values = []
                    bootstraps = []
                    for j,(axis,ordinate,valid,wave,_) in zip(FLOOR_INDEX,entries):
                        if domain=='common':
                            valid = valid & (wave>=common_lo) & (wave<=common_hi)
                        result, status, boot = sp._fit_one(axis,ordinate,valid,widths,blocks,draws,duration,config)
                        detected = bool(detection.sel(condition=f'B1_{0 if path=="direct" else j}')
                                        .isel(case=ci).sel(evaluation_domain='restricted' if ci else 'full'))
                        values.append(xr.Dataset(result).assign(regression_status=status,daw_detected=detected)
                                      .expand_dims(floor_index=[j]))
                        bootstraps.append(boot)
                    fit = xr.concat(values,dim='floor_index')
                    boot = np.stack(bootstraps)
                    fit['paired_difference'] = (('floor_index','spectral_trial','parameter'),boot-boot[1:2])
                    fit['bootstrap_fit'] = (('floor_index','spectral_trial','parameter'),boot)
                    records.append(fit.expand_dims(analysis=[path],regime=[family],normalization=[scale],
                        selection=[selection],density=[density],component=[component],range_type=[domain]))
    result = xr.combine_by_coords(records).assign_coords(parameter=['log10_X0','kappa']).assign(
        bootstrap_multiplicity=(('spectral_trial','block'),draws))
    units = sp._empty(config,'insufficient_bins').spectral_units
    frequency_units = units.sel(spectrum_type='frequency_psd',drop=True)
    wave_units = units.sel(spectrum_type='wavenumber_psd',drop=True)
    result['density_units'] = xr.concat([wave_units if d=='wave_number_density' else frequency_units
                                         for d in result.density.values],dim=result.density)
    result = result.assign_coords(propagation='all',aw_method='conventional',
        magnetic_psd_floor=('floor_index',[np.nan,FLOORS[3],FLOORS[4]]))
    result.attrs['bootstrap'] = 'Paired nominal 10 s blocks; fixed mask, solution and Jacobian.'
    diagnostics = []
    for (ci,j),(spectra,mask) in sorted(prepared.items()):
        jac, fold, unstable = spectra[4:]
        raw = raws[j].isel(case=ci)
        valid = np.isfinite(jac['rho_i'])
        use = valid | fold | unstable | mask
        time,freq = np.nonzero(use)
        ix = (time,freq)
        diagnostics.append(xr.Dataset(dict(
            jacobian_rho_i=('bin',jac['rho_i'][ix]),jacobian_d_e=('bin',jac['d_e'][ix]),
            corrected_k=('bin',raw.corrected_k.values[ix]),fold=('bin',fold[ix]),
            unstable=('bin',unstable[ix]),spectral_candidate=('bin',mask[ix]),
            bin_time=('bin',quality.time.values[time]),bin_frequency=('bin',quality.freq.values[freq]),
            floor_index=('bin',np.full(len(time),j)),fit_index=('bin',np.full(len(time),ci)))))
    support = xr.concat(diagnostics,dim='bin')
    support.attrs['direct_selection'] = 'Use fit_index=0, floor_index=0; apply floor to original magnetic PSD.'
    return result,support

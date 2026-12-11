"""Window-level DAW spectral regression, Jacobian conversion and paired block bootstrap."""

from .arase_performance import measure, timed
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
import json

import numpy as np
import xarray as xr

from . import arase_daw_fit as daw

AXES = {
    'regime': ('kaw', 'iaw', 'daw_all'),
    'normalization': ('rho_i', 'd_e'),
    'selection': ('all_valid', 'eb_matched'),
    'spectrum_type': ('frequency_psd', 'wavenumber_psd'),
    'component': ('electric', 'magnetic', 'poynting'),
    'propagation': ('all', 'northward', 'southward', 'standing'),
}
NAMES = ('PSD_Ex_prime', 'PSD_By_prime', 'Spara_Ex_prime_By_prime', 'EB_phase_primed')
QUANTILES = (('p025', 2.5), ('p16', 16), ('p50', 50), ('p84', 84), ('p975', 97.5))
JACOBIAN_RTOL = 32 * np.finfo(float).eps


@dataclass(frozen=True)
class SpectralConfig:
    min_bins: int = 30
    kinetic_min_kaw: float = 3.
    kinetic_min_iaw: float = 3.
    electron_scale_max: float = 1.
    eb_residual_max_dex: float = .3
    normalize_flux_b0: bool = True
    bootstrap_enabled: bool = True
    bootstrap_n: int = 2000
    bootstrap_block_sec: float = 10.
    bootstrap_min_blocks: int = 3
    bootstrap_reference_blocks: int = 6
    bootstrap_seed: int = 42

    def __post_init__(self):
        positive = [self.kinetic_min_kaw, self.kinetic_min_iaw, self.electron_scale_max,
                    self.bootstrap_block_sec]
        if (not np.all(np.isfinite(positive)) or min(positive) <= 0 or self.min_bins < 3
                or not np.isfinite(self.eb_residual_max_dex) or self.eb_residual_max_dex < 0
                or self.bootstrap_n < 1 or self.bootstrap_min_blocks < 1
                or self.bootstrap_reference_blocks < self.bootstrap_min_blocks or self.bootstrap_seed < 0):
            raise ValueError('Invalid spectral fit or bootstrap settings')


@timed('numerical_jacobian')
def frequency_jacobian(freq, k, used):
    """Return df/dk and per-bin fold/precision flags on the original 2D frequency grid."""
    freq = np.asarray(freq, dtype=float)
    k = np.asarray(k, dtype=float)
    if k.ndim != 2 or k.shape != np.shape(used) or k.shape[1] != freq.size:
        raise ValueError('Expected time-by-frequency wave numbers and mask')
    if np.any(~np.isfinite(freq)) or np.any(np.diff(freq) <= 0):
        raise ValueError('CWT frequency must be finite and strictly increasing')
    if freq.size == 0:
        return np.full_like(k, np.nan), np.zeros_like(k, dtype=bool), np.zeros_like(k, dtype=bool)
    valid = np.asarray(used, dtype=bool) & np.isfinite(k) & (k > 0)
    delta = np.diff(k, axis=1)
    adjacent = valid[:, :-1] & valid[:, 1:]
    tolerance = JACOBIAN_RTOL * np.maximum(k[:, :-1], k[:, 1:])
    fold_edge = adjacent & (delta < -tolerance)
    unstable_edge = adjacent & (np.abs(delta) <= tolerance)
    good = adjacent & (delta > tolerance)
    slope = np.divide(np.diff(freq), delta, out=np.full(delta.shape, np.nan), where=good)
    left = np.pad(slope, ((0, 0), (1, 0)), constant_values=np.nan)
    right = np.pad(slope, ((0, 0), (0, 1)), constant_values=np.nan)
    hleft = np.pad(delta, ((0, 0), (1, 0)), constant_values=np.nan)
    hright = np.pad(delta, ((0, 0), (0, 1)), constant_values=np.nan)
    two_sided = np.isfinite(left) & np.isfinite(right)
    central = (hright * left + hleft * right) / (hleft + hright)
    jacobian = np.where(two_sided, central, np.where(np.isfinite(left), left, right))
    fold = np.pad(fold_edge, ((0, 0), (1, 0))) | np.pad(fold_edge, ((0, 0), (0, 1)))
    unstable = np.pad(unstable_edge, ((0, 0), (1, 0))) | np.pad(unstable_edge, ((0, 0), (0, 1)))
    return np.where(valid & ~fold & ~unstable & (jacobian > 0) & np.isfinite(jacobian), jacobian, np.nan), fold, unstable


@timed('spectral_psd_and_jacobian')
def prepare_spectra(detail, sources, state, config):
    used = detail.used.values
    shape = used.shape
    jac = np.full(shape, np.nan)
    fold, unstable = np.zeros(shape, bool), np.zeros(shape, bool)
    fields = {name: np.full(shape, np.nan) for name in NAMES}
    # A joined DAW window can contain several different CWT frequency grids.
    # Differentiate and align source-by-source so union coordinates do not create artificial gaps.
    for source in sources:
        time = detail.get_index('time').intersection(source.get_index('time'))
        freq = detail.get_index('freq').intersection(source.get_index('freq'))
        if time.empty or freq.empty:
            continue
        ti = detail.get_index('time').get_indexer(time)
        fi = detail.get_index('freq').get_indexer(freq)
        position = np.ix_(ti, fi)
        mapped = detail.k_perp_fit.values[position]
        jac[position], fold[position], unstable[position] = frequency_jacobian(freq, mapped, used[position])
        selected = source[list(NAMES)].sel(time=time, freq=freq).load()
        for name in NAMES:
            fields[name][position] = selected[name].transpose('time', 'freq').values
    rhoi, de = detail.rho_i_m.values[:, None], detail.d_e_m.values[:, None]
    scales_valid = np.isfinite(rhoi) & (rhoi > 0) & np.isfinite(de) & (de > 0)
    jac = np.where(scales_valid, jac, np.nan)
    jac_normalized = {'rho_i': jac / rhoi, 'd_e': jac / de}
    conversion_valid = np.logical_and.reduce([np.isfinite(j) & (j > 0) for j in jac_normalized.values()])
    jac_normalized = {scale: np.where(conversion_valid, j, np.nan) for scale, j in jac_normalized.items()}
    flux = fields['Spara_Ex_prime_By_prime'] * 1e3
    b0 = state.B_total_nT.values[:, None]
    if config.normalize_flux_b0:
        flux = flux / np.where(np.isfinite(b0) & (b0 > 0), b0, np.nan)
    components = dict(zip(AXES['component'], (fields['PSD_Ex_prime'], fields['PSD_By_prime'], np.abs(flux))))
    converted = {scale: {component: value * j for component, value in components.items()}
                 for scale, j in jac_normalized.items()}
    return components, converted, fields['EB_phase_primed'], flux, jac_normalized, fold, unstable


@timed('spectral_ols_moments')
def _block_moments(x, y, block, n_blocks):
    x0, y0 = x.mean(), y.mean()
    xx, yy = x - x0, y - y0
    moments = np.stack([np.bincount(block, weights=w, minlength=n_blocks)
                        for w in (None, xx, yy, xx * xx, xx * yy, yy * yy)], axis=-1)
    return moments, (x0, y0)


@timed('spectral_ols_solution')
def _linear_fit(moments, origin, minimum):
    n, sx, sy, sxx, sxy, syy = np.moveaxis(moments, -1, 0)
    x0, y0 = origin
    with np.errstate(divide='ignore', invalid='ignore'):
        varx, vary, cov = sxx - sx*sx/n, syy - sy*sy/n, sxy - sx*sy/n
        valid = (n >= minimum) & np.isfinite(varx) & (varx > 32*np.finfo(float).eps*np.maximum(sxx, n))
        b = cov / np.where(valid, varx, np.nan)
        a = y0 + sy/n - b*(x0 + sx/n)
        sse = np.maximum(vary - b*cov, 0.)
        residual_var = sse / (n-2)
        slope_var = residual_var / varx
        mean_x = x0 + sx/n
        intercept_var = residual_var/n + mean_x**2*slope_var
        r2 = np.divide(sse, vary, out=np.full_like(sse, np.nan), where=vary > 0)
        return np.stack((a, -b, np.sqrt(sse/n), 1-r2, np.sqrt(intercept_var),
                         np.sqrt(slope_var), mean_x*slope_var), axis=-1)


FIT_VALUES = ('log10_X0', 'kappa', 'log_rmse', 'r2', 'formal_error_log10_X0', 'formal_error_kappa',
              'formal_cov_log10_X0_kappa')
METRICS = (*FIT_VALUES, 'X0', 'n_bins', 'n_distinct_wave_numbers', 'n_times', 'effective_time_sec',
           'coverage', 'wave_number_min', 'wave_number_max', 'log_wave_number_span',
           'bootstrap_n_requested', 'bootstrap_n_valid', 'bootstrap_valid_fraction', 'bootstrap_n_blocks',
           'bootstrap_block_sec', 'bootstrap_cov_log10_X0_kappa', 'bootstrap_corr_log10_X0_kappa',
           'matched_jacobian_frequency_kappa', 'matched_jacobian_frequency_log10_X0',
           'matched_jacobian_frequency_log_rmse',
           *(f'{v}_bootstrap_{q}' for v in ('log10_X0', 'kappa') for q in ('mean', 'std', *(x[0] for x in QUANTILES))))
PAIR_METRICS = ('covariance', 'n_paired', *(q for q, _ in QUANTILES))
COMPONENT_PAIRS = (('magnetic', 'electric'), ('poynting', 'electric'), ('poynting', 'magnetic'))
COMPONENT_PAIRED_DIMS = ('regime', 'normalization', 'selection', 'spectrum_type', 'propagation',
                         'component_pair', 'paired_stat')
SELECTION_DIMS = ('regime', 'normalization', 'spectrum_type', 'component', 'propagation')


FSC_DIMS = ('regime', 'selection', 'component', 'propagation')
FSC_NAMES = {'log10_X0': 'log10_A0', 'X0': 'A0', 'kappa': 'p',
             'wave_number_min': 'frequency_min_hz', 'wave_number_max': 'frequency_max_hz',
             'log_wave_number_span': 'log_frequency_span', 'n_distinct_wave_numbers': 'n_distinct_frequencies'}
FSC_METRICS = tuple(key for key in METRICS if not key.startswith('matched_jacobian_frequency_'))
COMPARISON_DIMS = ('regime', 'normalization', 'selection', 'component', 'propagation')
COMPARISONS = ('coordinate', 'jacobian_mask', 'jacobian_multiplier')


def fsc_name(name):
    return 'fsc_' + next((new + name[len(old):] for old, new in FSC_NAMES.items()
                          if name == old or name.startswith(old + '_')), name)


@timed('spectral_dataset_population')
def _store_fit(ds, record, status, pos, config, prefix=''):
    name = fsc_name if prefix else lambda key: key
    keys = FSC_METRICS if prefix else METRICS
    for key in keys:
        ds[name(key)].values[pos] = record[key]
    ds[name('spectral_status')].values[pos] = status
    ds[name('fit_success')].values[pos] = status == 'success'
    ds[name('bootstrap_success')].values[pos] = record['bootstrap_n_valid'] > 0
    ds[name('bootstrap_low_block_count')].values[pos] = (
        config.bootstrap_enabled and status == 'success'
        and record['bootstrap_n_blocks'] < config.bootstrap_reference_blocks
    )


def _fit_one(wave, values, mask, widths, blocks, draws, nominal_seconds, config):
    record = {key: np.nan for key in METRICS}
    with measure('spectral_regression_mask'):
        valid = mask & np.isfinite(values) & (values > 0) & np.isfinite(wave) & (wave > 0)
    with measure('spectral_regression_support'):
        # One traversal of the native mask yields ordered time and frequency indices.
        t, f = np.nonzero(valid)
        n = len(t)
        occupied = valid.any(axis=1)
        record['n_bins'] = n
        record['n_times'] = int(occupied.sum())
        record['effective_time_sec'] = widths[occupied].sum()
        record['coverage'] = record['effective_time_sec'] / nominal_seconds
        support = blocks[t]
        n_blocks = draws.shape[1]
        record['bootstrap_n_blocks'] = np.unique(blocks[occupied]).size
    with measure('spectral_numpy_gather'):
        k = wave[t, f]
        distinct = np.unique(k).size
        record['n_distinct_wave_numbers'] = distinct
        if n:
            low,high = k.min(),k.max()
            record.update(wave_number_min=low,wave_number_max=high,
                          log_wave_number_span=np.log10(high)-np.log10(low))
    record['bootstrap_block_sec'] = config.bootstrap_block_sec
    record['bootstrap_n_requested'] = len(draws)
    record['bootstrap_n_valid'] = 0
    record['bootstrap_valid_fraction'] = 0. if len(draws) else np.nan
    flag = 'insufficient_bins' if n < config.min_bins else 'degenerate_wave_numbers'
    boot = np.full((len(draws), 2), np.nan)
    if n >= config.min_bins and distinct > 1:
        moments, origin = _block_moments(np.log10(k), np.log10(values[t, f]), support, n_blocks)
        fit = _linear_fit(moments.sum(axis=0), origin, config.min_bins)
        if np.isfinite(fit[:2]).all():
            flag = 'success'
            record.update(zip(FIT_VALUES, fit))
            record['X0'] = np.power(10., fit[0])
            if len(draws) and record['bootstrap_n_blocks'] >= config.bootstrap_min_blocks:
                with measure('paired_bootstrap'):
                    boot = _linear_fit(draws @ moments, origin, config.min_bins)[:, :2]
                    good = np.isfinite(boot).all(axis=1)
                    count = good.sum()
                    record['bootstrap_n_valid'] = count
                    record['bootstrap_valid_fraction'] = count / len(draws)
                    if count:
                        for key, samples in zip(('log10_X0', 'kappa'), boot[good].T):
                            record[f'{key}_bootstrap_mean'] = samples.mean()
                            record[f'{key}_bootstrap_std'] = samples.std(ddof=1) if count > 1 else np.nan
                            with measure('spectral_quantiles'):
                                percentiles = np.percentile(samples, [p for _, p in QUANTILES])
                            record.update({f'{key}_bootstrap_{q}': val for (q, _), val in zip(QUANTILES, percentiles)})
                    if count > 1:
                        covariance = np.cov(boot[good].T)
                        denom = np.sqrt(covariance[0, 0] * covariance[1, 1])
                        record['bootstrap_cov_log10_X0_kappa'] = covariance[0, 1]
                        record['bootstrap_corr_log10_X0_kappa'] = covariance[0, 1]/denom if denom else np.nan
    return record, flag, boot


@timed('spectral_paired_diagnostics')
def _paired(left, right):
    good = np.isfinite(left) & np.isfinite(right)
    n = good.sum()
    delta = left[good] - right[good]
    return [np.cov(left[good], right[good])[0, 1] if n > 1 else np.nan, n,
            *(np.percentile(delta, [p for _, p in QUANTILES]) if n else np.full(len(QUANTILES), np.nan))]


@timed('spectral_dataset_initialization')
def _empty(config, status):
    dims = tuple(AXES)
    shape = tuple(map(len, AXES.values()))
    ds = xr.Dataset({key: (dims, np.full(shape, np.nan)) for key in METRICS},
                    coords={key: list(values) for key, values in AXES.items()})
    ds['spectral_status'] = (dims, np.full(shape, status, dtype='U30'))
    ds['fit_success'] = (dims, np.zeros(shape, bool))
    ds['bootstrap_success'] = (dims, np.zeros(shape, bool))
    ds['bootstrap_low_block_count'] = (dims, np.zeros(shape, bool))
    dims = ('normalization', 'jacobian_percentile')
    ds['jacobian_quantiles'] = (dims, np.full((2, 3), np.nan))
    ds = ds.assign_coords(jacobian_percentile=[10, 50, 90])
    for name in ('jacobian_valid_fraction', 'jacobian_fold_fraction', 'jacobian_unstable_fraction',
                 'jacobian_n_bins', 'jacobian_n_invalid_bins', 'jacobian_coverage'):
        ds[name] = np.nan
    ds['residual_selection_pass_fraction'] = (('regime', 'propagation'), np.full((3, 4), np.nan))
    ds['n_selection_candidates'] = (('regime', 'selection', 'propagation'), np.full((3, 2, 4), np.nan))
    unit = 'mW m^-2 nT^-1' if config.normalize_flux_b0 else 'mW m^-2'
    ds['spectral_units'] = (('spectrum_type', 'component'), [
        ['(mV/m)^2/Hz', 'nT^2/Hz', f'{unit} Hz^-1'], ['(mV/m)^2', 'nT^2', unit],
    ])
    ds = ds.assign_coords(component_pair=['_minus_'.join(pair) for pair in COMPONENT_PAIRS],
                          parameter=['log10_X0', 'kappa'], paired_stat=list(PAIR_METRICS))
    for name, dims in [('component_kappa_paired', COMPONENT_PAIRED_DIMS),
                       ('selection_paired', (*SELECTION_DIMS, 'parameter', 'paired_stat')),
                       ('delta_kappa_matched_minus_all', SELECTION_DIMS),
                       ('delta_log10_X0_matched_minus_all', SELECTION_DIMS),
                       ('selection_common_wave_number_min', SELECTION_DIMS),
                       ('selection_common_wave_number_max', SELECTION_DIMS),
                       ('signed_flux_median', ('regime', 'selection', 'propagation'))]:
        ds[name] = (dims, np.full(tuple(ds.sizes[dim] for dim in dims), np.nan))
    ds = ds.assign_coords(slope_comparison=list(COMPARISONS), iaw_scale_order=['de_ge_rhoi', 'rhoi_gt_de'])
    shape = tuple(ds.sizes[dim] for dim in FSC_DIMS)
    for key in FSC_METRICS:
        ds[fsc_name(key)] = (FSC_DIMS, np.full(shape, np.nan))
    ds['fsc_spectral_status'] = (FSC_DIMS, np.full(shape, status, dtype='U30'))
    for key in ('fit_success', 'bootstrap_success', 'bootstrap_low_block_count'):
        ds[fsc_name(key)] = (FSC_DIMS, np.zeros(shape, bool))
    ds['fsc_units'] = ds.spectral_units.sel(spectrum_type='frequency_psd', drop=True)
    dims = ('regime', 'component', 'propagation')
    for key, axes in (
        ('fsc_eb_index_difference', dims),
        ('fsc_eb_index_difference_paired', (*dims, 'paired_stat')),
        ('method_index_difference', (*COMPARISON_DIMS, 'slope_comparison')),
        ('method_index_difference_paired', (*COMPARISON_DIMS, 'slope_comparison', 'paired_stat')),
        ('coordinate_common_n_bins', COMPARISON_DIMS),
        ('fsc_component_paired', ('regime', 'selection', 'propagation', 'component_pair', 'paired_stat')),
    ):
        ds[key] = (axes, np.full(tuple(ds.sizes[d] for d in axes), np.nan))
    ds['iaw_fit_scale_order'] = ('iaw_scale_order', [False, False])
    ds['kaw_fit_models'] = ('kaw_model', [False, False])
    ds = ds.assign_coords(kaw_model=['high_beta', 'low_beta'])
    return ds


@timed('spectral_selection_mask')
def spectral_selection(detail, config):
    codes = detail.regime_at_time.values[:, None]
    kaw = (codes == daw.HIGH) | (codes == daw.LOW)
    iaw = codes == daw.IAW
    group = {'kaw': kaw, 'iaw': iaw, 'daw_all': kaw | iaw}
    kinetic = np.where(iaw, detail.corrected_z.values >= config.kinetic_min_iaw,
                       detail.corrected_x.values >= config.kinetic_min_kaw)
    base = detail.used.values & kinetic & (detail.k_perp_rho_e.values <= config.electron_scale_max)
    eb_match = np.abs(detail.log_residual.sel(model='Doppler-corrected DAW').values) <= config.eb_residual_max_dex
    return base, eb_match, group


@lru_cache(maxsize=16)
def _block_draws(n_blocks, n_trials, seed):
    draws = (np.random.default_rng(seed).multinomial(n_blocks,np.full(n_blocks,1./n_blocks),size=n_trials)
             if n_trials else np.empty((0,n_blocks)))
    draws.setflags(write=False)
    return draws


@timed('spectral_regression_including_bootstrap')
def fit_window(detail, sources, state, duration_sec, config=SpectralConfig(), *, diagnostics=False, prepared=None):
    ds = _empty(config, 'insufficient_bins')
    if prepared is None:
        prepared = prepare_spectra(detail, sources, state, config)
    values, converted, phase, flux, jac, fold, unstable = prepared
    used = detail.used.values
    wave_numbers = {'rho_i': detail.corrected_x.values, 'd_e': detail.corrected_y.values}
    base, eb_match, group = spectral_selection(detail, config)
    abs_phase = np.abs(phase)
    directions = dict(all=np.ones_like(base), northward=abs_phase <= 60., southward=abs_phase >= 120.,
                      standing=(abs_phase > 60.) & (abs_phase < 120.))
    widths = detail.time_support_sec.values
    jac_valid = np.isfinite(jac['rho_i'])
    n_used = used.sum()
    ds['jacobian_n_bins'] = jac_valid.sum()
    ds['jacobian_n_invalid_bins'] = n_used - jac_valid.sum()
    ds['jacobian_coverage'] = widths[jac_valid.any(axis=1)].sum() / duration_sec
    for name, mask in [('valid', jac_valid), ('fold', fold), ('unstable', unstable)]:
        ds[f'jacobian_{name}_fraction'] = mask.sum()/n_used if n_used else np.nan
    for i, scale in enumerate(AXES['normalization']):
        if jac_valid.any():
            ds.jacobian_quantiles.values[i] = np.percentile(jac[scale][jac_valid], ds.jacobian_percentile)
    start = np.datetime64(detail.attrs['window_start'], 'ns')
    elapsed = (detail.time.values - start) / np.timedelta64(1, 's')
    n_blocks = int(np.ceil(duration_sec / config.bootstrap_block_sec))
    blocks = np.minimum(np.floor(elapsed/config.bootstrap_block_sec).astype(int), n_blocks-1)
    # The same count vector is used by every regression in this window.
    draws = _block_draws(n_blocks,config.bootstrap_n if config.bootstrap_enabled else 0,config.bootstrap_seed)
    bootstrap, frequency_bootstrap, frequency_fits = {}, {}, {}
    frequency = np.broadcast_to(detail.freq.values, used.shape)
    time_codes = detail.regime_at_time.values
    rho_i, d_e = detail.rho_i_m.values, detail.d_e_m.values

    def regress(abscissa, ordinate, mask):
        return _fit_one(abscissa, ordinate, mask, widths, blocks, draws, duration_sec, config)

    def note_regimes(mask):
        occupied = mask.any(axis=1)
        iaw = occupied & (time_codes == daw.IAW)
        ds.iaw_fit_scale_order.values[:] |= [
            np.any(iaw & (d_e >= rho_i)), np.any(iaw & (rho_i > d_e)),
        ]
        ds.kaw_fit_models.values[:] |= [
            np.any(occupied & (time_codes == daw.HIGH)), np.any(occupied & (time_codes == daw.LOW)),
        ]

    for rg, prop in product(AXES['regime'], AXES['propagation']):
        qualifying = base & group[rg] & directions[prop]
        i, p = AXES['regime'].index(rg), AXES['propagation'].index(prop)
        ds.n_selection_candidates.values[i, :, p] = [qualifying.sum(), (qualifying & eb_match).sum()]
        if qualifying.any():
            ds.residual_selection_pass_fraction.values[i, p] = (qualifying & eb_match).sum()/qualifying.sum()
        for s, selected in enumerate((qualifying, qualifying & eb_match)):
            signed = flux[selected & np.isfinite(flux)]
            if signed.size:
                ds.signed_flux_median.values[i, s, p] = np.median(signed)
        for s, mask in enumerate((qualifying, qualifying & eb_match)):
            for c, component in enumerate(AXES['component']):
                density = values[component]
                observed_mask = mask & np.isfinite(density) & (density > 0) & np.isfinite(frequency) & (frequency > 0)
                fit, status, boot = regress(frequency, density, observed_mask)
                fpos = (i, s, c, p)
                _store_fit(ds, fit, status, fpos, config, prefix='fsc')
                frequency_bootstrap[fpos] = boot
                frequency_fits[fpos] = fit
                if status == 'success' and rg != 'daw_all':
                    note_regimes(observed_mask)
                for j, scale in enumerate(AXES['normalization']):
                    wave = wave_numbers[scale]
                    wave_mask = mask & np.isfinite(density) & (density > 0) & np.isfinite(wave) & (wave > 0)
                    position = (i, j, s, c, p)
                    # Refits occur only for the coordinate diagnostic when the supports differ.
                    wave_fit, wave_status, wave_boot = regress(wave, density, mask)
                    _store_fit(ds, wave_fit, wave_status, (i,j,s,0,c,p), config)
                    bootstrap[i,j,s,0,c,p] = wave_boot
                    if wave_status == 'success' and rg != 'daw_all':
                        note_regimes(wave_mask)
                    shared = observed_mask & wave_mask
                    ds.coordinate_common_n_bins.values[position] = shared.sum()
                    f_ref, f_boot = fit, boot
                    k_ref, k_boot = wave_fit, wave_boot
                    if not np.array_equal(shared, observed_mask):
                        f_ref, _, f_boot = regress(frequency, density, shared)
                    if not np.array_equal(shared, wave_mask):
                        k_ref, _, k_boot = regress(wave, density, shared)

                    ordinate = converted[scale][component]
                    mapped, mapped_status, mapped_boot = regress(wave, ordinate, mask)
                    matched = mask & np.isfinite(ordinate) & (ordinate > 0)
                    matched_valid = matched & wave_mask
                    if np.array_equal(matched_valid,wave_mask):
                        ref,ref_boot = wave_fit,wave_boot
                    elif np.array_equal(matched_valid,shared):
                        ref,ref_boot = k_ref,k_boot
                    else:
                        ref, _, ref_boot = regress(wave, density, matched_valid)
                    if mapped_status == 'success':
                        mapped['matched_jacobian_frequency_kappa'] = ref['kappa']
                        mapped['matched_jacobian_frequency_log10_X0'] = ref['log10_X0']
                        mapped['matched_jacobian_frequency_log_rmse'] = ref['log_rmse']
                        if rg != 'daw_all':
                            note_regimes(wave_mask & matched)
                    _store_fit(ds, mapped, mapped_status, (i,j,s,1,c,p), config)
                    bootstrap[i,j,s,1,c,p] = mapped_boot
                    for m, (left, right, draw_left, draw_right) in enumerate((
                        (k_ref, f_ref, k_boot, f_boot),
                        (ref, wave_fit, ref_boot, wave_boot),
                        (mapped, ref, mapped_boot, ref_boot),
                    )):
                        pos = (*position, m)
                        ds.method_index_difference.values[pos] = left['kappa'] - right['kappa']
                        ds.method_index_difference_paired.values[pos] = _paired(draw_left[:,1], draw_right[:,1])

        for c in range(len(AXES['component'])):
            left, right = (i, 1, c, p), (i, 0, c, p)
            ds.fsc_eb_index_difference.values[i,c,p] = frequency_fits[left]['kappa'] - frequency_fits[right]['kappa']
            ds.fsc_eb_index_difference_paired.values[i,c,p] = _paired(
                frequency_bootstrap[left][:,1], frequency_bootstrap[right][:,1],
            )
        for pos, (left, right) in enumerate(COMPONENT_PAIRS):
            for sel in range(len(AXES['selection'])):
                draws_left = frequency_bootstrap[i,sel,AXES['component'].index(left),p][:,1]
                draws_right = frequency_bootstrap[i,sel,AXES['component'].index(right),p][:,1]
                ds.fsc_component_paired.values[i,sel,p,pos] = _paired(draws_left, draws_right)

    first = ds.component_kappa_paired.values
    diff = ds.selection_paired.values
    for i, j, s, t, p in np.ndindex(first.shape[:5]):
        for idx, (a, b) in enumerate(COMPONENT_PAIRS):
            ai, bi = AXES['component'].index(a), AXES['component'].index(b)
            first[i,j,s,t,p,idx] = _paired(bootstrap[i,j,s,t,ai,p][:,1], bootstrap[i,j,s,t,bi,p][:,1])
    for i, j, t, c, p in np.ndindex(diff.shape[:5]):
        for v in range(2):
            diff[i,j,t,c,p,v] = _paired(bootstrap[i,j,1,t,c,p][:,v], bootstrap[i,j,0,t,c,p][:,v])
    ds['delta_kappa_matched_minus_all'] = (ds.kappa.sel(selection='eb_matched', drop=True)
                                           - ds.kappa.sel(selection='all_valid', drop=True))
    ds['delta_log10_X0_matched_minus_all'] = (ds.log10_X0.sel(selection='eb_matched', drop=True)
                                              - ds.log10_X0.sel(selection='all_valid', drop=True))
    common_min = ds.wave_number_min.max('selection', skipna=False)
    common_max = ds.wave_number_max.min('selection', skipna=False)
    ds['selection_common_wave_number_min'] = common_min.where(common_min <= common_max)
    ds['selection_common_wave_number_max'] = common_max.where(common_min <= common_max)
    model_labels = ('High-beta KAW', 'Low-beta KAW')
    kaw_models = ', '.join(label for label, present in zip(model_labels, ds.kaw_fit_models.values) if present)
    payload = dict(window_start=detail.attrs['window_start'],
                   window_end=detail.attrs.get('window_end', np.datetime_as_string(start + np.timedelta64(
                       round(duration_sec*1e9), 'ns'))),
                   duration_sec=duration_sec, kaw_models=f' · {kaw_models}' if kaw_models else '',
                   values=values, converted=converted, wave=wave_numbers, jac=jac, base=base,
                   group=group, eb_match=eb_match, flux=flux, frequency=detail.freq.values,
                   used=used, fold=fold, bootstrap=bootstrap, fsc_bootstrap=frequency_bootstrap, abs_phase=abs_phase) if diagnostics else None
    return ds, payload


def approximation_diagnostics(detail, config):
    """Count values above the guides on each bin selection before component-specific regression."""
    counts = np.zeros((3, 2), dtype=int)
    fraction = np.full((3, 2, 2), np.nan)
    guides = np.array([.1, 1.])
    quantities = ('omega_over_omega_i', 'xi_e')
    if detail is not None:
        base, matched, _ = spectral_selection(detail, config)
        for i, selection in enumerate((detail.used.values, base, base & matched)):
            for j, name in enumerate(quantities):
                values = detail[name].values
                valid = selection & np.isfinite(values)
                counts[i, j] = valid.sum()
                if counts[i, j]:
                    fraction[i, j] = (values[valid, None] > guides).mean(axis=0)
    return xr.Dataset(
        {'approximation_n_bins': (('approximation_selection', 'approximation_quantity'), counts),
         'approximation_fraction_above': (('approximation_selection', 'approximation_quantity',
                                           'approximation_guide'), fraction,
                                          {'definition': 'Fraction of finite selected bins strictly above each guide'})},
        coords={'approximation_selection': ['daw_used', 'spectral_candidate', 'spectral_eb_matched'],
                'approximation_quantity': list(quantities), 'approximation_guide': guides},
    )


class SpectralWindows:
    """Consume one solved DAW window at a time and keep its scalar results."""

    def __init__(self, config=SpectralConfig(), *, enabled=True, diagnostics=None, defer_plot=None, jacobian_comparison=None):
        self.config = config
        self.enabled = enabled
        self.diagnostics = diagnostics
        self.defer_plot = defer_plot
        self.jacobian_comparison = jacobian_comparison
        self.results = {}

    def __call__(self, center, decision, detail, sources, state):
        detected = decision.daw_detected.item()
        fit_enabled = detected and self.enabled
        comparison = self.jacobian_comparison if detected else None
        prepared = prepare_spectra(detail, sources, state, self.config) if comparison is not None else None
        diagnostics = self.diagnostics is not None and self.diagnostics.wants(center, fit_enabled)
        if fit_enabled:
            result, payload = fit_window(detail, sources, state, decision.window_duration_sec.item(),
                                         self.config, diagnostics=diagnostics, prepared=prepared)
        else:
            status = ('disabled' if not self.enabled else
                      'daw_not_detected' if decision.daw_fit_success.item() else 'daw_unevaluable')
            result = _empty(self.config, status)
            payload = None
        if comparison is not None:
            comparison(center, detail, sources, state, self.config, prepared, decision)
        for name in ('window_start', 'window_end', 'window_duration_sec'):
            if name in decision:
                result[f'spectral_{name}'] = decision[name]
        if diagnostics:
            if self.defer_plot is None:
                self.diagnostics.save(center, result, payload)
            else:
                self.defer_plot(self.diagnostics.save, center, result, payload)
        result = xr.merge([result, approximation_diagnostics(detail, self.config)])
        result['spectral_daw_detected'] = decision.daw_detected
        result['spectral_daw_fit_success'] = decision.daw_fit_success
        result['spectral_daw_regime'] = decision.daw_regime
        result['spectral_detection_status'] = decision.detection_status
        self.results[center] = result

    def dataset(self):
        centers = list(self.results)
        variables = [name for name in next(iter(self.results.values())).data_vars if name not in ('spectral_units', 'fsc_units')]
        ds = xr.concat(list(self.results.values()), dim=xr.IndexVariable('window_center', centers),
                       data_vars=variables, coords='minimal', compat='equals', join='exact')
        ds.attrs.update(
            spectral_config=json.dumps(asdict(self.config)), spectral_enabled=int(self.enabled),
            jacobian='df_sc/d|k_xprime| on native increasing CWT runs within DAW used; divided by rho_i or d_e',
            jacobian_stencil='unequal-spacing three-point interior; one-sided at run ends; folds and duplicates masked',
            jacobian_edge_rtol=JACOBIAN_RTOL,
            fit='equal-bin OLS: log10(P) = log10(X0) - kappa*log10(normalized wave number); X0 extrapolated to 1',
            formal_error='OLS residual model; does not account for correlations among CWT bins',
            bootstrap='fixed non-overlapping time blocks, common multinomial draws including empty blocks',
            bootstrap_conditioning='fixed DAW solution, Jacobian and bin masks; excludes DAW and plasma uncertainties',
            phase_classes='absolute phase degrees: northward <=60; southward >=120; standing between; signed flux for diagnostics',
        )
        for name in ('X0', 'log10_X0'):
            ds[name].attrs['units_reference'] = 'spectral_units(spectrum_type, component)'
        for name in ('effective_time_sec', 'bootstrap_block_sec'):
            ds[name].attrs['units'] = 's'
        ds.fsc_A0.attrs.update(reference_frequency_hz=1., units_reference='fsc_units(component)')
        ds.fsc_log10_A0.attrs.update(reference_frequency_hz=1., units_reference='fsc_units(component)')
        ds.fsc_p.attrs['definition'] = 'Negative equal-bin OLS slope of log10(P_f) against log10(f_sc / 1 Hz)'
        ds.fsc_frequency_min_hz.attrs['units'] = 'Hz'
        ds.fsc_frequency_max_hz.attrs['units'] = 'Hz'
        ds.fsc_eb_index_difference.attrs['definition'] = 'E/B matched p minus all-valid p'
        ds.method_index_difference.attrs['definition'] = (
            'Coordinate: kappa_f minus p on common bins. Jacobian mask: matched minus native kappa_f. '
            'Jacobian multiplier: kappa_K minus matched kappa_f on common bins.'
        )
        ds.jacobian_quantiles.attrs['units'] = 'Hz per unit normalized wave number'
        ds.signed_flux_median.attrs['units'] = ds.spectral_units.sel(
            spectrum_type='frequency_psd', component='poynting',
        ).item()
        return ds

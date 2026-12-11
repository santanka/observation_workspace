"""Axial SVD orientation diagnostics for the existing Arase DAW solutions."""

from .arase_performance import timed
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.constants import electron_mass
import xarray as xr

from . import arase_daw_fit as daw
from .arase_alfven_fit import COI_VARS, _eb_quality
from .arase_daw_products import save_dataset, window_directory
from .arase_daw_spectral import spectral_selection
from .wavelet_quality import saved_limit

DIMS = ('time', 'freq')
STAGES = ('magnetic_svd', 'electric_geometry', 'quality', 'initial_daw',
          'final_daw', 'kinetic_all', 'kinetic_eb_matched')
REGIMES = ('all_plasma', 'kaw', 'iaw', 'daw_all')
PHASES = ('all', 'northward', 'southward', 'standing')
CLASSES = ('Predominantly toroidal polarization', 'Intermediate polarization',
           'Predominantly poloidal polarization')
SCALES = ('frequency', 'rho_i', 'd_e', 'iaw_scale')
WEIGHTS = ('equal_bin', 'time')


@dataclass(frozen=True)
class PolarizationConfig:
    radial_max_deg: float = 30.
    azimuthal_min_deg: float = 60.
    histogram_width_deg: float = 5.
    virtual_step_deg: float = 1.
    save_bins: bool = True

    def __post_init__(self):
        if not 0 < self.radial_max_deg < self.azimuthal_min_deg < 90:
            raise ValueError('Polarization boundaries must be ordered within (0, 90) degrees')
        for width, bound in ((self.histogram_width_deg, 90), (self.virtual_step_deg, 180)):
            if not np.isfinite(width) or width <= 0 or not np.isclose(bound / width, round(bound / width)):
                raise ValueError(f'Angular widths must divide {bound} degrees')
        if not np.isclose(90 / self.virtual_step_deg, round(90 / self.virtual_step_deg)):
            raise ValueError('Virtual angular width must also divide 90 degrees for folding')


def axial_orientation(x, y):
    """Direction of an unoriented axis in the local radial–azimuthal plane."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    norm = np.hypot(x, y)
    valid = np.isfinite(norm) & (norm > 0)
    radial = np.divide(x, norm, out=np.full(norm.shape, np.nan), where=valid)
    azimuthal = np.divide(y, norm, out=np.full(norm.shape, np.nan), where=valid)
    phi = np.rad2deg(np.arctan2(azimuthal, radial)) % 180.
    phi = np.where(phi < 180., phi, np.where(np.isfinite(phi), 0., np.nan))
    theta = np.rad2deg(np.arccos(np.clip(abs(radial), 0, 1)))
    return phi, theta, radial**2 - azimuthal**2, abs(radial), abs(azimuthal)


def noise_gain(x, y, spin, magnetic):
    """Same instantaneous-field reconstruction formula as project_magnetic_axes."""
    spin = np.asarray(spin)
    magnetic = np.asarray(magnetic)
    denominator = np.sum(spin * magnetic, axis=-1)[:, None]
    numerator = x * spin[:, :1] + y * spin[:, 1:2]
    ratio = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                      where=np.isfinite(denominator) & (abs(denominator) > 1e-14))
    projection = x * magnetic[:, :1] + y * magnetic[:, 1:2]
    return abs(ratio), np.maximum(1. + ratio**2 - 2. * ratio * projection, 0.)


def archived_spin_azimuth(phi, theta_ks, inclination):
    """Recover the spin projection axis from saved |x'·s| and independent SVD axes."""
    theta = np.deg2rad(inclination)
    result = np.full(len(theta), np.nan)
    for i, (angles, projections, tilt) in enumerate(zip(phi, theta_ks, theta)):
        good = np.isfinite(angles) & np.isfinite(projections)
        if not np.isfinite(tilt):
            continue
        if abs(np.cos(tilt)) < 1e-7:
            result[i] = 0.
            continue
        if good.sum() < 2:
            continue
        a = 2 * np.deg2rad(angles[good])
        matrix = np.column_stack((np.cos(a), np.sin(a)))
        target = 2 * (np.cos(np.deg2rad(projections[good])) / np.cos(tilt))**2 - 1
        coef, _, rank, singular = np.linalg.lstsq(matrix, target, rcond=None)
        if rank == 2 and singular[-1] > 1e-3 * singular[0] and abs(np.linalg.norm(coef) - 1) < .01:
            result[i] = np.rad2deg(np.arctan2(coef[1], coef[0])) / 2 % 180
    return result


def spin_projection_azimuth(spec, spin_fac, *, phi=None):
    """Use the native spin axis where available and the saved SVD geometry elsewhere."""
    psi = np.full(spec.sizes['time'], np.nan)
    if spin_fac is not None:
        spin = spin_fac.reindex(time=spec.time).transpose('time', 'fac_component').values
        psi = np.rad2deg(np.arctan2(spin[:, 1], spin[:, 0])) % 180.
    missing = ~np.isfinite(psi)
    if missing.any():
        subset = spec.isel(time=missing)
        angles = subset.svd_phi_k.transpose(*DIMS).values if phi is None else phi[missing]
        psi[missing] = archived_spin_azimuth(angles, subset.theta_ks.transpose(*DIMS).values,
                                            subset.theta_spin_0.values)
    return psi


def virtual_acceptance(inclination, psi, widths, max_qb, config):
    """Time-support-weighted Q_B-only acceptance about the background field."""
    step = config.virtual_step_deg
    angle = (np.arange(round(180 / step)) + .5) * step
    critical = np.rad2deg(np.arctan2(1., max_qb)) if max_qb is not None else 0.
    thresholds = np.array([0., 15., critical, 30., 45.])
    tilt = np.asarray(inclination, float)
    psi = np.asarray(psi, float)
    widths = np.asarray(widths, float)
    valid = np.isfinite(tilt) & np.isfinite(psi) & (abs(tilt) > 0) & (widths > 0)
    tilt, psi, widths = tilt[valid], psi[valid], widths[valid]
    qb = abs(np.cos(np.deg2rad(angle[None, :] - psi[:, None]))
             / np.tan(np.deg2rad(tilt[:, None])))
    gain = 1 + qb**2
    accept = np.ones(qb.shape, bool) if max_qb is None else qb <= max_qb + 1e-12
    weights = widths * (abs(tilt)[None, :] + 1e-10 >= thresholds[:, None])
    support = weights.sum(axis=1)
    denominator = np.where(support > 0, support, np.nan)[:, None]
    acceptance = (weights @ accept) / denominator
    gain_mean = (weights @ gain) / denominator
    integral = acceptance.sum(axis=1) * step
    density = acceptance / np.where(integral > 0, integral, np.nan)[:, None]
    half = len(angle)//2
    folded = density[:, :half] + density[:, half:][:, ::-1]
    # Fractional overlap keeps class boundaries independent of virtual grid resolution.
    folded_theta = np.minimum(angle, 180 - angle)
    limits = np.array([0., config.radial_max_deg, config.azimuthal_min_deg, 90.])
    overlap = np.maximum(0., np.minimum(folded_theta[:, None] + step/2, limits[1:])
                         - np.maximum(folded_theta[:, None] - step/2, limits[:-1]))
    ds = xr.Dataset(dict(
        acceptance=(('inclination_cut', 'virtual_phi'), acceptance),
        expected_phi_density=(('inclination_cut', 'virtual_phi'), density, {'units': 'degree^-1'}),
        expected_polarization_fraction=(('inclination_cut', 'polarization_class'), density @ overlap),
        virtual_gain_mean=(('inclination_cut', 'virtual_phi'), gain_mean),
        geometry_support_sec=('inclination_cut', support),
        maximum_gain_at_minimum_inclination=('inclination_cut', np.divide(
            1., np.sin(np.deg2rad(thresholds))**2,
            out=np.full(thresholds.shape, np.inf), where=thresholds > 0)),
    ), coords=dict(inclination_cut=['all', '15_deg', 'all_orientations_threshold', '30_deg', '45_deg'],
                   virtual_phi=angle, polarization_class=list(CLASSES),
                   inclination_min_deg=('inclination_cut', thresholds)))
    ds['expected_theta_density'] = (('inclination_cut', 'virtual_theta'), folded, {'units': 'degree^-1'})
    ds = ds.assign_coords(virtual_theta=angle[:half])
    for name in ('virtual_phi', 'virtual_theta', 'inclination_min_deg'):
        ds[name].attrs['units'] = 'degree'
    ds.geometry_support_sec.attrs['units'] = 's'
    return ds


@timed('polarization_bins')
def window_bins(sources, state, observed_attrs, begin, stop, config, spectral_config,
                *, detail=None, archived=None, spin_fac=None, max_qb=None, max_gain=None,
                archived_fit_options=None):
    """Materialize one window of independent diagnostics on the union of native axes."""
    times = state.time.values
    names = ('svd_kperp_hat_x_FAC', 'svd_kperp_hat_y_FAC', 'svd_anisotropy',
             'svd_direction_valid', 'theta_spin_0', 'theta_ks', 'Q_B', 'G_E2', 'svd_valid_mask',
             'PSD_By_prime', 'PSD_Ex_prime', 'EB_phase_primed', 'EB_coherence_primed',
             'Spara_Ex_prime_By_prime', *COI_VARS)
    parts = []
    for source in sources:
        common = state.get_index('time').intersection(source.get_index('time'))
        if len(common):
            parts.append(source[list(names)].sel(time=common).load())
    if not parts:
        return xr.Dataset(coords={'time': times, 'freq': []})
    spec = xr.concat(parts, dim='time', join='outer').sortby('time').sortby('freq').reindex(time=times)
    coords = {'time': times, 'freq': spec.freq}
    bins = xr.Dataset(coords=coords)
    x, y = (spec[n].transpose(*DIMS).values for n in names[:2])
    phi, theta, pk, radial, azimuthal = axial_orientation(x, y)
    inclination = spec.theta_spin_0.values
    psi = spin_projection_azimuth(spec, spin_fac, phi=phi)
    valid = np.isfinite(inclination)[:, None] & np.isfinite(phi)
    phi, theta, pk, radial, azimuthal = [np.where(valid, value, np.nan)
                                          for value in (phi, theta, pk, radial, azimuthal)]
    vx = state.sys_velocity_x.values
    vy = state.sys_velocity_y.values
    speed = abs(vx[:, None] * x + vy[:, None] * y)
    perp = np.hypot(vx, vy)[:, None]
    cv = np.clip(np.divide(speed, perp, out=np.full_like(speed, np.nan), where=perp > 0), 0., 1.)
    rhoi, de = (state[name].values for name in ('rho_i_m', 'd_e_m'))
    rhoi, de = (np.where(np.isfinite(v) & (v > 0), v, np.nan) for v in (rhoi, de))
    rhoe = rhoi * np.sqrt(state.temp_electron_eV.values * float(state.attrs.get('polarization_electron_mass_kg', electron_mass))
                         / (state.ion_mass_kg.values * state.temp_ion_eV.values))
    taylor = np.divide(2 * np.pi * spec.freq.values[None, :], speed,
                       out=np.full_like(speed, np.nan), where=speed > 0)
    ratio, eb_geometry, coherence, noise = _eb_quality(
        spec, observed_attrs['coherence_squared_min'], saved_limit(observed_attrs, 'min_anisotropy'),
        saved_limit(observed_attrs, 'magnetic_noise_floor_nT2_Hz'))
    magnetic_coi = (spec.freq >= spec.B64_fac_x_coi) & (spec.freq >= spec.B64_fac_y_coi)
    magnetic = valid & spec.svd_direction_valid.fillna(False).values.astype(bool) & magnetic_coi.transpose(*DIMS).values
    anisotropy_min = saved_limit(observed_attrs, 'min_anisotropy')
    if anisotropy_min is not None:
        magnetic &= spec.svd_anisotropy.values >= anisotropy_min
    magnetic &= noise.values
    geom = magnetic & np.isfinite(spec.Q_B.values) & np.isfinite(spec.G_E2.values)
    if max_qb is not None:
        geom &= spec.Q_B.values <= max_qb
    if max_gain is not None:
        geom &= spec.G_E2.values <= max_gain
    quality = (eb_geometry.values & coherence.values & noise.values & np.isfinite(ratio.values)
               & state.spin_quality_mask.values[:, None]
               & (spec.freq.values >= observed_attrs['min_spacecraft_frequency_hz']))
    quality &= valid
    codes = state.regime_at_time.values
    shape = theta.shape
    k, residual = np.full(shape, np.nan), np.full(shape, np.nan)
    initial, final, kinetic, matched, taylor_range = [np.zeros(shape, bool) for _ in range(5)]
    if detail is not None:
        base, eb, _ = spectral_selection(detail, spectral_config)
        def to_grid(da, fill=np.nan):
            return da.reindex_like(bins, fill_value=fill).transpose(*DIMS).values
        k = to_grid(detail.k_perp_fit)
        residual = to_grid(detail.log_residual.sel(model='Doppler-corrected DAW', drop=True))
        initial, final, kinetic, matched, taylor_range = (
            to_grid(da, False).astype(bool) for da in
            (detail.candidate, detail.used, detail.used.copy(data=base),
             detail.used.copy(data=base & eb), detail.within_taylor_range))
    elif archived_fit_options is not None:
        if archived is not None:
            k = archived.wave_number.reindex_like(bins).values
            final, kinetic, matched = (archived[n].reindex_like(bins, fill_value=False).values.astype(bool)
                                       for n in ('used', 'kinetic_mask', 'eb_matched_mask'))
        # Recreate only the screening mask from saved AW adoption and model options.
        xt = (state.ion_thermal_speed.values[:, None] / np.where(speed > 0, speed, np.nan)
              * (spec.freq.values / state.ion_cycl_freq_Hz.values[:, None]))
        zt = np.maximum(xt, xt * (de / rhoi)[:, None])
        taylor_range = daw._initial_daw_scale_mask(codes[:, None], xt, zt, rhoi[:, None],
                                                  rhoe[:, None], de[:, None], archived_fit_options)
        initial = quality & taylor_range & state.aw_adopted.values[:, None] & np.isfinite(xt)
        tau = (state.temp_electron_eV.values / state.temp_ion_eV.values)[:, None]
        beta = (state.beta_i_obs.values + state.beta_e_obs.values)[:, None]
        theoretical = np.full(shape, np.nan)
        for code in daw.MODEL_ORDER:
            select = codes == code
            _, theoretical[select] = daw.phase_and_eb(
                code, (k * rhoi[:, None])[select], (k * de[:, None])[select], tau[select], beta[select])
        model_ratio = theoretical * state.aw_speed.values[:, None]
        residual = np.log10(ratio.values / model_ratio)
    classes = np.where(theta <= config.radial_max_deg + 1e-10, 0,
                       np.where(theta >= config.azimuthal_min_deg - 1e-10, 2, 1))
    classes = np.where(valid, classes, -1).astype('int8')
    fields = {
        'phi_k': (phi, 'degree'), 'theta_k': (theta, 'degree'), 'polarization_index': (pk, '1'),
        'k_perp': (k, 'm^-1'), 'k_r': (k * radial, 'm^-1'), 'k_phi': (k * azimuthal, 'm^-1'),
        'k_r_rho_i': (k * radial * rhoi[:, None], '1'), 'k_phi_rho_i': (k * azimuthal * rhoi[:, None], '1'),
        'k_r_d_e': (k * radial * de[:, None], '1'), 'k_phi_d_e': (k * azimuthal * de[:, None], '1'),
        'k_rho_i': (k * rhoi[:, None], '1'), 'k_d_e': (k * de[:, None], '1'),
        'k_iaw_scale': (k * np.maximum(rhoi, de)[:, None], '1'),
        'k_taylor': (taylor, 'm^-1'), 'projected_speed': (speed, 'm s^-1'),
        'C_V': (cv, '1'), 'Q_B': (spec.Q_B.values, '1'), 'G_E2': (spec.G_E2.values, '1'),
        'A_B': (spec.svd_anisotropy.values, '1'), 'log_eb_residual': (residual, 'dex'),
        'abs_phase': (abs(spec.EB_phase_primed.values), 'degree'),
        'poynting_flux': (spec.Spara_Ex_prime_By_prime.values, spec.Spara_Ex_prime_By_prime.attrs.get('units', 'W m^-2 Hz^-1')),
    }
    for name, (values, units) in fields.items():
        bins[name] = (DIMS, values.astype('float32'), {'units': units})
    widths = daw._sample_widths(times, state.sampling_interval_sec.values, begin, stop)
    bins['stage_mask'] = (('stage', *DIMS), np.stack([magnetic, geom, quality, initial, final, kinetic, matched]))
    bins = bins.assign_coords(stage=list(STAGES))
    bins.freq.attrs['units'] = 'Hz'
    for name, values in dict(taylor_range=taylor_range, electron_taylor_pass=taylor*rhoe[:, None] <=
                             (detail.attrs['daw_taylor_electron_scale_max'] if detail is not None
                              else (archived_fit_options or {}).get('electron_scale_max', 1.)),
                             doppler_solution=np.isfinite(k) & (k > 0),
                             electron_doppler_pass=k*rhoe[:, None] <= spectral_config.electron_scale_max,
                             eb_residual_pass=abs(residual) <= spectral_config.eb_residual_max_dex,
                             polarization_class_code=classes).items():
        bins[name] = (DIMS, values)
    for name, values, units in (
        ('inclination', inclination, 'degree'), ('spin_projection_axis', psi, 'degree'),
        ('time_support_sec', widths, 's'), ('v_sys_r', vx, 'm s^-1'), ('v_sys_phi', vy, 'm s^-1'),
        ('v_sys_perp', perp[:, 0], 'm s^-1'), ('rho_i_m', rhoi, 'm'), ('d_e_m', de, 'm'),
        ('regime_at_time', codes, '1'),
    ):
        bins[name] = ('time', values, {'units': units})
    bins.polarization_class_code.attrs['categories'] = json.dumps(dict(enumerate(CLASSES)))
    bins.regime_at_time.attrs['categories'] = json.dumps(dict(enumerate(daw.REGIMES)))
    bins.k_perp.attrs['definition'] = 'Doppler-corrected magnitude of the perpendicular wave number'
    bins.k_taylor.attrs['definition'] = 'Taylor estimate from absolute projected speed, before any wave-number cut'
    bins.log_eb_residual.attrs['definition'] = 'log10(observed E/B) minus log10(Doppler DAW E/B)'
    bins.attrs.update(spin_azimuth_source='cached theta_ks axial inversion' if spin_fac is None
                      else 'DSI-z in FAC, with cached theta_ks axial inversion at missing timestamps',
                      stage_policy='Magnetic SVD uses COI for Bx and By and magnetic noise/anisotropy. '
                                   'Quality uses the existing E/B geometry, coherence, spin and minimum frequency.',
                      coordinate_policy='FAC x is geocentric radial projected perpendicular to B0; FAC y = B0hat cross x')
    return bins


def _hist(values, edges, weights):
    valid = np.isfinite(values)
    ids = np.searchsorted(edges, values[valid], side='right') - 1
    ids = np.clip(ids, 0, len(edges)-2)
    return np.bincount(ids, weights[valid], minlength=len(edges)-1)


def _weighted_quantiles(values, weights):
    valid = np.isfinite(values) & (weights > 0)
    if not valid.any():
        return np.full(3, np.nan)
    values, weights = values[valid], weights[valid]
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    rank = (np.cumsum(weights)-weights/2) / weights.sum()
    return np.interp([.25, .5, .75], rank, values)


def _hist_quantiles(mass, edges):
    centers = np.where(np.isfinite(edges[1:]), (edges[1:] + edges[:-1])/2, edges[:-1])
    return xr.apply_ufunc(
        _weighted_quantiles, xr.DataArray(centers, dims=mass.dims[-1:]), mass,
        input_core_dims=[list(mass.dims[-1:])]*2, output_core_dims=[['quartile']], vectorize=True,
    )


def _orientation_metrics(ds):
    weight = ds.weight_sum.where(ds.weight_sum > 0)
    for name, axis in [*((name, f'{name}_bin') for name in HISTOGRAMS), ('class', 'polarization_class')]:
        mass = ds[f'{name}_mass']
        total = mass.sum(axis)
        ds[f'{name}_fraction'] = mass / total.where(total > 0)
    ds['C2'] = ds.cos_sum / weight
    ds['S2'] = ds.sin_sum / weight
    ds['R_k'] = np.hypot(ds.C2, ds.S2).clip(0, 1)
    ds['mean_polarization_index'] = ds.C2
    ds['representative_axis_deg'] = (np.rad2deg(np.arctan2(ds.S2, ds.C2)) / 2 % 180).where(ds.R_k > 1e-10)
    return ds


def _edges(config):
    width = config.histogram_width_deg
    return dict(phi=np.linspace(0, 180, round(180/width)+1),
                theta=np.linspace(0, 90, round(90/width)+1),
                pk=np.linspace(-1, 1, 41), theta_fine=np.linspace(0, 90, 181),
                gain=np.r_[np.geomspace(1, 1e5, 151), np.inf],
                cv=np.linspace(0, 1, 101))


HISTOGRAMS = {'phi': 'phi_k', 'theta': 'theta_k', 'pk': 'polarization_index',
              'theta_fine': 'theta_k', 'gain': 'G_E2', 'cv': 'C_V'}


def summarize_window(bins, duration_sec, config):
    """Return window counts and weighted sufficient statistics for period aggregation."""
    edges = _edges(config)
    dims = ('stage', 'regime', 'propagation', 'weighting')
    shape = (len(STAGES), len(REGIMES), len(PHASES), len(WEIGHTS))
    variables = {f'{key}_mass': ((*dims, f'{key}_bin'), np.zeros((*shape, len(edge)-1)))
                 for key, edge in edges.items()}
    variables.update({key: (dims, np.zeros(shape)) for key in ('weight_sum', 'cos_sum', 'sin_sum')})
    variables['class_mass'] = ((*dims, 'polarization_class'), np.zeros((*shape, len(CLASSES))))
    for name in ('n_bins', 'n_times', 'support_sec', 'time_coverage'):
        variables[name] = (dims[:-1], np.zeros(shape[:-1]))
    for name in ('theta', 'gain', 'cv'):
        variables[f'{name}_quartile'] = ((*dims, 'quartile'), np.full((*shape, 3), np.nan))
    coords = dict(stage=list(STAGES), regime=list(REGIMES), propagation=list(PHASES),
                  weighting=list(WEIGHTS), polarization_class=list(CLASSES), quartile=[25, 50, 75])
    for key, edge in edges.items():
        coords[f'{key}_bin'] = np.where(np.isfinite(edge[1:]), (edge[:-1] + edge[1:])/2, edge[:-1])
        coords[f'{key}_lower'] = (f'{key}_bin', edge[:-1])
        coords[f'{key}_upper'] = (f'{key}_bin', edge[1:])
    result = xr.Dataset(variables, coords=coords)
    result['time_coverage'][:] = np.nan
    if 'stage_mask' not in bins:
        return _orientation_metrics(result)
    widths = bins.time_support_sec.values
    theta, phase, code = bins.theta_k.values, bins.abs_phase.values, bins.regime_at_time.values
    kaw = np.isin(code, [daw.LOW, daw.HIGH])
    iaw = code == daw.IAW
    regimes = (np.ones(len(code), bool), kaw, iaw, kaw | iaw)
    phases = (True, phase <= 60., phase >= 120., (phase > 60.) & (phase < 120.))
    data = {name: bins[n].values for name, n in HISTOGRAMS.items()}
    doubled = 2*np.deg2rad(data['phi'].astype(float))
    cosine, sine = np.cos(doubled), np.sin(doubled)
    for si, stage in enumerate(bins.stage_mask.values):
        for ri, regime in enumerate(regimes):
            for pi, prop in enumerate(phases):
                mask = stage & regime[:, None] & prop & np.isfinite(theta)
                if not mask.any():
                    continue
                index = (si, ri, pi)
                count = mask.sum(axis=1)
                it, jf = np.nonzero(mask)
                support = widths[count > 0].sum()
                for name, val in dict(n_bins=len(it), n_times=np.count_nonzero(count),
                                      support_sec=support, time_coverage=support/duration_sec).items():
                    result[name].values[index] = val
                for wi, weight in enumerate((np.ones(len(it)), widths[it] / count[it])):
                    idx = (*index, wi)
                    result.weight_sum.values[idx] = weight.sum()
                    result.cos_sum.values[idx] = weight @ cosine[it, jf]
                    result.sin_sum.values[idx] = weight @ sine[it, jf]
                    for name, values in data.items():
                        result[f'{name}_mass'].values[idx] = _hist(values[it, jf], edges[name], weight)
                    for name in ('theta', 'gain', 'cv'):
                        result[f'{name}_quartile'].values[idx] = _weighted_quantiles(data[name][it, jf], weight)
                    result.class_mass.values[idx] = np.bincount(bins.polarization_class_code.values[it, jf],
                                                                weight, minlength=len(CLASSES))
    return _orientation_metrics(result)


def _conditional(bins, config):
    """Counts and support by angle, scale, projection and quality gate."""
    theta_edges = _edges(config)['theta']
    phi_edges = _edges(config)['phi']
    f_edges = np.r_[0., np.geomspace(.01, 64, 41), np.inf]
    k_edges = np.r_[0., np.geomspace(.01, 100, 41), np.inf]
    variables = dict()
    coords = dict(stage=list(STAGES), regime=list(REGIMES), selection=['all_valid', 'eb_matched'],
                  scale=list(SCALES), propagation=list(PHASES), scale_bin=np.arange(len(k_edges)-1),
                  theta_bin=(theta_edges[1:]+theta_edges[:-1])/2,
                  phi_bin=(phi_edges[1:]+phi_edges[:-1])/2,
                  scale_range=['below_1', '1_to_3', '3_to_10', '10_and_above'])
    limits = np.stack([f_edges, k_edges, k_edges, k_edges])
    coords['scale_lower'] = (('scale', 'scale_bin'), limits[:, :-1])
    coords['scale_upper'] = (('scale', 'scale_bin'), limits[:, 1:])
    variables['scale_theta_count'] = (('selection', 'regime', 'propagation', 'scale', 'scale_bin', 'theta_bin'),
                                      np.zeros((2, 4, 4, 4, len(k_edges)-1, len(theta_edges)-1), dtype='int64'))
    variables['range_theta_count'] = (('selection', 'regime', 'propagation', 'scale', 'scale_range', 'theta_bin'),
                                      np.zeros((2, 4, 4, 4, 4, len(theta_edges)-1), dtype='int64'))
    pairs = [('magnetic_parent', name) for name in STAGES] + list(zip(STAGES[:-1], STAGES[1:])) + [
        ('quality', 'taylor_range'), ('quality', 'electron_taylor_pass'),
        ('initial_daw', 'doppler_solution'), ('final_daw', 'kinetic_electron_pass')]
    coords['gate'] = [f'{parent} → {child}' for parent, child in pairs]
    variables['gate_parent_count'] = (('gate', 'phi_bin'), np.zeros((len(pairs), len(phi_edges)-1)))
    variables['gate_pass_count'] = (('gate', 'phi_bin'), np.zeros((len(pairs), len(phi_edges)-1)))
    fields = ['C_V', 'projected_speed', 'G_E2', 'A_B', 'log_eb_residual']
    coords['quality_metric'] = fields
    coords['quartile'] = [25, 50, 75]
    variables['quality_by_theta'] = (('quality_metric', 'theta_bin', 'quartile'),
                                     np.full((len(fields), len(theta_edges)-1, 3), np.nan))
    variables['quality_count_by_theta'] = (('quality_metric', 'theta_bin'),
                                           np.zeros((len(fields), len(theta_edges)-1), dtype='int64'))
    result = xr.Dataset(variables, coords=coords)
    if 'stage_mask' not in bins:
        result['gate_pass_rate'] = xr.full_like(result.gate_parent_count, np.nan)
        result['scale_theta_fraction'] = xr.full_like(result.scale_theta_count, np.nan, dtype=float)
        return result
    theta, phi = bins.theta_k.values, bins.phi_k.values
    masks = dict(zip(STAGES, bins.stage_mask.values))
    masks.update(magnetic_parent=masks['magnetic_svd'], taylor_range=bins.taylor_range.values,
                 electron_taylor_pass=bins.electron_taylor_pass.values, doppler_solution=bins.doppler_solution.values,
                 kinetic_electron_pass=bins.electron_doppler_pass.values)
    for i, (parent, child) in enumerate(pairs):
        base = masks[parent]
        for field, mask in (('gate_parent_count', base), ('gate_pass_count', base & masks[child])):
            angles = phi[mask]
            result[field].values[i] = _hist(angles, phi_edges, np.ones(len(angles)))
    kaw = np.isin(bins.regime_at_time, [daw.LOW, daw.HIGH])[:, None]
    iaw = (bins.regime_at_time.values == daw.IAW)[:, None]
    radii = [np.broadcast_to(bins.freq.values, theta.shape), bins.k_rho_i.values,
             bins.k_d_e.values, bins.k_iaw_scale.values]
    phase = bins.abs_phase.values
    phases = (True, phase <= 60., phase >= 120., (phase > 60.) & (phase < 120.))
    for si, mask in enumerate((masks['final_daw'], masks['final_daw'] & bins.eb_residual_pass.values)):
        # Final evaluation spans sub-kinetic scales. The E/B tolerance is the
        # same as the spectral mask; no kinetic lower bound is imposed here.
        for ri, regime in enumerate((True, kaw, iaw, kaw | iaw)):
            for ki, values in enumerate(radii):
                valid = mask & regime & np.isfinite(theta) & np.isfinite(values) & (values > 0)
                for pi, prop in enumerate(phases):
                    keep = valid & prop
                    counts, _, _ = np.histogram2d(values[keep], theta[keep], bins=(limits[ki], theta_edges))
                    result.scale_theta_count.values[si, ri, pi, ki] = counts
                    if ki:
                        counts, _, _ = np.histogram2d(values[keep], theta[keep],
                                                       bins=([0, 1, 3, 10, np.inf], theta_edges))
                        result.range_theta_count.values[si, ri, pi, ki] = counts
    # Use the magnetic parent for geometry/projection and final DAW for residuals.
    angular_id = np.clip(np.searchsorted(theta_edges, theta, side='right')-1, 0, len(theta_edges)-2)
    for i, field in enumerate(fields):
        values = bins[field].values
        parent = masks['final_daw'] if field == 'log_eb_residual' else masks['magnetic_svd']
        for j in range(len(theta_edges)-1):
            data = values[parent & (angular_id == j) & np.isfinite(values)]
            result.quality_count_by_theta.values[i, j] = len(data)
            if len(data):
                result.quality_by_theta.values[i, j] = np.percentile(data, [25, 50, 75])
    result['gate_pass_rate'] = result.gate_pass_count / result.gate_parent_count.where(result.gate_parent_count > 0)
    n = result.scale_theta_count.sum('theta_bin')
    result['scale_theta_fraction'] = result.scale_theta_count / n.where(n > 0)
    return result


def inclination_samples(bins, geometry):
    """Conditional observations and exposure for the inclination sensitivity table."""
    variables = {}
    counts = np.zeros((len(geometry.inclination_cut), 3, len(geometry.virtual_phi)))
    classes = np.zeros((len(geometry.inclination_cut), 3, len(CLASSES)))
    time_mass, class_mass = np.zeros_like(counts), np.zeros_like(classes)
    stages = ['magnetic_svd', 'electric_geometry', 'final_daw']
    if 'stage_mask' in bins:
        phi = bins.phi_k.values
        edges = np.linspace(0, 180, len(geometry.virtual_phi)+1)
        for i, minimum in enumerate(geometry.inclination_min_deg.values):
            time_gate = abs(bins.inclination.values) + 1e-10 >= minimum
            for j, stage in enumerate(stages):
                mask = bins.stage_mask.sel(stage=stage).values & time_gate[:, None]
                counts[i, j] = np.histogram(phi[mask], bins=edges)[0]
                classes[i, j] = np.bincount(bins.polarization_class_code.values[mask], minlength=len(CLASSES))
                it, _ = np.nonzero(mask)
                weights = bins.time_support_sec.values[it] / mask.sum(axis=1)[it]
                time_mass[i, j] = np.histogram(phi[mask], bins=edges, weights=weights)[0]
                class_mass[i, j] = np.bincount(bins.polarization_class_code.values[mask], weights, minlength=len(CLASSES))
        for name in ('L_shell', 'MLT', 'MLAT'):
            if name in bins:
                values = bins[name].values
                means = []
                for minimum in geometry.inclination_min_deg.values:
                    weights = bins.time_support_sec.values.copy()
                    valid = np.isfinite(values) & (abs(bins.inclination.values) >= minimum) & (weights > 0)
                    if not valid.any():
                        means.append(np.nan)
                    elif name == 'MLT':
                        vector = np.average(np.exp(1j * values[valid] * np.pi/12), weights=weights[valid])
                        means.append(np.angle(vector) * 12/np.pi % 24 if abs(vector) > 1e-10 else np.nan)
                    else:
                        means.append(np.average(values[valid], weights=weights[valid]))
                variables[f'inclination_{name}_mean'] = ('inclination_cut', means)
    variables.update(inclination_phi_count=(('inclination_cut', 'inclination_stage', 'virtual_phi'), counts),
                     inclination_class_count=(('inclination_cut', 'inclination_stage', 'polarization_class'), classes),
                     inclination_phi_time_mass=(('inclination_cut', 'inclination_stage', 'virtual_phi'), time_mass),
                     inclination_class_time_mass=(('inclination_cut', 'inclination_stage', 'polarization_class'), class_mass))
    return xr.Dataset(variables, coords={'inclination_stage': stages})


class PolarizationWindows:
    """Consume solved windows once. Bin products are optionally written as each window completes."""

    def __init__(self, data_dir, window_dir, observed_attrs, spectral_config, *,
                 config=PolarizationConfig(), spin_fac=None, orbit=None, max_qb=None, max_gain=None,
                 defer_plot=None, wants_plot=None):
        self.data_dir = Path(data_dir)
        self.window_dir = Path(window_dir)
        self.observed_attrs = observed_attrs
        self.spectral_config = spectral_config
        self.config = config
        self.spin_fac = spin_fac
        self.orbit = orbit or {}
        self.max_qb = max_qb
        self.max_gain = max_gain
        self.defer_plot = defer_plot
        self.wants_plot = wants_plot
        self.rows = []
        self.geometry_samples = []

    def __call__(self, center, decision, detail, sources, state, *, archived=None, archived_fit_options=None,
                 spectral_result=None):
        start = decision.window_start.values.astype('datetime64[ns]')
        end = decision.window_end.values.astype('datetime64[ns]')
        stop = decision.window_data_end.values.astype('datetime64[ns]')
        duration = decision.window_duration_sec.item()
        detected = decision.daw_detected.item()
        bins = window_bins(sources, state, self.observed_attrs, start, stop, self.config, self.spectral_config,
                           detail=detail, archived=archived, spin_fac=self.spin_fac,
                           max_qb=self.max_qb, max_gain=self.max_gain, archived_fit_options=archived_fit_options)
        folder = window_directory(self.window_dir, start, duration)
        for name, keys in {'L_shell': ('l_shell', 'McIlwain L (90°)'),
                           'MLT': ('mlt', 'MLT [h]'), 'MLAT': ('mlat', 'MLAT [deg]')}.items():
            source = next((self.orbit[key] for key in keys if key in self.orbit), None)
            if source is not None:
                bins[name] = source.sortby('time').drop_duplicates('time').reindex(
                    time=bins.time.values, method='nearest', tolerance=pd.Timedelta(minutes=2)).reset_coords(drop=True)
        geometry = virtual_acceptance(*[bins[name].values if name in bins else [] for name in
                                        ('inclination', 'spin_projection_axis', 'time_support_sec')],
                                      self.max_qb, self.config)
        if 'inclination' in bins:
            context = bins[['inclination', 'spin_projection_axis']].copy()
            context['cadence'] = state.sampling_interval_sec
            context['detected_time'] = xr.full_like(context.inclination, detected, dtype=bool)
            self.geometry_samples.append(context)
        summary = summarize_window(bins, duration, self.config)
        for name in ('window_start', 'window_end', 'window_data_end', 'window_duration_sec', 'daw_detected',
                     'epsilon_fit', 'detection_status', 'l_shell_median_all', 'mlt_median_all', 'mlat_median_all'):
            if name in decision:
                summary[name] = decision[name]
        summary['window_id'] = folder.name
        summary['final_masks_available'] = detail is not None or archived is not None
        if 'stage_mask' in bins:
            da = bins.k_rho_i.where(bins.stage_mask.sel(stage='kinetic_all') & (bins.regime_at_time == daw.IAW))
            available = np.isfinite(da) & np.isfinite(bins.k_d_e)
            summary['iaw_has_rho_i_gt_d_e'] = bool((available & (bins.rho_i_m > bins.d_e_m)).any())
        else:
            summary['iaw_has_rho_i_gt_d_e'] = False
        counts = summary.n_bins.sel(stage='kinetic_all', propagation='all')
        plot_kaw, plot_iaw = (counts.sel(regime=r).item() > 0 for r in ('kaw', 'iaw'))
        plot_combined = plot_kaw and plot_iaw
        if spectral_result is not None and 'fsc_fit_success' in spectral_result and (
                spectral_result.fit_success.any() or spectral_result.fsc_fit_success.any()):
            from .arase_daw_spectral_plots import plot_choices
            choices, _ = plot_choices(spectral_result)
            plot_groups = {regime for regime, _, _ in choices}
            plot_kaw, plot_iaw, plot_combined = (r in plot_groups for r in ('kaw', 'iaw', 'daw_all'))
            summary['iaw_has_rho_i_gt_d_e'] = bool(spectral_result.iaw_fit_scale_order.sel(iaw_scale_order='rhoi_gt_de'))
        summary['plot_kaw'] = plot_kaw
        summary['plot_iaw'] = plot_iaw
        summary['plot_daw_all'] = plot_combined
        for name in ('beta_i_obs', 'beta_e_obs', 'temp_ion_eV', 'temp_electron_eV', 'n_e_obs'):
            if name in state:
                values = state[name].values
                summary[f'{name}_median'] = np.median(values[np.isfinite(values)]) if np.isfinite(values).any() else np.nan
        if 'temp_ion_eV' in state and 'temp_electron_eV' in state:
            ti_te = (state.temp_ion_eV / state.temp_electron_eV.where(state.temp_electron_eV > 0)).values
            summary['Ti_over_Te_median'] = np.median(ti_te[np.isfinite(ti_te)]) if np.isfinite(ti_te).any() else np.nan
        if 'poynting_flux' in bins:
            flux = bins.poynting_flux.where(bins.stage_mask.sel(stage='kinetic_all')).values
            summary['poynting_flux_median'] = np.median(flux[np.isfinite(flux)]) if np.isfinite(flux).any() else np.nan
        else:
            summary['poynting_flux_median'] = np.nan
        row = xr.merge([summary, geometry, _conditional(bins, self.config), inclination_samples(bins, geometry)])
        row.attrs = {}
        self.rows.append(row.expand_dims(window_center=[pd.Timestamp(center).to_datetime64().astype('datetime64[ns]')]))
        bins.attrs.update(window_id=folder.name, window_start=str(start), window_end=str(end), window_data_end=str(stop),
                          window_duration_sec=duration, daw_detected=int(detected),
                          final_masks_available=int(detail is not None or archived is not None),
                          polarization_config=json.dumps(asdict(self.config)))
        if self.config.save_bins:
            path = self.data_dir / 'polarization_diagnostics' / f'polarization_{folder.name}.nc'
            path.parent.mkdir(parents=True, exist_ok=True)
            save_dataset(bins, path)
        if self.wants_plot is not None and self.wants_plot(center, detected) and 'stage_mask' in bins:
            from .arase_polarization_plots import plot_window
            # Queue only summaries and a bounded spectrogram preview. NetCDF above retains native bins.
            preview = bins[['phi_k', 'theta_k', 'polarization_index', 'G_E2', 'C_V']].where(
                bins.stage_mask.sel(stage='magnetic_svd', drop=True))
            preview = preview.isel(time=slice(None, None, max(1, int(np.ceil(len(bins.time)/800)))))
            args = (row, preview, folder, detected)
            if self.defer_plot is None:
                plot_window(*args)
            else:
                self.defer_plot(plot_window, *args)

    def save_summary(self, segments, start, end, *, spectral_fit=None, geomagnetic=None):
        windows = xr.concat(self.rows, dim='window_center', data_vars='all', coords='minimal', compat='equals')
        windows = windows.sortby('window_center')
        period = _period_metrics(windows, self.config)
        geometry = self._period_geometry(segments, start, end)
        result = xr.merge([windows, period, geometry], compat='no_conflicts', join='exact')
        # Window-matched spectral data keep their original coordinates and meanings.
        if spectral_fit is not None:
            for name in ('r2', 'fsc_r2', 'kappa', 'X0', 'fsc_p', 'fsc_A0'):
                if name in spectral_fit:
                    da = spectral_fit[name].reindex(window_center=result.window_center)
                    axes = {dim: f'spectral_{dim}' for dim in da.dims if dim != 'window_center'}
                    result[f'linked_spectral_{name}'] = da.reset_coords(drop=True).rename(axes)
        if geomagnetic is not None:
            for name, da in geomagnetic.data_vars.items():
                if da.dims == ('window_center',):
                    result[f'context_{name}'] = da.reindex(window_center=result.window_center)
        result.attrs.update(
            config=json.dumps(asdict(self.config)),
            q_b_max='disabled' if self.max_qb is None else self.max_qb,
            geometry='Background-field virtual Q_B only; actual Q_B and G_E2 use the instantaneous field',
            magnetic_availability='Orientation diagnostics use existing cached SVD time-frequency support. No new CWT or SVD.',
            definition='Local axial orientation; no signed k or global eigenmode inferred',
            weights='Equal bin; time support divided by valid bins at each time within each stratum; '
                    'equal window averages equal-bin normalized window distributions',
            period_pooling='Window-bin memberships pooled by scope; overlapping windows may count the same CWT bin '
                           'multiple times. Period geometry uses unique CWT timestamps across the requested interval.',
            coverage='Disjoint, cadence-limited support of times with at least one valid bin divided by nominal '
                     'window duration, or by summed nominal duration for pooled windows. Empty fractions are NaN.',
            period_quartiles='Estimated from weighted histograms; gain overflow at >=1e5 assigned to the lower edge',
            scale_condition='Final-evaluation bins; matched adds existing E/B tolerance. No spectral kinetic lower '
                            'bound is imposed across the four scale ranges. All Doppler scales use saved |k_x-prime|.',
            magnetic_parent='Magnetic-only COI, axis validity, configured anisotropy and magnetic noise floor',
            polarization_classes=' | '.join(CLASSES),
        )
        self.data_dir.mkdir(parents=True, exist_ok=True)
        save_dataset(result, self.data_dir / 'polarization_summary.nc')
        return result

    def _period_geometry(self, segments, start, end):
        seen = xr.concat(self.geometry_samples, dim='time').sortby('time') if self.geometry_samples else None
        detected_times = seen.time.values[seen.detected_time.values] if seen is not None else []
        seen = seen.drop_duplicates('time') if seen is not None else seen
        chunks = []
        for segment in segments:
            segment = segment.sel(time=slice(start, end))
            segment = segment.isel(time=segment.time.values < end)
            if not segment.sizes['time']:
                continue
            tilt = segment.theta_spin_0
            psi = seen.spin_projection_axis.reindex(time=segment.time) if seen is not None else xr.full_like(tilt, np.nan)
            unseen = ~np.isin(segment.time.values, seen.time.values) if seen is not None else np.ones(len(tilt), bool)
            if unseen.any():
                psi.values[unseen] = spin_projection_azimuth(segment.isel(time=unseen), self.spin_fac)
            chunks.append(xr.Dataset(dict(inclination=tilt, psi=psi,
                                          cadence=xr.full_like(tilt, segment.attrs['sampling_interval_sec']))))
        if chunks:
            full = xr.concat(chunks, dim='time').sortby('time')
            widths = daw._sample_widths(full.time.values, full.cadence.values, start, end)
            detected = np.isin(full.time.values, detected_times)
            inputs = full.inclination.values, full.psi.values
        else:
            inputs, widths, detected = ([], []), np.array([]), np.array([], bool)
        mixed_windows = [row for row in self.rows if row.daw_detected.item() and row.plot_daw_all.item()]
        mixed_time = np.zeros(len(widths), bool)
        for row in mixed_windows if chunks else ():
            mixed_time |= (full.time.values >= row.window_start.values[0]) & (full.time.values < row.window_data_end.values[0])
        geometry = xr.concat([virtual_acceptance(*inputs, w, self.max_qb, self.config)
                              for w in (widths, widths * detected, widths * mixed_time)], dim='scope')
        return geometry.assign_coords(scope=['all_windows', 'detected_windows', 'mixed_detected_windows']).rename(
            {name: f'period_{name}' for name in geometry.data_vars})


def _period_metrics(windows, config):
    periods = []
    edges = _edges(config)
    mixed = windows.plot_daw_all
    for select in (np.ones(windows.sizes['window_center'], bool), windows.daw_detected.values,
                   (windows.daw_detected & mixed).values):
        part = windows.isel(window_center=select)
        additive = [*map(lambda k: f'{k}_mass', HISTOGRAMS), 'class_mass', 'cos_sum', 'sin_sum', 'weight_sum']
        pooled = part[additive].sum('window_center')
        equal = part[additive].sel(weighting='equal_bin', drop=True)
        weights = equal.weight_sum.where(equal.weight_sum > 0)
        equal = (equal / weights).sum('window_center', skipna=True).expand_dims(weighting=['equal_window'])
        pooled = _orientation_metrics(xr.concat([pooled, equal], dim='weighting'))
        for name, bins in (('theta', 'theta_fine'), ('gain', 'gain'), ('cv', 'cv')):
            pooled[f'{name}_quartile'] = _hist_quantiles(pooled[f'{bins}_mass'], edges[bins])
        counts = ('n_bins', 'n_times', 'support_sec', 'gate_parent_count', 'gate_pass_count',
                  'scale_theta_count', 'range_theta_count', 'inclination_phi_count', 'inclination_class_count',
                  'inclination_phi_time_mass', 'inclination_class_time_mass')
        for name in counts:
            pooled[name] = part[name].sum('window_center')
        duration = part.window_duration_sec.sum('window_center')
        pooled['time_coverage'] = pooled.support_sec.where(pooled.n_times > 0) / duration.where(duration > 0)
        pooled['gate_pass_rate'] = pooled.gate_pass_count / pooled.gate_parent_count.where(pooled.gate_parent_count > 0)
        n = pooled.scale_theta_count.sum('theta_bin')
        pooled['scale_theta_fraction'] = pooled.scale_theta_count / n.where(n > 0)
        periods.append(pooled)
    # A separate dimension preserves the two physical weighting schemes on each window.
    period = xr.concat(periods, dim='scope').assign_coords(scope=['all_windows', 'detected_windows', 'mixed_detected_windows'])
    period = period.rename(weighting='period_weighting')
    return period.rename({name: f'period_{name}' for name in period.data_vars})


def analyze_saved_windows(analysis, segments, observed_state, daw_summary, jacobian_directory, *, spectral_fit=None):
    """Populate the diagnostic consumer from an archived DAW run without any fitting.

    Saved Jacobian bin products supply Doppler magnitudes and final masks.
    Missing bin products leave those diagnostics unavailable. Screening can
    still be evaluated from the archived AW adoption and CWT cache.
    """
    from contextlib import ExitStack

    fit_options = json.loads(daw_summary.attrs['daw_fit_settings'])
    native = daw_summary[['aw_adopted', 'aw_speed', 'regime_at_time', 'rho_i_m',
                          'd_e_m', 'sampling_interval_sec']]
    state = observed_state.merge(native, join='exact')
    state.attrs['polarization_electron_mass_kg'] = fit_options['electron_mass_kg']
    files = {}
    for path in Path(jacobian_directory).glob('jacobian_*.nc'):
        with xr.open_dataset(path) as dataset:
            key = np.datetime64(dataset.attrs['window_start'], 'ns')
        if key in files:
            raise ValueError(f'Duplicate saved Jacobian windows for {key}')
        files[key] = path
    segments = list(segments)
    for center in daw_summary.window_center.values:
        decision = daw_summary.sel(window_center=center)
        begin = decision.window_start.values.astype('datetime64[ns]')
        stop = decision.window_data_end.values
        win_state = state.isel(time=(state.time.values >= begin) & (state.time.values < stop))
        with ExitStack() as stack:
            archive = stack.enter_context(xr.open_dataset(files[begin])) if begin in files else None
            if archive is not None and np.datetime64(archive.attrs['window_end'], 'ns') != decision.window_end.values:
                raise ValueError(f'Saved Jacobian end time does not match the DAW window {begin}')
            fit = spectral_fit.sel(window_center=center) if spectral_fit is not None else None
            analysis(center, decision, None, segments, win_state, archived=archive,
                     archived_fit_options=fit_options, spectral_result=fit)
    return analysis

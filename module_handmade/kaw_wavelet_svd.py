"""FAC wavelet spectra and magnetic polarization in the plane normal to B0."""

from .arase_performance import timed
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve
import xarray as xr


class WaveletSmoothing:
    """Apply the same weighted smoothing to all auto- and cross-spectra."""

    def __init__(self, coefficients, frequencies, dt, dj):
        self.valid = np.isfinite(coefficients[0])
        for wave in coefficients[1:]:
            self.valid &= np.isfinite(wave)
        self.scales = (1. / (frequencies.astype(float) * dt)).astype(np.float32)
        self.width = int(0.6 / dj) | 1
        self.kernels = []
        for scale in self.scales:
            sigma = scale / np.sqrt(2.)
            samples = np.arange(-int(np.ceil(6 * sigma)), int(np.ceil(6 * sigma)) + 1)
            kernel = np.exp(-0.5 * (samples / sigma)**2)
            self.kernels.append(kernel / kernel.sum())
        self.weights = self._smooth(self.valid.astype(np.float32))

    def _smooth(self, values):
        filtered = np.empty_like(values)
        fft_dtype = np.result_type(values.dtype, np.float64)
        for column, kernel in enumerate(self.kernels):
            signal = values[:, column].astype(fft_dtype)
            filtered[:, column] = fftconvolve(signal, kernel, mode='same')
        return uniform_filter1d(filtered, size=self.width, axis=1)

    def spectrum(self, first, second, raw_factor):
        cross = first * second.conj()
        if first is second:
            cross = cross.real
        weighted = np.divide(cross, self.scales, out=np.zeros_like(cross), where=self.valid)
        averaged = self._smooth(weighted)
        np.divide(averaged, self.weights, out=averaged, where=self.valid)
        averaged *= self.scales * raw_factor
        averaged[~self.valid] = np.nan
        if first is second:
            np.maximum(averaged, 0., out=averaged)
        return averaged


def pair_diagnostics(power_e, power_b, cross):
    """Return amplitude ratio in km/s, signed phase in degrees and coherence squared."""
    valid = (power_e > 0) & (power_b > 0) & np.isfinite(cross)
    ratio = np.sqrt(np.divide(power_e, power_b, out=np.full_like(power_e, np.nan), where=valid))
    coherence = np.divide(
        np.abs(cross)**2, power_e * power_b,
        out=np.full_like(power_e, np.nan), where=valid,
    )
    # Roundoff can give values slightly above unity for a rank-one spectrum.
    np.minimum(coherence, 1., out=coherence)
    phase = np.where(valid & (np.abs(cross) > 0), np.angle(cross, deg=True), np.nan)
    return ratio, phase, coherence


@timed('magnetic_svd_and_projection')
def project_magnetic_axes(power_e, power_b, cross_e, cross_b, cross_eb, b_hat, spin_hat,
                          *, min_anisotropy=None, max_qb=1., max_noise_gain_squared=None):
    """Project smoothed spectra onto the minimum and maximum magnetic variance axes."""
    # Use float64 for the eigenvalue difference and the quadratic projections.
    a, b = (value.astype(float) for value in power_b)
    c = cross_b.real.astype(float)
    trace = a + b
    separation = np.hypot(a - b, 2. * c)
    maximum = (trace + separation) / 2.
    minimum = (trace - separation) / 2.
    tolerance = 32 * np.finfo(np.float32).eps * trace
    physical = (trace > 0) & np.isfinite(separation) & (minimum >= -tolerance)
    anisotropy = np.divide(separation, trace, out=np.full_like(trace, np.nan), where=physical)
    direction_valid = physical & (separation > tolerance)
    angle = (np.arctan2(2. * c, a - b) / 2. + np.pi / 2.) % np.pi
    qx = np.where(direction_valid, np.cos(angle), np.nan)
    qy = np.where(direction_valid, np.sin(angle), np.nan)

    # x' = q and y' = (-qy, qx). All directions used here are expressed in FAC.
    q_dot_s = qx * spin_hat[:, 0, None] + qy * spin_hat[:, 1, None]
    q_dot_b = qx * b_hat[:, 0, None] + qy * b_hat[:, 1, None]
    b_dot_s = np.sum(b_hat * spin_hat, axis=1)[:, None]
    r = np.divide(q_dot_s, b_dot_s, out=np.full_like(q_dot_s, np.nan), where=b_dot_s != 0)
    qb = np.abs(r)
    noise_gain_squared = np.maximum(1. + qb**2 - 2. * r * q_dot_b, 0.)
    valid = direction_valid & np.isfinite(qb) & np.isfinite(noise_gain_squared)
    if min_anisotropy is not None:
        valid &= anisotropy >= min_anisotropy
    if max_qb is not None:
        valid &= qb <= max_qb
    if max_noise_gain_squared is not None:
        valid &= noise_gain_squared <= max_noise_gain_squared

    ex = qx**2 * power_e[0] + qy**2 * power_e[1] + 2. * qx * qy * cross_e.real
    ex = np.maximum(ex, 0.).astype(np.float32)
    by = qy**2 * a + qx**2 * b - 2. * qx * qy * c
    by = np.maximum(by, 0.).astype(np.float32)
    exby = (-qx * qy * cross_eb[0][0] + qx**2 * cross_eb[0][1]
            - qy**2 * cross_eb[1][0] + qx * qy * cross_eb[1][1]).astype(np.complex64)
    ratio, phase, coherence = pair_diagnostics(ex, by, exby)
    return {
        'svd_lambda_max': np.where(physical, maximum, np.nan),
        'svd_lambda_min': np.where(physical, np.maximum(minimum, 0.), np.nan),
        'svd_kperp_hat_x_FAC': qx,
        'svd_kperp_hat_y_FAC': qy,
        'svd_phi_k': np.where(direction_valid, np.rad2deg(angle), np.nan),
        'svd_anisotropy': np.minimum(anisotropy, 1.),
        'theta_ks': np.rad2deg(np.arccos(np.clip(np.abs(q_dot_s), 0., 1.))),
        'Q_B': qb,
        'G_E2': noise_gain_squared,
        'svd_direction_valid': direction_valid,
        'svd_valid_mask': valid & np.isfinite(ratio) & np.isfinite(phase) & np.isfinite(coherence),
        'PSD_Ex_prime': ex,
        'PSD_By_prime': by,
        'C_Ex_prime_By_prime_real': exby.real,
        'C_Ex_prime_By_prime_imag': exby.imag,
        'EB_ratio_primed': ratio,
        'EB_phase_primed': phase,
        'EB_coherence_primed': coherence,
    }


def unit_vectors(vector):
    norms = np.linalg.norm(vector, axis=1, keepdims=True)
    return np.divide(vector, norms, out=np.full_like(vector, np.nan), where=norms > 0)


def add_spectral_products(ds_cwt, segment, spin_axis_fac, dt, dj, cdelta, **thresholds):
    """Store fixed-FAC and projected diagnostics using one set of smoothed spectra."""
    names = ['E64_fac_x', 'E64_fac_y', 'B64_fac_x', 'B64_fac_y', 'E64_fac_z', 'B64_fac_z']
    waves = [ds_cwt[f'{name}_coef'].values for name in names]
    smoother = WaveletSmoothing(waves, ds_cwt.freq.values, dt, dj)
    raw_factor = dt / cdelta
    dims = ('time', 'freq')
    auto = [smoother.spectrum(w, w, raw_factor) for w in waves]
    for name, power in zip(names, auto):
        ds_cwt[f'{name}_cwt'].values = power
        ds_cwt[f'{name}_cwt'].attrs['post_transform_smoothing'] = 'scale * S(power / scale)'

    cross_e = smoother.spectrum(waves[0], waves[1], raw_factor)
    cross_b = smoother.spectrum(waves[2], waves[3], raw_factor)
    cross_eb = [[smoother.spectrum(e, b, raw_factor) for b in waves[2:4]] for e in waves[:2]]
    for suffix, e, b in [('exby', 0, 1), ('eybx', 1, 0)]:
        ratio, phase, coherence = pair_diagnostics(auto[e], auto[2 + b], cross_eb[e][b])
        ds_cwt[f'EB64_ratio_{suffix}'] = (dims, ratio, {'units': 'km/s'})
        ds_cwt[f'EB64_phase_{suffix}'] = (dims, phase, {'units': 'degree'})
        ds_cwt[f'EB64_wco_{suffix}'] = (dims, coherence, {'units': '1', 'definition': 'coherence squared'})

    # Use the transform's time grid within this continuous segment for the geometry.
    b_fac = (
        segment[[f'B64_fac_{component}' for component in 'xyz']]
        .to_array(dim='fac_component').transpose('time', 'fac_component')
    )
    b_hat = unit_vectors(b_fac.interp(time=ds_cwt.time).values)
    spin_hat = unit_vectors(spin_axis_fac.interp(time=ds_cwt.time).values)
    b_dot_s = np.sum(b_hat * spin_hat, axis=1)
    ds_cwt['theta_spin_B'] = ('time', np.rad2deg(np.arcsin(np.clip(b_dot_s, -1., 1.))), {'units': 'degree'})
    ds_cwt['theta_spin_0'] = ('time', np.rad2deg(np.arcsin(np.clip(spin_hat[:, 2], -1., 1.))), {'units': 'degree'})

    # Work in time blocks to limit the size of float64 geometry intermediates.
    for start in range(0, ds_cwt.sizes['time'], 256):
        block = slice(start, start + 256)
        projected = project_magnetic_axes(
            [p[block] for p in auto[:2]], [p[block] for p in auto[2:4]], cross_e[block], cross_b[block],
            [[cross[block] for cross in row] for row in cross_eb], b_hat[block], spin_hat[block], **thresholds,
        )
        for name, values in projected.items():
            if start == 0:
                dtype = bool if values.dtype == bool else np.float32
                ds_cwt[name] = (dims, np.empty(smoother.valid.shape, dtype=dtype))
            ds_cwt[name].values[block] = values

    units = {'svd_lambda_max': 'nT^2/Hz', 'svd_lambda_min': 'nT^2/Hz', 'PSD_By_prime': 'nT^2/Hz',
             'PSD_Ex_prime': '(mV/m)^2/Hz', 'C_Ex_prime_By_prime_real': '(mV/m)*nT/Hz',
             'C_Ex_prime_By_prime_imag': '(mV/m)*nT/Hz', 'EB_ratio_primed': 'km/s',
             'theta_ks': 'degree', 'svd_phi_k': 'degree', 'EB_phase_primed': 'degree'}
    for name, unit in units.items():
        ds_cwt[name].attrs['units'] = unit
    ds_cwt['svd_phi_k'].attrs['definition'] = 'FAC x to x-prime, modulo 180 degrees'
    ds_cwt['EB_coherence_primed'].attrs.update(units='1', definition='coherence squared')
    ds_cwt['svd_valid_mask'].attrs['definition'] = 'valid axis, geometry thresholds, and finite pair diagnostics'
    for name in ('svd_anisotropy', 'Q_B', 'G_E2', 'svd_kperp_hat_x_FAC', 'svd_kperp_hat_y_FAC'):
        ds_cwt[name].attrs['units'] = '1'
    flux_factor = 1e-12 / (4. * np.pi * 1e-7)
    ds_cwt['Spara_Ex_prime_By_prime'] = (
        dims, ds_cwt['C_Ex_prime_By_prime_real'].values * flux_factor, {'units': 'W/m^2/Hz'},
    )
    ds_cwt['Spara_total_smoothed'] = (
        dims, (cross_eb[0][1].real - cross_eb[1][0].real) * flux_factor, {'units': 'W/m^2/Hz'},
    )
    ds_cwt.attrs['spectral_normalization'] = 'dt/Cdelta * scale * S(coefficient product / scale); uncalibrated'
    ds_cwt.attrs['spectral_smoothing'] = 'Gaussian time convolution, shared finite weights, scale boxcar, COI remask'

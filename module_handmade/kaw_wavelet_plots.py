"""Compare fixed FAC and 2D B-SVD spectra from saved complex CWT coefficients."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize, SymLogNorm
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import xarray as xr

from .kaw_wavelet_svd import WaveletSmoothing, pair_diagnostics


FIELDS = [f'{field}64_fac_{axis}' for field in 'EB' for axis in 'xyz']
FAC_POWER = [f'{field}_cwt' for field in FIELDS]
SVD_POWER = [
    'PSD_Ex_prime', 'PSD_Ey_prime', 'E64_fac_z_cwt',
    'PSD_Bx_prime', 'PSD_By_prime', 'B64_fac_z_cwt',
]
GEOMETRY = ['theta_spin_0', 'theta_spin_B', 'theta_ks', 'Q_B', 'G_E2', 'svd_anisotropy']
FLUX_FACTOR = 1e-12 / (4. * np.pi * 1e-7)
MAGNETIC_NOISE_FLOOR_NT2_HZ = 2e-4


def rotate_cross_spectra(cxx, cxy, cyx, cyy, qx, qy):
    """Return (x',y') and (y',x') cross-spectra after rotating both fields."""
    mixed = qx * qy * (cyy - cxx)
    return qx**2 * cxy - qy**2 * cyx + mixed, qx**2 * cyx - qy**2 * cxy + mixed


def _plot_samples(path, windows, max_time_points, min_anisotropy=None):
    """Smooth across the full saved segment, then keep just the display samples."""
    with xr.open_dataset(path) as source:
        timestamps = source.time.values
        selections = []
        for start, end in windows:
            first = np.searchsorted(timestamps, start)
            last = np.searchsorted(timestamps, end, side='right')
            if first < last:
                step = max(1, int(np.ceil((last - first) / max_time_points)))
                selections.append(np.union1d(np.arange(first, last, step), [last - 1]))
            else:
                selections.append(np.empty(0, dtype=int))
        if not any(indices.size for indices in selections):
            return [None] * len(windows)

        indices = np.unique(np.concatenate(selections))
        required = FAC_POWER + GEOMETRY + [
            'svd_direction_valid', 'svd_valid_mask', 'svd_kperp_hat_x_FAC', 'svd_kperp_hat_y_FAC',
            'svd_lambda_min', 'PSD_Ex_prime', 'PSD_By_prime',
        ]
        # Older caches store the same quantity under this name.
        angle_name = 'theta_k' if 'theta_k' in source else 'svd_phi_k'
        data = source[required + [angle_name]].isel(time=indices).load()
        if angle_name != 'theta_k':
            data = data.rename({angle_name: 'theta_k'})
        data.theta_k.attrs.update(units='degree', definition='FAC-x to estimated k_perp axis, modulo 180 degrees')

        waves = []
        for name in FIELDS:
            wave = source[f'{name}_coef_real'].values.astype(np.complex64)
            wave.imag = source[f'{name}_coef_imag'].values
            waves.append(wave)
        dt = source.attrs['sampling_interval_sec']
        dj = source[FAC_POWER[0]].attrs['dj']
        cdelta = source['EB64_Spara_exby'].attrs['Cdelta']
        smoother = WaveletSmoothing(waves, source.freq.values, dt, dj)

        def cross(first, second):
            return smoother.spectrum(waves[first], waves[second], dt / cdelta)[indices]

        e_xy = cross(0, 1)
        cxx, cxy, cyx, cyy = cross(0, 3), cross(0, 4), cross(1, 3), cross(1, 4)
        available = smoother.valid[indices]
        del waves, smoother

    dims = ('time', 'freq')
    qx = data.svd_kperp_hat_x_FAC.values.astype(float)
    qy = data.svd_kperp_hat_y_FAC.values.astype(float)
    q_norm = np.hypot(qx, qy)
    qx, qy = qx / q_norm, qy / q_norm
    ey = qy**2 * data[FAC_POWER[0]].values + qx**2 * data[FAC_POWER[1]].values - 2. * qx * qy * e_xy.real
    data['PSD_Ey_prime'] = (dims, np.maximum(ey, 0.).astype(np.float32))
    data['PSD_Bx_prime'] = data.svd_lambda_min.where(data.svd_direction_valid)
    primed_xy, primed_yx = rotate_cross_spectra(cxx, cxy, cyx, cyy, qx, qy)

    for frame, powers, xy, yx in [
        ('fac', FAC_POWER, cxy, cyx), ('svd', SVD_POWER, primed_xy, primed_yx),
    ]:
        for pair, e, b, coeff in [('xy', 0, 4, xy), ('yx', 1, 3, yx)]:
            ratio, phase, coherence = pair_diagnostics(data[powers[e]].values, data[powers[b]].values, coeff)
            data[f'{frame}_phase_{pair}'] = (dims, phase)
            data[f'{frame}_coherence_{pair}'] = (dims, coherence)
            if frame == 'svd' and pair == 'xy':
                # (mV/m)/nT = 10^6 m/s = 10^3 km/s.
                data['svd_ratio_xy'] = (dims, 1e3 * ratio, {'units': 'km/s'})
        data[f'{frame}_flux_xy'] = (dims, xy.real * FLUX_FACTOR)
        data[f'{frame}_flux_yx'] = (dims, -yx.real * FLUX_FACTOR)
        data[f'{frame}_flux_total'] = (dims, (xy.real - yx.real) * FLUX_FACTOR)

    state = np.zeros(available.shape, dtype=np.int8)
    state[available] = 1
    state[available & data.svd_direction_valid.values] = 2
    accepted = available & data.svd_valid_mask.values
    if min_anisotropy is not None:
        accepted &= data.svd_anisotropy.values >= min_anisotropy
    state[accepted] = 3
    data['plot_svd_valid'] = (dims, accepted)
    data['quality_state'] = (dims, state)
    data.attrs['sampling_interval_sec'] = dt
    return [data.isel(time=np.searchsorted(indices, selection)) if selection.size else None
            for selection in selections]


def _cell_edges(centers, *, logarithmic=False, half_width=None):
    if centers.size == 1:
        if logarithmic:
            return centers[0] * np.array([0.99, 1.01])
        return centers[0] + np.array([-half_width, half_width])
    values = np.log(centers) if logarithmic else centers
    half_offsets = np.diff(values) / 2.
    edges = np.r_[values[0] - half_offsets[0], values[:-1] + half_offsets, values[-1] + half_offsets[-1]]
    return np.exp(edges) if logarithmic else edges


def _color_panel(ax, segments, quantity, title, color_label, norm, cmap,
                 *, mask_svd=False, coherence_field=None, coherence_min=0.5, labels=None,
                 contour=None, extend='neither'):
    for data in segments:
        values = data[quantity]
        if mask_svd:
            values = values.where(data.plot_svd_valid)
        if coherence_field is not None:
            values = values.where(data[coherence_field] > coherence_min)
        times = mdates.date2num(data.time.values)
        freq = data.freq.values
        half_sample = data.attrs['sampling_interval_sec'] / 172800.
        time_edges = _cell_edges(times, half_width=half_sample)
        time_edges[0], time_edges[-1] = times[0] - half_sample, times[-1] + half_sample
        freq_edges = _cell_edges(freq, logarithmic=True)
        ax.pcolormesh(time_edges, freq_edges, values.values.T, shading='flat', norm=norm, cmap=cmap,
                      rasterized=True)
        if contour is not None and times.size >= 2 and freq.size >= 2:
            finite = values.values[np.isfinite(values.values)]
            if finite.size and finite.min() < contour < finite.max():
                ax.contour(times, freq, values.values.T, levels=[contour], colors='black',
                           linewidths=0.8, linestyles='dashed')

    ax.set_yscale('log')
    ax.set_ylabel(f'{title}\nFrequency [Hz]')
    ax.set_facecolor('0.91')
    bar = ax.figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.01, extend=extend)
    bar.set_label(color_label)
    if labels is not None:
        bar.set_ticks(np.arange(len(labels)), labels=labels)
    return bar


def _grid(ax):
    ax.set_axisbelow(False)
    ax.minorticks_on()
    ax.grid(True, which='major', color='0.45', linewidth=0.55, alpha=0.40)
    ax.grid(True, which='minor', color='0.55', linewidth=0.4, linestyle=':', alpha=0.26)


def _axes(n, window, frequency_range, title):
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.35 * n), sharex=True, layout='constrained')
    fig.suptitle(title)
    for ax in axes:
        ax.set_xlim(mdates.date2num(np.array(window)))
        ax.set_ylim(*frequency_range)
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8, tz='UTC')
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz='UTC'))
    axes[-1].set_xlabel('Time [UTC]')
    for ax in axes:
        _grid(ax)
    axes[-1].xaxis.set_minor_locator(AutoMinorLocator(4))
    return fig, axes


def _save(fig, folder, filename):
    path = folder / filename
    folder.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)
    return path


def _field_figures(segments, window, frequency_range, frame, coherence_min, kinds, magnetic_noise_floor):
    rotated = frame == 'svd'
    label = 'SVD axes' if rotated else 'Fixed FAC'
    mark = "'" if rotated else ''
    if 'cwt' in kinds:
        fig, axes = _axes(6, window, frequency_range, f'{label} | wavelet power (uncalibrated)')
        for ax, name, field, axis in zip(axes, SVD_POWER if rotated else FAC_POWER, 'EEEBBB', 'xyzxyz'):
            units = '(mV/m)²/Hz' if field == 'E' else f'nT²/Hz\n(dashed: {magnetic_noise_floor:g})'
            _color_panel(ax, segments, name, f'${field}_{{{axis}{mark}}}$', units, LogNorm(1e-6, 1e3),
                         'turbo', mask_svd=rotated,
                         contour=magnetic_noise_floor if field == 'B' else None)
        yield 'cwt', fig

    if 'xwt' in kinds:
        fig, axes = _axes(4, window, frequency_range, f'{label} | cross-wavelet coherence and phase')
        for index, (pair, e, b) in enumerate([('xy', 'x', 'y'), ('yx', 'y', 'x')]):
            title = f'$E_{{{e}{mark}}}–B_{{{b}{mark}}}$'
            coh_name = f'{frame}_coherence_{pair}'
            _color_panel(axes[2 * index], segments, coh_name, title, r'Wavelet coherence $R^2$', Normalize(0, 1),
                         'viridis', mask_svd=rotated)
            _color_panel(axes[2 * index + 1], segments, f'{frame}_phase_{pair}', title,
                         f'Phase [deg], $R^2>{coherence_min:g}$', Normalize(-180, 180),
                         'twilight_shifted', mask_svd=rotated, coherence_field=coh_name, coherence_min=coherence_min)
        yield 'xwt', fig

    if 'poynting' in kinds:
        fig, axes = _axes(3, window, frequency_range, f'{label} | smoothed parallel Poynting flux (+FAC-z)')
        titles = [f'$E_{{x{mark}}}B_{{y{mark}}}^*$', f'$-E_{{y{mark}}}B_{{x{mark}}}^*$', 'Total']
        for ax, term, title in zip(axes, ('xy', 'yx', 'total'), titles):
            # Plot in mW/m²/Hz with the same symmetric scale in both coordinate systems.
            name = f'{frame}_flux_{term}'
            display = [data.assign({name: data[name] * 1e3}) for data in segments]
            _color_panel(ax, display, name, title, 'mW/m²/Hz',
                         SymLogNorm(1e-6, vmin=-1e-1, vmax=1e-1), 'BrBG', mask_svd=rotated)
        yield 'poynting', fig


def _main_pair_figure(segments, window, frequency_range, coherence_min, alfven_speed_ms, min_anisotropy=None,
                      *, magnetic_noise_floor=MAGNETIC_NOISE_FLOOR_NT2_HZ):
    title = r"SVD axes | main pair $E_{x'}$ and $B_{y'}$"
    if min_anisotropy is not None:
        threshold = '2/3' if min_anisotropy == 2 / 3 else f'{min_anisotropy:g}'
        title += rf" | $A_B\geq {threshold}$"
    title += '\n' + (
        rf"Lower three panels  $R^2>{coherence_min:g}$, "
        rf"$P_{{B_{{y'}}}}>{magnetic_noise_floor:g}$ nT²/Hz"
    )
    fig, axes = _axes(6, window, frequency_range, title)
    panels = [
        ('PSD_Ex_prime', r"$E_{x'}$", '(mV/m)²/Hz', LogNorm(1e-6, 1e3), 'turbo'),
        ('PSD_By_prime', r"$B_{y'}$", f'nT²/Hz\n(dashed: {magnetic_noise_floor:g})', LogNorm(1e-6, 1e3), 'turbo'),
        ('svd_coherence_xy', 'Coherence', rf'Wavelet coherence $R^2$' + f'\n(dashed: {coherence_min:g})',
         Normalize(0, 1), 'viridis'),
        ('svd_abs_phase_xy', 'Absolute phase', r'$|\Delta\phi_{EB}|$ [deg]', Normalize(0, 180), 'Spectral'),
        ('svd_ratio_over_va', 'Normalized E/B ratio',
         r"$(E_{x'}/B_{y'})/v_{\mathrm{A}}$" + '\n(dashed: 1)', LogNorm(1e-1, 1e1), 'viridis'),
        ('svd_flux_xy_mW', 'Parallel flux of main pair', 'mW/m²/Hz',
         SymLogNorm(1e-6, vmin=-1e-1, vmax=1e-1), 'BrBG'),
    ]
    display = []
    for data in segments:
        speed_kms = 1e-3 * alfven_speed_ms.interp(time=data.time, assume_sorted=True)
        speed_kms = speed_kms.where(np.isfinite(speed_kms) & (speed_kms > 0))
        above_noise = data.PSD_By_prime > magnetic_noise_floor
        display.append(data.assign(
            svd_abs_phase_xy=np.abs(data.svd_phase_xy).where(above_noise),
            svd_ratio_over_va=(data.svd_ratio_xy / speed_kms).where(above_noise),
            svd_flux_xy_mW=(data.svd_flux_xy * 1e3).where(above_noise),
        ))
    contours = {'PSD_By_prime': magnetic_noise_floor,
                'svd_coherence_xy': coherence_min, 'svd_ratio_over_va': 1.}
    for index, (ax, (name, label, unit, norm, cmap)) in enumerate(zip(axes, panels)):
        bar = _color_panel(ax, display, name, label, unit, norm, cmap, mask_svd=True,
                           coherence_field='svd_coherence_xy' if index >= 3 else None,
                           coherence_min=coherence_min,
                           contour=contours.get(name),
                           extend='both' if name == 'svd_ratio_over_va' else 'neither')
        if name == 'svd_abs_phase_xy':
            bar.set_ticks([0, 45, 90, 135, 180])
    return fig


def _geometry_figure(segments, window, frequency_range, min_anisotropy):
    fig, axes = _axes(7, window, frequency_range, '2D B-SVD | direction and electric-field geometry')
    axes[0].autoscale(enable=True, axis='y')
    for index, data in enumerate(segments):
        axes[0].plot(data.time.values, data.theta_spin_0.values, color='tab:blue',
                     label=r'$\theta_{\mathrm{spin},0}$' if index == 0 else None)
        axes[0].plot(data.time.values, data.theta_spin_B.values, color='tab:orange',
                     label=r'$\theta_{\mathrm{spin},B}$' if index == 0 else None)
    axes[0].set_ylabel('Inclination [deg]')
    axes[0].legend(loc='upper right')
    anisotropy_label = 'Directional anisotropy'
    if min_anisotropy is not None:
        anisotropy_label += f'\n(dashed: {min_anisotropy:.3g})'
    panels = [
        ('theta_k', r'$\theta_{\mathrm{k}}$ (FAC)', 'Axis angle [deg]', Normalize(0, 180), 'twilight', None),
        ('svd_anisotropy', r'$A_B$', anisotropy_label, Normalize(0, 1), 'viridis', min_anisotropy),
        ('theta_ks', r'$\theta_{ks}$', 'Angle to DSI-z [deg]', Normalize(0, 90), 'cividis', None),
        ('Q_B', r'$Q_B$', 'Error coefficient\n(dashed: 1)', Normalize(0, 2), 'magma', 1.),
        ('G_E2', r'$G_E^2$', 'Noise PSD gain', Normalize(0, 4), 'magma', None),
    ]
    for ax, (name, title, unit, norm, cmap, contour) in zip(axes[1:], panels):
        bar = _color_panel(ax, segments, name, title, unit, norm, cmap, contour=contour,
                           extend='max' if name in ('Q_B', 'G_E2') else 'neither')
        if name == 'theta_k':
            bar.set_ticks([0, 45, 90, 135, 180])
    status_labels = ['COI / gap', 'Axis undefined', 'Rejected', 'Accepted']
    status_colors = ['0.91', '#8177a7', '#d98228', '#207d57']
    _color_panel(axes[-1], segments, 'quality_state', 'Quality selection', '',
                 BoundaryNorm(np.arange(5) - 0.5, 4), ListedColormap(status_colors), labels=status_labels)
    return fig


def save_fac_svd_comparison(paths, t_start, t_end, out_dir, *, max_time_points=2500,
                            coherence_min=0.5, kinds=('cwt', 'xwt', 'poynting'),
                            plot_geometry=True, plot_main_pair=True, min_anisotropy=None,
                            alfven_speed_ms=None, magnetic_noise_floor=MAGNETIC_NOISE_FLOOR_NT2_HZ):
    """Write spectral, main-pair and quality views per window. The noise floor is in nT²/Hz."""
    if not np.isfinite(magnetic_noise_floor) or magnetic_noise_floor <= 0:
        raise ValueError('The magnetic noise floor must be finite and positive (nT²/Hz).')
    if not kinds and not plot_geometry and not plot_main_pair:
        return []
    if plot_main_pair:
        if alfven_speed_ms is None or alfven_speed_ms.dims != ('time',):
            raise ValueError('The main-pair plot requires an Alfvén speed time series in m/s.')
        alfven_speed_ms = alfven_speed_ms.sortby('time').drop_duplicates('time')
    start, end = np.datetime64(t_start, 'ns'), np.datetime64(t_end, 'ns')
    step = np.timedelta64(5, 'm')
    windows = [(time, min(time + step, end)) for time in np.arange(start, end, step)]
    window_segments = [[] for _ in windows]
    for path in paths:
        print(f'Preparing comparison from {path}', flush=True)
        for segments, data in zip(window_segments, _plot_samples(path, windows, max_time_points, min_anisotropy)):
            if data is not None:
                segments.append(data)

    output = []
    for window, segments in zip(windows, window_segments):
        if not segments:
            continue
        frequency_range = (
            min(float(data.freq.min()) for data in segments),
            max(float(data.freq.max()) for data in segments),
        )
        # A single scale still needs positive extent for a log axis.
        if frequency_range[0] == frequency_range[1]:
            frequency_range = (frequency_range[0] * 0.99, frequency_range[1] * 1.01)
        stamp = np.datetime_as_string(window[0], unit='ms').replace(':', '')
        for frame, subdir in [('fac', 'fixed_fac'), ('svd', 'svd_fac')]:
            for kind, fig in _field_figures(segments, window, frequency_range, frame, coherence_min, kinds,
                                           magnetic_noise_floor):
                output.append(_save(fig, Path(out_dir) / subdir, f'{kind}_{stamp}.png'))
        if plot_geometry:
            output.append(_save(_geometry_figure(segments, window, frequency_range, min_anisotropy),
                                Path(out_dir) / 'geometry', f'geometry_{stamp}.png'))
        if plot_main_pair:
            output.append(_save(_main_pair_figure(segments, window, frequency_range, coherence_min,
                                                  alfven_speed_ms, min_anisotropy=min_anisotropy,
                                                  magnetic_noise_floor=magnetic_noise_floor),
                                Path(out_dir) / 'main_pair', f"Ex_prime_By_prime_{stamp}.png"))
    return output

"""Compare fixed FAC and 2D B-SVD spectra from saved complex CWT coefficients."""

from .arase_performance import timed
from pathlib import Path
import pickle
from contextlib import contextmanager
from contextvars import ContextVar
from tempfile import TemporaryDirectory

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize, SymLogNorm
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import xarray as xr

from .kaw_wavelet_svd import WaveletSmoothing, pair_diagnostics
from .wavelet_quality import saved_limit, validate_magnetic_noise_floor


FIELDS = [f'{field}64_fac_{axis}' for field in 'EB' for axis in 'xyz']
FAC_POWER = [f'{field}_cwt' for field in FIELDS]
FIXED_PAIRS = (('exby', 'x', 'y'), ('eybx', 'y', 'x'))
SVD_POWER = [
    'PSD_Ex_prime', 'PSD_Ey_prime', 'E64_fac_z_cwt',
    'PSD_Bx_prime', 'PSD_By_prime', 'B64_fac_z_cwt',
]
GEOMETRY = ['theta_spin_0', 'theta_spin_B', 'theta_ks', 'Q_B', 'G_E2', 'svd_anisotropy']
FLUX_FACTOR = 1e-12 / (4. * np.pi * 1e-7)
MAGNETIC_NOISE_FLOOR_NT2_HZ = 2e-4
FIELD_COLORS = {'electric': '#237a3b', 'magnetic': '#6a3299', 'poynting': '#161616'}
FIELD_CMAPS = {'electric': 'turbo', 'magnetic': 'turbo', 'poynting': 'bwr'}
FLUX_TICKS = [-1e-1, -1e-3, -1e-5, 0., 1e-5, 1e-3, 1e-1]
FIXED_FLUX_TICKS = [-1e-2, -1e-3, -1e-5, 0., 1e-5, 1e-3, 1e-2]
CAPTION_BOX = dict(boxstyle='round,pad=.3', facecolor='white', edgecolor='0.8', alpha=.86)
F_SC_LABEL = r'$f_{\mathrm{sc}}$ $[\mathrm{Hz}]$'
E_PSD_UNITS = r'$[(\mathrm{mV\,m^{-1}})^2\,\mathrm{Hz^{-1}}]$'
B_PSD_UNITS = r'$[\mathrm{nT^2\,Hz^{-1}}]$'
FLUX_PSD_UNITS = r'$[\mathrm{mW\,m^{-2}\,Hz^{-1}}]$'
_FIGURE_OUTPUT = ContextVar('arase_figure_output', default=(True, False))
_FIGURE_RECORD = ContextVar('arase_figure_record', default=None)


@contextmanager
def figure_output(*, save=True, show=False, record=None):
    """Choose a local destination for the figures prepared by a plotting call."""
    token = _FIGURE_OUTPUT.set((save, show))
    record_token = _FIGURE_RECORD.set(record if record is not None else _FIGURE_RECORD.get())
    try:
        yield
    finally:
        _FIGURE_OUTPUT.reset(token)
        _FIGURE_RECORD.reset(record_token)


class DeferredWindowPlots:
    """Stage locally computed window payloads for later, one-window-at-a-time rendering."""

    def __init__(self):
        self._directory = None
        self._pending = []

    def submit(self, plot, *args):
        if self._directory is None:
            self._directory = TemporaryDirectory(prefix='arase_window_plots_')
        path = Path(self._directory.name) / f'{len(self._pending)}.pkl'
        with path.open('wb') as stream:
            pickle.dump(args, stream, protocol=pickle.HIGHEST_PROTOCOL)
        self._pending.append((plot, path))

    def render(self):
        for plot, path in self._pending:
            # Only reopen payloads this instance wrote in its private temp directory.
            with path.open('rb') as stream:
                args = pickle.load(stream)
            plot(*args)
            del args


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
        level = saved_limit(data.attrs, contour) if isinstance(contour, str) else contour
        if level is not None and times.size >= 2 and freq.size >= 2:
            finite = values.values[np.isfinite(values.values)]
            if finite.size and finite.min() < level < finite.max():
                ax.contour(times, freq, values.values.T, levels=[level], colors='black',
                           linewidths=0.8, linestyles='dashed')

    ax.set_yscale('log')
    ax.set_ylabel(f'{title}\n{F_SC_LABEL}')
    ax.set_facecolor('0.91')
    bar = ax.figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.01, extend=extend)
    bar.set_label(color_label)
    if labels is not None:
        bar.set_ticks(np.arange(len(labels)), labels=labels)
    return bar


def _grid(ax):
    ax.set_axisbelow(False)
    ax.minorticks_on()
    ax.grid(True, which='both', color='0.45', linewidth=0.55, alpha=0.40)
    ax.grid(True, which='minor', color='0.55', linewidth=0.4, linestyle=':', alpha=0.26)


def _epsilon_math():
    """Return the TeX epsilon shape inside math delimiters in either renderer."""
    # In Unicode-based MathText fonts, both command names can resolve to U+03B5.
    return r'\epsilon' if plt.rcParams['text.usetex'] else 'ϵ'


def _axes(n, window, frequency_range, title):
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.35 * n), sharex=True, layout='constrained')
    fig.suptitle(title, bbox=CAPTION_BOX)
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


@timed('figure_generation')
def _save(fig, folder, filename, *, dpi=None):
    path = folder / filename
    if path.suffix == '.png':
        path = path.with_suffix(f".{plt.rcParams['savefig.format']}")
    save, show = _FIGURE_OUTPUT.get()
    try:
        if save:
            folder.mkdir(parents=True, exist_ok=True)
            configured_dpi = plt.rcParams['savefig.dpi']
            fig.savefig(path, dpi=(150 if configured_dpi == 'figure' else configured_dpi) if dpi is None else dpi)
            if (record := _FIGURE_RECORD.get()) is not None:
                record.append(path)
        if show:
            plt.show()
    finally:
        plt.close(fig)
    return path if save else None


def _magnetic_psd_label(floor):
    return B_PSD_UNITS if floor is None else B_PSD_UNITS + f'\n(dashed: {floor:g})'


def _field_figures(segments, window, frequency_range, frame, coherence_min, kinds, magnetic_noise_floor,
                   *, cached_fixed=False):
    rotated = frame == 'svd'
    label = 'SVD axes' if rotated else 'Fixed FAC'
    mark = "'" if rotated else ''
    if 'cwt' in kinds:
        cwt_range = (1e-2, 32.) if cached_fixed else frequency_range
        fig, axes = _axes(6, window, cwt_range, f'{label} | wavelet power (uncalibrated)')
        for ax, name, field, axis in zip(axes, SVD_POWER if rotated else FAC_POWER, 'EEEBBB', 'xyzxyz'):
            units = E_PSD_UNITS if field == 'E' else _magnetic_psd_label(magnetic_noise_floor)
            _color_panel(ax, segments, name, f'${field}_{{{axis}{mark}}}$', units, LogNorm(1e-6, 1e3),
                         FIELD_CMAPS['electric' if field == 'E' else 'magnetic'], mask_svd=rotated,
                         contour=magnetic_noise_floor if field == 'B' else None)
        yield 'cwt', fig

    if 'xwt' in kinds:
        fig, axes = _axes(4, window, frequency_range, f'{label} | cross-wavelet coherence and phase')
        for index, (pair, e, b) in enumerate([('xy', 'x', 'y'), ('yx', 'y', 'x')]):
            title = f'$E_{{{e}{mark}}}–B_{{{b}{mark}}}$'
            coh_name = f'{frame}_coherence_{pair}'
            _color_panel(axes[2 * index], segments, coh_name, title, r'Wavelet coherence $R^2$', Normalize(0, 1),
                         'viridis', mask_svd=rotated)
            phase_norm, phase_cmap = (Normalize(0, 180), 'Spectral') if cached_fixed else (
                Normalize(-180, 180), 'twilight_shifted',
            )
            phase_label = (f'Absolute phase [deg]\n$R^2>{coherence_min:g}$' if cached_fixed
                           else f'Phase [deg], $R^2>{coherence_min:g}$')
            bar = _color_panel(axes[2 * index + 1], segments, f'{frame}_phase_{pair}', title,
                               phase_label, phase_norm,
                               phase_cmap, mask_svd=rotated, coherence_field=coh_name,
                               coherence_min=coherence_min)
            if cached_fixed:
                bar.set_ticks([0, 45, 90, 135, 180])
        yield 'xwt', fig

    if 'poynting' in kinds:
        title = 'Parallel Poynting flux (+FAC-z), stored without smoothing' if cached_fixed else (
            'smoothed parallel Poynting flux (+FAC-z)'
        )
        fig, axes = _axes(3, window, frequency_range, f'{label} | {title}')
        titles = [f'$E_{{x{mark}}}B_{{y{mark}}}^*$', f'$-E_{{y{mark}}}B_{{x{mark}}}^*$', 'Total']
        norm = _fixed_flux_norm() if cached_fixed else SymLogNorm(1e-6, vmin=-1e-1, vmax=1e-1)
        for ax, term, title in zip(axes, ('xy', 'yx', 'total'), titles):
            # Convert from the stored W/m²/Hz to mW/m²/Hz.
            name = f'{frame}_flux_{term}'
            display = [data.assign({name: data[name] * 1e3}) for data in segments]
            bar = _color_panel(ax, display, name, title, FLUX_PSD_UNITS,
                               norm, FIELD_CMAPS['poynting'], mask_svd=rotated,
                               extend='both' if cached_fixed else 'neither')
            bar.set_ticks(FIXED_FLUX_TICKS if cached_fixed else FLUX_TICKS)
        yield 'poynting', fig


def _eb_ratio_kms(power_e, power_b):
    """Amplitude ratio in km/s from PSDs in (mV/m)^2/Hz and nT^2/Hz.

    Reconstruct from PSDs rather than trusting legacy EB_ratio_* values,
    whose units metadata may incorrectly claim km/s.
    """
    e = power_e.where(np.isfinite(power_e) & (power_e > 0))
    b = power_b.where(np.isfinite(power_b) & (power_b > 0))
    ratio = 1e3 * np.sqrt(e / b)
    ratio.attrs = {'units': 'km/s', 'definition': '1e3 * sqrt(P_E / P_B)'}
    return ratio


def _fixed_flux_norm():
    return SymLogNorm(1e-5, vmin=-1e-2, vmax=1e-2)


def _cached_fixed_fac_samples(paths, start, end, max_time_points):
    coi_names = [f'{field}_coi' for field in FIELDS]
    pairs = [f'EB64_{name}_{suffix}' for suffix, _, _ in FIXED_PAIRS
             for name in ('wco', 'phase', 'Spara')]
    fields = [*FAC_POWER, *coi_names, *pairs]
    for path in paths:
        with xr.open_dataset(path) as source:
            times = source.time.values
            first, last = times.searchsorted([start, end])
            if first >= last:
                continue
            dt = float(source.attrs['sampling_interval_sec'])
            # Split at native time gaps before thinning, so pcolormesh cannot span them.
            gaps = np.flatnonzero(np.diff(times[first:last]) / np.timedelta64(1, 's') > 1.5 * dt)
            boundaries = np.r_[first, first + gaps + 1, last]
            stride = max(1, int(np.ceil((last - first) / max_time_points)))
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                ii = np.r_[np.arange(left, right - 1, stride), right - 1]
                data = source[fields].isel(time=ii).load()
                for power, coi in zip(FAC_POWER, coi_names):
                    data[power] = data[power].where(
                        np.isfinite(data[power]) & (data.freq >= data[coi])
                    )
                for suffix, ex, by in FIXED_PAIRS:
                    e, b = data[f'E64_fac_{ex}_cwt'], data[f'B64_fac_{by}_cwt']
                    valid = np.isfinite(e) & np.isfinite(b)
                    pair = ex + by
                    for target, stored in [('coherence', 'wco'), ('phase', 'phase'), ('flux', 'Spara')]:
                        values = data[f'EB64_{stored}_{suffix}']
                        if target == 'phase':
                            values = abs(values)
                        data[f'fac_{target}_{pair}'] = values.where(valid & np.isfinite(values))
                # The stored Ey–Bx term already carries the minus sign of (E × B)z.
                data['fac_flux_total'] = data.fac_flux_xy + data.fac_flux_yx
                yield data


def _fixed_fac_pair_figure(parts, window, limits, ex, by, alfven_speed_ms, coherence_min, floor):
    pair = ex + by
    electric, magnetic = f'E64_fac_{ex}_cwt', f'B64_fac_{by}_cwt'
    coherence, phase, flux = (f'fac_{name}_{pair}' for name in ('coherence', 'phase', 'flux'))
    pair_label = rf'$E_{ex}$ and $B_{by}$'
    fig, axes = _axes(6, window, limits, f'Fixed FAC | {pair_label}')
    display = []
    for part in parts:
        speed = 1e-3 * alfven_speed_ms.interp(time=part.time, assume_sorted=True)
        speed = speed.where(np.isfinite(speed) & (speed > 0))
        display.append(part.assign(
            ratio_over_va=_eb_ratio_kms(part[electric], part[magnetic]) / speed,
            flux_mw=1e3 * part[flux],
        ))
    panels = [
        (electric, rf'$P_{{E_{ex}}}$', E_PSD_UNITS, LogNorm(1e-6, 1e3), FIELD_CMAPS['electric'], None, 'neither'),
        (magnetic, rf'$P_{{B_{by}}}$', _magnetic_psd_label(floor), LogNorm(1e-6, 1e3),
         FIELD_CMAPS['magnetic'], floor, 'neither'),
        (coherence, 'Coherence', f'$R^2$\n(dashed: {coherence_min:g})',
         Normalize(0, 1), 'viridis', coherence_min, 'neither'),
        (phase, 'Absolute phase', f'$[\\mathrm{{deg}}]$\n$R^2>{coherence_min:g}$',
         Normalize(0, 180), 'Spectral', None, 'neither'),
        ('ratio_over_va', 'Normalized E/B',
         rf'$(E_{ex}/B_{by})/v_{{\mathrm{{A}}}}^{{\mathrm{{obs}}}}$' + '\n(dashed: 1)',
         LogNorm(1e-1, 1e1), 'viridis', 1., 'both'),
        ('flux_mw', 'Poynting flux (+FAC-z)', FLUX_PSD_UNITS, _fixed_flux_norm(),
         FIELD_CMAPS['poynting'], None, 'both'),
    ]
    for ax, (name, label, unit, norm, cmap, contour, extend) in zip(axes, panels):
        bar = _color_panel(ax, display, name, label, unit, norm, cmap, contour=contour, extend=extend,
                           coherence_field=coherence if name == phase else None, coherence_min=coherence_min)
        if name == phase:
            bar.set_ticks([0, 45, 90, 135, 180])
        elif name == 'flux_mw':
            bar.set_ticks(FIXED_FLUX_TICKS)
    return fig


def save_fixed_fac_wavelet(paths, t_start, t_end, directory, *, overview_output,
                           plot_basics=True, plot_pairs=True, alfven_speed_ms=None,
                           coherence_min=.5, magnetic_noise_floor=MAGNETIC_NOISE_FLOOR_NT2_HZ,
                           max_time_points=2500):
    """Draw fixed-FAC quality checks from cached PSD, XWT and flux, using no SVD inputs."""
    if not any(overview_output.get(key, False) for key in ('save', 'show')) or not (plot_basics or plot_pairs):
        return []
    if max_time_points < 1:
        raise ValueError('max_time_points must be at least 1')
    if plot_pairs:
        if alfven_speed_ms is None or alfven_speed_ms.dims != ('time',):
            raise ValueError('The fixed-FAC pair plots require an Alfvén speed time series in m/s.')
        alfven_speed_ms = alfven_speed_ms.sortby('time').drop_duplicates('time')
    floor = validate_magnetic_noise_floor(magnetic_noise_floor)
    window = np.datetime64(t_start, 'ns'), np.datetime64(t_end, 'ns')
    parts = list(_cached_fixed_fac_samples(paths, *window, max_time_points))
    if not parts:
        return []
    lower = min(float(part.freq.min()) for part in parts)
    upper = max(float(part.freq.max()) for part in parts)
    limits = (lower, upper) if lower < upper else (lower * .99, upper * 1.01)
    directory, output = Path(directory), []
    with figure_output(**overview_output):
        if plot_basics:
            filenames = {'cwt': 'fixed_fac_cwt.png', 'xwt': 'fixed_fac_xwt.png',
                         'poynting': 'fixed_fac_poynting_flux.png'}
            for kind, fig in _field_figures(parts, window, limits, 'fac', coherence_min,
                                            filenames, floor, cached_fixed=True):
                output.append(_save(fig, directory, filenames[kind]))
        if plot_pairs:
            for suffix, ex, by in FIXED_PAIRS:
                fig = _fixed_fac_pair_figure(parts, window, limits, ex, by, alfven_speed_ms, coherence_min, floor)
                output.append(_save(fig, directory, f'fixed_fac_{suffix}_wavelet.png'))
    return [path for path in output if path is not None]


def _main_pair_figure(segments, window, frequency_range, coherence_min, alfven_speed_ms, min_anisotropy=None,
                      *, magnetic_noise_floor=MAGNETIC_NOISE_FLOOR_NT2_HZ):
    title = r"SVD axes | main pair $E_{x'}$ and $B_{y'}$"
    if min_anisotropy is not None:
        threshold = '2/3' if min_anisotropy == 2 / 3 else f'{min_anisotropy:g}'
        title += rf" | $A_{{\mathrm{{B}}}}\geq {threshold}$"
    title += '\n' + rf"Lower three panels  $R^2>{coherence_min:g}$"
    if magnetic_noise_floor is not None:
        title += rf", $P_{{B_{{y'}}}}>{magnetic_noise_floor:g}$ $\mathrm{{nT^2\,Hz^{{-1}}}}$"
    fig, axes = _axes(6, window, frequency_range, title)
    panels = [
        ('PSD_Ex_prime', r"$P_{E_{x'}}$", E_PSD_UNITS, LogNorm(1e-6, 1e3), FIELD_CMAPS['electric']),
        ('PSD_By_prime', r"$P_{B_{y'}}$", _magnetic_psd_label(magnetic_noise_floor), LogNorm(1e-6, 1e3), FIELD_CMAPS['magnetic']),
        ('svd_coherence_xy', 'Coherence', rf'Wavelet coherence $R^2$' + f'\n(dashed: {coherence_min:g})',
         Normalize(0, 1), 'viridis'),
        ('svd_abs_phase_xy', 'Absolute phase', r'$|\Delta\phi_{\mathrm{EB}}|$ $[\mathrm{deg}]$', Normalize(0, 180), 'Spectral'),
        ('svd_ratio_over_va', 'Normalized E/B ratio',
         r"$(E_{x'}/B_{y'})/v_{\mathrm{A}}^{\mathrm{obs}}$" + '\n(dashed: 1)', LogNorm(1e-1, 1e1), 'viridis'),
        ('svd_flux_xy_mW', r"$S_{\parallel}^{x'y'}$", FLUX_PSD_UNITS,
         SymLogNorm(1e-6, vmin=-1e-1, vmax=1e-1), FIELD_CMAPS['poynting']),
    ]
    display = []
    for data in segments:
        speed_kms = 1e-3 * alfven_speed_ms.interp(time=data.time, assume_sorted=True)
        speed_kms = speed_kms.where(np.isfinite(speed_kms) & (speed_kms > 0))
        above_noise = data.PSD_By_prime > magnetic_noise_floor if magnetic_noise_floor is not None else True
        display.append(data.assign(
            svd_abs_phase_xy=np.abs(data.svd_phase_xy).where(above_noise),
            svd_ratio_over_va=(_eb_ratio_kms(data.PSD_Ex_prime, data.PSD_By_prime) / speed_kms).where(above_noise),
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
        elif name == 'svd_flux_xy_mW':
            bar.set_ticks(FLUX_TICKS)
    return fig


def _geometry_figure(segments, window, frequency_range, min_anisotropy):
    fig, axes = _axes(7, window, frequency_range, '2D B-SVD | direction and electric-field geometry')
    axes[0].autoscale(enable=True, axis='y')
    for index, data in enumerate(segments):
        axes[0].plot(data.time.values, data.theta_spin_0.values, color='tab:blue',
                     label=r'$\theta_{\mathrm{spin},0}$' if index == 0 else None)
        axes[0].plot(data.time.values, data.theta_spin_B.values, color='tab:orange',
                     label=r'$\theta_{\mathrm{spin},B}$' if index == 0 else None)
    axes[0].set_ylabel(r'Inclination $[\mathrm{deg}]$')
    axes[0].legend(loc='upper right')
    anisotropy_label = 'Directional anisotropy'
    if min_anisotropy is not None:
        anisotropy_label += f'\n(dashed: {min_anisotropy:.3g})'
    def geometry_cutoff(key, title, initial_max):
        limits = {saved_limit(data.attrs, key) for data in segments}
        finite_limits = limits - {None}
        if len(limits) == 1 and finite_limits:
            title += f'\n(dashed: {next(iter(finite_limits)):g})'
        elif finite_limits:
            title += '\n(dashed: per segment)'
        return title, Normalize(0, max(initial_max, 1.15 * max(finite_limits, default=0.)))

    qb_label, qb_norm = geometry_cutoff('svd_max_Q_B', 'Error coefficient', 4.)
    gain_label, gain_norm = geometry_cutoff('svd_max_noise_gain_squared', 'Noise PSD gain', 10.)
    panels = [
        ('theta_k', r'$\theta_{\mathrm{k}}$ (FAC)', r'Axis angle $[\mathrm{deg}]$', Normalize(0, 180), 'twilight', None),
        ('svd_anisotropy', r'$A_{\mathrm{B}}$', anisotropy_label, Normalize(0, 1), 'viridis', min_anisotropy),
        ('theta_ks', r'$\theta_{\mathrm{ks}}$', r'Angle to DSI-$z$ $[\mathrm{deg}]$', Normalize(0, 90), 'cividis', None),
        ('Q_B', r'$Q_{\mathrm{B}}$', qb_label, qb_norm, 'magma', 'svd_max_Q_B'),
        ('G_E2', r'$G_{\mathrm{E}}^2$', gain_label, gain_norm, 'magma', 'svd_max_noise_gain_squared'),
    ]
    for ax, (name, title, unit, norm, cmap, contour) in zip(axes[1:], panels):
        bar = _color_panel(ax, segments, name, title, unit, norm, cmap, contour=contour,
                           extend='max' if name in ('Q_B', 'G_E2') else 'neither')
        if name == 'theta_k':
            bar.set_ticks([0, 45, 90, 135, 180])
        elif name == 'Q_B' and norm.vmax == 4.:
            bar.set_ticks([0, 1, 2, 3, 4])
        elif name == 'G_E2' and norm.vmax == 10.:
            bar.set_ticks([0, 2, 4, 6, 8, 10])
    status_labels = ['COI / gap', 'Axis undefined', 'Rejected', 'Accepted']
    status_colors = ['0.91', '#8177a7', '#d98228', '#207d57']
    _color_panel(axes[-1], segments, 'quality_state', 'Quality selection', '',
                 BoundaryNorm(np.arange(5) - 0.5, 4), ListedColormap(status_colors), labels=status_labels)
    return fig


def save_fac_svd_comparison(paths, t_start, t_end, out_dir, *, max_time_points=2500,
                            coherence_min=0.5, kinds=('cwt', 'xwt', 'poynting'),
                            plot_geometry=True, plot_main_pair=True, min_anisotropy=None,
                            alfven_speed_ms=None, magnetic_noise_floor=MAGNETIC_NOISE_FLOOR_NT2_HZ,
                            overview_only=False):
    """Write spectral views. The noise floor is in nT²/Hz or None to disable."""
    magnetic_noise_floor = validate_magnetic_noise_floor(magnetic_noise_floor)
    if not kinds and not plot_geometry and not plot_main_pair:
        return []
    if plot_main_pair:
        if alfven_speed_ms is None or alfven_speed_ms.dims != ('time',):
            raise ValueError('The main-pair plot requires an Alfvén speed time series in m/s.')
        alfven_speed_ms = alfven_speed_ms.sortby('time').drop_duplicates('time')
    start, end = np.datetime64(t_start, 'ns'), np.datetime64(t_end, 'ns')
    step = np.timedelta64(5, 'm')
    windows = [(time, min(time + step, end)) for time in np.arange(start, end, step)]
    if overview_only:
        windows = [(start, end)]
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
                                Path(out_dir) if overview_only else Path(out_dir) / 'geometry',
                                '05_svd_quality.png' if overview_only else f'geometry_{stamp}.png'))
        if plot_main_pair:
            output.append(_save(_main_pair_figure(segments, window, frequency_range, coherence_min,
                                                  alfven_speed_ms, min_anisotropy=min_anisotropy,
                                                  magnetic_noise_floor=magnetic_noise_floor),
                                Path(out_dir) if overview_only else Path(out_dir) / 'main_pair',
                                '04_wavelet_spectrogram.png' if overview_only else f"Ex_prime_By_prime_{stamp}.png"))
    return [path for path in output if path is not None]


def save_cached_wavelet_views(paths, t_start, t_end, overview_dir, diagnostic_dir, *,
                              alfven_speed_ms, coherence_min, min_anisotropy, magnetic_noise_floor,
                              max_time_points, overview_output, comparison_output):
    """Plot the saved SVD main pair and its fixed-FAC counterpart without smoothing or refitting."""
    overview = any(overview_output.get(key, False) for key in ('save', 'show'))
    compare = any(comparison_output.get(key, False) for key in ('save', 'show'))
    if not (overview or compare):
        return []
    start, end = np.datetime64(t_start, 'ns'), np.datetime64(t_end, 'ns')
    minimum = validate_magnetic_noise_floor(magnetic_noise_floor)
    fixed = ('E64_fac_x_cwt', 'B64_fac_y_cwt', 'EB64_ratio_exby',
             'EB64_wco_exby', 'EB64_phase_exby', 'EB64_Spara_exby')
    primed = ('PSD_Ex_prime', 'PSD_By_prime', 'EB_ratio_primed',
              'EB_coherence_primed', 'EB_phase_primed', 'Spara_Ex_prime_By_prime')
    aliases = dict(zip(primed[2:], ('svd_ratio_xy', 'svd_coherence_xy', 'svd_phase_xy', 'svd_flux_xy')))
    parts = []
    for path in paths:
        with xr.open_dataset(path) as source:
            times = source.get_index('time')
            start_index, end_index = times.searchsorted([start, end])
            if start_index >= end_index:
                continue
            stride = max(1, int(np.ceil((end_index-start_index) / max_time_points)))
            ii = np.union1d(np.arange(start_index, end_index, stride), [end_index-1])
            angle = 'theta_k' if 'theta_k' in source else 'svd_phi_k'
            masks = ['svd_direction_valid', 'svd_valid_mask', 'svd_anisotropy']
            geometry = [*GEOMETRY, angle] if overview else []
            fields = sorted(set([*primed, *(fixed if compare else ()), *masks, *geometry]))
            data = source[fields].isel(time=ii).load()
            available = np.ones(data.PSD_Ex_prime.shape, dtype=bool)
            if overview:
                # Match the finite-coefficient support used for the quality map.
                for name in FIELDS:
                    for part in ('real', 'imag'):
                        available &= np.isfinite(source[f'{name}_coef_{part}'].isel(time=ii).values)
        if overview and angle != 'theta_k':
            data = data.rename({angle: 'theta_k'})
        data = data.rename(aliases)
        # Plot-time correction only: never modify the on-disk CWT cache.
        data['svd_ratio_xy'] = _eb_ratio_kms(data.PSD_Ex_prime, data.PSD_By_prime)
        if compare:
            data['EB64_ratio_exby'] = _eb_ratio_kms(data.E64_fac_x_cwt, data.B64_fac_y_cwt)
        candidate = data.svd_valid_mask & available
        if min_anisotropy is not None:
            candidate &= data.svd_anisotropy >= min_anisotropy
        data['plot_svd_valid'] = candidate
        data['quality_state'] = xr.where(candidate, 3, xr.where(available & data.svd_direction_valid, 2, available))
        parts.append(data)
    if not parts:
        return []

    lower = min(float(part.freq.min()) for part in parts)
    upper = max(float(part.freq.max()) for part in parts)
    limits = (lower, upper) if lower < upper else (lower*.99, upper*1.01)
    window, output = (start, end), []
    if overview:
        speed = alfven_speed_ms.sortby('time').drop_duplicates('time')
        with figure_output(**overview_output):
            output.append(_save(_geometry_figure(parts, window, limits, min_anisotropy),
                                Path(overview_dir), '05_svd_quality.png'))
            output.append(_save(_main_pair_figure(parts, window, limits, coherence_min, speed,
                                                  min_anisotropy, magnetic_noise_floor=minimum),
                                Path(overview_dir), '04_wavelet_spectrogram.png'))
    if compare:
        with figure_output(**comparison_output):
            output.append(_save(_cached_frame_comparison(parts, window, limits, fixed, primed, aliases,
                                                          coherence_min, minimum),
                                Path(diagnostic_dir), 'fixed_fac_svd_main_pair.png'))
    return [path for path in output if path is not None]


def _cached_frame_comparison(parts, window, limits, fixed, primed, aliases, coherence_min, floor):
    fig, axes = plt.subplots(6, 2, figsize=(17, 16), sharex=True, sharey='row', layout='constrained')
    first, last = map(np.datetime_as_string, window)
    fig.suptitle(f'Saved fixed-FAC and SVD main pairs\n{first[:19]} – {last[:19]} UTC', bbox=CAPTION_BOX)
    for col, fields in enumerate((fixed, tuple(aliases.get(name, name) for name in primed))):
        mark = "'" if col else ''
        electric, magnetic, ratio, coherence, phase, flux = fields
        panels = [
            (electric, rf'$P_{{E_{{x{mark}}}}}$', E_PSD_UNITS, LogNorm(1e-6, 1e3), FIELD_CMAPS['electric'], None),
            (magnetic, rf'$P_{{B_{{y{mark}}}}}$', _magnetic_psd_label(floor), LogNorm(1e-6, 1e3),
             FIELD_CMAPS['magnetic'], floor),
            (ratio, rf'$E_{{x{mark}}}/B_{{y{mark}}}$', r'$[\mathrm{km\,s^{-1}}]$', LogNorm(1, 1e5), 'viridis', None),
            (coherence, r'$R^2$', f'Dashed: {coherence_min:g}', Normalize(0, 1), 'viridis', coherence_min),
            (phase, r'$|\Delta\phi_{\mathrm{EB}}|$', r'$[\mathrm{deg}]$', Normalize(0, 180), 'Spectral', None),
            (flux, rf"$S_\parallel^{{x{mark}y{mark}}}$", FLUX_PSD_UNITS,
             SymLogNorm(1e-6, vmin=-1e-1, vmax=1e-1), FIELD_CMAPS['poynting'], None),
        ]
        display = [part.assign({ratio: _eb_ratio_kms(part[electric], part[magnetic]),
                                phase: abs(part[phase]), flux: 1e3*part[flux]}) for part in parts]
        for ax, (name, label, unit, norm, cmap, contour) in zip(axes[:, col], panels):
            bar = _color_panel(ax, display, name, label, unit, norm, cmap, mask_svd=bool(col), contour=contour)
            if name == flux:
                bar.set_ticks(FLUX_TICKS)
            ax.set(xlim=window, ylim=limits)
            _grid(ax)
        axes[0, col].set_title('SVD axes' if col else 'Fixed FAC')
        axes[-1, col].set_title('Smoothed stored flux' if col else 'Unsmoothed stored flux')
        locator = mdates.AutoDateLocator(minticks=4, maxticks=7, tz='UTC')
        axes[-1, col].xaxis.set_major_locator(locator)
        axes[-1, col].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz='UTC'))
        axes[-1, col].set_xlabel('UTC')
    return fig

"""Draw observation context from existing Arase arrays without refitting the event."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LogNorm
from scipy.constants import electron_mass, elementary_charge, epsilon_0

from .arase_daw_plots import STYLE, _time_axis
from .kaw_wavelet_plots import CAPTION_BOX, E_PSD_UNITS, FIELD_CMAPS, FIELD_COLORS, _cell_edges, _grid, _save

DENSITY = r'$[\mathrm{cm}^{-3}]$'
SPEED = r'$[\mathrm{km\,s^{-1}}]$'
AXIS_COLORS = ('tab:blue', 'tab:orange', 'tab:brown')


def _caption(fig, title, start, end):
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    stop = f'{last:%H:%M:%S}' if first.date() == last.date() else f'{last:%Y-%m-%d %H:%M:%S}'
    fig.suptitle(f'{title}\n{first:%Y-%m-%d %H:%M:%S} – {stop} UTC', bbox=CAPTION_BOX)


def _event_axis(ax, start, end, *, seconds=False):
    _time_axis(ax, start, end, seconds=seconds)
    _grid(ax)


def _plot_native(ax, values, start, end, *, color, label=None, max_points=12000):
    data = values.sel(time=slice(start, end))
    time = data.time.values
    signal = np.asarray(data.values, dtype=float)
    if not time.size:
        return
    # Split timestamp gaps before thinning. Preserve the extrema and the start
    # of each solid trace rather than selecting one arbitrary CWT cadence.
    dt = np.diff(time) / np.timedelta64(1, 's')
    positive = dt[dt > 0]
    breaks = np.flatnonzero(dt > 3 * np.median(positive)) + 1 if positive.size else []
    finite = np.flatnonzero(np.isfinite(signal))
    edges = np.union1d(breaks, finite[1:][np.diff(finite) > 1]).astype(int)
    stride = max(1, int(np.ceil(len(time) / max_points * 2))) if len(time) > max_points else 1
    for idx in np.split(np.arange(len(time)), edges):
        idx = idx[np.isfinite(signal[idx])]
        if not idx.size:
            continue
        if stride > 1:
            complete = len(idx) // stride * stride
            blocks = idx[:complete].reshape(-1, stride)
            rows = np.arange(len(blocks))
            high = blocks[rows, np.argmax(signal[blocks], axis=1)]
            low = blocks[rows, np.argmin(signal[blocks], axis=1)]
            idx = np.unique(np.r_[idx[0], high, low, idx[complete:], idx[-1]])
        ax.plot(time[idx], signal[idx], lw=.8, color=color, label=label, marker='.' if len(idx) < 5 else None)
        label = None


def plot_eb_waveforms(segments, coordinate, t0, t1):
    """Original six-panel native waveforms, without subtracting B0."""
    if coordinate not in ('dsi', 'fac'):
        raise ValueError("coordinate must be 'dsi' or 'fac'")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(6, 1, figsize=(14, 12), sharex=True, layout='constrained')
        for ax, (field, component) in zip(axes, [(f, c) for f in ('E', 'B') for c in 'xyz']):
            variable = f'{field}64_{coordinate}_{component}'
            for segment in segments:
                window = segment.sel(time=slice(t0, t1)).sortby('time')
                times = window.time.values
                # Preserve every native sample, and do not bridge a >63 ms gap.
                breaks = np.flatnonzero(np.diff(times) > np.timedelta64(63, 'ms')) + 1
                for idx in np.split(np.arange(times.size), breaks):
                    if idx.size:
                        ax.plot(times[idx], window[variable].values[idx], lw=0.7, color='black')
            unit = r'\mathrm{mV\,m^{-1}}' if field == 'E' else r'\mathrm{nT}'
            ax.set_ylabel(rf'${field}_{component}$ ({coordinate.upper()})' '\n' rf'$[{unit}]$')
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
            ax.grid(True, which='both', alpha=0.3)
            ax.minorticks_on()
        axes[-1].set_xlim(t0, t1)
        locator = mdates.AutoDateLocator(minticks=4, maxticks=8, tz='UTC')
        axes[-1].xaxis.set_major_locator(locator)
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz='UTC'))
        axes[-1].set_xlabel('Time [UTC]')
        first = np.datetime_as_string(np.datetime64(t0), unit='ms')
        last = np.datetime_as_string(np.datetime64(t1), unit='ms')
        fig.suptitle(f'Arase E/B waveforms | {coordinate.upper()} | {first} – {last} UTC')
        return fig


def save_waveforms(frames, start, end, directory, *, full=True, every_minute=False):
    """Save/display DSI and FAC separately; minute windows start at analysis start."""
    start, end = np.datetime64(start, 'ns'), np.datetime64(end, 'ns')
    windows = [('full', start, end)] if full else []
    if every_minute:
        for first in np.arange(start, end, np.timedelta64(60, 's')):
            windows.append(('1min', first, min(first + np.timedelta64(60, 's'), end)))
    paths = []
    for coordinate, segments in frames.items():
        for kind, t0, t1 in windows:
            fig = plot_eb_waveforms(segments, coordinate, t0, t1)
            stamp = np.datetime_as_string(t0, unit='ms').replace(':', '').replace('-', '')
            paths.append(_save(fig, Path(directory), f'EB_{coordinate}_{kind}_{stamp}.png'))
    return paths


def save_ion_composition(densities, effective_mass, proton_mass, start, end, directory):
    labels = (r'$n_{\mathrm{H}^{+}}$', r'$n_{\mathrm{He}^{+}}$', r'$n_{\mathrm{O}^{+}}$', r'$n_{\mathrm{i}}$')
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, layout='constrained')
        _caption(fig, 'Arase LEP-i partial moments | ion composition', start, end)
        for values, label, color in zip(densities, labels, (*AXIS_COLORS, '0.25')):
            _plot_native(axes[0], values.where(values > 0), start, end, color=color, label=label)
        if axes[0].lines:
            axes[0].set_yscale('log')
            axes[0].legend(loc='best', ncol=4)
        axes[0].set_ylabel(f'Number density {DENSITY}')
        _plot_native(axes[1], effective_mass/proton_mass, start, end, color='0.25')
        axes[1].set_ylabel(r'$m_{\mathrm{i}}/m_{\mathrm{p}}$')
        for ax in axes:
            _event_axis(ax, start, end)
        axes[-1].set_xlabel('UTC')
        return _save(fig, Path(directory), '02_ion_composition.png')


def save_hfa_context(spectrum, background, hfa_density, lep_density, start, end, directory, *,
                     frequency_khz=(5., 50.)):
    """Compare native HFA spectra and L3 accepted densities with LEP-e partial density."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, layout='constrained')
        _caption(fig, 'Arase PWE/HFA | spectra and electron density', start, end)
        ax = axes[0]
        if spectrum is not None:
            spectrum = spectrum.sortby('time').drop_duplicates('time').sel(time=slice(start, end))
            freq = spectrum.spec_bins.values
            valid = np.isfinite(freq) & (freq > 0)
            order = np.flatnonzero(valid)[np.argsort(freq[valid])]
            freq = freq[order]
            if spectrum.sizes['time'] and freq.size:
                freq_dim = spectrum.spec_bins.dims[0]
                power = spectrum.isel({freq_dim: order}).transpose(freq_dim, 'time').values
                if np.any(np.isfinite(power) & (power > 0)):
                    times = mdates.date2num(spectrum.time.values)
                    edges = _cell_edges(times, half_width=4/86400)
                    mesh = ax.pcolormesh(edges, _cell_edges(freq, logarithmic=True),
                                         np.ma.masked_invalid(np.where(power > 0, power, np.nan)),
                                         norm=LogNorm(1e-8, 1e-4), cmap=FIELD_CMAPS['electric'],
                                         rasterized=True)
                    fig.colorbar(mesh, ax=ax, label=E_PSD_UNITS)
        if not ax.collections:
            ax.text(.5, .5, 'No usable HFA L2 spectrum', transform=ax.transAxes, ha='center', bbox=CAPTION_BOX)
        # This is an overlay on the measured spectrum, using the native density
        # and background as in the original HFA plot.
        b0 = background.sel(time=slice(start, end))
        density = hfa_density.sortby('time').drop_duplicates('time').interp(time=b0.time)
        f_ce = elementary_charge * b0 * 1e-9 / (2*np.pi*electron_mass*1e3)
        f_pe = np.sqrt(density.where(density > 0)*1e6*elementary_charge**2/(epsilon_0*electron_mass))/(2*np.pi*1e3)
        for series, name, style in ((np.hypot(f_ce, f_pe), r'$f_{\mathrm{UHR}}$', '-'),
                                    (f_pe, r'$f_{\mathrm{pe}}$', '--'), (f_ce, r'$f_{\mathrm{ce}}$', ':')):
            if ((series >= frequency_khz[0]) & (series <= frequency_khz[1])).any():
                ax.plot(series.time, series, color='0.18', ls=style, label=name)
        if ax.lines:
            ax.legend(loc='upper right', ncol=3)
        ax.set(yscale='log', ylim=frequency_khz, ylabel=r'HFA frequency $[\mathrm{kHz}]$')

        for series, name, color in ((hfa_density, 'HFA L3 (quality accepted)', FIELD_COLORS['electric']),
                                    (lep_density, 'LEP-e partial moment', '0.3')):
            _plot_native(axes[1], series.where(series > 0), start, end, color=color, label=name)
        if axes[1].lines:
            axes[1].set_yscale('log')
            axes[1].legend(loc='upper right', ncol=2)
        else:
            axes[1].text(.5, .5, 'No valid electron density', transform=axes[1].transAxes,
                         ha='center', bbox=CAPTION_BOX)
        axes[1].set_ylabel(r'$n_{\mathrm{e}}$ '+DENSITY)
        axes[1].set_xlabel('UTC')
        for panel in axes:
            _event_axis(panel, start, end)
        return _save(fig, Path(directory), '02_hfa_context.png')


def save_velocity_frames(spacecraft, ions, relative, start, end, directory):
    """One panel per vector and available coordinate frame."""
    series = [(label, frame, vector) for label, group in (
        (r'$\mathbf{V}_{\mathrm{sc}}$', spacecraft), (r'$\mathbf{V}_{\mathrm{i}}$', ions),
        (r'$\mathbf{V}_{\mathrm{sys}}$', relative),
    ) for frame, vector in group.items()]
    if not series:
        return None
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots((len(series)+1)//2, 2, figsize=(16, 10), sharex=True, squeeze=False,
                                 layout='constrained')
        _caption(fig, 'Arase velocity comparison by frame', start, end)
        for ax, (label, frame, vector) in zip(axes.flat, series):
            dim = next(d for d in vector.dims if d != 'time')
            for i, (coord, color) in enumerate(zip('xyz', AXIS_COLORS)):
                _plot_native(ax, vector.isel({dim: i}, drop=True)*1e-3, start, end,
                             color=color, label=rf'${coord}$')
            ax.set_ylabel(f'{label} ({frame})\n{SPEED}')
            _event_axis(ax, start, end)
            if ax.lines:
                ax.legend(loc='upper right', ncol=3)
        for ax in axes.flat[len(series):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel('UTC')
        return _save(fig, Path(directory), 'velocity_frames.png')


def _aligned_fac_unit_vectors_dsi(fac_x_dsi, fac_y_dsi, fac_z_dsi):
    """入力基底は変更せず、角度計算用に正規化・時刻整合・正規直交性を確認する。"""
    axes = [a.transpose('time', 'dsi_component').sel(dsi_component=['x', 'y', 'z'])
            for a in (fac_x_dsi, fac_y_dsi, fac_z_dsi)]
    axes = xr.align(*axes, join='exact')
    times = axes[0].time.values.astype('datetime64[ns]')
    if times.size == 0 or np.isnat(times).any() or np.any(np.diff(times) <= np.timedelta64(0, 'ns')):
        raise ValueError('FAC時刻は空でなく、NaTを含まず単調増加である必要がある。')
    raw = np.stack([np.asarray(a.values, dtype=np.float64) for a in axes], axis=1)
    norms = np.linalg.norm(raw, axis=2)
    finite = np.isfinite(raw).all(axis=(1, 2)) & np.isfinite(norms).all(axis=1) & (norms > 0).all(axis=1)
    unit = np.full_like(raw, np.nan)
    unit[finite] = raw[finite] / norms[finite, :, None]
    valid = np.zeros(times.size, dtype=bool)
    # 正規化後も非直交・左手系である入力から方向角を作らない。
    if finite.any():
        gram = unit[finite] @ np.swapaxes(unit[finite], 1, 2)
        valid[finite] = (np.max(np.abs(gram - np.eye(3)), axis=(1, 2)) <= 1e-6)
        valid[finite] &= np.linalg.det(unit[finite]) > 0
    unit[~valid] = np.nan
    return unit, valid, times


def make_fac_orientation_angles_dsi(fac_x_dsi, fac_y_dsi, fac_z_dsi, singularity_tol=1e-10):
    """FAC3軸から仰角θ、最小回転後の方位角ξ、補助基底での投影方向ζを求める。"""
    if not np.isfinite(singularity_tol) or not 0 < singularity_tol < 1:
        raise ValueError('singularity_tolは0より大きく1未満を指定する。')
    unit, valid, times = _aligned_fac_unit_vectors_dsi(fac_x_dsi, fac_y_dsi, fac_z_dsi)
    x, y, z = unit[:, 0], unit[:, 1], unit[:, 2]
    theta = np.rad2deg(np.arcsin(np.clip(z[:, 2], -1., 1.)))
    xi_y, xi_x = x[:, 1] - y[:, 0], x[:, 0] + y[:, 1]
    xi_norm = np.hypot(xi_y, xi_x)
    zeta_norm = np.hypot(x[:, 2], y[:, 2])
    xi_singular = valid & (xi_norm <= singularity_tol)
    zeta_singular = valid & (zeta_norm <= singularity_tol)
    xi_defined = valid & (xi_norm > singularity_tol)
    zeta_defined = valid & (zeta_norm > singularity_tol)
    xi = np.full(theta.shape, np.nan)
    zeta = np.full(theta.shape, np.nan)
    xi[xi_defined] = np.rad2deg(np.arctan2(xi_y[xi_defined], xi_x[xi_defined])) % 360.
    zeta[zeta_defined] = np.rad2deg(np.arctan2(-y[zeta_defined, 2], -x[zeta_defined, 2])) % 360.
    # 微小な負角の丸めで上端になった場合も[0, 360)に収める。
    xi[xi >= 360.] = 0.
    zeta[zeta >= 360.] = 0.
    angles = xr.Dataset(
        {'theta_deg': ('time', theta), 'xi_deg': ('time', xi), 'zeta_deg': ('time', zeta)},
        coords={
            'time': times,
            # 診断用座標。点線補間で通常欠損と幾何学的特異点を区別する。
            'basis_valid': ('time', valid),
            'xi_singular': ('time', xi_singular),
            'zeta_singular': ('time', zeta_singular),
        },
        attrs={
            'coordinate_system': 'DSI',
            'definition_id': 'dsi_fac_minimal_rotation_xi_zeta_0_360_v3',
            'definition': 'theta=asin(z_Z); xi=atan2(x_Y-y_X,x_X+y_Y); zeta=atan2(-y_Z,-x_Z)',
            'periodic_angle_mapping': 'rad2deg(angle_rad) % 360',
            'singularity_tol': singularity_tol,
            'basis_orthogonality_atol': 1e-6,
        },
    )
    angles.theta_deg.attrs = {
        'units': 'degree', 'valid_range': [-90., 90.],
        'description': 'Signed elevation of FAC-Z above DSI XY plane; positive toward +Z',
    }
    angles.xi_deg.attrs = {
        'units': 'degree', 'valid_range': [0., 360.], 'upper_bound_exclusive': True,
        'description': 'Azimuth of FAC-X after the minimal rotation aligning FAC-Z with DSI +Z',
    }
    angles.zeta_deg.attrs = {
        'units': 'degree', 'valid_range': [0., 360.], 'upper_bound_exclusive': True,
        'description': 'Horizontal projection direction of FAC-Z in the auxiliary basis defined by xi',
    }
    angles.basis_valid.attrs['description'] = 'Finite, nonzero, right-handed orthonormal FAC basis after normalization'
    angles.xi_singular.attrs['description'] = 'Valid basis with hypot(x_Y-y_X,x_X+y_Y) <= singularity_tol'
    angles.zeta_singular.attrs['description'] = 'Valid basis with hypot(x_Z,y_Z) <= singularity_tol'
    return angles


def validate_fac_orientation_reconstruction_dsi(fac_x_dsi, fac_y_dsi, fac_z_dsi, angles, atol=1e-6):
    """3角度から再構成して基底・旧θ・特異点ノルムの恒等式を検証する。"""
    if angles.attrs.get('definition_id') != 'dsi_fac_minimal_rotation_xi_zeta_0_360_v3':
        raise ValueError('方向角の定義が旧版。角度計算セルを再実行する。')
    unit, valid, times = _aligned_fac_unit_vectors_dsi(fac_x_dsi, fac_y_dsi, fac_z_dsi)
    if not np.array_equal(angles.time.values, times):
        raise ValueError('検証対象のFACと方向角の時刻が一致しない。')
    theta_old = np.rad2deg(np.arcsin(np.clip(unit[:, 2, 2], -1., 1.)))
    np.testing.assert_allclose(angles.theta_deg.values[valid], theta_old[valid], atol=0, rtol=0)
    joint = valid & np.isfinite(angles.to_array().transpose('time', 'variable').values).all(axis=1)
    report = {'n_basis_valid': int(valid.sum()), 'n_reconstructed': int(joint.sum()),
              'n_xi_singular': int(angles.xi_singular.sum()),
              'n_zeta_singular': int(angles.zeta_singular.sum()),
              'theta_old_max_abs_error_deg': 0. if valid.any() else None,
              'max_abs_component_error': None}
    if valid.any():
        xi_norm = np.hypot(unit[valid, 0, 1] - unit[valid, 1, 0], unit[valid, 0, 0] + unit[valid, 1, 1])
        zeta_norm = np.hypot(unit[valid, 0, 2], unit[valid, 1, 2])
        theta_valid = np.deg2rad(angles.theta_deg.values[valid])
        np.testing.assert_allclose(xi_norm, 1 + np.sin(theta_valid), atol=atol, rtol=0)
        np.testing.assert_allclose(zeta_norm, np.cos(theta_valid), atol=atol, rtol=0)
    if joint.any():
        theta, xi, zeta = [np.deg2rad(angles[key].values[joint]) for key in ('theta_deg', 'xi_deg', 'zeta_deg')]
        zero = np.zeros_like(xi)
        x0 = np.stack([np.cos(xi), np.sin(xi), zero], axis=1)
        y0 = np.stack([-np.sin(xi), np.cos(xi), zero], axis=1)
        Z = np.array([0., 0., 1.])
        h = np.cos(zeta)[:, None] * x0 + np.sin(zeta)[:, None] * y0
        z_reconstructed = np.cos(theta)[:, None] * h + np.sin(theta)[:, None] * Z
        x_reconstructed = x0 + ((np.sin(theta) - 1) * np.cos(zeta))[:, None] * h - (np.cos(theta) * np.cos(zeta))[:, None] * Z
        y_reconstructed = y0 + ((np.sin(theta) - 1) * np.sin(zeta))[:, None] * h - (np.cos(theta) * np.sin(zeta))[:, None] * Z
        errors = []
        for index, reconstructed in enumerate((x_reconstructed, y_reconstructed, z_reconstructed)):
            expected = unit[joint, index]
            np.testing.assert_allclose(reconstructed, expected, atol=atol, rtol=0)
            errors.append(float(np.max(np.abs(reconstructed - expected))))
        report['max_abs_component_error'] = max(errors)
    # 全時刻が特異点でも他のパネルを妨げず、スキップ件数を報告する。
    return report


def fac_orientation_angle_limits_dsi(angles, time_start, time_end, padding_fraction=0.05, min_padding_deg=0.5):
    """区間内の有限値から全フレーム共通の範囲を作る。全不定の角度は物理範囲を使う。"""
    if angles.attrs.get('definition_id') != 'dsi_fac_minimal_rotation_xi_zeta_0_360_v3':
        raise ValueError('方向角の定義が旧版。角度計算セルを再実行する。')
    if not np.isfinite(padding_fraction) or not np.isfinite(min_padding_deg) or padding_fraction < 0 or min_padding_deg <= 0:
        raise ValueError('余白率は非負の有限値、最小余白は正の有限値にする。')
    selected = angles.sel(time=slice(time_start, time_end))
    if selected.sizes['time'] == 0:
        raise ValueError('指定時間範囲に方向角の時刻がない。')
    limits = {}
    for key, physical_range in (('theta_deg', (-90., 90.)), ('xi_deg', (0., 360.)), ('zeta_deg', (0., 360.))):
        values = selected[key].values
        values = values[np.isfinite(values)]
        if values.size == 0:
            limits[key] = physical_range
            continue
        low, high = float(values.min()), float(values.max())
        pad = max((high - low) * padding_fraction, min_padding_deg)
        limits[key] = (max(physical_range[0], low - pad), min(physical_range[1], high + pad))
    return limits


def setup_polar_ax(ax, horizontal, vertical):
    ax.set_title(f'DSI ({horizontal}, {vertical}) plane')
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    ax.set_thetagrids(np.arange(0, 360, 45))
    minor_deg = np.arange(0, 360, 15)
    ax.set_xticks(np.deg2rad(minor_deg[minor_deg % 45 != 0]), minor=True)
    ax.tick_params(axis='x', which='minor', labelbottom=False)
    ax.set_ylim(0, 1.05)
    ax.set_rticks([0.25, 0.5, 0.75, 1.0])
    ax.set_rlabel_position(135)
    ax.grid(True, which='major')
    ax.xaxis.grid(True, which='minor', linestyle=':', linewidth=0.6, alpha=0.6)


def cart_to_polar(u, v):
    return np.arctan2(v, u), np.hypot(u, v)


def plot_polar_vector(ax, u, v, color, label):
    theta, r = cart_to_polar(u, v)
    ax.plot([theta, theta], [0, r], color=color, lw=2, label=label)
    ax.plot(theta, r, 'o', color=color, ms=5)


def setup_ax(ax, horizontal, vertical):
    ax.axhline(0, color='k', linewidth=0.5)
    ax.axvline(0, color='k', linewidth=0.5)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlabel(f'DSI-{horizontal}')
    ax.set_ylabel(f'DSI-{vertical}')
    ax.minorticks_on()
    ax.grid(True, which='both', alpha=0.3)
    ax.set_title(f'DSI ({horizontal}, {vertical}) plane')


def angle_line_with_breaks(times, values, wrapped=False):
    """方位角の境界と時間欠損にNaNを挿入し、両側の有効点を保持する。"""
    times = np.asarray(times).astype('datetime64[ns]')
    values = np.asarray(values, dtype=float)
    if times.size < 2:
        return times, values
    dt = np.diff(times) / np.timedelta64(1, 's')
    breaks = dt > 3 * np.median(dt)
    if wrapped:
        breaks |= np.abs(np.diff(values)) > 180.
    indices = np.flatnonzero(breaks) + 1
    return np.insert(times, indices, times[indices]), np.insert(values, indices, np.nan)


def add_orientation_time_series(fig, gridspec, snapshot_time, angles, time_range=None, angle_limits=None):
    """DSI基準のθ・ξ・ζを、固定した周期範囲と共有時間軸で描く。"""
    if angles.attrs.get('definition_id') != 'dsi_fac_minimal_rotation_xi_zeta_0_360_v3':
        raise ValueError('方向角の定義が旧版。DSIのFAC3軸から方向角を再計算する。')
    if any(key not in angles for key in ('theta_deg', 'xi_deg', 'zeta_deg')):
        raise ValueError('θ・ξ・ζを含むDatasetが必要。')
    if time_range is not None:
        angles = angles.sel(time=slice(*time_range))
        if angles.sizes['time'] == 0:
            raise ValueError('指定時間範囲に方向角の時刻がない。')
    if angle_limits is None:
        angle_limits = fac_orientation_angle_limits_dsi(angles, angles.time.values[0], angles.time.values[-1])
    if any(key not in angle_limits for key in ('theta_deg', 'xi_deg', 'zeta_deg')):
        raise ValueError('θ・ξ・ζの共通縦軸範囲が必要。')
    ax_theta = fig.add_subplot(gridspec[1, :])
    ax_xi = fig.add_subplot(gridspec[2, :], sharex=ax_theta)
    ax_zeta = fig.add_subplot(gridspec[3, :], sharex=ax_theta)
    for ax, key, color, panel, ylabel in (
        (ax_theta, 'theta_deg', 'tab:blue', '(j)', r'$\theta$ [deg]'),
        (ax_xi, 'xi_deg', 'tab:orange', '(k)', r'$\xi$ [deg]'),
        (ax_zeta, 'zeta_deg', 'tab:purple', '(l)', r'$\zeta$ [deg]'),
    ):
        # ξ・ζはともに0°/360°で線を切り、時間欠損も接続しない。
        t, values = angle_line_with_breaks(angles.time.values, angles[key].values,
                                          wrapped=key in ('xi_deg', 'zeta_deg'))
        ax.plot(t, values, color=color, lw=1.2)
        ax.axvline(snapshot_time, color='red', linestyle='--', lw=1.5)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*angle_limits[key])
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        ax.minorticks_on()
        ax.grid(True, which='both', alpha=0.3)
        ax.text(0.01, 0.96, panel, transform=ax.transAxes, ha='left', va='top', fontweight='bold')
        if not np.isfinite(angles[key].values).any():
            ax.text(0.5, 0.5, 'No defined angles in this interval', transform=ax.transAxes,
                    ha='center', va='center', color='gray', fontsize=11)
    if time_range is not None:
        ax_zeta.set_xlim(*time_range)
    elif angles.sizes['time'] > 1:
        ax_zeta.set_xlim(angles.time.values[0], angles.time.values[-1])
    locator = mdates.AutoDateLocator(minticks=4, maxticks=10, tz='UTC')
    ax_zeta.xaxis.set_major_locator(locator)
    ax_zeta.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz='UTC'))
    for ax in (ax_theta, ax_xi):
        ax.tick_params(axis='x', which='both', labelbottom=False)
        ax.xaxis.get_offset_text().set_visible(False)
    ax_zeta.set_xlabel('Time [UTC]')
    return ax_theta, ax_xi, ax_zeta


def make_fac_dsi_figure(matrix, it, angles, style='polar', time_range=None, angle_limits=None):
    """上段(g)-(i): FAC基底、下の3段(j)-(l): θ・ξ・ζ。"""
    if style not in ('polar', 'cartesian'):
        raise ValueError("styleは'polar'または'cartesian'を指定する。")
    if time_range is None:
        time_range = (matrix.time.values[0], matrix.time.values[-1])
    if angles.attrs.get('definition_id') != 'dsi_fac_minimal_rotation_xi_zeta_0_360_v3':
        raise ValueError('方向角の定義が旧版。DSIのFAC3軸から方向角を再計算する。')
    if not np.array_equal(matrix.time.values, angles.time.values):
        raise ValueError('FAC行列と方向角の時刻が一致しない。')
    vectors = matrix.isel(time=it).transpose('fac_component', 'dsi_component').values
    if not np.isfinite(vectors).all():
        raise ValueError('FAC basis contains invalid values.')
    fig = plt.figure(figsize=(16, 13.3), layout='constrained')
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.08)
    gs = fig.add_gridspec(4, 3, height_ratios=[2.8, 1, 1, 1], hspace=0.10)
    snapshot_time = matrix.time.values[it]
    for col, ((i, j), panel) in enumerate(zip(((0, 1), (0, 2), (1, 2)), ('(g)', '(h)', '(i)'))):
        ax = fig.add_subplot(gs[0, col], projection='polar' if style == 'polar' else None)
        horizontal, vertical = 'XYZ'[i], 'XYZ'[j]
        if style == 'polar':
            setup_polar_ax(ax, horizontal, vertical)
            plot_polar_vector(ax, 1, 0, 'k', f'DSI-{horizontal}')
            plot_polar_vector(ax, 0, 1, 'gray', f'DSI-{vertical}')
            for vector, color, label in zip(vectors, ('r', 'b', 'g'), ('FAC-x', 'FAC-y', 'FAC-z')):
                plot_polar_vector(ax, vector[i], vector[j], color, label)
        else:
            setup_ax(ax, horizontal, vertical)
            for u, v, color, label in ((1, 0, 'k', f'DSI-{horizontal}'), (0, 1, 'gray', f'DSI-{vertical}')):
                ax.quiver(0, 0, u, v, angles='xy', scale_units='xy', scale=1, color=color, label=label)
            for vector, color, label in zip(vectors, ('r', 'b', 'g'), ('FAC-x', 'FAC-y', 'FAC-z')):
                ax.quiver(0, 0, vector[i], vector[j], angles='xy', scale_units='xy', scale=1, color=color, label=label)
        ax.text(-0.08, 1.10, panel, transform=ax.transAxes, ha='left', va='top', fontweight='bold')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=STYLE['legend.fontsize'])
    add_orientation_time_series(fig, gs, snapshot_time, angles, time_range=time_range, angle_limits=angle_limits)
    time_label = np.datetime_as_string(snapshot_time, unit='ms')
    fig.suptitle(f'Arase | FAC unit vectors in DSI | {time_label} UTC', fontsize=max(20, STYLE['font.size']))
    return fig


def select_minute_frames(times, tolerance_sec=None, target_start=None, target_end=None):
    """毎分00秒に最も近いサンプルを選ぶ。戻り値のoffsetは実時刻−00秒（秒）。"""
    times = np.asarray(times).astype('datetime64[ns]')
    if times.ndim != 1 or times.size == 0 or np.isnat(times).any():
        raise ValueError('時刻は空でない1次元配列で、NaTを含まない必要がある。')
    dt_ns = np.diff(times.astype(np.int64))
    if np.any(dt_ns <= 0):
        raise ValueError('時刻は単調増加である必要がある。')
    # 既定許容差はサンプル間隔の中央値。長い欠損区間をまたいで選ばない。
    if tolerance_sec is None:
        tolerance_sec = float(np.median(dt_ns) / 1e9) if dt_ns.size else 0.
    if not np.isfinite(tolerance_sec) or tolerance_sec < 0:
        raise ValueError('tolerance_secは非負の有限値を指定する。')
    first_minute = times[0].astype('datetime64[m]').astype('datetime64[ns]')
    if first_minute < times[0]:
        first_minute += np.timedelta64(1, 'm')
    if target_start is not None:
        first_minute = np.datetime64(target_start, 'ns')
    last_time = times[-1] if target_end is None else np.datetime64(target_end, 'ns')
    if np.isnat(first_minute) or np.isnat(last_time):
        raise ValueError('毎分00秒の選択対象範囲が不正。')
    targets = np.arange(first_minute, last_time + np.timedelta64(1, 'ns'),
                        np.timedelta64(1, 'm'))
    right = np.clip(np.searchsorted(times, targets), 0, times.size - 1)
    left = np.maximum(right - 1, 0)
    # 同距離なら前のサンプルを選ぶ。
    indices = np.where(np.abs(times[left] - targets) <= np.abs(times[right] - targets), left, right)
    offsets = (times[indices] - targets) / np.timedelta64(1, 's')
    keep = np.abs(offsets) <= tolerance_sec
    return targets, indices, offsets, keep, tolerance_sec


def save_fac_basis(matrix, start, end, directory, *, every_minute=True, midpoint=True,
                   style='polar', tolerance_sec=None, angle_limits=None):
    """Save six-panel DSI orientation figures with the original filenames and frame selection."""
    start, end = np.datetime64(start, 'ns'), np.datetime64(end, 'ns')
    sample = matrix.transpose('time', 'dsi_component', 'fac_component').sel(
        dsi_component=list('xyz'), fac_component=list('xyz'), time=slice(start, end))
    times = sample.time.values.astype('datetime64[ns]')
    valid = np.isfinite(sample.values).all(axis=(1, 2))
    points = np.flatnonzero(valid)
    if not points.size:
        print('No valid FAC basis in the analysis interval.')
        return []
    axes = [sample.sel(fac_component=axis, drop=True) for axis in 'xyz']
    angles = make_fac_orientation_angles_dsi(*axes)
    valid &= angles.basis_valid.values
    points = np.flatnonzero(valid)
    if not points.size:
        print('No valid right-handed orthonormal FAC basis in the analysis interval.')
        return []
    validation = validate_fac_orientation_reconstruction_dsi(*axes, angles)
    print(f'FAC orientation validation (DSI): {validation}')
    # 全フレームで同じ区間・同じ縦軸範囲を使う。全不定の角度も描画を続行する。
    if angle_limits is None:
        angle_limits = fac_orientation_angle_limits_dsi(angles, start, end)
    targets = []
    if midpoint:
        center = start + (end - start) // 2
        i = int(points[np.argmin(np.abs(times[points] - center))])
        offset = (times[i] - center) / np.timedelta64(1, 's')
        print(f'Midpoint target: {center} UTC; sample offset: {offset:g} s')
        targets.append(('midpoint', i))
    if every_minute:
        first_minute = np.datetime64(pd.Timestamp(start).ceil('min'), 'ns')
        # Use the original nearest-sample selection with a cadence-based tolerance.
        wanted, indices, offsets, keep, used_tolerance = select_minute_frames(
            times[points], tolerance_sec=tolerance_sec,
            target_start=first_minute, target_end=end,
        )
        print(f'Minute frames: {int(keep.sum())} / {wanted.size} (tolerance {used_tolerance:g} s)')
        targets.extend(('minute', int(i)) for i in points[indices[keep]])
    paths = []
    for kind, i in targets:
        with plt.rc_context(STYLE):
            fig = make_fac_dsi_figure(sample, i, angles, style=style,
                                     time_range=(start, end), angle_limits=angle_limits)
            stamp = np.datetime_as_string(times[i], unit='ms')
            stamp = stamp.replace('-', '').replace(':', '').replace('T', '_').replace('.', '_')
            paths.append(_save(fig, Path(directory), f'fac_in_dsi_{style}_{kind}_{stamp}UTC.png'))
    return paths


def _legacy_parameter_time_axis(ax, start, end):
    """Preserve the legacy UTC time ticks for the basic parameter plots."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    ax.set_xlim(start, end)
    if end - start <= pd.Timedelta(hours=1):
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8, tz='UTC'))
    else:
        ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=20, tz='UTC'))
    fmt = '%H:%M:%S' if end - start < pd.Timedelta(minutes=2) else '%H:%M'
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt, tz='UTC'))
    return fmt


def _legacy_parameter_series(ax, data, start, end, *, color='k', label=None,
                             log=False, lw=1, linestyle='solid'):
    """Plot the supplied product, without additional smoothing or resampling."""
    data = data.sel(time=slice(start, end))
    t = data.time.values
    y = np.asarray(data.values, dtype=float)
    y = np.where(np.isfinite(y) & ((y > 0) if log else True), y, np.nan)
    if not len(t):
        return
    dt = np.diff(t) / np.timedelta64(1, 's')
    positive = dt[np.isfinite(dt) & (dt > 0)]
    breaks = np.flatnonzero(dt > 3*np.median(positive)) + 1 if positive.size else []
    for idx in np.split(np.arange(len(t)), breaks):
        if not idx.size:
            continue
        ax.plot(t[idx], y[idx], c=color, lw=lw, linestyle=linestyle,
                label=label, marker='.' if np.count_nonzero(np.isfinite(y[idx])) == 1 else None)
        label = None


def _legacy_gsm_tick_labels(ax, pos_gsm, fmt):
    """Print UTC and interpolated GSM X/Y/Z at the same tick positions."""
    from matplotlib.ticker import FuncFormatter

    pos = pos_gsm.sortby('time').drop_duplicates('time')
    dim = next(d for d in pos.dims if d != 'time')
    t = mdates.date2num(pos.time.values)
    xyz = np.asarray(pos.transpose('time', dim).values, dtype=float)
    if xyz.shape[1] != 3:
        raise ValueError('Expected three GSM position components')
    unit = str(pos.attrs.get('data_att', {}).get('units', '')).strip().upper()
    if unit and unit not in {'RE', 'R_E'}:
        raise ValueError(f'Expected GSM position in Earth radii, got {unit!r}')
    positive = np.diff(t)
    positive = positive[positive > 0]
    max_gap = 3*np.median(positive) if positive.size else 0.
    tol = 1e-10  # days, for floating-point date conversion only

    def at_tick(x):
        i = int(np.searchsorted(t, x))
        for j in (i, i-1):
            if 0 <= j < len(t) and abs(t[j]-x) <= tol:
                return xyz[j]
        if i == 0 or i == len(t) or t[i]-t[i-1] > max_gap:
            return np.full(3, np.nan)
        return xyz[i-1] + (xyz[i]-xyz[i-1]) * (x-t[i-1])/(t[i]-t[i-1])

    def tick_formatter(x, _):
        vals = at_tick(x)
        return mdates.num2date(x, tz='UTC').strftime(fmt) + '\n' + '\n'.join(
            f'{v:.2f}' if np.isfinite(v) else '—' for v in vals
        )

    ax.xaxis.set_major_formatter(FuncFormatter(tick_formatter))
    # One multiline tick label avoids the alignment problems of two bottom axes.
    ax.tick_params(axis='x', which='major', pad=3)
    ax.annotate(
        'UTC\n' + r'$X_{\mathrm{GSM}}$' + '\n' + r'$Y_{\mathrm{GSM}}$' + '\n' + r'$Z_{\mathrm{GSM}}$',
        xy=(0, 0), xycoords='axes fraction', xytext=(-48, -7),
        textcoords='offset points', ha='right', va='top', annotation_clip=False,
        linespacing=1.2,
    )
    ax.set_xlabel(r'Position in $R_{\mathrm{E}}$')


def save_plasma_parameters(parameter, velocity, pos_gsm, start, end, directory,
                           *, electron_mass_kg=electron_mass, raw=False):
    """Restore the eight-panel pre-wavelet Arase_parameter plot."""
    parameter = parameter.sel(time=slice(start, end))
    velocity = velocity.sel(time=slice(start, end))
    with plt.rc_context({**STYLE, **{key: 25 for key in STYLE},
                         "axes.titlesize": 25, "figure.titlesize": 25}):
        fig, axes = plt.subplots(8, 1, figsize=(11, 24), sharex=True,
                                 gridspec_kw={'hspace': 0})
        panels = [
            ([(parameter.number_density_HFA_cc, 'k', None)], r'$n_{\mathrm{e}}$'+'\n'+DENSITY, True),
            ([(parameter.temp_ion_eV, 'red', r'$T_{\mathrm{i}}$'),
              (parameter.temp_electron_eV, 'blue', r'$T_{\mathrm{e}}$')],
             r'$T_{\mathrm{i}}, T_{\mathrm{e}}$'+'\n'+r'$[\mathrm{eV}]$', True),
            ([(parameter.B_total_nT, 'k', None)], (r'$|\mathbf{B}|$' if raw else r'$B_0$')+'\n'+r'$[\mathrm{nT}]$', False),
            ([(parameter.ion_plasma_beta_HFA, 'k', r'$\beta_{\mathrm{i}}$')],
             r'$\beta_{\mathrm{i}}$', True),
            ([(parameter.electron_plasma_beta_HFA, 'k', r'$\beta_{\mathrm{e}}$')],
             r'$\beta_{\mathrm{e}}$', True),
            ([(velocity.electron_thermal_speed*1e-3, 'blue', None)], r'$v_{\mathrm{th},\mathrm{e}}$'+'\n'+SPEED, False),
            ([(velocity.Alfven_speed_HFA*1e-3, 'k', None)], r'$v_{\mathrm{A}}^{\mathrm{obs}}$'+'\n'+SPEED, False),
            ([(velocity.ion_thermal_speed*1e-3, 'red', None)], r'$v_{\mathrm{th},\mathrm{i}}$'+'\n'+SPEED, False),
        ]
        mass = parameter.ion_mass_kg
        mass_ratio = electron_mass_kg / mass.where(np.isfinite(mass) & (mass > 0))
        ratio_values = np.asarray(mass_ratio.values)
        ratio_values = ratio_values[np.isfinite(ratio_values) & (ratio_values > 0)]
        for i, (ax, (series, ylabel, log)) in enumerate(zip(axes, panels)):
            if log:
                ax.set_yscale('log')
            for data, color, label in series:
                _legacy_parameter_series(ax, data, start, end, color=color, label=label, log=log)
            if i in (3, 4) and ratio_values.size:
                beta = np.asarray(series[0][0].values)
                beta = beta[np.isfinite(beta) & (beta > 0)]
                if not beta.size or beta.min() < 5*ratio_values.max():
                    _legacy_parameter_series(ax, mass_ratio, start, end, color='green',
                                             label=r'$m_{\mathrm{e}}/m_{\mathrm{i}}$', log=True,
                                             lw=2, linestyle='-.')
            ax.set_ylabel(ylabel)
            ax.minorticks_on()
            if log:
                # Narrow log ranges can generate overlapping minor labels at 25 pt.
                # Keep logarithmic scaling and both grids; label at most four
                # major ticks in a narrow displayed interval.
                from matplotlib.ticker import MaxNLocator, FuncFormatter, NullFormatter
                low, high = ax.get_ylim()
                if low > 0 and high / low < 10:
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.3g}'))
                    ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(which='both', alpha=.5)
            if i in (1, 3, 4) and ax.get_legend_handles_labels()[0]:
                ax.legend(ncol=2)
            if i < len(axes)-1:
                ax.tick_params(axis='x', which='both', labelbottom=False)
        axes[0].set_title(f'Arase | {pd.Timestamp(start):%Y-%m-%d} UTC' + (' (unaveraged)' if raw else ''))
        fmt = _legacy_parameter_time_axis(axes[-1], start, end)
        _legacy_gsm_tick_labels(axes[-1], pos_gsm, fmt)
        fig.tight_layout(pad=.7, h_pad=0)
        fig.subplots_adjust(hspace=0)
        return _save(fig, Path(directory), 'Arase_parameter_raw.png' if raw else 'Arase_parameter.png')


def save_characteristic_velocities(velocity, start, end, directory, *, raw=False):
    """Plot characteristic velocities and all three FAC system-flow components."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(7, 1, figsize=(10, 14), sharex=True)
        series = [
            ('Alfven_speed_HFA', r'$v_{\mathrm{A}}^{\mathrm{obs}}$', True),
            ('ion_thermal_speed', r'$v_{\mathrm{th},\mathrm{i}}$', False),
            ('electron_thermal_speed', r'$v_{\mathrm{th},\mathrm{e}}$', False),
            ('ion_acoustic_speed', r'$c_{\mathrm{s}}$', False),
            ('sys_velocity_x', r'$V_{\mathrm{sys},x}$', False),
            ('sys_velocity_y', r'$V_{\mathrm{sys},y}$', False),
            ('sys_velocity_z', r'$V_{\mathrm{sys},z}$', False),
        ]
        for i, (ax, (name, label, log)) in enumerate(zip(axes, series)):
            if log:
                ax.set_yscale('log')
            _legacy_parameter_series(ax, velocity[name]*1e-3, start, end, log=log)
            ax.set_ylabel(label+'\n'+SPEED)
            ax.minorticks_on()
            ax.grid(which='both', alpha=.5)
            if i < len(axes)-1:
                ax.tick_params(axis='x', which='both', labelbottom=False)
        axes[0].set_title(f'Arase | {pd.Timestamp(start):%Y-%m-%d} UTC' + (' (unaveraged)' if raw else ''))
        _legacy_parameter_time_axis(axes[-1], start, end)
        axes[-1].set_xlabel('Time [UTC]')
        fig.tight_layout()
        return _save(fig, Path(directory), 'Arase_velocity_raw.png' if raw else 'Arase_velocity.png')


def _legacy_stack(series, start, end, directory, filename, *, figsize=(10, 10), title=None):
    """Independent black-line panels, using the original layout."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(series), 1, figsize=figsize, sharex=True, squeeze=False)
        axes = axes[:, 0]
        for i, (ax, (data, label, logarithmic)) in enumerate(zip(axes, series)):
            if logarithmic:
                ax.set_yscale('log')
            _legacy_parameter_series(ax, data, start, end, log=logarithmic)
            ax.set_ylabel(label)
            ax.minorticks_on()
            ax.grid(which='both', alpha=.5)
            if i < len(axes)-1:
                ax.tick_params(axis='x', which='both', labelbottom=False)
        if title:
            axes[0].set_title(title)
        _legacy_parameter_time_axis(axes[-1], start, end)
        axes[-1].set_xlabel('Time [UTC]')
        fig.tight_layout()
        return _save(fig, Path(directory), filename)


def save_legacy_velocity_vector(vector, kind, frame, start, end, directory, *, averaged=False):
    """Original three-panel figure, one file per vector and coordinate frame."""
    if kind not in {'sc', 'ion', 'sys'}:
        raise ValueError(f'Unexpected velocity kind {kind}')
    dim = next(d for d in vector.dims if d != 'time')
    if vector.sizes[dim] != 3:
        raise ValueError('Expected three vector components')
    subscript = {'sc': 'sc', 'ion': 'i', 'sys': 'sys'}[kind]
    series = [(vector.isel({dim: i}, drop=True)*1e-3,
               rf'$V_{{\mathrm{{{subscript}}},{coord}}}$ ({frame.upper()})' + '\n' + SPEED,
               False) for i, coord in enumerate('xyz')]
    suffix = '_mean' if averaged else ''
    return _legacy_stack(series, start, end, directory,
                         f'v_{kind}_{frame.lower()}{suffix}.png')


def save_legacy_ion_composition(densities, effective_mass, proton_mass, start, end,
                                directory, *, averaged=False):
    """Original four number-density panels and one effective ion-mass panel."""
    labels = (r'$n_{\mathrm{H}^{+}}$', r'$n_{\mathrm{He}^{+}}$',
              r'$n_{\mathrm{O}^{+}}$', r'$n_{\mathrm{i}}$')
    series = [(data, label+'\n'+DENSITY, True)
              for data, label in zip(densities, labels)]
    series.append((effective_mass/proton_mass, r'$m_{\mathrm{i}}/m_{\mathrm{p}}$', False))
    suffix = '_mean' if averaged else ''
    return _legacy_stack(series, start, end, directory, f'ion_composition_ND{suffix}.png')


def save_ion_density_fractions(fractions, start, end, directory, *, averaged=False):
    """Fractions of the sum of available, positive partial LEP-i species densities."""
    labels = (r'$n_{\mathrm{H}^{+}}/n_{\mathrm{i}}$',
              r'$n_{\mathrm{He}^{+}}/n_{\mathrm{i}}$',
              r'$n_{\mathrm{O}^{+}}/n_{\mathrm{i}}$')
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        for i, (ax, label) in enumerate(zip(axes, labels)):
            data = fractions.isel(species=i, drop=True)
            logarithmic = i > 0
            if logarithmic:
                ax.set_yscale('log')
            _legacy_parameter_series(ax, data, start, end, log=logarithmic)
            ax.set_ylabel(label)
            if logarithmic:
                values = np.asarray(data.sel(time=slice(start, end)).values, dtype=float)
                if not np.any(np.isfinite(values) & (values > 0)):
                    ax.set_ylim(1e-4, 1.)  # Display-only fallback for empty positive data.
                    ax.text(.5, .5, 'No positive fractions', transform=ax.transAxes,
                            ha='center', va='center')
            else:
                ax.ticklabel_format(axis='y', style='plain', useOffset=False)
            ax.minorticks_on()
            ax.grid(which='both', alpha=.5)
            if i < 2:
                ax.tick_params(axis='x', which='both', labelbottom=False)
        _legacy_parameter_time_axis(axes[-1], start, end)
        axes[-1].set_xlabel('Time [UTC]')
        axes[0].set_title('LEP-i partial ion density fractions' + (' (mean densities)' if averaged else ''))
        fig.tight_layout()
        suffix = '_mean' if averaged else ''
        return _save(fig, Path(directory), f'ion_composition_ratio{suffix}.png')


def save_legacy_hfa_spectrum(spectrum, background, hfa_density, start, end, directory,
                             *, frequency_khz=(5., 50.)):
    """Restore the original one-panel turbo HFA spectrum with white UHR curve."""
    if spectrum is None:
        print('HFA L2 spectrum unavailable; no PWE-HFA_spec figure.')
        return None
    spectrum = spectrum.sortby('time').drop_duplicates('time').sel(time=slice(start, end))
    freq = np.asarray(spectrum.spec_bins.values, dtype=float)
    order = np.flatnonzero(np.isfinite(freq) & (freq > 0))
    order = order[np.argsort(freq[order])]
    if not spectrum.sizes['time'] or not order.size:
        print('No HFA L2 samples in analysis interval.')
        return None
    freq = freq[order]
    dim = spectrum.spec_bins.dims[0]
    power = spectrum.isel({dim: order}).transpose('time', dim).values.astype(float)
    power = np.where(np.isfinite(power) & (power > 0), power, np.nan)
    if not np.isfinite(power).any():
        print('No positive HFA spectral power in analysis interval.')
        return None
    time = mdates.date2num(spectrum.time.values)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(12, 5))
        # Preserve the original scales and avoid painting across missing time blocks.
        dt = np.diff(time)
        positive = dt[dt > 0]
        step = np.median(positive) if positive.size else 8/86400
        breaks = np.flatnonzero(dt > 3*step) + 1
        for idx in np.split(np.arange(len(time)), breaks):
            if not idx.size:
                continue
            pcm = ax.pcolormesh(_cell_edges(time[idx], half_width=step/2),
                                _cell_edges(freq, logarithmic=True), power[idx].T,
                                shading='flat', norm=LogNorm(1e-8, 1e-4), cmap='turbo')
        b0 = background.sortby('time').drop_duplicates('time')
        density = hfa_density.sortby('time').drop_duplicates('time').interp(time=b0.time)
        f_ce = elementary_charge*b0*1e-9/(2*np.pi*electron_mass*1e3)
        f_pe = np.sqrt(density.where(density > 0)*1e6*elementary_charge**2 /
                       (epsilon_0*electron_mass))/(2*np.pi*1e3)
        uhr = np.sqrt(f_ce**2 + f_pe**2)
        _legacy_parameter_series(ax, uhr, start, end, color='white', lw=2, log=True)
        ax.set_yscale('log')
        ax.set_ylim(*frequency_khz)
        ax.set_ylabel(r'PWE-HFA $[\mathrm{kHz}]$')
        ax.minorticks_on()
        ax.grid(which='both', alpha=.5)
        _legacy_parameter_time_axis(ax, start, end)
        ax.set_xlabel('Time [UTC]')
        cax = ax.inset_axes([1.01, .05, .02, .9])
        cb = fig.colorbar(pcm, cax=cax)
        cb.minorticks_on()
        cb.set_label(E_PSD_UNITS)
        fig.tight_layout()
        return _save(fig, Path(directory), 'PWE-HFA_spec.png')

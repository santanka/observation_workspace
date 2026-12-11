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


def make_fac_orientation_angles_dsi(fac_z_dsi, singularity_tol=1e-10):
    """FAC-ZのDSI XY平面からの仰角θと、+X→+Yの方位角ξ（degree）。"""
    ez_da = fac_z_dsi.transpose('time', 'dsi_component').sel(dsi_component=['x', 'y', 'z'])
    times = ez_da.time.values.astype('datetime64[ns]')
    if times.size == 0 or np.isnat(times).any() or np.any(np.diff(times) <= np.timedelta64(0, 'ns')):
        raise ValueError('FAC時刻は空でなく、NaTを含まず単調増加である必要がある。')
    if not np.isfinite(singularity_tol) or not 0 < singularity_tol < 1:
        raise ValueError('singularity_tolは0より大きく1未満を指定する。')
    raw = np.asarray(ez_da.values, dtype=np.float64)
    norm = np.linalg.norm(raw, axis=1)
    valid = np.isfinite(raw).all(axis=1) & np.isfinite(norm) & (norm > 0)
    ez = np.full_like(raw, np.nan)
    ez[valid] = raw[valid] / norm[valid, None]
    theta = np.rad2deg(np.arcsin(np.clip(ez[:, 2], -1., 1.)))
    # XY投影が消える場合、仰角は±90°だが方位角は定義できない。
    xi_valid = valid & (np.hypot(ez[:, 0], ez[:, 1]) > singularity_tol)
    xi = np.full(theta.shape, np.nan)
    azimuth_deg = np.rad2deg(np.arctan2(ez[xi_valid, 1], ez[xi_valid, 0]))
    xi[xi_valid] = azimuth_deg % 360.
    angles = xr.Dataset(
        {'theta_deg': ('time', theta), 'xi_deg': ('time', xi)},
        coords={'time': ez_da.time.values},
        attrs={
            'coordinate_system': 'DSI',
            'definition_id': 'dsi_xy_elevation_azimuth_auto_v2',
            'definition': 'theta=asin(e_z.DSI_Z); xi=atan2(e_z.DSI_Y, e_z.DSI_X) degrees mod 360; display branch chosen per analysis window',
            'singularity_tol': singularity_tol,
        },
    )
    angles.theta_deg.attrs = {
        'units': 'degree', 'valid_range': [-90., 90.],
        'description': 'Signed elevation of FAC-Z above DSI XY plane; positive toward +Z',
    }
    angles.xi_deg.attrs = {
        'units': 'degree', 'valid_range': [0., 360.],
        'description': 'Azimuth of FAC-Z projected onto DSI XY plane in [0, 360) degrees; positive from +X toward +Y',
    }
    return angles


def xi_for_plot_window(xi):
    """最大の方位角の空隙に境界を置く。全周を回る場合は連続角に展開する。"""
    values = np.asarray(xi, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError('表示期間に有効な方位角がない。')
    circular = values[finite] % 360.
    ordered = np.unique(circular)
    gaps = np.diff(np.r_[ordered, ordered[0] + 360.])
    gap_index = int(np.argmax(gaps))
    minimum_span = 360. - gaps[gap_index]
    lower = 0.
    if np.ptp(circular) > minimum_span + 1e-8:
        lower = (ordered[gap_index] + gaps[gap_index] / 2.) % 360.
        if lower > 180.:
            lower -= 360.
    displayed = np.full_like(values, np.nan)
    displayed[finite] = (circular - lower) % 360. + lower
    # 周回により単一の360°区間で連続表示できない場合。
    if np.any(np.abs(np.diff(displayed[finite])) > 180.):
        displayed[finite] = np.rad2deg(np.unwrap(np.deg2rad(displayed[finite])))
        return displayed, None
    return displayed, (lower, lower + 360.)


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
    if angles.attrs.get('definition_id') != 'dsi_xy_elevation_azimuth_auto_v2':
        raise ValueError('角度の定義が旧版。DSI XY基準の角度計算セルを再実行する。')
    if time_range is not None:
        angles = angles.sel(time=slice(*time_range))
        if angles.sizes['time'] == 0:
            raise ValueError('指定時間範囲に角度データがない。')
    angles = angles.copy()
    xi_values = angles.xi_deg.values
    xi_display, xi_branch = (xi_for_plot_window(xi_values) if np.isfinite(xi_values).any()
                             else (xi_values, None))
    angles['xi_deg'] = ('time', xi_display)
    ax_theta = fig.add_subplot(gridspec[1, :])
    ax_xi = fig.add_subplot(gridspec[2, :], sharex=ax_theta)
    for ax, key, color, panel, ylabel in (
        (ax_theta, 'theta_deg', 'tab:blue', '(d)', r'$\theta_{\mathrm{spin},0}$ $[\mathrm{deg}]$'),
        (ax_xi, 'xi_deg', 'tab:orange', '(e)', r'$\xi_{\mathrm{spin},0}$ $[\mathrm{deg}]$'),
    ):
        t, values = angle_line_with_breaks(angles.time.values, angles[key].values, wrapped=False)
        ax.plot(t, values, color=color, lw=1.2)
        ax.axvline(snapshot_time, color='red', linestyle='--', lw=1.5)
        ax.set_ylabel(ylabel)
        if angle_limits is not None:
            ax.set_ylim(*angle_limits[key])
        ax.minorticks_on()
        ax.grid(True, which='both', alpha=0.3)
        ax.text(0.01, 0.96, panel, transform=ax.transAxes, ha='left', va='top', fontweight='bold')
    for ax in (ax_theta, ax_xi):
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    if time_range is not None:
        ax_xi.set_xlim(*time_range)
    elif angles.sizes['time'] > 1:
        ax_xi.set_xlim(angles.time.values[0], angles.time.values[-1])
    locator = mdates.AutoDateLocator(minticks=4, maxticks=10, tz='UTC')
    ax_xi.xaxis.set_major_locator(locator)
    ax_xi.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz='UTC'))
    ax_theta.tick_params(axis='x', labelbottom=False)
    ax_xi.set_xlabel('Time [UTC]')
    return ax_theta, ax_xi


def make_fac_dsi_figure(matrix, it, angles, style='polar', time_range=None, angle_limits=None):
    """上段(a)-(c): FAC基底、中段(d): θ、下段(e): ξ。"""
    if style not in ('polar', 'cartesian'):
        raise ValueError("styleは'polar'または'cartesian'を指定する。")
    if time_range is None:
        time_range = (matrix.time.values[0], matrix.time.values[-1])
    vectors = matrix.isel(time=it).transpose('fac_component', 'dsi_component').values
    if not np.isfinite(vectors).all():
        raise ValueError('FAC basis contains invalid values.')
    fig = plt.figure(figsize=(16, 11), layout='constrained')
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.08)
    gs = fig.add_gridspec(3, 3, height_ratios=[2.8, 1, 1], hspace=0.10)
    snapshot_time = matrix.time.values[it]
    for col, ((i, j), panel) in enumerate(zip(((0, 1), (0, 2), (1, 2)), ('(a)', '(b)', '(c)'))):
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
    """Restore original polar (or Cartesian) basis figures and minute selection."""
    start, end = np.datetime64(start, 'ns'), np.datetime64(end, 'ns')
    sample = matrix.transpose('time', 'dsi_component', 'fac_component').sel(
        dsi_component=list('xyz'), fac_component=list('xyz'), time=slice(start, end))
    times = sample.time.values.astype('datetime64[ns]')
    valid = np.isfinite(sample.values).all(axis=(1, 2))
    points = np.flatnonzero(valid)
    if not points.size:
        print('No valid FAC basis in the analysis interval.')
        return []
    angles = make_fac_orientation_angles_dsi(sample.sel(fac_component='z', drop=True))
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

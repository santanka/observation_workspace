"""Arase GSM orbit and Tsyganenko magnetic field line context for case studies."""

from pathlib import Path
from functools import lru_cache
from warnings import warn

import numpy as np
import pandas as pd
import requests

from .arase_geomagnetic_indices import KYOTO_DATASETS, _load_kyoto_dst_local, _load_kyoto_hapi, _load_omni
from .tracers_t04_worker import (
    _load_local_geopack, initialize_t04_worker, trace_orbit_timestamp, gsm_z0_crossings,
)


MODEL_NAMES = {"t96": "T96", "t04": "TS05"}
MODEL_COLORS = {"t96": "tab:orange", "t04": "tab:purple"}
W_COLUMNS = [f"W{i}" for i in range(1, 7)]


def _interpolate(source, times, max_gap):
    """Interpolate only between consecutive samples within max_gap."""
    index = source.index
    result = pd.DataFrame(np.nan, index=times, columns=source.columns, dtype=float)
    if index.empty:
        return result
    left = index.get_indexer(times, method="pad")
    right = index.get_indexer(times, method="backfill")
    covered = (left >= 0) & (right >= 0)
    rows = np.flatnonzero(covered)
    lo, hi = left[covered], right[covered]
    gap = index[hi] - index[lo]
    valid = gap <= max_gap
    rows, lo, hi, gap = rows[valid], lo[valid], hi[valid], gap[valid]
    values = source.to_numpy(dtype=float)
    exact = lo == hi
    result.iloc[rows[exact]] = values[lo[exact]]
    between = ~exact
    fraction = (times[rows[between]] - index[lo[between]]) / gap[between]
    a, b = values[lo[between]], values[hi[between]]
    result.iloc[rows[between]] = a + np.asarray(fraction)[:, None] * (b - a)
    return result


def _frame(times, values, columns):
    frame = pd.DataFrame(values, index=pd.DatetimeIndex(times), columns=columns, dtype=float)
    return frame.loc[~frame.index.duplicated()].sort_index().replace([np.inf, -np.inf], np.nan)


def _nearest_driver_rows(grid, times):
    # Choose the earlier sample in a tie.
    right = grid.searchsorted(times).clip(0, len(grid) - 1)
    left = (right - 1).clip(0)
    use_right = abs(grid[right] - times) < abs(grid[left] - times)
    nearest = np.where(use_right, right, left)
    covered = ((times >= grid[0]) & (times <= grid[-1])
               & (abs(grid[nearest] - times) <= pd.Timedelta(seconds=90)))
    return nearest, covered


def _orbit_dst(psp, start, end, grid, required, *, allow_download):
    """Fill each required driver time from the first Dst source with coverage."""
    dst = pd.Series(np.nan, index=grid, name="Dst")
    source = pd.Series(pd.NA, index=grid, name="Dst_source", dtype="string")

    def accept(data):
        if data is None:
            return
        interpolated = _interpolate(data.to_series().to_frame("Dst"), grid, pd.Timedelta(hours=1))["Dst"]
        fill = dst.isna() & interpolated.notna()
        dst.loc[fill] = interpolated.loc[fill]
        source.loc[fill] = data.attrs["source"]

    def missing():
        return dst.iloc[required].isna().any()

    if len(required):
        accept(_load_omni(psp, start, end, "hourly", {"Dst": "DST"}).get("Dst"))
        if missing() and allow_download:
            accept(_load_omni(psp, start, end, "hourly", {"Dst": "DST"}, allow_download=True).get("Dst"))
        if missing():
            accept(_load_kyoto_dst_local(psp, start, end))
        if missing() and allow_download:
            try:
                accept(_load_kyoto_hapi("hour_dst", KYOTO_DATASETS["hour_dst"], start, end).get("Dst"))
            except (requests.RequestException, ValueError, KeyError) as exc:
                warn(f"WDC Kyoto HAPI Dst unavailable: {exc}", stacklevel=2)
        if missing():
            warn("Dst unavailable at some model trace times after checking OMNI and WDC Kyoto", stacklevel=2)
    return dst, source


def _common_drivers(trace_times, *, allow_download=True):
    """Load solar wind from OMNI and use OMNI first for Dst."""
    import pyspedas as psp

    columns = ["Pressure", "BY_GSM", "BZ_GSM", "proton_density"]
    # Pad for hourly Dst interpolation and month boundaries.
    start = trace_times[0] - pd.Timedelta(hours=2)
    end = trace_times[-1] + pd.Timedelta(hours=2)
    window = [t.strftime("%Y-%m-%d/%H:%M:%S") for t in (start, end)]
    for no_update in ((True, False) if allow_download else (True,)):
        try:
            omni = psp.projects.omni.data(
                trange=window, varnames=columns, no_update=no_update, notplot=True,
            )
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            warn(f"OMNI 1-min load failed: {exc}", stacklevel=2)
            continue
        if omni and all(column in omni for column in columns):
            break
    else:
        raise FileNotFoundError(f"OMNI 1-min solar wind data unavailable for {window}")

    frames = {
        key: _frame(pd.to_datetime(omni[key]["x"], unit="s"), omni[key]["y"], [key])
        for key in columns
    }
    density = frames["proton_density"]["proton_density"]
    grid = density.loc[start:end].dropna().index
    if grid.empty:
        raise ValueError(f"OMNI 1-min solar wind grid is empty for {window}")
    nearest, covered = _nearest_driver_rows(grid, trace_times)
    dst, dst_source = _orbit_dst(psp, start, end, grid, nearest[covered], allow_download=allow_download)
    drivers = pd.concat(
        [
            _interpolate(frames["Pressure"], grid, pd.Timedelta(minutes=1)),
            dst,
            dst_source,
            _interpolate(frames["BY_GSM"], grid, pd.Timedelta(minutes=1)),
            _interpolate(frames["BZ_GSM"], grid, pd.Timedelta(minutes=1)),
        ],
        axis=1,
    )
    drivers.loc[drivers["Pressure"] <= 0, "Pressure"] = np.nan
    return drivers


@lru_cache(maxsize=4)
def _read_w_year(path, year, mtime_ns, size_bytes):
    """Cache parsed annual data; invalidate on file metadata change."""
    rows = pd.read_csv(path, sep=r"\s+", header=None)
    if rows.shape[1] != 23 or not rows[0].eq(year).all():
        raise ValueError("Unexpected year or TS05 column count")
    times = pd.to_datetime(
        rows[0].astype(str) + rows[1].astype(str).str.zfill(3), format="%Y%j",
    ) + pd.to_timedelta(rows[2], unit="h") + pd.to_timedelta(rows[3], unit="min")
    return _frame(times, rows.iloc[:, -6:].to_numpy(), W_COLUMNS)


def _read_w_drivers(grid, directory):
    padded = [grid[0] - pd.Timedelta(minutes=5), grid[-1] + pd.Timedelta(minutes=5)]
    frames = []
    for year in range(padded[0].year, padded[-1].year + 1):
        path = directory / f"{year}_OMNI_5m_with_TS05_variables.dat"
        try:
            stat = path.stat()
            frames.append(_read_w_year(str(path.resolve()), year, stat.st_mtime_ns, stat.st_size))
        except (OSError, ValueError) as exc:
            warn(f"TS04 W1–W6 unavailable from {path}: {exc}", stacklevel=2)
    if not frames:
        return pd.DataFrame(np.nan, index=grid, columns=W_COLUMNS)
    return _interpolate(pd.concat(frames).sort_index(), grid, pd.Timedelta(minutes=5))


def _model_parameters(times, models, w_directory, *, allow_download=True):
    try:
        base = _common_drivers(times, allow_download=allow_download)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        warn(str(exc), stacklevel=2)
        missing = {model: np.full((len(times), 10), np.nan) for model in models}
        return missing, pd.Series(pd.NA, index=times, dtype="string")

    nearest, covered = _nearest_driver_rows(base.index, times)
    dst_source = pd.Series(base["Dst_source"].array[nearest], index=times).where(covered)
    base = base[["Pressure", "Dst", "BY_GSM", "BZ_GSM"]]
    parameters = {}
    for model in models:
        if model == "t04":
            w = _read_w_drivers(base.index, w_directory)
        else:
            w = pd.DataFrame(0., index=base.index, columns=W_COLUMNS)
        drivers = pd.concat([base, w], axis=1)
        parameters[model] = drivers.to_numpy(dtype=float)[nearest]
        parameters[model][~covered] = np.nan
    return parameters, dst_source


def _trace_model(seed, parameters, model, midpoint, geopack):
    track = pd.DataFrame(index=seed.index, data=parameters, columns=[
        "Pressure", "Dst", "BY_GSM", "BZ_GSM", *W_COLUMNS,
    ])
    if model == "t96":
        track = track.drop(columns=W_COLUMNS)
    track[["x", "y", "z"]] = seed
    track[["x_z0", "y_z0"]] = np.nan
    track[["status_plus", "status_minus"]] = pd.NA
    track["crossings"] = pd.Series(pd.NA, index=seed.index, dtype="Int64")
    track["state"] = "missing input"
    representative = np.empty((0, 3))
    multiple = []
    for t, xyz, parmod in zip(seed.index, seed.to_numpy(), parameters):
        if not np.isfinite(xyz).all() or not np.isfinite(parmod).all():
            continue
        try:
            geopack.recalc(t.value / 1e9)
            branches = []
            for direction, label in [(1, "status_plus"), (-1, "status_minus")]:
                _, _, _, x, y, z, status = geopack.trace_vectorized(
                    *xyz, dir=direction, parmod=parmod, exname=model, inname="igrf",
                    r0=1.015, rlim=30.0, maxloop=5000, return_full_path=True,
                    strict_scalar_models=False,
                )
                track.at[t, label] = status
                branches.append(np.column_stack((x, y, z)))
            statuses = track.loc[t, ["status_plus", "status_minus"]]
            if not statuses.isin([0, 1]).all() or any(len(path) < 2 for path in branches):
                track.at[t, "state"] = "incomplete trace"
                continue
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            track.at[t, "state"] = "trace failed"
            warn(f"{MODEL_NAMES[model]} {t} UTC: {exc}", stacklevel=2)
            continue
        path = np.concatenate([branches[1][::-1], branches[0][1:]])
        if not np.isfinite(path).all():
            track.at[t, "state"] = "incomplete trace"
            continue
        if t == midpoint:
            representative = path
        crossings = gsm_z0_crossings(path)
        count = len(crossings)
        track.at[t, "crossings"] = count
        if count == 1:
            track.loc[t, ["x_z0", "y_z0"]] = crossings[0]
            track.at[t, "state"] = "unique crossing"
        elif count == 0:
            track.at[t, "state"] = "no crossing"
        else:
            track.at[t, "state"] = "multiple crossings"
            multiple.append(crossings)
    return track, representative, np.concatenate(multiple) if multiple else np.empty((0, 2))



def _trace_models(seeds, parameters, midpoint, *, n_jobs=1, show_progress=False):
    """Run one task per time; assemble model tables in chronological order."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    from operator import index as integer_index
    import os

    if isinstance(n_jobs, bool):
        raise ValueError("n_jobs must be a positive integer")
    n_jobs = integer_index(n_jobs)
    if n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer")
    models = list(parameters)
    tasks = []
    for i, (t, xyz) in enumerate(zip(seeds.index, seeds.to_numpy())):
        model_parameters = {
            model: parameters[model][i] for model in models
            if np.isfinite(parameters[model][i]).all()
        }
        if np.isfinite(xyz).all() and model_parameters:
            tasks.append((i, t, xyz, model_parameters, t == midpoint))

    results = {}
    n_workers = min(n_jobs, len(tasks), os.cpu_count() or 1)
    progress = None
    if show_progress:
        try:
            from tqdm.auto import tqdm
            progress = tqdm(total=len(tasks), desc="Orbit field line tracing", unit="time")
        except ImportError:
            print(f"Orbit field line tracing: 0/{len(tasks)}", flush=True)

    def collect(pair):
        i, records = pair
        results[i] = records
        if progress is not None:
            progress.update(1)
        elif show_progress:
            print(f"Orbit field line tracing: {len(results)}/{len(tasks)}", flush=True)

    try:
        if n_workers == 1:
            geopack = _load_local_geopack()
            for task in tasks:
                collect(trace_orbit_timestamp(task, geopack=geopack))
        elif n_workers > 1:
            # Avoid inheriting Geopack or other scientific-library global state.
            # Only the lightweight worker module is imported by spawned workers.
            with ProcessPoolExecutor(
                max_workers=n_workers, mp_context=mp.get_context("spawn"),
                initializer=initialize_t04_worker,
            ) as pool:
                futures = [pool.submit(trace_orbit_timestamp, task) for task in tasks]
                for future in as_completed(futures):
                    collect(future.result())
    finally:
        if progress is not None:
            progress.close()

    tracks = {}
    for model in models:
        track = pd.DataFrame(index=seeds.index, data=parameters[model], columns=[
            "Pressure", "Dst", "BY_GSM", "BZ_GSM", *W_COLUMNS,
        ])
        if model == "t96":
            track = track.drop(columns=W_COLUMNS)
        track[["x", "y", "z"]] = seeds
        track[["x_z0", "y_z0"]] = np.nan
        track[["status_plus", "status_minus"]] = pd.NA
        track["crossings"] = pd.Series(pd.NA, index=seeds.index, dtype="Int64")
        track["state"] = "missing input"
        representative = np.empty((0, 3))
        multiple = []
        for i in sorted(results):
            record = results[i].get(model)
            if record is None:
                continue
            t = seeds.index[i]
            for label in ("status_plus", "status_minus"):
                if label in record:
                    track.at[t, label] = record[label]
            track.at[t, "state"] = record["state"]
            if "error" in record:
                warn(f"{MODEL_NAMES[model]} {t} UTC: {record['error']}", stacklevel=2)
            if "representative" in record:
                representative = record["representative"]
            if "crossings" in record:
                crossings = record["crossings"]
                track.at[t, "crossings"] = len(crossings)
                if len(crossings) == 1:
                    track.loc[t, ["x_z0", "y_z0"]] = crossings[0]
                elif len(crossings) > 1:
                    multiple.append(crossings)
        tracks[model] = (
            track, representative,
            np.concatenate(multiple) if multiple else np.empty((0, 2)),
        )
    return tracks


def _set_limits(ax, points, reverse, earth):
    finite = points[np.isfinite(points).all(axis=1)]
    if earth:
        finite = np.vstack([finite, [-1., -1.], [1., 1.]])
    if not len(finite):
        return
    low, high = finite.min(axis=0), finite.max(axis=0)
    center = (low + high) / 2
    half_span = max(np.max(high - low), 0.04) * (0.58 if earth else 0.68)
    for setter, middle, flip in zip((ax.set_xlim, ax.set_ylim), center, reverse):
        limits = (middle - half_span, middle + half_span)
        setter(*(limits[::-1] if flip else limits))


def _draw_markers(ax, values):
    ax.scatter(*values[1:-2].T, s=16, color="tab:blue", zorder=5)
    for point, marker, color, size in zip(
        values[[0, -2, -1]], ["o", "D", "*"], ["tab:green", "white", "tab:red"], [55, 42, 100],
    ):
        ax.scatter(*point, marker=marker, color=color, edgecolor="black", s=size, zorder=6)


def _plot_context(orbit, markers, tracks, start, end, marker_minutes):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Wedge
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 4, figsize=(19, 11), layout="constrained")
    fig.get_layout_engine().set(w_pad=.10, h_pad=.13, hspace=.11)
    panels = [
        ("X–Y", (0, 1), (True, True)),
        ("Y–Z", (1, 2), (True, False)),
        ("X–Z", (0, 2), (True, False)),
        (r"X–Y at $Z_{\mathrm{GSM}}=0$", (0, 1), (True, True)),
    ]
    for col, (title, pair, reverse) in enumerate(panels):
        mapped = col == 3
        for row, ax in enumerate(axes[:, col]):
            overview = row == 0
            points = []
            if mapped:
                for model, (track, _, multiple) in tracks.items():
                    xy = track[["x_z0", "y_z0"]]
                    ax.plot(*xy.to_numpy().T, color=MODEL_COLORS[model], zorder=4)
                    ax.scatter(*multiple.T, s=22, marker="x", color=MODEL_COLORS[model], zorder=5)
                    _draw_markers(ax, xy.reindex(markers.index).to_numpy())
                    points.extend([xy.to_numpy(), multiple])
            else:
                points.append(orbit.to_numpy()[:, pair])
                ax.plot(*points[0].T, color="tab:blue", zorder=4)
                _draw_markers(ax, markers.to_numpy()[:, pair])
                for model, (_, path, _) in tracks.items():
                    projection = path[:, pair]
                    ax.plot(*projection.T, color=MODEL_COLORS[model], ls="--", lw=1.1, zorder=2)
                    if overview:
                        points.append(projection)
            limits_data = np.concatenate(points)
            _set_limits(ax, limits_data, reverse, overview)
            if mapped and not np.isfinite(limits_data).all(axis=1).any():
                ax.text(.5, .5, "No valid crossings", transform=ax.transAxes, ha="center")
            if overview:
                ax.axhline(0, color="0.35", ls="-.", lw=.8)
                ax.axvline(0, color="0.35", ls="-.", lw=.8)
                ax.add_patch(Circle((0, 0), 1, color="black", zorder=3))
                if pair[0] == 0:
                    ax.add_patch(Wedge((0, 0), 1, -90, 90, facecolor="white", zorder=3))
                    ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor="black", zorder=3))
            letter = "abcdefgh"[row * 4 + col]
            ax.set_title(f"({letter}) {title} {'overview' if overview else 'detail'}",
                         fontsize=18, pad=9)
            for label, setter in zip(pair, (ax.set_xlabel, ax.set_ylabel)):
                axis = "XYZ"[label]
                setter(rf"${axis}_{{\mathrm{{GSM}}}}$ [$R_{{\mathrm{{E}}}}$]",
                       fontsize=17, labelpad=6)
            ax.set_aspect("equal", adjustable="box")
            ax.set_axisbelow(True)
            ax.grid(ls="--", color="0.85")
            ax.tick_params(labelsize=16)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5 if overview else 4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5 if overview else 4))

    handles = [Line2D([], [], color="tab:blue", label="Arase orbit")]
    for model in tracks:
        color = MODEL_COLORS[model]
        label = MODEL_NAMES[model]
        handles.extend([
            Line2D([], [], color=color, ls="--", label=f"{label} field line (midpoint)"),
            Line2D([], [], color=color, label=f"{label} Z=0 track"),
        ])
    for marker, color, label in [
        ("o", "tab:green", "Start"), ("D", "white", "Midpoint"), ("*", "tab:red", "End"),
        ("o", "tab:blue", f"Every {marker_minutes:g} min"),
    ]:
        handles.append(Line2D([], [], marker=marker, ls="", markerfacecolor=color,
                              markeredgecolor="black" if color != "tab:blue" else color, label=label))
    if any(len(multiple) for _, _, multiple in tracks.values()):
        handles.append(Line2D([], [], marker="x", color="0.4", ls="", label="Multiple crossings"))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(5, len(handles)),
               fontsize=16)
    duration = (end - start).total_seconds() / 60
    fig.suptitle(f"Arase orbit (GSM)\n{start} to {end} UTC ({duration:.2f} min)",
                 fontsize=21)
    return fig


def plot_arase_orbit_context(pos_gsm, analysis_range, *, model="t04", trace_cadence="1min",
                             marker_minutes=2., w_directory=None, allow_driver_download=True,
                             n_jobs=1, show_progress=False):
    """Return the 2×4 figure and model driver/trace tables indexed by UTC.

    n_jobs=1 runs serially; larger values use independent spawned processes.
    show_progress reports completed valid-input timestamps.
    """
    model = model.lower()
    if model not in {"t96", "t04", "both"}:
        raise ValueError("model must be 't96', 't04', or 'both'")
    models = list(MODEL_NAMES) if model == "both" else [model]
    start, end = pd.to_datetime(analysis_range, utc=True).tz_localize(None)
    cadence = pd.Timedelta(trace_cadence)
    marker_step = pd.Timedelta(minutes=marker_minutes)
    if start >= end or cadence <= pd.Timedelta(0) or marker_step <= pd.Timedelta(0):
        raise ValueError("Analysis interval and plot cadences must be positive")
    units = str(pos_gsm.attrs.get("data_att", {}).get("units", "")).strip().upper()
    if units not in {"RE", "R_E"}:
        raise ValueError(f"Expected Arase L2 GSM position in R_E, found {units!r}")

    native = _frame(pos_gsm.time.values, pos_gsm.values, list("xyz"))
    if len(native) < 2:
        raise ValueError("Arase orbit requires at least two native samples")
    max_gap = 3 * native.index.to_series().diff().median()
    midpoint = start + (end - start) / 2
    regular_markers = pd.date_range(start + marker_step, end, freq=marker_step, inclusive="left")
    regular_markers = regular_markers.difference([midpoint])
    markers = pd.DatetimeIndex([start]).append(regular_markers).append(pd.DatetimeIndex([midpoint, end]))
    marker_positions = _interpolate(native, markers, max_gap)
    trace_times = pd.date_range(start, end, freq=cadence).union(markers).sort_values()
    seeds = _interpolate(native, trace_times, max_gap)
    inside = native.loc[start:end].index
    orbit_times = inside.union(pd.DatetimeIndex([start, end])).sort_values()
    orbit = _interpolate(native, orbit_times, max_gap)
    # Insert a NaN vertex where both samples are valid but the interval is a gap.
    gaps = orbit.index[1:] - orbit.index[:-1]
    breaks = orbit.index[:-1][gaps > max_gap] + gaps[gaps > max_gap] / 2
    orbit = orbit.reindex(orbit.index.union(breaks))

    if w_directory is None:
        import os
        w_directory = Path(os.environ.get("SPEDAS_DATA_DIR", "/mnt/j/observation_data")) / "geom_indices/tsyganenko/TS05"
    parameters, dst_source = _model_parameters(
        trace_times, models, Path(w_directory), allow_download=allow_driver_download,
    )
    tracks = _trace_models(
        seeds, parameters, midpoint, n_jobs=n_jobs, show_progress=show_progress,
    )

    figure = _plot_context(orbit, marker_positions, tracks, start, end, marker_minutes)
    return figure, {name: result[0].assign(Dst_source=dst_source) for name, result in tracks.items()}

"""Analysis paths, run provenance and window-level products for the DAW notebook."""

from .arase_performance import timed
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import xarray as xr


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def analysis_paths(root, start, end, config, *, overwrite=False, run_id=None):
    start, end = pd.to_datetime([start, end], utc=True)
    last = end.strftime('%H%M%S' if start.date() == end.date() else '%Y-%m-%d_%H%M%S')
    label = f'{start:%Y-%m-%d_%H%M%S}-{last}'
    if run_id:
        if Path(run_id).name != run_id or run_id in ('.', '..'):
            raise ValueError('run_id must be a file-name component')
        label += f'_{run_id}'
    base = Path(root) / label
    base.mkdir(parents=True, exist_ok=True)
    path = base / 'analysis_config.json'
    saved_config = _json_value({'start_utc': start.isoformat(), 'end_utc': end.isoformat(), **config})
    serial = json.dumps(saved_config, ensure_ascii=False, default=str, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if path.exists() and _json_value(json.loads(path.read_text())) != json.loads(serial) and not overwrite:
        raise FileExistsError(f'A run with different settings exists at {base}. Set a new run_id or enable overwrite.')
    _atomic(path, lambda p: p.write_text(serial))
    result = dict(base=base, config=path)
    for name, relative in {
        'data': 'data', 'wavelet': 'data/wavelet', 'figures': 'figures',
        'observation': 'figures/observation', 'wavelet_figures': 'figures/wavelet',
        'daw_figures': 'figures/daw', 'spectral_figures': 'figures/spectral',
        'window_spectra': 'window_spectra', 'window_diagnostics': 'diagnostics/windows',
        'integration_diagnostics': 'diagnostics/integration',
        'jacobian_diagnostics': 'diagnostics/jacobian', 'spectral_diagnostics': 'diagnostics/spectral',
        'polarization_figures': 'figures/polarization',
        'polarization_diagnostics': 'diagnostics/polarization',
    }.items():
        result[name] = base / relative
        result[name].mkdir(parents=True, exist_ok=True)
    return result


def window_directory(root, start, duration_sec):
    stamp = pd.Timestamp(start)
    name = stamp.strftime('%Y%m%dT%H%M%S')
    fraction = stamp.microsecond * 1000 + stamp.nanosecond
    if fraction:
        name += f'.{fraction:09d}'.rstrip('0')
    return Path(root) / f'{name}_{np.format_float_positional(float(duration_sec), trim="-")}s'


def window_title(start, end, duration_sec):
    start = start.item() if isinstance(start, np.str_) else start
    end = end.item() if isinstance(end, np.str_) else end
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    end_label = f'{end:%H:%M:%S}' if start.date() == end.date() else f'{end:%Y-%m-%d %H:%M:%S}'
    return f'{start:%Y-%m-%d %H:%M:%S}–{end_label} UTC | {float(duration_sec):g} s'


def save_figure_manifest(root, paths, omissions):
    root = Path(root)
    paths = sorted({str(Path(path).relative_to(root)) for path in paths})
    payload = {'files': paths, 'omissions': list(omissions)}
    return _atomic(root / 'figure_manifest.json',
                   lambda p: p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n'))


def _atomic(path, write):
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as stream:
        temp = Path(stream.name)
    try:
        write(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


@timed('netcdf_save')
def save_dataset(ds, path):
    path = Path(path)
    ds = ds.copy(deep=False)
    # CDF/tplot metadata can be nested. Preserve their content in a portable
    # NetCDF attribute rather than altering the in-memory inputs.
    for item in (ds, *ds.variables.values()):
        item.attrs = {
            key: int(value) if isinstance(value, (bool, np.bool_)) else value
            if isinstance(value, (str, bytes, int, float, np.number))
            or isinstance(value, np.ndarray) and value.dtype.kind in 'fiuS'
            else json.dumps(value, default=str, ensure_ascii=False)
            for key, value in item.attrs.items()
        }
    encoding = {name: {'zlib': True, 'complevel': 1} for name, arr in ds.data_vars.items()
                if arr.ndim and arr.dtype.kind in 'bifu'}
    return _atomic(path, lambda p: ds.to_netcdf(p, engine='netcdf4', encoding=encoding))


def window_statistics(daw, spectral, geomag=None, *, integration=None):
    xr.align(daw.window_center, spectral.window_center, join='exact')
    summary = xr.merge([daw.drop_dims([dim for dim in ('time', 'epsilon_trial') if dim in daw.dims]), spectral],
                       compat='no_conflicts', combine_attrs='drop_conflicts')
    fit_dims = [name for name in spectral.fit_success.dims if name != 'window_center']
    any_fit = spectral.fit_success.any(fit_dims)
    any_boot = spectral.bootstrap_success.any(fit_dims)
    status = xr.where(daw.daw_fit_success, 'daw_not_detected', 'daw_unevaluable')
    fitted = xr.where(any_boot, 'spectral_success', 'spectral_success_bootstrap_unavailable')
    if not spectral.attrs['spectral_enabled']:
        fitted = 'spectral_disabled'
    elif not json.loads(spectral.attrs['spectral_config'])['bootstrap_enabled']:
        fitted = 'spectral_success'
    summary['statistics_status'] = xr.where(
        daw.daw_detected, xr.where(any_fit | (not spectral.attrs['spectral_enabled']), fitted,
                                   'spectral_unavailable'), status,
    )
    if geomag is not None:
        for name, data in geomag.data_vars.items():
            if data.dims != ('time',):
                continue
            vals, counts = [], []
            for begin, stop in zip(daw.window_start.values, daw.window_data_end.values):
                series = data.values[(data.time.values >= begin) & (data.time.values < stop)]
                finite = series[np.isfinite(series)]
                vals.append(np.median(finite) if finite.size else np.nan)
                counts.append(finite.size)
            summary[f'{name}_median'] = ('window_center', vals)
            summary[f'{name}_n_native'] = ('window_center', counts)
            summary[f'{name}_median'].attrs.update(data.attrs)
            summary[f'{name}_median'].attrs['aggregation'] = 'Median of available index samples on native UTC timestamps within half-open window'
    summary.attrs['statistics_scope'] = 'All DAW windows, including non-detections and unevaluable windows'
    if integration is not None:
        xr.align(daw.window_center, integration.window_center, join='exact')
        for name in ('window_start', 'window_end', 'window_data_end'):
            if not np.array_equal(daw[name].values, integration[name].values):
                raise ValueError(f'DAW and integration diagnostics disagree on {name}')
        for name, data in integration.data_vars.items():
            if not name.startswith('integration_') or 'window_center' not in data.dims or 'freq' in data.dims:
                continue
            if 'reference_wavenumber' in data.dims:
                for wave_number in data.reference_wavenumber.values:
                    field = data.sel(reference_wavenumber=wave_number, drop=True)
                    field.attrs = dict(field.attrs, reference_wavenumber=int(wave_number))
                    summary[f'{name}_k{wave_number}'] = field.variable
            else:
                summary[name] = data.variable
        summary.attrs['integration_diagnostic_settings'] = json.dumps(dict(integration.attrs), default=str)
    return summary


def save_products(directory, daw, spectral, geomag=None, phases=None, *, integration=None):
    directory = Path(directory)
    if phases is not None:
        from .arase_geomagnetic_phases import attach_window_phases
        daw = attach_window_phases(daw, phases)
    statistics = window_statistics(daw, spectral, geomag, integration=integration)
    paths = [
        save_dataset(daw, directory / 'daw_summary.nc'),
        save_dataset(spectral, directory / 'spectral_fit.nc'),
        save_dataset(statistics, directory / 'statistics.nc'),
    ]
    fields = [name for name, arr in statistics.data_vars.items() if arr.dims == ('window_center',)]
    paths.append(_atomic(directory / 'statistics.csv', lambda p: statistics[fields].to_dataframe().to_csv(p)))
    fields = ('X0', 'kappa', 'log_rmse', 'n_bins', 'coverage', 'fit_success',
              'bootstrap_success', 'spectral_status')
    table = spectral[list(fields)].to_dataframe().reset_index()
    paths.append(_atomic(directory / 'spectral_fit.csv', lambda p: table.to_csv(p, index=False)))
    fsc_fields = ('fsc_A0', 'fsc_p', 'fsc_log_rmse', 'fsc_n_bins', 'fsc_coverage',
                  'fsc_fit_success', 'fsc_bootstrap_success', 'fsc_spectral_status')
    if 'fsc_p' in spectral:
        table = spectral[list(fsc_fields)].to_dataframe().reset_index()
        paths.append(_atomic(directory / 'observed_frequency_fit.csv', lambda p: table.to_csv(p, index=False)))
    return statistics, paths

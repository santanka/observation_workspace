"""Batch GSM plots from Arase valid_time_ranges. Run with the workspace PySPEDAS Python."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import traceback

from batch_arase import (
    ROOT, DEFAULT_OUTPUT_ROOT, DEFAULT_RANGES, DEFAULT_SPEDAS_DIR, atomic_json,
    dataset_key, file_sha256, load_ranges, range_label, selected_ranges,
)

NOTEBOOK = ROOT / 'statistical_analysis_arase/Arase_GSM_timevariation.ipynb'
EB_PLOTS = ('EB_GSM.png', 'EB_GSM_filtered.png')
RESIDUAL_PLOTS = ('EB_GSM_deltaB_T89_Kp0.png', 'EB_GSM_filtered_deltaB_T89_Kp0.png')
VDH_PLOT = 'EB_VDH_filtered_ExB_T89_Kp0.png'
PLOTS = EB_PLOTS + RESIDUAL_PLOTS + (VDH_PLOT,)
NO_SAMPLES = {
    'No valid B64 DSI samples after quality filtering',
    'No B64 DSI segment survived spin-tone removal',
    'No overlapping E64/B64 DSI segments after spin-tone removal',
    'Not enough valid spin segments to interpolate A,B. Check phase_rad and min_points.',
}


class NoData(ValueError):
    pass


def analysis_cells():
    """Use the notebook science cells, replacing its single-event input and output UI."""
    cells = json.loads(NOTEBOOK.read_text())['cells']
    code = []
    for c in cells:
        if c['cell_type'] != 'code':
            continue
        s = ''.join(c['source'])
        if c['id'] == 't89-plot-gsm':
            # Reuse the angle calculation, before the notebook selects its first segment.
            code.append((c['id'], s[:s.index('\nda_alpha_T89 = ')]))
            continue
        if c['id'] == 'vdh-filtered-diagnostics':
            code.append((c['id'], s[:s.index('\nds_vdh_diagnostics = ')]))
            continue
        if c['id'] == 'vdh-filtered-diagnostics-plot':
            code.append((c['id'], s))
            break
        if c['id'] in ('92d1cfb4', '2d204d31', '32241b8c', 'plot-gsm-filtered'):
            continue
        if c['id'] == '5455d52a':
            start = s.index('time_range_input = ')
            s = s[:start] + s[s.index('def normalize_time_range', start):]
            start = s.index('folder_time_label = ')
            s = s[:start] + s[s.index('def load_erg_eb_tplot', start):]
            s = s.replace('get_support_data=True)', 'get_support_data=True, no_update=cache_only)')
        if c['id'] == '35b7045e':
            s = s.replace('cache_only = True', '# cache_only supplied by runner')
        code.append((c['id'], s))
    return code


def make_vdh_plot(ns, directory, left, right, plot_source):
    import matplotlib.pyplot as plt
    import numpy as np
    import xarray as xr

    parts = []
    count = 0
    for observed, model, residual in zip(ns['ds_EB64_gsm_filtered_segs'],
                                         ns['ds_delta_B_gsm_filtered_segs'],
                                         ns['ds_delta_B_vdh_filtered_segs'], strict=True):
        data = ns['filtered_vdh_diagnostics'](observed, model, residual).sel(time=slice(left, right))
        if not data.sizes['time']:
            continue
        count += int(np.isfinite(data.to_array()).all('variable').sum())
        times = data.time.values
        gaps = np.flatnonzero(np.diff(times) > np.timedelta64(23437500, 'ns'))
        # A NaN row breaks all plotted lines across gaps and between segments.
        separators = times[gaps] + np.timedelta64(1, 'ns')
        if parts:
            separators = np.append(separators, times[0] - np.timedelta64(1, 'ns'))
        parts.append(data.reindex(time=np.sort(np.concatenate((times, separators)))))
    if not parts:
        raise NoData('No VDH samples in the display interval')
    context = dict(ns, plt=plt, ds_vdh_diagnostics=xr.concat(parts, dim='time'),
                   time_range_plot=(left, right), path_base_save_plot_0=directory)
    exec(compile(plot_source, f'{NOTEBOOK.name}#vdh-filtered-diagnostics-plot', 'exec'), context)
    return count


def make_plots(ns, directory, vdh_plot_source):
    import matplotlib.pyplot as plt
    import numpy as np
    import xarray as xr

    segments = ns['ds_EB64_gsm_segs']
    times = np.concatenate([seg.time.values for seg in segments])
    trim = 64 * 15
    if len(segments) == 1 and len(times) < 2 * trim + 1:
        raise NoData('Event too short after trimming')
    # Same limits as the notebook for a single segment. Use elapsed time across gaps.
    if len(segments) == 1:
        left, right = times[trim], times[-trim]
    else:
        left, right = times.min() + np.timedelta64(15, 's'), times.max() - np.timedelta64(15, 's')
    panels = [
        ('B64_gsm_x', 'b', r'$B_{x}$ (GSM)', 'nT'), ('B64_gsm_y', 'g', r'$B_{y}$ (GSM)', 'nT'),
        ('B64_gsm_z', 'r', r'$B_{z}$ (GSM)', 'nT'), ('theta_GSM', 'k', r'$\theta_{\mathrm{GSM}}$', 'deg'),
        ('E64_gsm_x', 'b', r'$E_{x}$ (GSM)', 'mV/m'), ('E64_gsm_y', 'g', r'$E_{y}$ (GSM)', 'mV/m'),
        ('E64_gsm_z', 'r', r'$E_{z}$ (GSM)', 'mV/m'),
    ]
    residual_panels = []
    for frame, components in [('GSM', 'xyz'), ('VDH', 'vdh')]:
        for component, color in zip(components, 'bgr'):
            subscript = component.upper() if frame == 'VDH' else component
            label = rf'$\Delta B_{{{subscript}}}$ ({frame})'
            residual_panels.append((f'dB_{frame.lower()}_{component}', color, label, 'nT'))
    residual_rows = residual_panels + [('alpha_T89', 'k', r'$\alpha$ (obs, model)', 'deg')]

    counts = {}
    plt.rcParams['font.size'] = 20
    plots = [
        (EB_PLOTS[0], segments, panels),
        (EB_PLOTS[1], ns['ds_EB64_gsm_filtered_segs'], panels),
    ]
    for name, suffix in zip(RESIDUAL_PLOTS, ('', '_filtered')):
        datasets = []
        for observed, gsm, vdh in zip(ns[f'ds_EB64_gsm{suffix}_segs'], ns[f'ds_delta_B_gsm{suffix}_segs'],
                                      ns[f'ds_delta_B_vdh{suffix}_segs'], strict=True):
            alpha = ns['field_model_angle'](observed, gsm)
            datasets.append(xr.merge([gsm, vdh, alpha], join='exact'))
        plots.append((name, datasets, residual_rows))

    for name, datasets, rows in plots:
        residual = name in RESIDUAL_PLOTS
        fig, axes = plt.subplots(len(rows), 1, sharex=True, figsize=(15, 3 * len(rows)))
        count = 0
        for ds in datasets:
            ds = ds.sel(time=slice(left, right))
            if not ds.sizes['time']:
                continue
            if residual:
                finite = np.isfinite(ds[[var for var, *_ in residual_panels]].to_array()).all('variable')
            else:
                if 'theta_GSM' not in ds:
                    bxy = np.hypot(ds.B64_gsm_x, ds.B64_gsm_y)
                    ds = ds.assign(theta_GSM=np.rad2deg(np.arctan2(ds.B64_gsm_z, bxy)).where((bxy > 0) | (abs(ds.B64_gsm_z) > 0)))
                finite = np.isfinite(ds.theta_GSM)
            count += int(finite.sum())
            t = ds.time.values
            breaks = np.flatnonzero(np.diff(t) > np.timedelta64(23437500, 'ns')) + 1
            for indices in np.split(np.arange(len(t)), breaks):
                for ax, (var, color, _, _) in zip(axes, rows):
                    ax.plot(t[indices], ds[var].values[indices], color=color, lw=1)
        if not count:
            raise NoData(f'No valid samples within display interval for {name}')
        for ax, (_, _, label, unit) in zip(axes, rows):
            ax.set_ylabel(f'{label}\n [{unit}]')
            ax.minorticks_on()
            ax.grid(which='both', alpha=0.5, color='gray', linestyle='--', linewidth=0.5)
        if residual:
            axes[0].set_title('Magnetic residual relative to IGRF + T89 (Kp = 0)')
        axes[-1].set_xlim(left, right)
        fig.tight_layout()
        fig.savefig(directory / name)
        plt.close(fig)
        counts[name] = count
    counts[VDH_PLOT] = make_vdh_plot(ns, directory, left, right, vdh_plot_source)
    return counts


def process_event(job):
    item, directory, signature, cache, download, force = job
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / 'gsm_timevariation_status.json'
    start = time.monotonic()
    with (directory / '.gsm_timevariation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = json.loads(marker.read_text()) if marker.exists() else {}
        if not force and old.get('signature') == signature and old.get('status') == 'complete' and all(
            (directory / name).is_file() for name in PLOTS
        ):
            return directory, 'skipped'
        status = dict(range_id=item['range_id'], start_time=item['start_time'], end_time=item['end_time'],
                      signature=signature, status='running')
        atomic_json(marker, status)
        ns = dict(time_range_input=[item['start_time'], item['end_time']], cache_only=not download)
        try:
            os.chdir(ROOT)
            os.environ['SPEDAS_DATA_DIR'] = str(cache)
            with (directory / 'gsm_timevariation.log').open('w') as log, contextlib.redirect_stdout(log):
                *science_cells, (plot_id, vdh_plot_source) = analysis_cells()
                if plot_id != 'vdh-filtered-diagnostics-plot':
                    raise ValueError('Missing notebook VDH diagnostics plot cell')
                for cell_id, source in science_cells:
                    exec(compile(source, f'{NOTEBOOK.name}#{cell_id}', 'exec'), ns)
                with TemporaryDirectory(dir=directory) as tmp:
                    staging = Path(tmp)
                    counts = make_plots(ns, staging, vdh_plot_source)
                    status['valid_theta_samples'] = {name: counts[name] for name in EB_PLOTS}
                    status['valid_residual_samples'] = {name: counts[name] for name in RESIDUAL_PLOTS}
                    status['valid_vdh_diagnostic_samples'] = counts[VDH_PLOT]
                    for name in PLOTS:
                        (staging / name).replace(directory / name)
            status['status'] = 'complete'
        except Exception as exc:
            status['status'] = 'no_data' if isinstance(exc, NoData) or str(exc) in NO_SAMPLES else 'failed'
            status['error'] = traceback.format_exc()
        finally:
            ns.clear()  # Release notebook arrays between events in the same process.
            import matplotlib.pyplot as plt
            plt.close('all')
        status['elapsed_s'] = round(time.monotonic() - start, 2)
        atomic_json(marker, status)
        return directory, status['status']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranges', type=Path, nargs='+', default=[DEFAULT_RANGES], help='One or more monthly JSON manifests')
    parser.add_argument('--range-id', type=int, nargs='+', help='Select event IDs in a single manifest')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--spedas-dir', type=Path, default=DEFAULT_SPEDAS_DIR)
    parser.add_argument('--download', action='store_true', help='Allow online loaders (single worker to avoid shared cache races)')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or (args.download and args.workers != 1):
        parser.error('Use a positive worker count and --workers 1 when downloading')
    if args.range_id and len(args.ranges) != 1:
        parser.error('--range-id requires a single manifest')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    digest = hashlib.sha256(json.dumps(analysis_cells()).encode())
    for path in [Path(__file__), ROOT/'module_handmade/erg_mgf_spintone_rm.py', ROOT/'lepi_gsm_velocity/core.py']:
        digest.update(path.read_bytes())
    signature = digest.hexdigest()
    jobs = []
    for manifest in args.ranges:
        if json.loads(manifest.read_text()).get('ranges') == [] and not args.range_id:
            continue
        _, ranges = load_ranges(manifest)
        root = args.output_root.resolve() / dataset_key(manifest, file_sha256(manifest))
        for item in selected_ranges(ranges, args.range_id):
            directory = root / range_label(item)
            jobs.append((item, directory, signature, args.spedas_dir.resolve(), args.download, args.force))
    if len({job[1] for job in jobs}) != len(jobs):
        parser.error('Selected events have overlapping output paths')
    print(f'{len(jobs)} events, {args.workers} workers', flush=True)
    if args.dry_run:
        for item, directory, *_ in jobs:
            print(item['range_id'], directory)
        return 0
    if jobs and args.workers > 1:
        import spacepy  # Initialize the shared SpacePy config before starting workers.
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for directory, result in executor.map(process_event, jobs):
            print(result, directory, flush=True)
            failures += result == 'failed'
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())

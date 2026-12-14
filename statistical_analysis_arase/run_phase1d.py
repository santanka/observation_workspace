"""Replay the third notebook's preparation for the eight Phase 1-D events."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/'statistical_analysis_arase/Arase_BE_dispersion_relation_third.ipynb'
CATALOG = Path('/mnt/j/statistical_analysis_arase/case_study/Arase_DAW_Phase_1D_0/phase_1d_candidate_events.csv')
STARTS = dict(zip((f'D{i:02}' for i in range(1,9)), (
    '2022-04-14 17:12','2020-01-20 18:01','2022-05-23 06:52','2020-03-21 11:46',
    '2020-01-31 11:28','2022-04-10 06:49','2020-01-28 18:18','2021-03-25 22:58')))


def catalog():
    rows = pd.read_csv(CATALOG).query("priority == 'primary'").set_index('candidate_id')
    assert set(rows.index) == set(STARTS)
    for name,start in STARTS.items():
        a = pd.Timestamp(rows.loc[name,'recommended_start_utc'])
        b = pd.Timestamp(rows.loc[name,'recommended_end_utc'])
        if a != pd.Timestamp(start,tz='UTC') or b-a != pd.Timedelta(minutes=5):
            raise ValueError(f'Confirmed interval differs from Phase 1-D-0 for {name}')
    return rows


def configure(source, start, root):
    tree = ast.parse(source)
    changes = dict(time_range_input=[start.isoformat(),(start+pd.Timedelta(minutes=5)).isoformat()],
                   CASE_STUDY_ROOT=str(root),SAVE_OVERVIEW_FIGURES=False,SAVE_DIAGNOSTIC_FIGURES=False)
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            key = node.targets[0].id
            if key.startswith('PLOT_'):
                changes[key] = False
            if key in changes:
                node.value = ast.parse(repr(changes[key]),mode='eval').body
    return compile(ast.fix_missing_locations(tree),str(NOTEBOOK),'exec')


def prepare(name, output):
    log = output/'logs'/f'{name}_prepare.log'
    event = output/'events'/name
    event.mkdir(parents=True,exist_ok=True)
    digest = hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()
    marker = event/'prepared.json'
    if marker.exists():
        prior = json.loads(marker.read_text())
        data = event/prior['data_relative'] if 'data_relative' in prior else Path(prior['data'])
        if prior['notebook_sha256']==digest and all((data/k).exists() for k in ('spin_noise.nc','alfven_fit.nc')) and list((data/'wavelet').glob('*.nc')):
            return prior
    with log.open('w',buffering=1) as stream:
        stdout,stderr = sys.stdout,sys.stderr
        sys.stdout = sys.stderr = stream
        try:
            os.chdir(ROOT)
            cells = json.loads(NOTEBOOK.read_text())['cells']
            state = {'__name__':'__main__'}
            start = pd.Timestamp(STARTS[name])
            for i,cell in enumerate(cells[:87]):
                if cell['cell_type']!='code' or i in (73,74):
                    continue
                source = ''.join(cell['source'])
                print(f'{name} notebook cell {i}',flush=True)
                code = configure(source,start,event/'preparation') if i==2 else compile(source,f'{NOTEBOOK.name}:cell{i}','exec')
                exec(code,state)
            get = state.__getitem__
            opts = dict(aw_rmse_dex=get('ALFVEN_FIT_RMSE_GUIDE_DEX'),aw_min_bins=get('ALFVEN_FIT_MIN_VALID_BINS'),
                wave_number_min=get('DAW_INITIAL_TAYLOR_MIN'),electron_mass_kg=get('electron_mass_kg'),
                epsilon_max=get('KAW_TRIAL_EPSILON_MAX'),min_bins=get('KAW_TRIAL_MIN_BINS'),
                beta_high=get('DAW_BETA_HIGH_THRESHOLD'),electron_beta_factor=get('DAW_ELECTRON_BETA_MASS_RATIO_FACTOR'),
                aw_limits=[get(k) for k in ('DAW_AW_LIMIT_LOW_BETA','DAW_AW_LIMIT_HIGH_BETA','DAW_AW_LIMIT_IAW')],
                high_k_min=get('DAW_HIGH_BETA_KAW_MIN'),kinetic_limits=get('DAW_KINETIC_LIMITS'),
                electron_scale_max=get('DAW_KPERP_RHOE_MAX'),aw_k=get('DAW_AW_LIMIT_LOW_BETA'),
                require_aw_fit=True,apply_electron_scale_cut=True,aw_relative_dex=None,spin_filter=True,duration_sec=60.)
            thresholds = dict(log_rmse_max=get('DAW_LOG_RMSE_MAX'),delta_rmse_aw_min=get('DAW_IMPROVEMENT_AW_MIN'),
                kinetic_match_fraction_min=get('DAW_KINETIC_MATCH_MIN'),nominal_coverage_min=get('DAW_NOMINAL_TIME_COVERAGE_MIN'))
            outcome = dict(event=name,status='prepared',data=str(get('data_dir')),
                data_relative=str(Path(get('data_dir')).relative_to(event)),
                start=start.isoformat(),notebook_sha256=digest,options=opts,thresholds=thresholds,
                turnover=asdict(get('turnover_config')),spectral=asdict(get('spectral_config')))
            marker.write_text(json.dumps(outcome,indent=2))
            return outcome
        except Exception as exc:
            traceback.print_exc()
            return dict(event=name,status='preparation_failed',reason=f'{type(exc).__name__}: {exc}')
        finally:
            sys.stdout,sys.stderr = stdout,stderr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--events',nargs='+',choices=STARTS,default=list(STARTS))
    p.add_argument('--prepare-only',action='store_true')
    args = p.parse_args()
    catalog()
    for k in ('events','logs','summary','diagnostics','configuration'):
        (args.output/k).mkdir(parents=True,exist_ok=True)
    workers = min(args.workers,len(args.events),2)
    print(f'Preparation workers: {workers}; requested {args.workers}',flush=True)
    with ProcessPoolExecutor(workers,max_tasks_per_child=1) as pool:
        jobs = {name:pool.submit(prepare,name,args.output) for name in args.events}
        for name,job in jobs.items():
            try:
                result = job.result()
            except Exception as exc:
                result = dict(event=name,status='preparation_failed',reason=str(exc))
            path = args.output/'configuration'/f'{name}_status.json'
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(result,indent=2))
            temporary.replace(path)
            print(name,result['status'],result.get('reason',''),flush=True)
    if not args.prepare_only:
        from phase1d_comparison import compare_all
        compare_all(args.output,args.events,args.workers)


if __name__=='__main__':
    main()

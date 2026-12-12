#!/usr/bin/env python3
"""Active manuscript benchmark. Older authentication experiments: legacy_main.py."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,shutil,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import pandas as pd
from framework.dataset import load,fingerprint
from framework.storage import atomic_json,atomic_csv,digest
from framework.manuscript_benchmark import *
ROOT=Path(__file__).resolve().parent
EXPERIMENTS={'E01':'main','E02':'ablation','E03':'capacity','E06':'mathematical','E08':'complexity','E09':'statistics','E13':'combined_attacks','E22':'spatial_cropping'}


def run(a):
    hosts,wms=load(a.data, reference_decode=True)
    selected=tuple(PAPER_HOSTS if a.profile!='smoke' else ('airplane','Girl'))
    if a.profile=='extended': selected=tuple(sorted(set(PAPER_HOSTS)|{'athens','baboon','lenna'}))
    if a.profile=='smoke':wms={'wm':wms['wm']}
    sizes=[int(n) for n in a.sizes.split(',')] if a.sizes else [32]
    max_size=min(int(prop.capacity_bits(*hosts[h].shape[:2])**0.5) for h in selected)
    if not sizes or len(sizes)!=len(set(sizes)) or not all(1<=n<=max_size for n in sizes):raise ValueError(f'Binary sizes must be in 1..{max_size} with fivefold redundancy')
    for wn,wm in wms.items():
        for n in sorted(set(sizes+([16,32,max_size] if not a.sizes else []))):
            w=binary_watermark(wm,n)
            if w.min()==w.max():print(f'WARNING: {wn} at {n}x{n} is a constant binary payload under reference preprocessing; NC is not a meaningful robustness test for this case.',file=sys.stderr)
    workers=a.workers or (1 if a.profile=='smoke' else 4)
    if workers<1:raise ValueError('workers must be positive')
    ids=a.experiment.upper().split(',') if a.experiment else (['E01','E02','E06'] if a.profile=='smoke' else list(EXPERIMENTS))
    unsupported=set(ids)-set(EXPERIMENTS)
    if unsupported:raise ValueError(f'Not applicable to the manuscript method: {sorted(unsupported)}. Historical runs: legacy_main.py.')
    if any(e in ids for e in ('E08','E09')) and 'E01' not in ids:ids.insert(0,'E01')
    ids=list(dict.fromkeys(ids))
    if 'E01' in ids:ids.remove('E01');ids.insert(0,'E01')
    single=list(SINGLE) if a.profile!='smoke' else ['jpeg90','blur1','randomloss50']
    if a.profile=='extended':single=list(dict.fromkeys(single+[x for x in ATTACKS if x!='clean' and '+' not in x]))
    combo=list(COMBINED) if a.profile!='smoke' else [COMBINED[0]]
    out=Path(a.out or ROOT/'results'/a.profile).resolve()
    plan=dict(method=prop.ALGORITHM_ID,capacity_sizes=([16,32,max_size] if not a.sizes else sizes),parameters=asdict(prop.DEFAULT),iterations=ITERATIONS,key=KEY,baseline_parameters=BASE_PARAMS,profile=a.profile,hosts=list(selected),watermarks=list(wms),sizes=sizes,experiments=ids,single_attacks=single,combined_attacks=combo,dataset_sha256=fingerprint(a.data),algorithm_version=digest([(str(p.relative_to(ROOT)),p.read_text()) for p in [ROOT/'main.py',*sorted((ROOT/'methods').glob('*.py')),*sorted((ROOT/'framework').glob('*.py'))]]))
    if a.dry_run:print(json.dumps(plan,indent=2));return
    out.mkdir(parents=True,exist_ok=True);manifest=out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text())!=plan:raise ValueError('Protocol changed: use a new --out directory')
    atomic_json(manifest,plan)
    stages=[]
    for eid in ids:
        folder=out/f'{eid}_{EXPERIMENTS[eid]}';folder.mkdir(exist_ok=True)
        if eid in ('E08','E09'):
            d=pd.read_csv(out/'E01_main'/'all_results.csv');v=d[d.status=='ok']
            if eid=='E08':
                if v.empty:atomic_csv(folder/'results.csv',[])
                else:
                    em=v.drop_duplicates(['host','watermark','n','method']).groupby(['method','n']).embed_ms.agg(['mean','median','std']).add_prefix('embed_ms_');ex=v.groupby(['method','n']).extract_ms.agg(['mean','median','std']).add_prefix('extract_ms_');atomic_csv(folder/'results.csv',em.join(ex).reset_index())
            else:summarize(d,folder)
            stages.append(dict(experiment=eid,status='completed'));continue
        if eid=='E06':
            rows=[]
            for h in selected:
                for wn,wm in wms.items():
                    for n in sizes:
                        w=binary_watermark(wm,n);diag=[];z,f=prop.embed(hosts[h],w,KEY,ITERATIONS,diagnostics=diag);rec=prop.extract(z,f,n,KEY,ITERATIONS)
                        for r in diag:r.update(host=h,watermark=wn,n=n)
                        rows.extend(diag)
                        print(eid,h,wn,n,binary_scores(w,rec),flush=True)
            atomic_csv(folder/'block_distortion.csv',rows);d=pd.DataFrame(rows);atomic_csv(folder/'results.csv',d.groupby(['host','watermark','n']).agg(q_fraction=('flag',lambda x:float((x==0).mean())),h_fraction=('flag','mean'),mean_q_distortion=('d_q','mean'),mean_h_distortion=('d_h','mean'),mean_selected_distortion=('d_selected','mean'),mean_quantized_distortion=('d_quantized','mean'),max_h_distortion=('d_h','max')).reset_index());stages.append(dict(experiment=eid,status='completed'));continue
        methods=MAIN if eid=='E01' else ABLATIONS if eid=='E02' else ('proposed',) if eid=='E03' else MAIN
        attacks=['clean',*single,*combo] if eid in ('E01','E02') else ['clean',*combo] if eid=='E13' else ['clean',*SPATIAL_CROPS] if eid=='E22' else ['clean',*single]
        ns=[16,32,max_size] if eid=='E03' and not a.sizes else sizes
        if a.profile=='smoke' and eid=='E22':attacks=['clean','cornerloss_tl_25','windowcrop_tl_25']
        cases=folder/'cases';cases.mkdir(exist_ok=True);tasks=[]
        for h in selected:
            for wn,wm in wms.items():
                for n in ns:
                    path=cases/f'{h}__{wn}__{n}.csv'
                    if not path.exists():tasks.append((h,hosts[h],wn,wm,n,methods,attacks,path))
        if workers==1:
            for t in tasks:print(eid,'rows:',evaluate_case(t),flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for count in pool.map(evaluate_case,tasks):print(eid,'rows:',count,flush=True)
        frame=pd.concat([pd.read_csv(p) for p in sorted(cases.glob('*.csv'))],ignore_index=True);expected=len(selected)*len(wms)*len(ns)*len(methods)*len(attacks)
        if len(frame)!=expected or frame.duplicated(['host','watermark','n','method','attack']).any():raise RuntimeError(f'{eid} coverage {len(frame)}/{expected}')
        atomic_csv(folder/'all_results.csv',frame);summarize(frame,folder);errors=int((frame.status!='ok').sum());stages.append(dict(experiment=eid,status='completed_with_failures' if errors else 'completed',rows=len(frame),error_rows=errors))
    atomic_csv(out/'execution_summary.csv',stages)
    if not a.no_zip:print('Results:',shutil.make_archive(str(out)+'_results','zip',out))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',choices=['smoke','pilot','full','extended'],default='smoke');p.add_argument('--experiment');p.add_argument('--workers',type=int);p.add_argument('--sizes');p.add_argument('--data',default=str(ROOT/'data'));p.add_argument('--out');p.add_argument('--list',action='store_true');p.add_argument('--validate',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--no-plots',action='store_true',help='Active runner writes CSV tables, no plots');p.add_argument('--no-zip',action='store_true');a=p.parse_args()
    if a.list:
        for k,v in EXPERIMENTS.items():print(k,v)
    elif a.validate:
        from tests.validate_manuscript import run_tests
        run_tests(a.data)
    else:run(a)
if __name__=='__main__':main()

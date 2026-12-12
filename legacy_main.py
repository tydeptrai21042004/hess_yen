#!/usr/bin/env python3
"""Single entry point for configurable, resumable watermarking experiments."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version, PackageNotFoundError
from framework.registry import EXPERIMENTS, resolve
from framework.storage import atomic_json,atomic_csv,digest

ROOT=Path(__file__).resolve().parent

def worker(task):
    from framework.benchmark import case
    try:return case(task)
    except (ValueError,ArithmeticError,AssertionError) as e:
        h,im,wn,wm,n,conf,attacks,methods,out=task
        atomic_csv(out/'failures'/f'{h}__{wn}__{n}.csv',[dict(host=h,watermark=wn,n=n,method=m,error=str(e) or type(e).__name__) for m in methods]);return 0

def benchmark(eid,hosts,wms,sizes,conf,folder,attacks,workers):
    from framework.benchmark import MAIN,ABLATIONS,summarize
    methods=MAIN if eid=='E01' else ABLATIONS
    (folder/'cases').mkdir(exist_ok=True);tasks=[]
    for h,im in hosts.items():
        for wn,wm in wms.items():
            for n in sizes:
                filename=f'{h}__{wn}__{n}.csv'
                if (folder/'cases'/filename).exists():continue
                tasks.append((h,im,wn,wm,n,conf[str(n)],attacks,methods,folder))
    if workers==1:
        for t in tasks:print(eid,'rows:',worker(t),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for count in pool.map(worker,tasks):print(eid,'rows:',count,flush=True)
    summarize(folder)
    if eid=='E02':
        import pandas as pd
        source=folder.parent/'E01_main'/'all_results.csv'
        if not source.exists():raise RuntimeError('E01 must finish before E02')
        proposal=pd.read_csv(source).query("method == 'proposed'").copy();proposal['group']='ablation'
        for f in sorted((folder/'cases').glob('*.csv')):
            d=pd.read_csv(f);key=d.iloc[0];q=proposal[(proposal.host==key.host)&(proposal.watermark==key.watermark)&(proposal.n==key.n)];d=d[d.method!='proposed'];atomic_csv(f,pd.concat([d,q],ignore_index=True))
        summarize(folder)
    import pandas as pd
    d=pd.read_csv(folder/'all_results.csv');expected=len(hosts)*len(wms)*len(sizes)*len(attacks)*(len(methods)+(eid=='E02'))
    if len(d)!=expected or d.duplicated(['host','watermark','n','attack','method']).any():raise RuntimeError(f'{eid}: coverage mismatch: {len(d)} / {expected}')
    from framework.storage import collect
    collect(folder/'failures',folder/'failed_cases.csv')
    if not (folder/'all_results.csv').exists():raise RuntimeError('No successful benchmark cases; inspect failures')

def cached_evaluate(original,cache):
    """Save expensive supplementary evaluations individually for restart."""
    from functools import wraps
    cache.mkdir(parents=True,exist_ok=True)
    @wraps(original)
    def wrapper(im,w,h,wn,n,method,p,attacks=None,prepared=None):
        from experiments.original import DIAGNOSTIC
        attacks=DIAGNOSTIC if attacks is None else tuple(attacks)
        key=digest([h,wn,n,method,p,attacks]);path=cache/(key+'.json')
        if path.exists():return json.loads(path.read_text())
        rows=original(im,w,h,wn,n,method,p,attacks,prepared)
        # Convert NumPy scalar types without changing numeric columns.
        import numpy as np
        clean=[{k:(v.item() if isinstance(v,np.generic) else v) for k,v in row.items()} for row in rows]
        atomic_json(path,clean);return clean
    return wrapper

def run(args):
    from framework.dataset import load,fingerprint,load_color
    from framework.attacks import TRAIN,TEST,ATTACKS
    from framework.benchmark import params_default,calibrate,ABLATIONS,MAIN
    from framework.hess_benchmark import calibrate_hess,run_cropping
    from framework.attacks import SPATIAL_CROPS
    from methods.legacy_proposed_hess import VARIANTS as HESS_VARIANTS
    from framework.reporting import report
    from framework.revision import calibrate_proposal, export_publication
    from experiments import original,diagnostics,color as color_experiment
    import numpy as np
    import pandas as pd
    config=json.loads((ROOT/'legacy_configs'/f'{args.profile}.json').read_text())
    if args.sizes:config['sizes']=[int(x) for x in args.sizes.split(',')]
    sizes=config['sizes'];assert sizes and len(set(sizes))==len(sizes) and set(sizes)<={64,128,256}
    smoke=args.profile=='smoke';ids=resolve(args.experiment.upper().split(',') if args.experiment else config['experiments'])
    data=Path(args.data).resolve();out=Path(args.out or ROOT/'legacy_results'/args.profile).resolve();workers=args.workers or config['workers']
    if workers<1:raise ValueError('workers must be positive')
    if args.plot_only or args.export_only:
        if not (out/'protocol.json').exists():raise FileNotFoundError(f'No existing run at {out}')
        if args.plot_only:
            for f in sorted(out.glob('E*_*')):
                if f.is_dir():report(f)
        export_publication(out,plots=not args.no_plots)
        return
    hosts,wms=load(data);train={h:hosts[h] for h in sorted(TRAIN)};test={h:hosts[h] for h in sorted(TEST)}
    if smoke:train=dict(list(train.items())[:1]);test={h:test[h] for h in ('airplane','athens')};wms=dict(list(wms.items())[:1])
    logo=load_color(data) if 'E21' in ids else None
    attacks=['clean','jpeg70','jp2_7','rotation5','gn_0.05'] if smoke else ATTACKS
    names={e:out/f'{e}_{EXPERIMENTS[e]}' for e in EXPERIMENTS}
    plan=dict(profile=args.profile,sizes=sizes,calibration=config['calibrate'],train=list(train),test=list(test),watermarks=list(wms),color_watermark='watermark_color/logo_img.png',color_sizes=[64,128],attacks=attacks,spatial_crop_attacks=SPATIAL_CROPS,seed_policy='sha256_case_seed_1234',dataset_sha256=fingerprint(data),algorithm_version=digest([(str(p.relative_to(ROOT)),p.read_text()) for folder in ('methods','framework','experiments') for p in sorted((ROOT/folder).glob('*.py'))]+[('legacy_main.py',(ROOT/'legacy_main.py').read_text())]),default_parameters={str(n):params_default(n) for n in sizes})
    if args.dry_run:
        print(json.dumps(dict(plan,experiments=ids,main_rows=len(test)*len(wms)*len(sizes)*len(attacks)*len(MAIN) if 'E01' in ids else 0,ablation_rows=len(test)*len(wms)*len(sizes)*len(attacks)*(1+len(ABLATIONS)) if 'E02' in ids else 0,color_rows=len(test)*2*len(MAIN)*len(attacks) if 'E21' in ids else 0,crop_rows=len(test)*len(wms)*len(sizes)*(6 if smoke else 1+len(SPATIAL_CROPS))*(len(MAIN)+len(HESS_VARIANTS)) if 'E22' in ids else 0),indent=2));return
    out.mkdir(parents=True,exist_ok=True);manifest=out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text())!=plan:raise ValueError('Protocol changed; use a new --out directory')
    atomic_json(manifest,plan)
    libs={}
    for name in ('numpy','scipy','Pillow','opencv-python-headless','numba','pandas','scikit-image','matplotlib'):
        try:libs[name]=version(name)
        except PackageNotFoundError:libs[name]='not installed under this distribution name'
    atomic_json(out/'environment.json',dict(python=sys.version,platform=platform.platform(),libraries=libs,workers=workers))
    conf={};cal=out/'calibration';cal.mkdir(exist_ok=True)
    # Only baseline comparisons need expensive calibration; all others retain default proposal parameters.
    need_calibration=config['calibrate'] and any(e in ids for e in ('E01','E02','E05','E22'))
    for n in sizes:
        p=cal/f'locked_{n}.json'
        if need_calibration:
            if not p.exists():
                sub=cal/str(n);sub.mkdir(exist_ok=True);locked=calibrate(train,wms,[n],sub);locked[str(n)]['proposed']=calibrate_proposal(train,wms,[n],sub)[str(n)];locked[str(n)]['proposed_hess']=calibrate_hess(train,wms,[n],sub)[str(n)];atomic_json(p,locked)
            conf.update(json.loads(p.read_text()))
        else:conf[str(n)]=params_default(n)
    atomic_json(out/'locked_config.json',conf)
    if need_calibration:
        selected=[]
        for f in sorted(cal.glob('*/*calibration.csv')):
            d=pd.read_csv(f);selected.append(d[d.selected.astype(str).str.lower()=='true'])
        if selected:atomic_csv(out/'calibration_selected.csv',pd.concat(selected,ignore_index=True))
    if args.plot_only:
        for f in names.values():
            if f.exists():report(f)
        return
    if args.export_only:return
    initial_eval=original.evaluate
    for eid in ids:
        folder=names[eid];folder.mkdir(exist_ok=True);done=folder/'completed.json';t=time.perf_counter()
        stage_conf=digest(dict(color_sizes=[64,128],calibrate=config['calibrate'],algorithm=plan['algorithm_version']) if eid=='E21' else conf if eid in ('E01','E02','E05','E08','E09','E14','E22') else {n:c['proposed'] for n,c in conf.items()})
        if done.exists():
            if json.loads(done.read_text())['config_sha256']!=stage_conf:raise ValueError(f'{eid}: locked configuration changed; use new --out')
            print(eid,'already complete',flush=True);continue
        # Guard against stale case checkpoints from different configuration.
        stage=folder/'stage.json';stage_plan=dict(config_sha256=stage_conf,experiment=eid)
        if stage.exists() and json.loads(stage.read_text())!=stage_plan:raise ValueError(f'{eid}: checkpoint configuration changed')
        atomic_json(stage,stage_plan)
        print('START',eid,EXPERIMENTS[eid],flush=True)
        original.evaluate=cached_evaluate(initial_eval,folder/'cache')
        if eid in ('E01','E02'):benchmark(eid,test,wms,sizes,conf,folder,attacks,workers)
        elif eid=='E22':run_cropping(test,wms,sizes,conf,folder,workers,smoke)
        elif eid=='E21':color_experiment.run(train,test,logo,folder,attacks,workers,config['calibrate'],smoke)
        elif eid=='E04':original.run_hyper(train,wms,sizes,conf,folder,smoke)
        elif eid=='E05':original.run_pareto(train,test,wms,sizes,conf,folder,smoke)
        elif eid=='E06':original.run_math(test,wms,sizes,conf,folder)
        elif eid=='E07':original.run_security(test,wms,conf,folder,smoke)
        elif eid=='E09':original.run_stats(names['E01']/'all_results.csv',folder)
        elif eid=='E03':
            d=pd.read_csv(names['E06']/'mathematical.csv'); cols=[c for c in ('host','watermark','n','payload_pixels','nominal_grayscale_bits','pixels_per_host_pixel','metadata_array_bytes','carrier_bits','psnr','ssim','nc','asr','error') if c in d];atomic_csv(folder/'results.csv',d[cols])
        elif eid=='E08':
            d=pd.read_csv(names['E01']/'all_results.csv');e=d.drop_duplicates(['host','watermark','n','method']);s=e.groupby(['method','n']).embed_ms.agg(['median','mean','std']).reset_index();s.columns=['method','n','embed_ms_median','embed_ms_mean','embed_ms_std'];q=d.groupby(['method','n']).extract_ms.agg(['median','mean','std']).reset_index();q.columns=['method','n','extract_ms_median','extract_ms_mean','extract_ms_std'];atomic_csv(folder/'results.csv',s.merge(q,on=['method','n']))
        elif eid=='E14':
            d=pd.read_csv(names['E01']/'all_results.csv');rows=[]
            for h,im in test.items():
                gray=im.astype(float).mean(axis=2);counts=np.histogram(gray,bins=256,range=(0,256))[0];p=counts[counts>0]/counts.sum();y,x=np.gradient(gray);r=d[(d.host==h)&(d.method=='proposed')&(d.attack!='clean')];rows.append(dict(host=h,entropy=-np.sum(p*np.log2(p)),gradient_mean=np.hypot(x,y).mean(),variance=gray.var(),nc=r.nc.mean(),asr=r.asr.mean()))
            df=pd.DataFrame(rows);atomic_csv(folder/'results.csv',df);atomic_csv(folder/'spearman.csv',df.select_dtypes('number').corr(method='spearman').reset_index())
        elif eid=='E18':
            d=pd.read_csv(names['E07']/'security_trials.csv');atomic_csv(folder/'results.csv',d[d.scenario=='wrong_key']);d=pd.read_csv(names['E07']/'security_summary.csv');atomic_csv(folder/'security_summary.csv',d[d.scenario=='wrong_key'])
        else:diagnostics.run(eid,test,wms,sizes,conf,folder,smoke)
        original.evaluate=initial_eval
        # Publication plots are generated once at export, avoiding duplicates.
        failures=0
        for file in folder.glob('*.csv'):
            if file.stem.endswith('_summary_auto'):continue
            try:
                df=pd.read_csv(file)
                if 'error' in df:failures+=int(df['error'].notna().sum())
            except pd.errors.EmptyDataError:pass
        if eid in ('E01','E02','E21','E22'):
            df=pd.read_csv(folder/('color_trials.csv' if eid=='E21' else 'all_results.csv'));failures+=int((df.status!='ok').sum()) if eid=='E21' else 0
            if eid!='E21':failures=int((df.status!='ok').sum())
        atomic_json(done,dict(config_sha256=stage_conf,elapsed_seconds=time.perf_counter()-t,error_rows=failures,status='completed_with_failures' if failures else 'completed'))
        print('DONE',eid,flush=True)
    status=[]
    for eid,f in names.items():
        p=f/'completed.json';status.append(dict(experiment=eid,name=EXPERIMENTS[eid],**(json.loads(p.read_text()) if p.exists() else dict(status='not_run'))))
    atomic_csv(out/'execution_summary.csv',status)
    export_publication(out,plots=not args.no_plots)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',choices=['smoke','pilot','full','extended'],default='smoke');p.add_argument('--experiment',help='Comma-separated experiment IDs');p.add_argument('--workers',type=int);p.add_argument('--sizes');p.add_argument('--data',default=str(ROOT/'data'));p.add_argument('--out');p.add_argument('--list',action='store_true');p.add_argument('--validate',action='store_true');p.add_argument('--resume',action='store_true',help='Resume is automatic for matching protocols');p.add_argument('--dry-run',action='store_true');p.add_argument('--plot-only',action='store_true');p.add_argument('--export-only',action='store_true');p.add_argument('--no-plots',action='store_true');p.add_argument('--no-zip',action='store_true');a=p.parse_args()
    if a.list:
        for k,v in EXPERIMENTS.items():print(k,v)
        return
    if a.validate:
        import subprocess
        subprocess.run([sys.executable,'-m','tests.validate','--data',a.data],cwd=ROOT,check=True)
        subprocess.run([sys.executable,'-m','tests.validate_hess','--data',a.data],cwd=ROOT,check=True);return
    run(a)
    if not (a.dry_run or a.plot_only or a.no_zip):
        out=Path(a.out or ROOT/'legacy_results'/a.profile).resolve();print('Results:',shutil.make_archive(str(out)+'_results','zip',out/'publication'))
if __name__=='__main__':main()

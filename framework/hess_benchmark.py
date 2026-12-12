"""New proposal evaluation, calibration and dedicated spatial-crop experiment."""
from dataclasses import asdict
import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
from methods import legacy_proposed_hess as hess
from methods.transforms import psnr
from framework.attacks import TRAIN,SPATIAL_CROPS,spatial_family,distort,case_seed
from framework.metrics import quality,payload_metrics,payload_nc
from framework.storage import atomic_csv,atomic_json


def evaluate_rows(im,w,h,wn,n,method,p,attacks):
    from framework.benchmark import BENCH_KEY
    conf=hess.HessConfig(**p);color_payload=wn.startswith('rgb_');layout='rgb_packed' if color_payload else 'gray'
    common=dict(host=h,watermark=wn,n=n,method=method,split='train' if h in TRAIN else 'test',group='paper_comparison' if method==hess.METHOD else 'ablation',payload_layout=layout,payload_rgb_size=n//2 if color_payload else None,nominal_payload_bits=24*(n//2)**2 if color_payload else 8*n*n)
    def failure(a,e,kind,extra=None):
        return dict(common,attack=a,attack_family=spatial_family(a),status=kind,auth_status=kind,error=f'{type(e).__name__}: {e}',asr=np.nan,nc=np.nan,nc_clipped=np.nan,psnr=np.nan,ssim=np.nan,embed_ms=np.nan,extract_ms=np.nan,ber_threshold=np.nan,mae=np.nan,rmse=np.nan,**(extra or {}))
    try:
        t=time.perf_counter();z,m,b=hess.embed_image(im,w,BENCH_KEY,f'{h}|{wn}|{n}',conf,method,layout);em=1000*(time.perf_counter()-t)
        pq,sq=quality(im,z);pb,sb=quality(im,b)
        import io
        buf=io.BytesIO();hess.save_meta(buf,m)
        fields=dict(psnr=pq,ssim=sq,mse=float(np.mean((im.astype(float)-z)**2)),max_pixel_error=int(np.max(abs(im.astype(int)-z.astype(int)))),embed_ms=em,psnr_before_auth=pb,psnr_after_auth=pq,psnr_auth_only=float(psnr(b,z)),delta_psnr=pb-pq,ssim_before_auth=sb,mse_before_auth=float(np.mean((im.astype(float)-b)**2)),mse_auth_only=float(np.mean((b.astype(float)-z)**2)),metadata_array_bytes=m['reference'].nbytes+sum(ids.nbytes for ids in m['ids']),metadata_npz_bytes=buf.tell(),tag_bits=128*len(m['ids']),carrier_bits=255*len(m['ids']),content_record_bytes=len(json.dumps(hess._manifest(m)).encode()),payload_copies=len(m['ids']))
    except Exception as e:
        return [failure(a,e,'method_error') for a in attacks]
    rows=[]
    for a in attacks:
        try:
            at=distort(z,a,case_seed(h,wn,n,a));t=time.perf_counter();r=hess.analyze(at,m,BENCH_KEY);ms=1000*(time.perf_counter()-t)
            metrics=payload_metrics(w,[r['raw']],color_payload)
            auth_nc=payload_nc(w,[r['authorized']],color_payload) if r['authorized'] is not None else None
            row=dict(common,**fields,**metrics,attack=a,attack_family=spatial_family(a),status='ok',auth_status='accepted' if r['asr'] else 'rejected',asr=r['asr'],authorized_nc=auth_nc,joint_success_85=int(auth_nc is not None and auth_nc>=.85),extract_ms=ms,alignment_mode=r['alignment_mode'],authenticated_tiles=r['authenticated_tiles'],observed_tiles=r['observed_tiles'],raw_ber=r['raw_ber'],content_distance=r['content_distance'],attack_changed=bool(np.any(at!=z)),attack_psnr=float(psnr(z,at)))
            rows.append(row)
        except Exception as e:
            row=failure(a,e,'execution_error');row.update(fields);rows.append(row)
    return rows


def calibrate_hess(hosts,wms,sizes,out,color_payload=False):
    """Train-only candidate selection; never discard infeasible test trials."""
    from framework.benchmark import BENCH_KEY
    if not hosts or not set(hosts)<=TRAIN:raise ValueError('Hess calibration requires training hosts')
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[];locked={}
    for n in sizes:
        candidates=[]
        for factor in (.65,.85,1.,1.25,1.6):
            p=asdict(hess.default_config(n));p['alpha']*=factor;vals=[];errors=0
            for h,im in hosts.items():
                for wn,wm in wms.items():
                    w=np.asarray(wm.resize((n,n),Image.Resampling.BICUBIC),float)
                    try:
                        z,m,_=hess.embed_image(im,w,BENCH_KEY,f'{h}|{wn}|{n}',hess.HessConfig(**p),layout='rgb_packed' if color_payload else 'gray');pq,sq=quality(im,z);clean=hess.analyze(z,m,BENCH_KEY);s=[]
                        for a in ('jpeg70','gn_0.005','crop20','cornerloss_tl_25','cornerloss_br_25','windowcrop_tl_25'):
                            r=hess.analyze(distort(z,a,case_seed(h,wn,n,a)),m,BENCH_KEY);raw=payload_nc(w,[r['raw']],color_payload);an=payload_nc(w,[r['authorized']],color_payload) if r['authorized'] is not None else 0.
                            s.append((raw,r['asr'],int(r['asr'] and an>=.85)))
                        vals.append((pq,sq,clean['asr'],*np.mean(s,axis=0)))
                    except Exception:errors+=1
            v=np.mean(vals,axis=0) if vals else [np.nan]*6
            row=dict(method=hess.METHOD,n=n,params=json.dumps(p,sort_keys=True),psnr=v[0],ssim=v[1],clean_asr=v[2],nc=v[3],asr=v[4],jsr=v[5],errors=errors,n_valid=len(vals),n_expected=len(hosts)*len(wms),feasible=bool(errors==0 and v[0]>=45 and v[1]>=.98 and v[2]==1),selected=False)
            candidates.append((p,row));rows.append(row);atomic_csv(out/'hess_calibration.csv',rows)
        valid=[x for x in candidates if x[1]['n_valid']>0];feasible=[x for x in valid if x[1]['feasible']]
        if not valid:best=min(candidates,key=lambda x:abs(x[0]['alpha']-hess.default_config(n).alpha))
        else:best=max(feasible or valid,key=lambda x:(x[1]['n_valid'],x[1]['jsr'],x[1]['asr'],x[1]['nc'],x[1]['psnr']) if feasible else (x[1]['n_valid'],min(x[1]['psnr'],45),x[1]['clean_asr'],x[1]['jsr'],x[1]['nc']))
        best[1].update(selected=True,fallback_infeasible=not bool(feasible));locked[str(n)]=best[0];atomic_csv(out/'hess_calibration.csv',rows)
        print('HESS LOCKED',n,best,flush=True)
    return locked


def run_cropping(test,wms,sizes,conf,out,workers,smoke=False):
    from framework.benchmark import MAIN,case
    out=Path(out);(out/'cases').mkdir(parents=True,exist_ok=True)
    attacks=['clean','cornerloss_tl_25','cornerloss_br_25','cornerloss_tl_50','windowcrop_tl_25','windowcrop_center_25'] if smoke else ['clean',*SPATIAL_CROPS]
    methods=(*MAIN,*hess.VARIANTS);tasks=[]
    for h,im in test.items():
        for wn,wm in wms.items():
            for n in sizes:
                path=out/'cases'/f'{h}__{wn}__{n}.csv'
                if path.exists():continue
                tasks.append((h,im,wn,wm,n,conf[str(n)],attacks,methods,out))
    if workers==1:
        for t in tasks:print('E22 rows:',case(t),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for count in pool.map(case,tasks):print('E22 rows:',count,flush=True)
    d=pd.concat([pd.read_csv(p) for p in sorted((out/'cases').glob('*.csv'))],ignore_index=True)
    expected=len(test)*len(wms)*len(sizes)*len(attacks)*len(methods)
    if len(d)!=expected or d.duplicated(['host','watermark','n','method','attack']).any():raise RuntimeError(f'E22 coverage mismatch {len(d)}/{expected}')
    d['attack_family']=d.attack.map(spatial_family)
    auth=d.method.isin(['proposed','proposed_hess','luo_2021',*hess.VARIANTS]);d['joint_success_85']=np.where(auth,((d.asr==1)&(d.authorized_nc>=.85)).astype(float),np.nan)
    atomic_csv(out/'all_results.csv',d)
    rows=[]
    for (n,m,a),g in d.groupby(['n','method','attack']):
        r=dict(n=n,method=m,attack=a,attack_family=spatial_family(a),planned=len(g),valid=int((g.status=='ok').sum()),errors=int((g.status!='ok').sum()),asr_overall=float((g.asr==1).sum()/len(g)) if m in ('proposed','proposed_hess','luo_2021',*hess.VARIANTS) else np.nan)
        for col in ('psnr','ssim','nc','nc_clipped','authorized_nc','joint_success_85','ber_threshold','watermark_psnr','embed_ms','extract_ms','metadata_array_bytes','metadata_npz_bytes','authenticated_tiles'):
            r[col]=g[col].mean() if col in g else np.nan
        rows.append(r)
    atomic_csv(out/'crop_summary.csv',rows)

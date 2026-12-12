"""E21: same five methods, shared packed RGB payloads, independent calibration."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image
from methods.color_payload import pack_rgb,unpack_rgb,resize_rgb
from methods.adaptive import carrier_indices
from framework.benchmark import signature_metrics
from framework.benchmark import (MAIN,BENCH_KEY,Config,params_default,calibrate,case,embed_image,authenticate,extract,rot,distort,case_seed,save_meta)
from framework.revision import calibrate_proposal
from framework.hess_benchmark import calibrate_hess
from framework.metrics import payload_metrics
from framework.storage import atomic_csv,atomic_json

COLOR_SIZES=(64,128)

def packed_image(logo,n):
    return Image.fromarray(pack_rgb(resize_rgb(logo,n)).astype(np.uint8),'L')

def run(train,test,logo,out,attacks,workers,calibration,smoke=False):
    out=Path(out);cases=out/'cases';cases.mkdir(exist_ok=True);conf={};tasks=[];flags=[]
    for n in COLOR_SIZES:
        packed_n=2*n;wms={'rgb_logo_img':packed_image(logo,n)};sub=out/'calibration'/str(n);sub.mkdir(parents=True,exist_ok=True);lock=sub/'locked.json'
        if calibration:
            if not lock.exists():
                cc=calibrate(train,wms,[packed_n],sub,color_payload=True)
                cc[str(packed_n)]['proposed']=calibrate_proposal(train,wms,[packed_n],sub,color_payload=True)[str(packed_n)]
                cc[str(packed_n)]['proposed_hess']=calibrate_hess(train,wms,[packed_n],sub,color_payload=True)[str(packed_n)]
                atomic_json(lock,cc[str(packed_n)])
            conf[str(n)]=json.loads(lock.read_text())
            for file in ('calibration.csv','proposal_calibration.csv','hess_calibration.csv'):
                f=pd.read_csv(sub/file);f=f[f.selected.astype(str).str.lower()=='true'];f['payload_rgb_size']=n;flags.extend(f.to_dict('records'))
        else:conf[str(n)]=params_default(packed_n)
        for h,im in test.items():
            if not (cases/f'{h}__rgb_logo_img__{packed_n}.csv').exists():tasks.append((h,im,'rgb_logo_img',wms['rgb_logo_img'],packed_n,conf[str(n)],attacks,MAIN,out))
    atomic_json(out/'locked_color_config.json',conf)
    if flags:atomic_csv(out/'color_calibration_selected.csv',flags)
    if workers==1:
        for task in tasks:case(task)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for count in pool.map(case,tasks):print('E21 rows:',count,flush=True)
    d=pd.concat([pd.read_csv(p) for p in sorted(cases.glob('*.csv'))],ignore_index=True)
    expected=len(test)*len(COLOR_SIZES)*len(MAIN)*len(attacks)
    if len(d)!=expected or d.duplicated(['host','n','attack','method']).any():raise RuntimeError(f'E21 coverage mismatch: {len(d)} / {expected}')
    d['payload_rgb_size']=d.n//2;d['nominal_payload_bits']=24*d.payload_rgb_size**2
    feasibility={(f['payload_rgb_size'],f['method']):bool(f['feasible']) for f in flags}
    d['calibration_feasible']=[feasibility.get((n,m)) for n,m in zip(d.payload_rgb_size,d.method)]
    d['joint_success_85']=np.where(d.method.isin(['proposed','proposed_hess','luo_2021']),((d.asr==1)&(d.authorized_nc>=.85)).astype(float),np.nan)
    atomic_csv(out/'color_trials.csv',d)
    rows=[]
    for (n,m,a),g in d.groupby(['payload_rgb_size','method','attack']):
        row=dict(payload_rgb_size=n,method=m,attack=a,planned=len(g),successful=int((g.status=='ok').sum()),error_count=int((g.status!='ok').sum()))
        for k in ('psnr','ssim','nc','nc_clipped','nc_R','nc_G','nc_B','watermark_psnr','watermark_ssim','mae','delta_e00','asr','joint_success_85','embed_ms','extract_ms','metadata_array_bytes','content_record_bytes'):
            row[k]=g[k].mean() if k in g else np.nan
        if m in ('proposed','proposed_hess','luo_2021'):row['asr_overall']=float((g.asr==1).sum()/len(g))
        rows.append(row)
    atomic_csv(out/'color_summary.csv',rows)
    # Negative controls and qualitative examples (unconditional recovery is explicitly diagnostic).
    negatives=[];visuals=out/'images';visuals.mkdir(exist_ok=True)
    for n in COLOR_SIZES:
        w=np.asarray(packed_image(logo,n),float);c=Config(**conf[str(n)]['proposed'])
        for idx,(h,im) in enumerate(test.items()):
            try:
                z,meta,_,_=embed_image(im,w,BENCH_KEY,f'{h}|rgb_logo_img|{2*n}',c,layout='rgb_packed',check=False)
                other=next((v for name,v in test.items() if name!=h),im)
                transplant=other.copy()
                for i in carrier_indices(meta['ids']):
                    y,x=divmod(int(i),32);transplant[16*y:16*y+16,16*x:16*x+16]=z[16*y:16*y+16,16*x:16*x+16]
                for label,img in [('genuine',z),('unwatermarked',im),('unrelated_host',other),('carrier_transplant',transplant)]:
                    c=meta['conf'];r,pred=signature_metrics(img,meta['k'],meta['record'],meta['ids'],c.code,c.cap,c.tau,[0.] if label=='unwatermarked' else np.arange(-5,5.01,.5).tolist(),return_payload=True);ok=bool(r['asr']);negatives.append(dict(host=h,payload_rgb_size=n,scenario=label,accepted=int(ok),**payload_metrics(w,[pred],True)))
                if idx<2:
                    folder=visuals/f'{h}_{n}';folder.mkdir(exist_ok=True)
                    Image.fromarray(np.uint8(unpack_rgb(w))).save(folder/'watermark.png');Image.fromarray(z).save(folder/'watermarked.png');Image.fromarray(im).save(folder/'host.png');save_meta(folder/'metadata.npz',meta)
                    for a in [a for a in ('clean','jpeg70','median5','rotation5','crop20') if a in attacks]:
                        at=distort(z,a,case_seed(h,'rgb_logo_img',2*n,a));c=meta['conf'];r,raw=signature_metrics(at,meta['k'],meta['record'],meta['ids'],c.code,c.cap,c.tau,np.arange(-5,5.01,.5).tolist(),return_payload=True);ok=bool(r['asr']);pred=unpack_rgb(raw);Image.fromarray(np.uint8(np.clip(np.rint(pred),0,255))).save(folder/f'{a}_diagnostic_recovery_{"accepted" if ok else "rejected"}.png')
            except Exception as e:negatives.append(dict(host=h,payload_rgb_size=n,scenario='embedding_failure',error=f'{type(e).__name__}: {e}'))
    atomic_csv(out/'color_negative_controls.csv',negatives)

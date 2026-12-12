"""Additional experiments using the same proposal implementation and original data."""
from pathlib import Path
import tempfile
import time
import numpy as np
from PIL import Image
from methods.legacy_proposed import (Config, embed_image, save_meta, expected, enc, dec, score_grid,
                              extract, rot, geometry, bch, fast, decoded_candidates, carrier_indices, raw_payload, decode_erasures)
from framework.benchmark import BENCH_KEY, signature_metrics
from framework.metrics import metrics, quality
from framework.attacks import distort, case_seed
from experiments.original import wm_array
from framework.storage import atomic_csv, collect

COMBINED=('jpeg70+gn_0.005','jpeg50+rotation3','jp2_7+rotation5','scale0.8+jpeg70',
          'median5+jpeg70','blur1+jpeg50','crop20+jpeg70','webp70+rotation3',
          'gn_0.005+median5','rotation3+scale0.8','scale0.8+crop20','jpeg70+gn_0.005+rotation3')


def coding(out, smoke):
    rng=np.random.default_rng(2024);rows=[]
    for count in (0,1,5,10,15,18,19,22,25,30):
        for trial in range(5 if smoke else 100):
            b=rng.integers(0,2,128,dtype=np.uint8);c=bch.encode(b);q=c.copy();flipped=rng.choice(255,count,replace=False);q[flipped]^=1
            # Simulated calibrated confidence channel, not a measured physical BER.
            magnitude=rng.uniform(.2,1.,255);magnitude[flipped]=rng.uniform(.02,.6,count)
            scores=(2*q.astype(float)-1)*magnitude
            for label,reliable in (('hard',False),('chase3',True)):
                t=time.perf_counter();candidates=list(decoded_candidates(scores,'bch',reliable));exact=any(np.array_equal(b,d) for d in candidates);d=candidates[0] if candidates else None
                rows.append(dict(method=label,error_count=count,trial=trial,raw_ber=count/255,decode_failure=int(not candidates),exact=int(exact),candidate_count=len(candidates),decoded_ber=None if d is None else np.mean(b!=d),decode_ms=1000*(time.perf_counter()-t)))
    atomic_csv(out/'results.csv',rows)
    erasure_rows=[]
    for e,s in ((0,36),(5,26),(10,16),(15,6),(18,0),(10,17),(19,0)):
        for trial in range(5 if smoke else 100):
            b=rng.integers(0,2,128,dtype=np.uint8);v=bch.encode(b);ix=rng.choice(255,e+s,replace=False);v[ix[:e]]^=1;v[ix[e:]]=rng.integers(0,2,s,dtype=np.uint8)
            t=time.perf_counter();d=decode_erasures(2*v.astype(float)-1,ix[e:]);erasure_rows.append(dict(errors=e,erasures=s,trial=trial,within_guarantee=2*e+s<=36,exact=int(d is not None and np.array_equal(b,d)),decode_ms=1000*(time.perf_counter()-t)))
    atomic_csv(out/'erasure_results.csv',erasure_rows)


def run_case(eid,h,im,wn,wm,n,params,out,smoke):
    w=wm_array(wm,n);rec=f'{h}|{wn}|{n}';base_row=dict(host=h,watermark=wn,n=n,method='proposed');rows=[]
    def embed(p):
        d={};z,m,b,c=embed_image(im,w,BENCH_KEY,rec,Config(**p),diagnostics=d);return z,m,b,d
    def evaluate(z,m,a,angles):
        c=m['conf'];at=distort(z,a,case_seed(h,wn,n,a));t=time.perf_counter()
        auth,ws=signature_metrics(at,m['k'],m['record'],m['ids'],c.code,c.cap,c.tau,angles,exhaustive=eid=='E10',return_payload=True)
        return dict(attack=a,extract_ms=1000*(time.perf_counter()-t),**auth,**metrics(w,[ws]))
    if eid=='E12':
        grid=[('default',params)]+[(f'tau_{v}',dict(params,tau=v)) for v in (2.,5.,10.,15.,20.)]
        if smoke:grid=grid[:2]
        for label,p in grid:
            try:
                z,m,b,d=embed(p);pq,sq=quality(im,z)
                for a in ('clean','jpeg70') if smoke else ('clean','jpeg70','rotation3','gn_0.005'):
                    rows.append(dict(base_row,setting=label,psnr=pq,ssim=sq,**d,**evaluate(z,m,a,np.arange(-5,5.01,.5).tolist())))
            except ValueError as e:rows.append(dict(base_row,setting=label,error=str(e)))
        return rows
    z,m,b,d=embed(params);c=m['conf'];pq,sq=quality(im,z);base_row.update(psnr=pq,ssim=sq)
    angles=np.arange(-5,5.01,.5).tolist()
    if eid=='E10':
        for step in (0.5,1.) if smoke else (0.,.25,.5,1.):
            aa=[0.] if step==0 else np.arange(-5,5.01,step).tolist()
            for angle in (-3,3) if smoke else (-5,-3,-1,1,3,5):
                r=evaluate(z,m,f'rotation{angle}',aa);rows.append(dict(base_row,search_step=step,attack_angle=angle,angle_error=None if r['angle'] is None else abs(r['angle']+angle),**r))
    elif eid=='E13':
        for a in COMBINED[:2] if smoke else COMBINED: rows.append(dict(base_row,**evaluate(z,m,a,angles)))
    elif eid=='E15':
        err=(z.astype(float)-im)**2;block=err.reshape(32,16,32,16,3).mean(axis=(1,3,4));ids=carrier_indices(m['ids']);sel=block.ravel()[ids];other=np.delete(block.ravel(),ids)
        rows.append(dict(base_row,local_mse_selected_mean=sel.mean(),local_mse_unselected_mean=other.mean(),local_mse_max=block.max(),max_pixel_error=np.max(abs(z.astype(float)-im)),auth_layer_mse=np.mean((z.astype(float)-b)**2)))
    elif eid=='E16':
        want=expected(m['k'],m['record'],m['ids'],c.code,c.cap,c.tau,BENCH_KEY);bits=enc(np.unpackbits(np.frombuffer(want,dtype=np.uint8)),c.code)
        for a in ('clean','jpeg70') if smoke else ('clean','jpeg70','rotation3','gn_0.005','crop20'):
            at=distort(z,a,case_seed(h,wn,n,a));ss=score_grid(at,m['ids'],[0.])[0]
            rows.extend(dict(base_row,attack=a,carrier=i,bit=int(bit),signed_margin=float((2*int(bit)-1)*score),pre_rounding_min_signed_margin=d["pre_rounding_min_signed_margin"],pre_rounding_mean_signed_margin=d["pre_rounding_mean_signed_margin"]) for i,(bit,score) in enumerate(zip(bits,ss)))
    elif eid=='E17':
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'meta.npz';save_meta(path,m);size=path.stat().st_size
        rows.append(dict(base_row,metadata_npz_bytes=size,metadata_array_bytes=sum(x.nbytes for x in m['k'] if isinstance(x,np.ndarray))+m['ids'].nbytes,nominal_payload_bits=8*n*n,metadata_bits_per_payload_bit=size/(n*n),carrier_bits=len(m['ids'])))
    elif eid=='E19':
        for a in ('clean','jpeg70') if smoke else ('clean','jpeg70','jpeg50','rotation5','gn_0.05','crop30','scale0.5'):
            r=evaluate(z,m,a,angles);rows.append(dict(base_row,failure_type=r['auth_failure_reason'],**r,**d))
    elif eid=='E20':
        folder=out/'images'/f'{h}__{wn}__{n}';folder.mkdir(parents=True,exist_ok=True)
        Image.fromarray(im).save(folder/'original.png');Image.fromarray(z).save(folder/'watermarked.png');Image.fromarray(np.uint8(np.clip(w,0,255))).save(folder/'watermark.png')
        for a in ('clean','jpeg70') if smoke else ('clean','jpeg70','rotation3','gn_0.005','crop20'):
            at=distort(z,a,case_seed(h,wn,n,a));r=evaluate(z,m,a,angles);angle=r['angle'];_,ws=signature_metrics(at,m['k'],m['record'],m['ids'],c.code,c.cap,c.tau,angles,return_payload=True);Image.fromarray(at).save(folder/f'{a}_host.png');Image.fromarray(np.uint8(np.clip(np.rint(ws),0,255))).save(folder/f'{a}_recovered.png');rows.append(dict(base_row,**r))
    return rows


def run(eid,hosts,wms,sizes,conf,out,smoke):
    if eid=='E11':coding(out,smoke);return
    cases=out/'cases';cases.mkdir(exist_ok=True)
    if eid=='E20':hosts=dict(list(hosts.items())[:3]);wms=dict(list(wms.items())[:1]);sizes=sizes[:1]
    for h,im in hosts.items():
        for wn,wm in wms.items():
            for n in sizes:
                p=cases/f'{h}__{wn}__{n}.csv'
                if p.exists():continue
                try:rows=run_case(eid,h,im,wn,wm,n,conf[str(n)]['proposed'],out,smoke)
                except ValueError as e:rows=[dict(host=h,watermark=wn,n=n,error=str(e))]
                atomic_csv(p,rows);print(eid,h,wn,n,flush=True)
    collect(cases,out/'results.csv')

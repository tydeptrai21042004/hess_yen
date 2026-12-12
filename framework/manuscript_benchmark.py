"""Binary-payload benchmark for the manuscript; legacy baselines are controls only."""
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity
from methods import proposed as prop
from methods.baselines import embed_paper, extract_paper, prepare
from methods.transforms import psnr
from framework.attacks import distort, case_seed, ATTACKS, SPATIAL_CROPS
from framework.storage import atomic_csv

PAPER_HOSTS = ('airplane','butfly','house','Girl','manhatan','milkdrop','pepper','safari','sailboat','tiffany')
KEY = prop.PRIVATE_KEY
ITERATIONS = prop.ARNOLD_ITER
BASELINES = ('liu_tan_2002','ganic_eskicioglu_2005','luo_2021','moulick_2016')
# Frozen original repository settings at n=64, explicitly adapted to binary n=32.
# These are not the four methods [9], [11], [21], [31] in the manuscript.
BASE_PARAMS = {'liu_tan_2002': {'ll':.06}, 'ganic_eskicioglu_2005': {'ll':.05,'detail':.005},
               'luo_2021': {'ll':.05,'detail':.005,'T':.03}, 'moulick_2016': {'ll':.12}}
MAIN = ('proposed', *BASELINES)
ABLATIONS = ('proposed','q_only','h_only')
SINGLE = ('blur1','sharp1','hist_eq','spkl_0.001','sp_0.1','jpeg90','jp2_7','median3','lowpass5','scale0.5','roundtrip45','randomloss50')
COMBINED = ('jp2_7+scale0.5','jp2_7+roundtrip10','scale0.5+blur0.5','sharp0.5+jpeg90','spkl_0.001+scale0.5','sharp0.5+spkl_0.001+jp2_7')


def binary_watermark(image,n):
    import cv2
    return (cv2.resize(np.asarray(image), (n,n), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)


def apply_attack(im,attack,seed):
    if '+' in attack:
        for i, a in enumerate(attack.split('+')): im=apply_attack(im,a,seed+i)
        return im
    if attack.startswith('roundtrip'):
        a=float(attack[len('roundtrip'):]); p=Image.fromarray(im)
        return np.array(p.rotate(-a,resample=Image.Resampling.BILINEAR).rotate(a,resample=Image.Resampling.BILINEAR))
    if attack=='randomloss50':
        # Explicit fixed-canvas deletion convention, not asserted to match original paper code.
        rng=np.random.default_rng(seed); h,w=im.shape[:2]; hh,ww=round(h*np.sqrt(.5)),round(w*np.sqrt(.5))
        y=int(rng.integers(0,h-hh+1)); x=int(rng.integers(0,w-ww+1)); z=im.copy(); z[y:y+hh,x:x+ww]=0; return z
    return distort(im,attack,seed)


def binary_scores(w,got):
    a=w.astype(float).ravel(); b=got.astype(float).ravel(); den=np.linalg.norm(a)*np.linalg.norm(b)
    # Identical zero arrays are exact recovery; zero vs nonzero has NC zero.
    nc=float(np.dot(a,b)/den) if den else float(np.array_equal(a,b))
    return dict(nc=float(np.clip(nc,0,1)),ber=float(np.mean(a!=b)),bit_errors=int(np.sum(a!=b)))


def evaluate_case(task):
    h,im,wn,wm,n,methods,attacks,output=task
    w=binary_watermark(wm,n); wf=w.astype(float)*255; rows=[]
    for method in methods:
        common=dict(host=h,watermark=wn,n=n,method=method,payload_bits=n*n,
                    payload_ones=int(w.sum()),degenerate_payload=bool(w.min()==w.max()))
        p=prop.DEFAULT; diagnostics=[]
        try:
            t=time.perf_counter()
            if method in BASELINES:
                marked,meta=embed_paper(im,wf,method,BASE_PARAMS[method]); flags=None
            else:
                mode={'q_only':'q_only','h_only':'h_only'}.get(method,'dual')
                marked,flags=prop.embed(im,w,KEY,ITERATIONS,p,mode=mode)
            em=(time.perf_counter()-t)*1000
            fields=dict(psnr=psnr(im,marked),ssim=float(structural_similarity(im,marked,channel_axis=2,data_range=255)),embed_ms=em,
                q_blocks=int(np.sum(flags==0)) if flags is not None else None,h_blocks=int(np.sum(flags==1)) if flags is not None else None,
                flag_bits=int(flags.size) if flags is not None else None,
                embedded_bits=int(flags.size) if flags is not None else None,
                redundancy=p.redundancy if flags is not None else None)
        except Exception as e:
            rows.extend(dict(common,attack=a,status='method_error',error=f'{type(e).__name__}: {e}') for a in attacks);continue
        for a in attacks:
            try:
                at=apply_attack(marked,a,case_seed(h,wn,n,a)); t=time.perf_counter()
                if method in BASELINES:
                    extracted=extract_paper(at,meta)
                    # Equal-weight soft averaging of all recovered subbands; threshold once.
                    got=(np.mean(np.stack(extracted),axis=0)>=128).astype(np.uint8)
                else:got=prop.extract(at,flags,n,KEY,ITERATIONS,p)
                ms=(time.perf_counter()-t)*1000
                rows.append(dict(common,**fields,attack=a,attack_type='clean' if a=='clean' else 'combined' if '+' in a else 'single',status='ok',extract_ms=ms,**binary_scores(w,got)))
            except Exception as e:rows.append(dict(common,**fields,attack=a,status='execution_error',error=f'{type(e).__name__}: {e}'))
    # Retain all errors, not only successful experiments.
    atomic_csv(output,rows)
    return len(rows)


def summarize(frame,folder):
    valid=frame[frame.status=='ok']; group=['method','n','attack']; fields=['psnr','ssim','nc','ber','embed_ms','extract_ms']
    coverage=frame.groupby(group).size().rename('planned').reset_index()
    if valid.empty: atomic_csv(folder/'summary.csv',coverage);return
    agg=valid.groupby(group)[fields].agg(['mean','std','min','max']);agg.columns=['_'.join(c) for c in agg.columns];agg=agg.reset_index()
    agg=coverage.merge(agg,on=group,how='left').merge(valid.groupby(group).size().rename('valid').reset_index(),on=group,how='left');agg['valid']=agg.valid.fillna(0).astype(int)
    atomic_csv(folder/'summary.csv',agg)
    atomic_csv(folder/'overall.csv',valid.groupby(['method','n','attack_type'])[fields].mean().reset_index())
    clean=valid[valid.attack=='clean'].copy();atomic_csv(folder/'clean.csv',clean)
    # Paired host means: descriptive, no claim of statistical significance.
    g=valid[valid.attack!='clean']; pivot=g.pivot_table(index=['host','watermark','n','attack'],columns='method',values='nc')
    pairs=[]
    if 'proposed' in pivot:
        for m in pivot.columns:
            if m=='proposed':continue
            d=(pivot.proposed-pivot[m]).dropna();host_d=d.groupby(level='host').mean()
            pairs.append(dict(baseline=m,paired_cases=len(d),wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),mean_difference=d.mean(),host_mean_difference=host_d.mean(),hosts=len(host_d)))
    if pairs:atomic_csv(folder/'paired_nc.csv',pairs)

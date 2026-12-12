#!/usr/bin/env python3
"""Reviewer supplement: no changes to the frozen reference proposal."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse, hashlib, json, platform, time
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from methods import proposed as p
from framework.dataset import load, fingerprint
from framework.manuscript_benchmark import (PAPER_HOSTS, SINGLE, COMBINED, BASELINES, BASE_PARAMS,
    binary_watermark, binary_scores, apply_attack, case_seed)
from methods.baselines import embed_paper, extract_paper
from methods.transforms import psnr
from framework.storage import atomic_csv, atomic_json
ROOT=Path(__file__).resolve().parent
FROZEN='27cc606f9c1aaeadf5d6499ebe68acc4e539bef3f1abcb7c5e09670d3a5224fc'
MODES=('proposed','q_only','h_only')


def embed(im,w,m,params=p.DEFAULT):
    if m in BASELINES: return embed_paper(im,w.astype(float)*255,m,BASE_PARAMS[m])
    return p.embed(im,w,p=params,mode='dual' if m=='proposed' else m)


def extract(im,meta,m,params=p.DEFAULT):
    if m in BASELINES: return (np.mean(np.stack(extract_paper(im,meta)),axis=0)>=128).astype(np.uint8)
    return p.extract(im,meta,32,p=p.DEFAULT if params==p.DEFAULT else params)


def case(task):
    h,im,wn,w,attacks,reps,smoke,folder=task
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    common=dict(host=h,watermark=wn,n=32); tables={k:[] for k in ('paired','sensitivity','matched','voting','distortion','overhead')}
    diag=[]; z,f=p.embed(im,w,diagnostics=diag); target=float(psnr(im,z))
    for d in diag:
        tables['distortion'].append(dict(common,**d,min_rule_pass=bool(np.isclose(d['d_selected'],min(d['d_q'],d['d_h']))),h_bound_pass=bool(d['d_h']<=p.DEFAULT.q**2/4+1e-8)))
    tables['overhead'].append(dict(common,payload_bits=w.size,embedded_bits=f.size,flag_bits=f.size,packed_flag_bytes=(f.size+7)//8,array_flag_bytes=f.nbytes,text_flag_bytes=2*f.size,net_bpp=w.size/(im.shape[0]*im.shape[1]),gross_bpp=f.size/(im.shape[0]*im.shape[1])))
    def eval_(name,m,params,marked,meta,aa,extra=None):
        fields=dict(common,method=m,psnr=float(psnr(im,marked)),q=params.q,T=params.T,**(extra or {}))
        for a in aa:
            for r in ([0] if a=='clean' else reps):
                row=dict(fields,attack=a,rep=r)
                try:
                    at=apply_attack(marked,a,case_seed(h,wn,32,f'{a}|{r}'))
                    tables[name].append(dict(row,status='ok',**binary_scores(w,extract(at,meta,m,params))))
                except Exception as e:tables[name].append(dict(row,status='error',error=repr(e)))
    for m in (*MODES,*BASELINES):
        try:
            marked,meta=(z,f) if m=='proposed' else embed(im,w,m)
            eval_('paired',m,p.DEFAULT,marked,meta,attacks)
        except Exception as e:
            for a in attacks:
                for r in ([0] if a=='clean' else reps):tables['paired'].append(dict(common,method=m,attack=a,rep=r,status='error',error=repr(e)))
    grid=sorted(set([(q,p.DEFAULT.T) for q in ([20,25,30] if smoke else [10,15,20,25,30,35,40])]+[(p.DEFAULT.q,t) for t in ([.02,.04,.06] if smoke else [.01,.02,.03,.04,.05,.06,.08])]))
    for q,T in grid:
        params=p.Parameters(q=q,T=T);marked,meta=(z,f) if params==p.DEFAULT else embed(im,w,'proposed',params)
        eval_('sensitivity','proposed',params,marked,meta,attacks,dict(is_frozen_default=params==p.DEFAULT))
    # Match only internal Q/H ablations by clean PSNR; never select by attacked NC.
    eval_('matched','proposed',p.DEFAULT,z,f,attacks,dict(target_psnr=target,psnr_gap=0.,within_0_5db=True))
    for m,grid in [('q_only',[.005,.02,.04,.08,.12] if smoke else [.001,.003,.005,.01,.02,.03,.04,.06,.08,.1,.12,.16,.2]),('h_only',[10,15,20,25,30] if smoke else [2,4,6,8,10,12,15,18,20,22,25,30,35,40])]:
        candidates=[]
        for v in grid:
            params=p.Parameters(T=v) if m=='q_only' else p.Parameters(q=v)
            marked,meta=embed(im,w,m,params);gap=float(psnr(im,marked))-target
            candidates.append((abs(gap),v,gap,params,marked,meta))
        d,v,gap,params,marked,meta=min(candidates,key=lambda c:(c[0],c[1]))
        eval_('matched',m,params,marked,meta,attacks,dict(target_psnr=target,psnr_gap=gap,within_0_5db=d<=.5))
    # Keep the embedded image and payload fixed; compare extraction using 1/3/5 votes.
    pos=p.select_blocks(*im.shape[:2],f.size,p.PRIVATE_KEY)
    for a in attacks:
        for r in ([0] if a=='clean' else reps):
            try:
                at=apply_attack(z,a,case_seed(h,wn,32,f'{a}|{r}'));ch=at[:,:,2];bits=[]
                for (i,j),flag in zip(pos,f):
                    try:bits.append(p.extract_block(ch[i:i+4,j:j+4],int(flag)))
                    except Exception:bits.append(0)
                votes=np.array(bits).reshape(-1,5)
                for k in (1,3,5):
                    got=p.arnold_transform((votes[:,:k].sum(1)>k/2).reshape(w.shape).astype(np.uint8),p.ARNOLD_ITER,True)
                    if k==5 and not np.array_equal(got,p.extract(at,f,32)):raise AssertionError('Frozen extractor mismatch')
                    tables['voting'].append(dict(common,attack=a,rep=r,votes=k,status='ok',**binary_scores(w,got)))
            except Exception as e:
                for k in (1,3,5):tables['voting'].append(dict(common,attack=a,rep=r,votes=k,status='error',error=repr(e)))
    for name,rows in tables.items():atomic_csv(folder/(name+'.csv'),rows)
    return h,wn


def stats(d):
    g=d[(d.status=='ok')&(d.attack!='clean')].copy();g['kind']=np.where(g.attack.str.contains('+',regex=False),'combined','single');rows=[];rng=np.random.default_rng(2026)
    for kind in ('single','combined','all'):
        sub=g if kind=='all' else g[g.kind==kind]
        pv=sub.pivot(index=['host','watermark','attack','rep'],columns='method',values='nc')
        if 'proposed' not in pv:continue
        for m in pv.columns:
            if m=='proposed':continue
            delta=(pv.proposed-pv[m]).dropna();x=delta.groupby(level='host').mean().to_numpy()
            if len(x)<2:continue
            lo,hi=np.quantile(rng.choice(x,(10000,len(x)),replace=True).mean(1),[.025,.975]);pv0=float(wilcoxon(x).pvalue) if np.any(x!=0) else 1.
            rows.append(dict(kind=kind,baseline=m,n_hosts=len(x),paired_rows=len(delta),mean_difference=x.mean(),ci95_low=lo,ci95_high=hi,p_wilcoxon=pv0,wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum())))
    df=pd.DataFrame(rows)
    if len(df):
        order=np.argsort(df.p_wilcoxon.to_numpy());adjusted=np.empty(len(df));adjusted[order]=np.minimum(1,np.maximum.accumulate(df.p_wilcoxon.to_numpy()[order]*(len(df)-np.arange(len(df)))));df['p_holm']=adjusted
    return df


def latex(df,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    esc=lambda s:str(s).replace('_',r'\_')
    lines=[r'\begin{tabular}{l'+'r'*len(df.columns)+'}',r'\hline','Attack & '+' & '.join(map(esc,df.columns))+r' \\',r'\hline']
    for a,row in df.iterrows():
        r=row.round(4);mx=r.max();cells=['--' if pd.isna(v) else r'\textbf{'+f'{v:.4f}'+'}' if v==mx else f'{v:.4f}' for v in r];lines.append(esc(a)+' & '+' & '.join(cells)+r' \\')
    path.write_text('\n'.join(lines+[r'\hline',r'\end{tabular}'])+'\n')


# Historical numbers transcribed from Figures 6–8 of the supplied manuscript.
# Kept entirely separate from results of the different frozen Python proposal.
HIST=[
 [[.8620,.6126,.6712,.6192,.9381],[.8837,.5031,.6043,.9951,.9853],[.9980,.9386,.9911,.9970,.9970],[.8478,.8027,.8943,.9950,.9872],[.8608,.6745,.8664,.7218,.9591],[.8537,.5938,.6561,.5462,.9312],[.8218,.5348,.500,.9722,.9664],[.8017,.7166,.8098,.9817,.9477],[.9081,.8115,.8988,.9970,.9682],[.9993,.7283,.8846,.6779,.9911],[.9443,.7468,.8523,.9669,.9833],[.7071,.6034,.5397,.7308,.9709]],
 [[.9373,.8360,.9137,.6231,.9629],[.9598,.5441,.8011,.9990,.9957],[1.,.9885,.9935,1.,.9993],[.8721,.8677,.9050,.9979,.9813],[.9129,.7436,.9878,.7644,.9790],[.9306,.8100,.9074,.6248,.9584],[.8428,.6046,.5191,.9703,.9357],[.8236,.7536,.8211,.9971,.8317],[.9928,.9411,.9892,.9993,.9971],[.9992,.9053,.9884,.7216,.9993],[.9591,.9665,.9885,.9733,.9964],[.7035,.6249,.5507,.8088,.9734]],
 [[.8546,.5749,.7040,.6707,.9189],[.7530,.5931,.6691,.9970,.9394],[.9881,.6843,.8250,.6139,.9843],[.7616,.6465,.7256,.9961,.9315],[.9751,.6342,.7699,.6675,.9756],[.6599,.4628,.5256,.9980,.9009]]]
HA=['blur1','sharp1','spkl_0.001','sp_0.1','median3','lowpass5','hist_eq','jpeg90','jp2_7','scale0.5','roundtrip45','randomloss50']


def historical(out):
    out.mkdir(parents=True,exist_ok=True);rows=[]
    for i,data in enumerate(HIST,6):
        d=pd.DataFrame(data,index=HA if i<8 else COMBINED,columns=['[11]','[9]','[21]','[31]','Historical proposed']);d.to_csv(out/f'figure{i}.csv',index_label='attack');latex(d,out/f'figure{i}.tex');delta=d.iloc[:,-1]-d['[21]'];rows.append(dict(figure=i,mean_nc_gain=delta.mean(),wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum())))
    atomic_csv(out/'reference21_historical.csv',rows);atomic_json(out/'provenance.json',dict(source='Hess_new__2_column_(2).pdf, Figures 6–8',warning='Historical reported results of a different proposal; not fresh benchmark outputs.'))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--profile',choices=['smoke','full'],default='smoke');ap.add_argument('--out',required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--data',default=str(ROOT/'data'));ap.add_argument('--historical-only',action='store_true');a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);historical(out/'E07_E12_historical')
    if a.historical_only:return
    sha=hashlib.sha256((ROOT/'methods/proposed.py').read_bytes()).hexdigest()
    if sha!=FROZEN:raise RuntimeError('Proposal is not the verified frozen version')
    hosts,wms=load(a.data,reference_decode=True);smoke=a.profile=='smoke';names=['airplane','Girl'] if smoke else list(PAPER_HOSTS);wms={k:binary_watermark(w,32) for k,w in wms.items()};excluded=[k for k,w in wms.items() if w.min()==w.max()];wms={k:w for k,w in wms.items() if k not in excluded}
    if not wms:raise ValueError('No nonconstant payloads')
    attacks=['clean','jpeg90','blur1','jp2_7+scale0.5'] if smoke else ['clean',*SINGLE,*COMBINED];reps=[0] if smoke else [0,1,2]
    plan=dict(proposal_sha256=sha,params=asdict(p.DEFAULT),dataset_sha256=fingerprint(a.data),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),profile=a.profile,hosts=names,watermarks=list(wms),excluded_constant_watermarks=excluded,attacks=attacks,replicates=reps,workers=a.workers,platform=platform.platform(),numpy=np.__version__,baseline_note='Legacy adaptations, not manuscript references [9], [11], [21], [31].',attack_note='Existing repository conventions; original manuscript implementation not independently verified.')
    f=out/'protocol.json'
    if f.exists() and json.loads(f.read_text())!=plan:raise RuntimeError('Protocol changed: use new output directory')
    atomic_json(f,plan);tasks=[(h,hosts[h],wn,w,attacks,reps,smoke,out/'cases'/f'{h}__{wn}') for h in names for wn,w in wms.items()]
    if a.workers==1:
        for t in tasks:print(case(t),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for result in pool.map(case,tasks):print(result,flush=True)
    dirs={'paired':'E01_E02_paired','sensitivity':'E04_sensitivity','matched':'E05_matched_internal_controls','voting':'E10_voting','distortion':'E06_distortion','overhead':'E11_overhead'};coverage={}
    for name,dest in dirs.items():
        df=pd.concat([pd.read_csv(Path(t[-1])/(name+'.csv')) for t in tasks],ignore_index=True);atomic_csv(out/dest/'results.csv',df);coverage[name]=dict(rows=len(df),errors=int((df.status!='ok').sum()) if 'status' in df else 0)
        if name=='paired':
            atomic_csv(out/'E09_statistics'/'results.csv',stats(df));good=df[df.status=='ok'];latex(good.groupby(['attack','method']).nc.mean().unstack(),out/dest/'best_nc.tex')
        if name=='distortion':atomic_csv(out/dest/'summary.csv',df.groupby(['host','watermark']).agg(blocks=('flag','size'),q_fraction=('flag',lambda x:(x==0).mean()),d_q=('d_q','mean'),d_h=('d_h','mean'),d_selected=('d_selected','mean'),d_quantized=('d_quantized','mean'),min_rule_pass=('min_rule_pass','all'),h_bound_pass=('h_bound_pass','all')).reset_index())
    # E08 serial, one BLAS thread; exclude metrics and file I/O; warmup, then repeat.
    timing=[]
    for h in names:
        for wn,w in wms.items():
            for m in (*MODES,*BASELINES):
                try:
                    z,f=embed(hosts[h],w,m);extract(z,f,m)
                    for r in range(2 if smoke else 5):
                        t=time.perf_counter();z,f=embed(hosts[h],w,m);e=(time.perf_counter()-t)*1000;t=time.perf_counter();extract(z,f,m);x=(time.perf_counter()-t)*1000;timing.append(dict(host=h,watermark=wn,method=m,rep=r,embed_ms=e,extract_ms=x,total_ms=e+x,status='ok'))
                except Exception as e:timing.append(dict(host=h,watermark=wn,method=m,status='error',error=repr(e)))
    td=pd.DataFrame(timing);atomic_csv(out/'E08_runtime'/'results.csv',td);good=td[td.status=='ok'];summary=good.groupby('method')[['embed_ms','extract_ms','total_ms']].agg(['mean','median','std']);summary.columns=['_'.join(x) for x in summary.columns];atomic_csv(out/'E08_runtime'/'summary.csv',summary.reset_index())
    atomic_json(out/'coverage.json',dict(experiments=coverage,runtime_rows=len(td),runtime_errors=int((td.status!='ok').sum()),excluded_constant_watermarks=excluded,native_reference21='MISSING',native_manuscript_comparators='MISSING',full_reviewer_resolution=False));print(out)

if __name__=='__main__':main()

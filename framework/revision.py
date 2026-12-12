"""Revision experiments: locked train-only selection and compact authentication reporting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from framework.storage import atomic_csv


def calibrate_proposal(hosts,wms,sizes,out,color_payload=False):
    from framework.benchmark import (TRAIN, ALPHA, BENCH_KEY, Config, prep, embed_image,
        quality, signature_metrics, ANGLES, distort, case_seed, extract, rot, nc, Image, CAL_ATTACKS)
    if not hosts or not set(hosts)<=TRAIN: raise ValueError('Calibration must use training hosts only')
    from framework.metrics import payload_nc
    rows=[];selected={}
    for n in sizes:
        prepared={h:prep(im) for h,im in hosts.items()}; candidates=[]
        for factor,tau,threshold in ((.25,2.,.12),(.5,2.,.12),(.75,2.,.12),(1.,2.,.12),(.5,5.,.12),(.75,5.,.12),(1.,5.,.12),(1.5,5.,.12),(.5,10.,.12),(.75,10.,.12),(1.,10.,.12),(.75,5.,.08),(.75,5.,.16)):
            p=dict(alpha=ALPHA[n]*factor,cap=.4,tau=tau,content_threshold=threshold); vals=[];errors=0
            for h,im in hosts.items():
                for wn,wm in wms.items():
                    w=np.asarray(wm.resize((n,n),Image.Resampling.BICUBIC),float);rec=f'{h}|{wn}|{n}'
                    try:
                        z,m,_,_=embed_image(im,w,BENCH_KEY,rec,Config(**p),prepared[h],layout='rgb_packed' if color_payload else 'gray',check=False);pq,sq=quality(im,z);k,ids=m['k'],m['ids'];rec=m['record']
                        clean=signature_metrics(z,k,rec,ids,'bch',p['cap'],tau,ANGLES)['asr'];scores=[]
                        for a in CAL_ATTACKS:
                            at=distort(z,a,case_seed(h,wn,n,a));r,raw=signature_metrics(at,k,rec,ids,'bch',p['cap'],tau,ANGLES,return_payload=True)
                            v=payload_nc(w,[raw],color_payload);scores.append((v,r['asr'],int(v>=.85 and r['asr']==1)))
                        vals.append((pq,sq,clean,*np.mean(scores,axis=0)))
                    except (ValueError,ArithmeticError):errors+=1
            v=np.mean(vals,axis=0) if vals else [np.nan]*6
            row=dict(n=n,method='proposed',params=json.dumps(p,sort_keys=True),psnr=v[0],ssim=v[1],clean_asr=v[2],nc=v[3],asr=v[4],jsr=v[5],errors=errors,n_valid=len(vals),n_expected=len(hosts)*len(wms),feasible=errors==0 and v[0]>=45 and v[1]>=.98 and v[2]==1,clean_auth_feasible=bool(v[2]==1),selected=False)
            rows.append(row);candidates.append((p,row));atomic_csv(out/'proposal_calibration.csv',rows)
        valid=[x for x in candidates if x[1]['errors']==0 and x[1]['n_valid']==x[1]['n_expected']]
        if not valid:raise RuntimeError(f'No complete proposal calibration candidate for {n}')
        feasible=[x for x in valid if x[1]['feasible']]
        best=max(feasible or valid,key=lambda x:(x[1]['jsr'],x[1]['asr'],x[1]['nc'],x[1]['psnr']) if feasible else (min(x[1]['psnr'],45),x[1]['clean_asr'],x[1]['nc']))
        selected[str(n)]=best[0];best[1]['selected']=True;best[1]['fallback_infeasible']=not bool(feasible);atomic_csv(out/'proposal_calibration.csv',rows)
        print('PROPOSAL LOCKED',n,best,flush=True)
    return selected


def auth_tables(source, out):
    from scipy.stats import binomtest
    d=pd.read_csv(source);d=d[d.method=='proposed'].copy()
    if d.empty:raise ValueError('No proposal rows in E01')
    keys=['host','watermark','n','attack']
    if d.duplicated(keys).any():raise ValueError('Duplicate planned trial')
    for c in ('nc','asr','raw_ber','signature_ber','aligned_raw_ber','psnr_before_auth','psnr_after_auth','psnr_auth_only','delta_psnr','ssim_before_auth','ssim','mse_before_auth','mse_auth_only','mse','authorized_nc'):
        if c not in d:d[c]=np.nan
    if 'auth_status' not in d:raise ValueError('Run revised E01; missing auth_status')
    out.mkdir(parents=True,exist_ok=True)
    def summarize(g):
        total=len(g);passed=int((g.auth_status=='accepted').sum());rejected=int((g.auth_status=='rejected').sum());valid=passed+rejected;error=total-valid
        ci=binomtest(passed,total).proportion_ci()
        row=dict(total=total,pass_count=passed,reject_count=rejected,error_count=error,asr_valid=passed/valid if valid else np.nan,asr_overall=passed/total,asr_ci95_low=ci.low,asr_ci95_high=ci.high,nc_mean=g.nc.mean(),nc_min=g.nc.min(),authorized_nc_mean=g.authorized_nc.mean(),raw_ber=g.raw_ber.mean(),aligned_raw_ber=g.aligned_raw_ber.mean(),signature_ber=g.signature_ber.mean(),nc_count=int(g.nc.notna().sum()))
        for t in (.85,.90,.95):row[f'jsr_{int(t*100)}']=float(((g.nc>=t)&(g.auth_status=='accepted')).sum()/total)
        return row
    def groups(names,frame=d):
        return pd.DataFrame([dict(zip(names,k if isinstance(k,tuple) else (k,)),**summarize(g)) for k,g in frame.groupby(names,sort=False,dropna=False)])
    per_attack=groups(['n','attack','attack_family']);atomic_csv(out/'authentication_per_attack.csv',per_attack)
    atomic_csv(out/'authentication_per_image.csv',groups(['n','host']))
    atomic_csv(out/'authentication_summary.csv',groups(['n'],d[d.attack!='clean']) if (d.attack!='clean').any() else groups(['n']))
    atomic_csv(out/'joint_success_rate.csv',groups(['n','attack_family']))
    emb=d.drop_duplicates(['host','watermark','n']); cols=['host','watermark','n','psnr_before_auth','psnr_after_auth','psnr_auth_only','delta_psnr','ssim_before_auth','ssim','mse_before_auth','mse_auth_only','mse'];atomic_csv(out/'authentication_distortion.csv',emb[cols]);atomic_csv(out/'authentication_distortion_summary.csv',emb.groupby('n')[cols[3:]].mean().reset_index())
    # Host-cluster bootstrap preserves correlation between attacks on one host.
    rng=np.random.default_rng(2024);boot=[]
    for n,g in d[d.attack!='clean'].groupby('n'):
        g=g.assign(accepted=(g.auth_status=='accepted').astype(float),joint=((g.auth_status=='accepted')&(g.nc>=.85)).astype(float));h=g.groupby('host')[['nc','accepted','joint']].mean()
        for name in h:
            a=h[name].dropna().to_numpy()
            if len(a):
                b=rng.choice(a,(2000,len(a)),replace=True).mean(axis=1);boot.append(dict(n=n,metric=name,hosts=len(a),mean=a.mean(),ci95_low=np.quantile(b,.025),ci95_high=np.quantile(b,.975)))
    atomic_csv(out/'authentication_host_bootstrap.csv',boot)
    atomic_csv(out/'authentication_failures.csv',d[d.auth_status!='accepted'])
    atomic_csv(out/'watermark_robustness.csv',per_attack[['n','attack','attack_family','total','nc_count','nc_mean','nc_min','authorized_nc_mean']])
    return per_attack


def export_publication(out, plots=True):
    """Only reproducible result tables, selected plots and compressed raw trials."""
    import shutil
    pub=out/'publication';pub.mkdir(exist_ok=True)
    source=out/'E01_main'/'all_results.csv'
    if source.exists():
        tab=auth_tables(source,pub);main=pd.read_csv(source);main.to_csv(pub/'main_trials.csv.gz',index=False,compression='gzip')
        hess=main[main.method=='proposed_hess']
        if not hess.empty:
            rows=[]
            for (n,a),g in hess.groupby(['n','attack']):
                rows.append(dict(n=n,attack=a,planned=len(g),errors=int((g.status!='ok').sum()),asr_overall=float((g.asr==1).mean()),nc_mean=g.nc.mean(),authorized_nc_mean=g.authorized_nc.mean(),jsr_85=float(((g.asr==1)&(g.authorized_nc>=.85)).mean()),psnr=g.psnr.mean(),ssim=g.ssim.mean()))
            atomic_csv(pub/'hess_authentication_summary.csv',rows)
        for name in ('summary.csv','summary_by_attack.csv','summary_by_size.csv'):
            p=source.parent/name
            if p.exists():shutil.copy2(p,pub/('main_'+name))
        if plots:
            import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
            for n,g in tab.groupby('n'):
                fig,ax=plt.subplots(figsize=(14,4));x=np.arange(len(g));ax.plot(x,g.nc_mean,label='NC');ax.plot(x,g.asr_overall,label='ASR');ax.plot(x,g.jsr_85,label='JSR (NC ≥ 0.85)');ax.set_xticks(x,g.attack,rotation=90);ax.set_ylim(-.1,1.05);ax.legend();fig.tight_layout();fig.savefig(pub/f'robustness_{n}.pdf');plt.close(fig)
    # Keep every original experiment's primary CSV (not generated duplicates/checkpoints).
    for folder in sorted(out.glob('E*_*')):
        if not folder.is_dir():continue
        dest=pub/folder.name;dest.mkdir(exist_ok=True)
        for p in sorted(folder.glob('*.csv')):
            if p.stem.endswith('_summary_auto') or (folder.name=='E01_main' and p.name in ('all_results.csv','summary.csv','summary_by_attack.csv','summary_by_size.csv')):continue
            if p.stat().st_size>1000000:pd.read_csv(p).to_csv(dest/(p.name+'.gz'),index=False,compression='gzip')
            else:shutil.copy2(p,dest/p.name)
    for name in ('locked_config.json','protocol.json','execution_summary.csv','environment.json','calibration_selected.csv'):
        p=out/name
        if p.exists():shutil.copy2(p,pub/name)
    color=out/'E21_color_watermark'
    if color.exists():
        dest=pub/color.name;dest.mkdir(exist_ok=True)
        if (color/'locked_color_config.json').exists():shutil.copy2(color/'locked_color_config.json',dest/'locked_color_config.json')
        for f in (color/'calibration').glob('*/*calibration.csv'):
            shutil.copy2(f,dest/f'calibration_rgb_{f.parent.name}_{f.name}')
        if (color/'images').exists():
            for f in (color/'images').rglob('*.png'):
                target=dest/'images'/f.relative_to(color/'images');target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,target)
        if plots and (color/'color_summary.csv').exists():
            import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
            frame=pd.read_csv(color/'color_summary.csv');frame=frame[frame.attack!='clean']
            for col in ('nc','watermark_psnr','delta_e00','asr_overall'):
                if col not in frame or not frame[col].notna().any():continue
                q=frame.groupby(['method','payload_rgb_size'])[col].mean().unstack();fig,ax=plt.subplots(figsize=(8,4));q.plot.bar(ax=ax);ax.set_ylabel(col);fig.tight_layout();fig.savefig(dest/f'color_{col}.pdf');plt.close(fig)
    for p in (out/'calibration').glob('*/**/*calibration.csv'):
        shutil.copy2(p,pub/f'calibration_{p.parent.name}_{p.name}')
    return pub

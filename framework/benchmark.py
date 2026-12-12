"""Train-only calibration and locked evaluation; 60 attacks + clean."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from methods.legacy_proposed import *
from methods.baselines import embed_paper,extract_paper,verify_paper,prepare,oam_embed,oam_read
from framework.attacks import ATTACKS,TRAIN,TEST,GROUPS,distort,case_seed
from skimage.metrics import structural_similarity
import pandas as pd
from framework.dataset import load
from framework.metrics import quality, metrics, payload_metrics, payload_nc
PAPERS=('liu_tan_2002','ganic_eskicioglu_2005','luo_2021','moulick_2016')
from methods.legacy_proposed_hess import METHOD as HESS_METHOD, VARIANTS as HESS_VARIANTS, default_config as hess_default_config
from dataclasses import asdict
MAIN=('proposed',HESS_METHOD,*PAPERS)
ABLATIONS=('docx_unsigned','luo_corrected_adaptation','heuristic_carriers','fixed_margin','no_sync','no_ecc','direct_update','with_schur','no_arnold','no_gap_filter','no_radius_filter','no_content_binding','legacy_margin','hard_bch','original_version','v4_reference','fixed_plane','no_compensation','no_erasure')
BENCH_KEY=hashlib.sha256(b'public reproducibility key; not a deployment secret').digest()
CAL_ATTACKS=('jpeg70','gn_0.005','gn_0.05','median5','rotation5','hist_eq','brightness0.9','crop20','translate10_0','shear0.10')
def params_default(n):
 return {'liu_tan_2002':{'ll':ALPHA[n]/2},'ganic_eskicioglu_2005':{'ll':.05,'detail':.005},'luo_2021':{'ll':.05,'detail':.005,'T':.03},'moulick_2016':{'ll':ALPHA[n]},'proposed':{'alpha':ALPHA[n],'cap':.4,'tau':5.,'content_threshold':.12},HESS_METHOD:asdict(hess_default_config(n))}
def candidates(m,n):
 if m in ('liu_tan_2002','moulick_2016'):return [{'ll':a} for a in (.005,.01,.02,.03,.05,.08,.12,.2)]
 if m=='ganic_eskicioglu_2005':return [{'ll':.05*f,'detail':.005*f} for f in (.25,.5,1,2,4)]
 if m=='luo_2021':return [{'ll':i/100,'detail':j/1000,'T':.03} for i in range(3,7) for j in range(2,9)]
 raise ValueError(m)
def calibrate(hosts,wms,sizes,outdir,color_payload=False):
 assert set(hosts)<=TRAIN and hosts
 table=[];frozen={str(n):params_default(n) for n in sizes}
 for m in PAPERS:
  cache={h:prepare(im,m) for h,im in hosts.items()}
  for n in sizes:
   scores=[]
   for p in candidates(m,n):
    vals=[]
    for h,im in hosts.items():
     for wn,wm in wms.items():
      w=np.asarray(wm.resize((n,n),Image.Resampling.BICUBIC),float);z,meta=embed_paper(im,w,m,p,cache[h]);pq,sq=quality(im,z)
      ncs=[payload_nc(w,extract_paper(distort(z,a,case_seed(h,wn,n,a)),meta),color_payload) for a in CAL_ATTACKS]
      obj=1/max(pq,1e-9)+1/max(sq,1e-9)+1-np.mean(ncs);vals.append((pq,sq,np.mean(ncs),obj))
    pq,sq,nn,obj=np.mean(vals,axis=0);row=dict(method=m,n=n,params=json.dumps(p,sort_keys=True),psnr=pq,ssim=sq,nc=nn,objective=obj,psnr_floor_met=bool(pq>=45),feasible=bool(pq>=45 and sq>=.98),selected=False);table.append(row);scores.append((p,row));pd.DataFrame(table).to_csv(outdir/'calibration.csv',index=False)
   eligible=[x for x in scores if x[1]['feasible']];best=max(eligible,key=lambda x:(x[1]['nc'],x[1]['psnr'])) if eligible else max(scores,key=lambda x:x[1]['psnr'])
   best[1]['selected']=True;best[1]['fallback_infeasible']=not bool(eligible);pd.DataFrame(table).to_csv(outdir/'calibration.csv',index=False);frozen[str(n)][m]=best[0];print('CALIBRATED',m,n,best,flush=True)
 return frozen
def signature_metrics(im,k,rec,ids,code,cap,tau,angles,reliable=True,exhaustive=False,require_content=True,return_payload=False,arnold=True,compensation=True,erasure=True):
 start_verify=time.perf_counter();want=expected(k,rec,ids,code,cap,tau,BENCH_KEY);true_bits=np.unpackbits(np.frombuffer(want,dtype=np.uint8));coded=enc(true_bits,code)
 chosen,rows=search(im,ids,code,want,rec,angles,reliable,exhaustive,require_content,erasure)
 zero=next(r for r in rows if r['angle']==0);selected=next((r for r in rows if r['ok']),zero);decoded=selected['decoded'];n_decoded=sum(r['decoded'] is not None for r in rows);tag_ok=any(r['tag_ok'] for r in rows)
 distances=[r['content_distance'] for r in rows if r['content_distance'] is not None]
 result=dict(asr=int(chosen is not None),raw_ber=float(np.mean((zero['scores']>0)!=coded)),aligned_raw_ber=float(np.mean((selected['scores']>0)!=coded)) if chosen is not None else None,signature_ber=float(np.mean(decoded!=true_bits)) if decoded is not None else None,decode_failure=int(n_decoded==0),decoded_hypotheses=n_decoded,verified_hypotheses=sum(r['ok'] for r in rows),angle=chosen,n_hypotheses=len(rows),available_hypotheses=len(angles),exhaustive_search=bool(exhaustive),tag_match=int(tag_ok),content_distance=min(distances) if distances else None,tag_bits=128,carrier_bits=len(coded),auth_failure_reason='accepted' if chosen is not None else 'content_mismatch' if tag_ok else 'tag_mismatch' if n_decoded else 'decode_failure')
 result['verify_ms']=1000*(time.perf_counter()-start_verify)
 result['alignment_mode']=selected['alignment'] if chosen is not None else 'rejected'
 if return_payload:
  ws=raw_payload(im,k,rec,chosen,aligned=selected['image'],support=selected['mask'] if chosen is not None else None,sync=len(angles)>1 and chosen is None,arnold=arnold,compensation=compensation)
  return result,ws
 return result
def _case(task):
 h,im,wn,wm,n,conf,attacks,methods,outdir=task
 w=np.asarray(wm.resize((n,n),Image.Resampling.BICUBIC),float);rec=f'{h}|{wn}|{n}';color_payload=wn.startswith('rgb_');layout='rgb_packed' if color_payload else 'gray'
 pc=Config(**conf['proposed']);base=k=g=None;base_ms=geom_ms=0.;bound_rec=None
 if any(m not in PAPERS and m!='luo_corrected_adaptation' for m in methods):
  t=time.perf_counter();base,k,_=embed(im,w,pc.alpha,prep(im));base_ms=1000*(time.perf_counter()-t)
  t=time.perf_counter();g=geometry(base);bound_rec=bind_record(rec,base,pc.content_threshold,layout,host=im);geom_ms=1000*(time.perf_counter()-t)
 items={};rows=[];local_keys={};local_bases={};diagnostics={}
 if any(m in methods for m in ('proposed','no_sync','hard_bch','no_compensation','no_erasure')):
  t=time.perf_counter();z,ids=embed_authentication(base,k,BENCH_KEY,bound_rec,pc,prepared_geometry=g);ms=base_ms+geom_ms+1000*(time.perf_counter()-t);items['proposed']=(z,(ids,'bch',pc.cap,pc.tau,bound_rec),ms);items['no_sync']=items['proposed'];items['hard_bch']=items['proposed'];items['no_compensation']=items['proposed'];items['no_erasure']=items['proposed']
 for method in methods:
  t=time.perf_counter()
  if method in PAPERS:
   z,meta=embed_paper(im,w,method,conf[method]);items[method]=(z,meta,1000*(time.perf_counter()-t))
  elif method=='docx_unsigned':items[method]=(base,None,base_ms)
  elif method=='luo_corrected_adaptation':
   z,meta=embed_paper(im,w,'luo_2021',conf['luo_2021'],corrected=True);items[method]=(z,meta,1000*(time.perf_counter()-t))
  elif method in ('heuristic_carriers','fixed_margin','no_ecc','direct_update','no_gap_filter','no_radius_filter','with_schur','no_arnold','no_content_binding','legacy_margin','original_version','v4_reference','fixed_plane'):
   cap=.4 if method=='original_version' else pc.cap;tau=.03 if method=='fixed_margin' else 40. if method=='original_version' else pc.tau;code='raw' if method=='no_ecc' else 'bch'
   gg,kk=g,k;rr=bound_rec;ms0=base_ms+geom_ms
   if method=='v4_reference':rr=bind_record(rec,base,pc.content_threshold,layout)
   if method in ('with_schur','no_arnold','original_version'):
    start=time.perf_counter();bb,kk,_=embed(im,w,ALPHA[n] if method=='original_version' else pc.alpha,prep(im,schur=method in ('with_schur','original_version')),arnold=method!='no_arnold');gg=geometry(bb);rr=bind_record(rec,bb,pc.content_threshold,layout,host=im);local_bases[method]=bb;ms0=0.;t=start
   local_keys[method]=kk
   z,ids,_,_=embed_sig(gg,kk,rr,code,cap,tau,BENCH_KEY,direct_update=method=='direct_update',gap_min=0 if method=='no_gap_filter' else 40,radius_min=0 if method=='no_radius_filter' else .25,selection='legacy' if method=='original_version' else 'stable' if method=='heuristic_carriers' else 'optimal',margin_model='legacy' if method in ('legacy_margin','original_version') else 'gap' if method=='fixed_margin' else 'certified');items[method]=(z,(ids,code,cap,tau,rr),ms0+1000*(time.perf_counter()-t))
 for method in methods:
  z,meta,ms=items[method];pq,sq=quality(im,z);kk=local_keys.get(method,k);mse=float(np.mean((im.astype(float)-z)**2));maxerr=int(np.max(abs(im.astype(int)-z.astype(int))))
  before=local_bases.get(method,base);qfields={}
  def array_bytes(obj):
   if isinstance(obj,np.ndarray):return obj.nbytes
   if isinstance(obj,dict):return sum(array_bytes(v) for v in obj.values())
   if isinstance(obj,(tuple,list)):return sum(array_bytes(v) for v in obj)
   return 0
  if method in PAPERS or method=='luo_corrected_adaptation':qfields['metadata_array_bytes']=array_bytes(meta)
  elif method!='docx_unsigned':qfields['metadata_array_bytes']=array_bytes(kk)+array_bytes(meta[0]);qfields['content_record_bytes']=len(meta[-1].encode())
  else:qfields['metadata_array_bytes']=array_bytes(kk)+array_bytes(meta)
  if method not in PAPERS and method!='luo_corrected_adaptation':
   pb,sb=quality(im,before);qfields.update(psnr_before_auth=pb,psnr_after_auth=pq,psnr_auth_only=float(psnr(before,z)),delta_psnr=pb-pq,ssim_before_auth=sb,mse_before_auth=float(np.mean((im.astype(float)-before)**2)),mse_auth_only=float(np.mean((before.astype(float)-z)**2)))
  for a in attacks:
   try:
    at=distort(z,a,case_seed(h,wn,n,a));t=time.perf_counter();extra={};verify_ms=0.
    if method in PAPERS or method=='luo_corrected_adaptation':
     ws=extract_paper(at,meta);vt=time.perf_counter();ok,ber=verify_paper(at,meta);verify_ms=1000*(time.perf_counter()-vt);extra=dict(asr=ok,signature_ber=ber,tag_bits=8 if method in ('luo_2021','luo_corrected_adaptation') else 0,carrier_bits=8 if method in ('luo_2021','luo_corrected_adaptation') else 0)
    else:
     if method!='docx_unsigned':
      ids,code,cap,tau,rr=meta;vt=time.perf_counter();extra,raw=signature_metrics(at,kk,rr,ids,code,cap,tau,[0.] if method=='no_sync' else ANGLES,reliable=method not in ('hard_bch','original_version'),require_content=method not in ('no_content_binding','original_version'),return_payload=True,arnold=method!='no_arnold',compensation=method!='no_compensation',erasure=method not in ('v4_reference','original_version','no_erasure'));verify_ms=extra.pop('verify_ms')
      ws=[raw]
     else:ws=[extract(at,kk)];extra=dict(asr=None,tag_bits=0,carrier_bits=0)
    extract_ms=1000*(time.perf_counter()-t)
    row=dict(host=h,split='train' if h in TRAIN else 'test',watermark=wn,n=n,method=method,group='paper_comparison' if method in MAIN else 'ablation',attack=a,attack_family=next((g for g,aa in GROUPS.items() if a in aa),'clean'),psnr=pq,ssim=sq,mse=mse,max_pixel_error=maxerr,embed_ms=ms,extract_ms=extract_ms,**payload_metrics(w,ws,color_payload),**extra);row.update(qfields,payload_layout=layout,payload_rgb_size=n//2 if color_payload else None,nominal_payload_bits=(24*(n//2)**2 if color_payload else 8*n*n),status='ok',auth_status='not_applicable' if row.get('asr') is None else 'accepted' if row['asr']==1 else 'rejected',verification_ms=verify_ms,payload_pipeline_ms=max(0.,row['extract_ms']-verify_ms),attack_changed=bool(np.any(at!=z)),attack_psnr=float(psnr(z,at)));row['authorized_nc']=row['nc'] if row.get('asr')==1 else None;rows.append(row)
   except Exception as e:
    rows.append(dict(host=h,split='train' if h in TRAIN else 'test',watermark=wn,n=n,method=method,group='paper_comparison' if method in MAIN else 'ablation',attack=a,attack_family=next((g for g,aa in GROUPS.items() if a in aa),'clean'),psnr=pq,ssim=sq,mse=mse,embed_ms=ms,**qfields,status='execution_error',auth_status='execution_error',error=f'{type(e).__name__}: {e}',asr=np.nan,nc=np.nan,extract_ms=np.nan,nc_clipped=np.nan,ber_threshold=np.nan,mae=np.nan,rmse=np.nan))
  print(h,wn,n,method,'done',flush=True)
 path=outdir/'cases'/f'{h}__{wn}__{n}.csv';tmp=path.with_suffix('.tmp');pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(path);return len(rows)
def _legacy_case(task):
 from tempfile import TemporaryDirectory
 h,im,wn,wm,n,conf,attacks,methods,outdir=task
 try:return _case(task)
 except Exception as e:print("Isolating failed batch:",type(e).__name__,str(e),flush=True)
 frames=[]
 for method in methods:
  # Use existing core and isolate errors to a single method. Keep all planned rows.
  try:
   with TemporaryDirectory(dir=outdir) as tmp:
    root=Path(tmp);(root/'cases').mkdir();_case((h,im,wn,wm,n,conf,attacks,[method],root))
    frames.append(pd.read_csv(root/'cases'/f'{h}__{wn}__{n}.csv'))
  except Exception as e:
   frames.append(pd.DataFrame([dict(host=h,split='train' if h in TRAIN else 'test',watermark=wn,n=n,method=method,group='paper_comparison' if method in MAIN else 'ablation',attack=a,attack_family=next((g for g,aa in GROUPS.items() if a in aa),'clean'),status='method_error',auth_status='method_error',error=f'{type(e).__name__}: {e}',asr=np.nan,nc=np.nan,psnr=np.nan,ssim=np.nan,embed_ms=np.nan,extract_ms=np.nan,nc_clipped=np.nan,ber_threshold=np.nan,mae=np.nan,rmse=np.nan) for a in attacks]))
 d=pd.concat(frames,ignore_index=True);path=outdir/'cases'/f'{h}__{wn}__{n}.csv';tmp=path.with_suffix('.tmp');d.to_csv(tmp,index=False);tmp.replace(path);return len(d)
def case(task):
    h,im,wn,wm,n,conf,attacks,methods,outdir=task
    new=[m for m in methods if m in (HESS_METHOD,*HESS_VARIANTS)]
    if not new:return _legacy_case(task)
    from framework.hess_benchmark import evaluate_rows
    from tempfile import TemporaryDirectory
    from framework.storage import atomic_csv
    legacy=[m for m in methods if m not in new];frames=[]
    if legacy:
        with TemporaryDirectory(dir=outdir) as tmp:
            root=Path(tmp);(root/'cases').mkdir()
            _legacy_case((h,im,wn,wm,n,conf,attacks,legacy,root))
            frames.append(pd.read_csv(root/'cases'/f'{h}__{wn}__{n}.csv'))
    w=np.asarray(wm.resize((n,n),Image.Resampling.BICUBIC),float)
    for m in new:
        frames.append(pd.DataFrame(evaluate_rows(im,w,h,wn,n,m,conf.get(HESS_METHOD,asdict(hess_default_config(n))),attacks)))
    d=pd.concat(frames,ignore_index=True)
    from framework.attacks import spatial_family
    d['attack_family']=d.attack.map(spatial_family)
    atomic_csv(outdir/'cases'/f'{h}__{wn}__{n}.csv',d);return len(d)

def summarize(outdir):
 fs=sorted((outdir/'cases').glob('*.csv'))
 if not fs:return
 d=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True);d.to_csv(outdir/'all_results.csv',index=False)
 for names,filename in [(['split','group','method','n'],'summary_by_size.csv'),(['split','group','method','attack'],'summary_by_attack.csv'),(['split','group','method','host'],'summary_by_host.csv'),(['split','group','method','attack_family'],'summary_by_family.csv'),(['split','group','method'],'summary.csv')]:
  rows=[]
  for key,x in d.groupby(names,dropna=False):
   clean=x[x.attack=='clean'];att=x[x.attack!='clean'];emb=x.drop_duplicates(['host','watermark','n','method']);a=att['asr'].dropna();c=clean['asr'].dropna()
   rows.append(dict(zip(names,key),cases=len(x),embeddings=len(emb),psnr=emb.psnr.mean(),ssim=emb.ssim.mean(),nc_clean=clean.nc.mean(),nc_attack=att.nc.mean(),nc_clipped_attack=att.nc_clipped.mean(),nc_attack_std=att.nc.std(),nc_attack_min=att.nc.min(),ber_attack=att.ber_threshold.mean(),mae_attack=att.mae.mean(),rmse_attack=att.rmse.mean(),embed_ms_median=emb.embed_ms.median(),extract_ms_median=att.extract_ms.median(),asr_clean=c.mean(),asr_attack=a.mean(),auth_pass=int(a.sum()),auth_total=len(a),auth_clean_pass=int(c.sum()),auth_clean_total=len(c)))
  pd.DataFrame(rows).to_csv(outdir/filename,index=False)
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',default='results/full');p.add_argument('--phase',choices=['calibrate','benchmark','all'],default='all');p.add_argument('--split',choices=['all','train','test'],default='all');p.add_argument('--sizes',default='64,128,256');p.add_argument('--workers',type=int,default=4);p.add_argument('--config');p.add_argument('--ablation',action='store_true');p.add_argument('--ablation-only',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
 hosts,wms=load(a.data);sizes=[int(x) for x in a.sizes.split(',')];assert sizes and len(set(sizes))==len(sizes) and set(sizes)<={64,128,256};assert set(hosts)==TRAIN|TEST and len(wms)==2 and len(ATTACKS)==61
 out=Path(a.out);(out/'cases').mkdir(parents=True,exist_ok=True);train={h:hosts[h] for h in sorted(TRAIN)}
 if a.smoke:
  assert a.phase=='benchmark','Use --smoke with --phase benchmark';hosts={h:hosts[h] for h in ('airplane','athens')};wms=dict(list(wms.items())[:1]);attacks=['clean','jpeg70','jp2_7','rotation5','gn_0.05']
 else:attacks=ATTACKS
 if a.phase in ('calibrate','all'):
  from framework.revision import calibrate_proposal
  conf=calibrate(train,wms,sizes,out)
  for size,p in calibrate_proposal(train,wms,sizes,out).items():conf[size]['proposed']=p
  from framework.hess_benchmark import calibrate_hess
  for size,p in calibrate_hess(train,wms,sizes,out).items():conf[size][HESS_METHOD]=p
 else:conf=json.loads(Path(a.config).read_text()) if a.config else {str(n):params_default(n) for n in sizes}
 if a.phase=='calibrate':
  (out/'locked_config.json').write_text(json.dumps(conf,indent=2));return
 methods=ABLATIONS if a.ablation_only else MAIN+ABLATIONS if a.ablation else MAIN
 protocol=dict(train=sorted(TRAIN),test=sorted(TEST),hosts=sorted(hosts),sizes=sizes,watermarks=sorted(wms),methods=methods,attacks=attacks,conf=conf,smoke=a.smoke,split=a.split)
 manifest=out/'protocol.json'
 if manifest.exists() and json.loads(manifest.read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Use a new output directory for a changed protocol')
 manifest.write_text(json.dumps(protocol,indent=2));(out/'locked_config.json').write_text(json.dumps(conf,indent=2));tasks=[]
 for h,im in hosts.items():
  if a.split=='train' and h not in TRAIN or a.split=='test' and h not in TEST:continue
  for wn,wm in wms.items():
   for n in sizes:
    if a.resume and (out/'cases'/f'{h}__{wn}__{n}.csv').exists():continue
    tasks.append((h,im,wn,wm,n,conf[str(n)],attacks,methods,out))
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for num in pool.map(case,tasks):print('completed rows:',num,flush=True)
 summarize(out)
if __name__=='__main__':main()

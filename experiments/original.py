"""Supplementary experiments; calibration-only tuning and independent host evaluation."""
from framework.benchmark import *
from scipy.stats import wilcoxon, binomtest
from itertools import combinations
from dataclasses import replace

# Subset of the same 60-condition registry. No extra attack definitions.
DIAGNOSTIC=('clean','jpeg70','jp2_7','webp70','gn_0.005','median5','rotation5','scale0.8','crop20')
TARGETS=(40,45,50)

def wm_array(wm,n):return np.asarray(wm.resize((n,n),Image.Resampling.BICUBIC),float)
def metadata_bytes(k):return sum(x.nbytes for x in k if isinstance(x,np.ndarray))
def evaluate(im,w,h,wn,n,method,p,attacks=DIAGNOSTIC,prepared=None):
 if method==HESS_METHOD:
  from framework.hess_benchmark import evaluate_rows
  return evaluate_rows(im,w,h,wn,n,method,p,attacks)
 rec=f'{h}|{wn}|{n}';t=time.perf_counter();row={}
 if method=='proposed':
  pc=Config(**p);diag={}
  z,meta,base,checks=embed_image(im,w,BENCH_KEY,rec,pc,prepared,diagnostics=diag)
  k,ids=meta['k'],meta['ids'];rec=meta['record'];bits=np.unpackbits(np.frombuffer(expected(k,rec,ids,pc.code,pc.cap,pc.tau,BENCH_KEY),dtype=np.uint8));coded=enc(bits,pc.code)
  row.update(checks);row.update(diag);row['metadata_array_bytes']=metadata_bytes(k)+ids.nbytes;row['carrier_bits']=len(coded);row['tag_bits']=128
  ss=score_grid(z,ids,[0.])[0];row['post_rounding_min_signed_margin']=float(np.min((2*coded.astype(float)-1)*ss));row['post_rounding_raw_ber']=float(np.mean((ss>0)!=coded))
 else:
  z,meta=embed_paper(im,w,method,p,prepared)
 row['embed_ms']=1000*(time.perf_counter()-t);row['psnr'],row['ssim']=quality(im,z);row['payload_pixels']=n*n;row['nominal_grayscale_bits']=8*n*n;row['pixels_per_host_pixel']=n*n/(im.shape[0]*im.shape[1]);row['host']=h;row['watermark']=wn;row['n']=n;row['method']=method
 rows=[]
 for a in attacks:
  at=distort(z,a,case_seed(h,wn,n,a));t=time.perf_counter()
  if method=='proposed':
   auth,raw=signature_metrics(at,k,rec,ids,pc.code,pc.cap,pc.tau,ANGLES,return_payload=True);ws=[raw]
  else:
   ws=extract_paper(at,meta);ok,ber=verify_paper(at,meta);auth=dict(asr=ok,signature_ber=ber)
  rows.append(dict(row,attack=a,extract_ms=1000*(time.perf_counter()-t),**metrics(w,ws),**auth))
 return rows

def parameter_grid(n,base):
 yield 'default',1.,dict(base)
 for f in (.25,.5,1.5,2.):yield 'alpha_factor',f,dict(base,alpha=base['alpha']*f)
 for v in (.08,.12,.16):yield 'content_threshold',v,dict(base,content_threshold=v)
 for v in (2.,5.,10.,15.,20.):yield 'tau',v,dict(base,tau=v)

def write_rows(path,rows):
 pd.DataFrame(rows).to_csv(path.with_suffix('.tmp'),index=False);path.with_suffix('.tmp').replace(path)

def run_hyper(hosts,wms,sizes,conf,out,smoke=False):
 rows=[]
 for h,im in hosts.items():
  prepared=prep(im)
  for wn,wm in wms.items():
   for n in sizes:
    w=wm_array(wm,n)
    grid=list(parameter_grid(n,conf[str(n)]['proposed']))
    if smoke:grid=grid[:2]
    for name,val,p in grid:
     try:r=evaluate(im,w,h,wn,n,'proposed',p,('clean','jpeg70') if smoke else DIAGNOSTIC,prepared)
     except ValueError as e:r=[dict(host=h,watermark=wn,n=n,method='proposed',attack=None,error=str(e))]
     rows.extend(dict(x,parameter=name,value=val,params=json.dumps(p,sort_keys=True)) for x in r)
   write_rows(out/'hyperparameter.csv',rows)
 print('hyperparameter complete',len(rows),flush=True)

def run_math(hosts,wms,sizes,conf,out):
 rows=[]
 for h,im in hosts.items():
  for wn,wm in wms.items():
   for n in sizes:
    p=conf[str(n)]['proposed'];w=wm_array(wm,n)
    try:rows+=evaluate(im,w,h,wn,n,'proposed',p,('clean',))
    except ValueError as e:rows.append(dict(host=h,watermark=wn,n=n,error=str(e)))
   write_rows(out/'mathematical.csv',rows)
 print('math complete',len(rows),flush=True)

def strength_candidates(method,n,p):
 key='alpha' if method in ('proposed',HESS_METHOD) else 'll'
 for f in (.125,.25,.5,.75,1.,1.5,2.,3.,4.,6.,8.):
  q=dict(p);q[key]*=f
  if 'detail' in q:q['detail']*=f
  yield f,q

def run_pareto(train,test,wms,sizes,conf,out,smoke=False):
 # Calibration only: select one global parameter configuration per size/method/target.
 cal=[];rows=[];selected=[]
 for n in sizes:
  for method in MAIN:
   p=conf[str(n)][method];cache={h:(prep(im) if method=='proposed' else None if method==HESS_METHOD else prepare(im,method)) for h,im in train.items()}
   cand=list(strength_candidates(method,n,p));cand=cand[3:5] if smoke else cand
   for f,q in cand:
    vals=[]
    for h,im in train.items():
     for wn,wm in wms.items():
      w=wm_array(wm,n)
      try:
       rr=evaluate(im,w,h,wn,n,method,q,('clean',),cache[h])
       if rr[0].get('status','ok')=='ok' and np.isfinite(rr[0]['psnr']):vals.append(rr[0]['psnr'])
      except ValueError:pass
    cal.append(dict(n=n,method=method,factor=f,params=json.dumps(q),mean_psnr=np.mean(vals) if vals else np.nan,n_valid=len(vals),n_expected=len(train)*len(wms)))
   ok=[r for r in cal if r['n']==n and r['method']==method and r['n_valid']==r['n_expected']]
   if not ok:continue
   for target in TARGETS:
    best=min(ok,key=lambda r:abs(r['mean_psnr']-target));q=json.loads(best['params']);selected.append(dict(best,target=target,calibration_gap=best['mean_psnr']-target,within_1db=abs(best['mean_psnr']-target)<=1))
    if abs(best['mean_psnr']-target)>1:continue
    for h,im in test.items():
     for wn,wm in wms.items():
      try:rr=evaluate(im,wm_array(wm,n),h,wn,n,method,q,('clean','jpeg70') if smoke else DIAGNOSTIC)
      except ValueError as e:rr=[dict(host=h,watermark=wn,n=n,method=method,error=str(e))]
      rows.extend(dict(r,target_psnr=target,calibration_psnr=best['mean_psnr'],factor=best['factor'],within_1db=abs(best['mean_psnr']-target)<=1) for r in rr)
   write_rows(out/'pareto_calibration.csv',cal);write_rows(out/'pareto_selected.csv',selected);write_rows(out/'pareto_test.csv',rows)
 print('pareto complete',len(rows),flush=True)

def run_security(hosts,wms,conf,out,smoke=False):
 # Separate positive and negative trials. No attack identity supplied to detector.
 n=64 if '64' in conf else int(next(iter(conf)));p=Config(**conf[str(n)]['proposed']);cases=[];rows=[];rng=np.random.default_rng(2024)
 for h,im in hosts.items():
  for wn,wm in wms.items():
   try:z,m,_,_=embed_image(im,wm_array(wm,n),BENCH_KEY,f'{h}|{wn}|{n}',p);cases.append((h,wn,im,z,m))
   except ValueError as e:rows.append(dict(host=h,watermark=wn,scenario='embedding_failure',error=str(e)))
 def trial(h,wn,scenario,z,m,key,positive,other=None):
  ok,angle,_=authenticate(z,m,key);rows.append(dict(host=h,watermark=wn,scenario=scenario,positive=int(positive),accepted=int(ok),angle=angle,other=other,content_distance=content_distance(rot(z,angle) if angle else z,m['record']),diagnostic_nc=nc(wm_array(wms[wn],n),raw_payload(z,m['k'],m['record'],angle,sync=angle is None))))
 for h,wn,im,z,m in cases:
  trial(h,wn,'genuine',z,m,BENCH_KEY,True)
  trial(h,wn,'unwatermarked',im,m,BENCH_KEY,False)
  trial(h,wn,'record_tamper',z,dict(m,record=m['record']+'|tamper'),BENCH_KEY,False)
  fields=record_fields(m['record']);fields['descriptor'][0]=(fields['descriptor'][0]+1)%256
  trial(h,wn,'descriptor_tamper',z,dict(m,record=CONTENT_PREFIX+json.dumps(fields,sort_keys=True,separators=(',',':'))),BENCH_KEY,False)
  u,v,s,a,nn=m['k'];ss=s.copy();ss[0,0]+=1
  trial(h,wn,'matrix_tamper',z,dict(m,k=(u,v,ss,a,nn)),BENCH_KEY,False)
  # Cache decoded tags: different keys change expected tag only, not image or grid.
  decoded={np.packbits(b).tobytes() for x in score_grid(z,m['ids'],ANGLES) for b in decoded_candidates(x,p.code)}
  for j in range(2 if smoke else 40):
   wrong=rng.bytes(32);want=expected(m['k'],m['record'],m['ids'],p.code,p.cap,p.tau,wrong)
   rows.append(dict(host=h,watermark=wn,scenario='wrong_key',positive=0,accepted=int(any(hmac.compare_digest(x,want) for x in decoded)),other=j))
  # Descriptor-bound authentication is perceptual, not exact pixel integrity.
  for side in (32,64,128):
   modified=z.copy();y=x=(512-side)//2;modified[y:y+side,x:x+side]=255-modified[y:y+side,x:x+side]
   trial(h,wn,f'local_content_{side}',modified,m,BENCH_KEY,False)
  wrong=bytearray(BENCH_KEY);wrong[0]^=1
  trial(h,wn,'single_bit_key',z,m,bytes(wrong),False)
  if len(cases)>1:
   other_case=next(q for q in cases if (q[0],q[1])!=(h,wn));other_image=other_case[3]
   collage=z.copy();collage[:256]=other_image[:256];trial(h,wn,'collage_half',collage,m,BENCH_KEY,False)
   transplant=other_image.copy()
   for i in carrier_indices(m['ids']):
    y,x=divmod(int(i),32);transplant[16*y:16*y+16,16*x:16*x+16]=z[16*y:16*y+16,16*x:16*x+16]
   trial(h,wn,'carrier_transplant',transplant,m,BENCH_KEY,False)
  for hh,ww,ii,zz,mm in cases:
   if hh==h and ww==wn:continue
   trial(h,wn,'wrong_host' if hh!=h else 'wrong_watermark',zz,m,BENCH_KEY,False,f'{hh}|{ww}')
  write_rows(out/'security_trials.csv',rows)
 df=pd.DataFrame(rows);valid=df.dropna(subset=['accepted']);summ=[]
 for (scenario,pos),g in valid.groupby(['scenario','positive']):
  count=int(g.accepted.sum());total=len(g);ci=binomtest(count,total).proportion_ci();summ.append(dict(scenario=scenario,positive=pos,trials=total,accepted=count,acceptance_rate=count/total,tar=count/total if pos else np.nan,far=count/total if not pos else np.nan,frr=1-count/total if pos else np.nan,trr=1-count/total if not pos else np.nan,ci95_low=ci.low,ci95_high=ci.high))
 write_rows(out/'security_summary.csv',summ);print('security complete',len(rows),flush=True)

def run_stats(source,out):
 d=pd.read_csv(source);d=d[(d.attack!='clean')&(d['group']=='paper_comparison')];rng=np.random.default_rng(2024);rows=[];pairs=[]
 for split,ds in d.groupby('split'):
  pivot=ds.groupby(['host','method']).nc.mean().unstack()
  for m in pivot:
   a=pivot[m].dropna().to_numpy()
   if not len(a):continue
   boot=rng.choice(a,(2000,len(a)),replace=True).mean(axis=1);rows.append(dict(split=split,method=m,hosts=len(a),mean=a.mean(),std=a.std(ddof=1) if len(a)>1 else np.nan,median=np.median(a),worst=a.min(),ci95_low=np.quantile(boot,.025),ci95_high=np.quantile(boot,.975)))
  for reference_method in ('proposed',HESS_METHOD):
   if reference_method not in pivot:continue
   pp=[]
   for m in pivot.columns.difference([reference_method]):
    v=(pivot[reference_method]-pivot[m]).dropna().to_numpy();pv=wilcoxon(v).pvalue if len(v) and np.any(v!=0) else 1.;pp.append(dict(split=split,reference_method=reference_method,baseline=m,hosts=len(v),mean_difference=np.mean(v) if len(v) else np.nan,wins=int((v>1e-9).sum()),ties=int((abs(v)<=1e-9).sum()),losses=int((v< -1e-9).sum()),p_value=pv))
   running=0
   for j,r in enumerate(sorted(pp,key=lambda r:r['p_value'])):
    running=max(running,min(1.,(len(pp)-j)*r['p_value']));r['holm_p']=running;pairs.append(r)
 write_rows(out/'host_bootstrap.csv',rows);write_rows(out/'paired_wilcoxon.csv',pairs)

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--out',default='results/extra');p.add_argument('--config');p.add_argument('--sizes',default='64,128,256');p.add_argument('--experiment',choices=['all','hyper','math','pareto','security','stats'],default='all');p.add_argument('--source',default='results/test/all_results.csv');p.add_argument('--smoke',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if a.experiment=='stats':run_stats(a.source,out);return
 hosts,wms=load(a.data);sizes=list(map(int,a.sizes.split(',')));conf=json.loads(Path(a.config).read_text()) if a.config else {str(n):params_default(n) for n in sizes};train={h:hosts[h] for h in sorted(TRAIN)};test={h:hosts[h] for h in sorted(TEST)}
 if a.smoke:train=dict(list(train.items())[:1]);test=dict(list(test.items())[:2]);wms=dict(list(wms.items())[:1]);sizes=sizes[:1]
 if a.experiment in ('all','hyper'):run_hyper(train,wms,sizes,conf,out,a.smoke)
 if a.experiment in ('all','math'):run_math(test,wms,sizes,conf,out)
 if a.experiment in ('all','pareto'):run_pareto(train,test,wms,sizes,conf,out,a.smoke)
 if a.experiment in ('all','security'):run_security(test,wms,conf,out,a.smoke)
if __name__=='__main__':main()

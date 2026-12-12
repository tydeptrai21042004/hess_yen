"""Small independent correctness checks on real images and BCH errors."""
import argparse,tempfile
from framework.dataset import load,load_color
from methods.legacy_proposed import *
from methods.baselines import embed_paper,extract_paper,verify_paper
from framework.attacks import ATTACKS,distort
from framework.benchmark import params_default,PAPERS,BENCH_KEY

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--host',default='athens');p.add_argument('--size',type=int,default=64);a=p.parse_args()
 hosts,wms=load(a.data);im=hosts[a.host];w=np.asarray(next(iter(wms.values())).resize((a.size,a.size),Image.Resampling.BICUBIC),float);n=a.size;key=BENCH_KEY
 assert len(ATTACKS)==61 and len(set(ATTACKS))==61
 rng=np.random.default_rng(2024);assert bch.setup(18)[2]==131
 for _ in range(100):
  bits=rng.integers(0,2,128,dtype=np.uint8);c=bch.encode(bits);c[rng.choice(255,18,replace=False)]^=1;assert np.array_equal(bits,fast(c.astype(float)-.5))
 print('BCH: 100/100 eighteen-error recoveries',flush=True)
 # Candidate generation is independent of original bits; only this test uses them as ground truth.
 bits=rng.integers(0,2,128,dtype=np.uint8);c=bch.encode(bits);idx=rng.choice(255,20,replace=False);c[idx]^=1;scores=2*c.astype(float)-1;scores[idx[:3]]*=.01
 assert any(np.array_equal(bits,d) for d in decoded_candidates(scores,'bch'))
 print('Reliability list: 20-error low-confidence synthetic test PASS',flush=True)
 z,m,base,ch=embed_image(im,w,key,'validation',Config(ALPHA[n]));assert ch['iwt_exact'] and ch['arnold_exact'] and ch['ideal_w_rel']<1e-8
 for name in ['schur_rel','svd_rel','second_svd_rel','rebuild_spectrum_rel']:assert ch[name]<1e-10
 # Physical extraction, never given original tag or attack identity.
 with tempfile.TemporaryDirectory() as d:
  save_meta(Path(d)/'metadata.npz',m);m=load_meta(Path(d)/'metadata.npz');ww,ok,angle=recover(z,m,key);assert ok and nc(w,ww)>.99
  assert not authenticate(z,m,b'wrong key of at least 16 bytes')[0]
  bad=dict(m,record='tampered');assert not authenticate(z,bad,key)[0]
  assert not authenticate(im,m,key)[0]
 print('DOCX algebra, metadata roundtrip, clean authentication, wrong-key and record rejection: PASS',flush=True)
 for method in PAPERS:
  out,meta=embed_paper(im,w,method,params_default(n)[method]);ws=extract_paper(out,meta);assert all(x.shape==w.shape and np.isfinite(x).all() for x in ws);print(method, 'clean',float(np.mean([nc(w,x) for x in ws])), 'ASR',verify_paper(out,meta)[0],flush=True)
 # Exact geometry and selected ids are identical; only matrix update differs.
 g=geometry(base);k=m['k'];a1,i1,_,_=embed_sig(g,k,'matched','bch',.4,40.,key);a2,i2,_,_=embed_sig(g,k,'matched','bch',.4,40.,key,direct_update=True);assert np.array_equal(i1,i2);assert a1.shape==a2.shape==im.shape
 print('Matched direct/Givens ablation: PASS',flush=True)
 for name in ATTACKS:
  out=distort(z,name);assert out.shape==im.shape and out.dtype==np.uint8
 print('All 61 conditions return valid RGB arrays',flush=True)
 from methods.color_payload import pack_rgb,unpack_rgb,resize_rgb
 from framework.metrics import payload_metrics
 logo=load_color(a.data)
 for size in (64,128):
  rgb_w=resize_rgb(logo,size);packed=pack_rgb(rgb_w);assert np.array_equal(unpack_rgb(packed),rgb_w)
  assert np.isclose(np.linalg.norm(packed),np.linalg.norm(rgb_w))
  diag={};zz,mm,bb,_=embed_image(im,packed,key,'color-test',Config(ALPHA[len(packed)]),diagnostics=diag,layout='rgb_packed',check=False)
  assert diag['certified_slack_min']>0 and diag['orth_max']<1e-12 and diag['spectrum_rel_max']<1e-12
  from methods.adaptive import plan,carrier_indices,carrier_planes,PLANES
  cost,best,*_=plan(geometry(bb),mm['conf'].tau);values=cost[np.arange(len(cost)),best];optimal=np.argsort(values,kind='stable')[:255];ids=carrier_indices(mm['ids']);assert set(optimal)==set(ids);assert np.array_equal(carrier_planes(mm['ids']),PLANES[best[ids]])
  with tempfile.TemporaryDirectory() as tmp:
   save_meta(Path(tmp)/'color.npz',mm);mm=load_meta(Path(tmp)/'color.npz');rec,ok,angle=recover(zz,mm,key);assert ok and rec.shape==rgb_w.shape and nc(rgb_w,rec)>.99
  want=expected(mm['k'],mm['record'],mm['ids'],mm['conf'].code,mm['conf'].cap,mm['conf'].tau,key)
  for aa in ('clean','jpeg70','rotation5'):
   at=distort(zz,aa);short,srows=search(at,mm['ids'],'bch',want,mm['record']);full,frows=search(at,mm['ids'],'bch',want,mm['record'],exhaustive=True);assert (short is None)==(full is None) or any(r["alignment"]=="affine" and r["ok"] for r in srows)
  assert not authenticate(im,mm,key)[0]
  assert not authenticate(zz,dict(mm,record='tampered'),key)[0]
  for method in PAPERS:
   out,meta=embed_paper(im,packed,method,params_default(len(packed))[method]);ws=extract_paper(out,meta);res=payload_metrics(packed,ws,True);assert all(np.isfinite(res[k]) for k in ('nc','nc_R','nc_G','nc_B','watermark_psnr','delta_e00'))
  print(f'RGB {size}: packing, optimal carriers, certificate slack, metadata, authenticated recovery, early/exhaustive equivalence, four baselines PASS',flush=True)
 # Independent perturbation sanity checks for the stated pre-rounding sufficient bound.
 for _ in range(100):
  a0=rng.normal(size=(4,4));u,s,v=np.linalg.svd(a0);e=rng.normal(size=(4,4));eps=.001;e*=eps/np.linalg.norm(e,2);up=np.linalg.svd(a0+e)[0][:,0];bound=perturbation_bound(s[None,:],eps)[0];d=lambda u:abs(u[1])-abs(u[2]);assert abs(d(up)-d(u[:,0]))<=bound+1e-12
 print('100 synthetic perturbation-bound checks PASS',flush=True)
 for errors,erasures in ((0,36),(5,26),(10,16),(15,6),(18,0)):
  for _ in range(100):
   bits=rng.integers(0,2,128,dtype=np.uint8);v=bch.encode(bits);ix=rng.choice(255,errors+erasures,replace=False);v[ix[:errors]]^=1;v[ix[errors:]]=rng.integers(0,2,erasures,dtype=np.uint8);assert np.array_equal(bits,decode_erasures(2*v.astype(float)-1,ix[errors:]))
 print('BCH error-and-erasure: 500/500 boundary cases PASS',flush=True)
if __name__=='__main__':main()

"""Independent correctness/real-image regressions for D-IWT–Hess–SVD."""
import argparse,tempfile
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[name]="1"
from pathlib import Path
import numpy as np
from PIL import Image
from framework.dataset import load,load_color
from framework.attacks import ATTACKS,SPATIAL_CROPS,distort,TEST
from framework.benchmark import BENCH_KEY
from methods import legacy_proposed_hess as hess
from methods.transforms import color,wave,nc,psnr
from methods.color_payload import pack_rgb,resize_rgb


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--full',action='store_true');a=p.parse_args()
    hosts,wms=load(a.data);key=BENCH_KEY
    y,_=color(hosts['athens']);A=wave(y[:256,:256])[0].astype(float)
    Q,U,s,V,G=hess._basis(A,hess.METHOD);H=(U*s)@V
    assert np.linalg.norm(Q@H@Q.T-A)/np.linalg.norm(A)<1e-12
    assert np.linalg.norm(Q.T@Q-np.eye(len(Q)))/len(Q)<1e-12
    assert np.max(abs(np.tril(H,-2)))<1e-9 and np.ptp(G)>.1
    P=np.random.default_rng(22).normal(size=A.shape);D=Q@(G*(U@P@V))@Q.T;X=U.T@((Q.T@D@Q)/G)@V.T
    assert np.linalg.norm(X-P)/np.linalg.norm(P)<1e-12
    print('Hessenberg/SVD reconstruction and nonuniform operator inverse: PASS',flush=True)
    assert len(ATTACKS)==61 and len(SPATIAL_CROPS)==50 and not set(ATTACKS)&set(SPATIAL_CROPS)
    for attack in SPATIAL_CROPS:
        im=distort(hosts['athens'],attack);assert im.shape==(512,512,3) and im.dtype==np.uint8
    probe=np.full((512,512,3),127,np.uint8);at=distort(probe,'cornerloss_tl_25');assert not at[:256,:256].any() and np.array_equal(at[256:],probe[256:]) and np.array_equal(at[:256,256:],probe[:256,256:])
    print('50 spatial attack outputs and exact upper-left 25% deletion: PASS',flush=True)
    names=sorted(TEST) if a.full else ['airplane','athens'];selected=wms if a.full else dict(list(wms.items())[:1]);rows=[]
    for n in (64,128,256):
        for name in names:
            for wn,wm in selected.items():
                w=np.asarray(wm.resize((n,n),Image.Resampling.BICUBIC),float);im=hosts[name]
                z,m,b=hess.embed_image(im,w,key,f'{name}|{wn}|{n}');r=hess.analyze(z,m,key);q=hess.analyze(distort(z,'cornerloss_tl_25'),m,key)
                assert z.shape==im.shape and r['asr'] and q['asr'] and r['authorized'].shape==w.shape and q['authorized'].shape==w.shape
                clean=nc(w,r['authorized']);crop=nc(w,q['authorized']);assert np.isfinite(clean) and np.isfinite(crop)
                rows.append((n,psnr(im,z),clean,crop,r['authenticated_tiles'],q['authenticated_tiles']))
                print(f'{name} {wn} {n}: PSNR={rows[-1][1]:.3f} clean_NC={clean:.5f} crop_NC={crop:.5f} tiles={r["authenticated_tiles"]}/{q["authenticated_tiles"]}',flush=True)
    w=np.asarray(next(iter(wms.values())).resize((64,64),Image.Resampling.BICUBIC),float);im=hosts['athens'];z,m,b=hess.embed_image(im,w,key,'security')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'meta.npz';hess.save_meta(path,m);loaded=hess.load_meta(path);assert hess.recover(z,loaded,key)[1]
        assert not hess.recover(z,loaded,b'wrong key with sufficient length')[1]
        assert not hess.recover(im,loaded,key)[1]
        assert not hess.recover(z,dict(loaded,record='tamper'),key)[1]
        ref=loaded['reference'].copy();ref[0,0]^=1;assert not hess.recover(z,dict(loaded,reference=ref),key)[1]
    print('Metadata roundtrip, wrong key, unwatermarked image, record/reference tamper: PASS',flush=True)
    for method in hess.VARIANTS:
        z,m,_=hess.embed_image(im,w,key,'ablation',method=method);r=hess.analyze(z,m,key);assert r['raw'].shape==w.shape and np.isfinite(r['raw']).all() and r['asr']
    print('Five V6 ablation implementations: PASS',flush=True)
    for n in (64,128):
        w=resize_rgb(load_color(a.data),n);z,m,_=hess.embed_image(im,pack_rgb(w),key,'rgb',layout='rgb_packed');out,ok,_=hess.recover(z,m,key);assert ok and out.shape==w.shape
    print('RGB packed 64 and 128: PASS',flush=True)
    d=np.asarray(rows)
    print(f'HESS VALIDATION PASS: {len(d)} clean/corner-loss pairs; PSNR>=45: {int((d[:,1]>=45).sum())}; clean NC>=.99: {int((d[:,2]>=.99).sum())}; crop NC>=.85: {int((d[:,3]>=.85).sum())}; clean/crop minimum NC={d[:,2].min():.6f}/{d[:,3].min():.6f}',flush=True)
if __name__=='__main__':main()

"""Structural checks and exact comparison against the unmodified supplied script."""
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from methods import proposed as p
from framework.dataset import load
from framework.manuscript_benchmark import binary_watermark, binary_scores, KEY, ITERATIONS, apply_attack
from tests import reference_hess_sha as ref


def run_tests(data='data'):
    print(p.self_test())
    hosts,wms=load(data, reference_decode=True)
    assert (p.DEFAULT.q,p.DEFAULT.T,p.DEFAULT.redundancy,KEY,ITERATIONS)==(ref.q,ref.T,ref.REDUNDANCY,ref.PRIVATE_KEY,ref.ARNOLD_ITER)
    assert p.capacity_bits(512,512)==3276
    assert p.select_blocks(512,512,5120,KEY)==ref.generate_block_indices((512,512),4,5120,KEY)
    rng=np.random.default_rng(11)
    w=rng.integers(0,2,(32,32),dtype=np.uint8)
    assert np.array_equal(p.arnold_transform(w,ITERATIONS),ref.arnold_transform(w,ITERATIONS))
    assert np.array_equal(p.arnold_transform(w,ITERATIONS,True),ref.invert_arnold_transform(w,ITERATIONS))
    count=attacked=0
    with TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for h,host in hosts.items():
            # All original hosts, both dataset watermarks; lossless files isolate the algorithm.
            hp,wp,zp,fp,rp,ap=[str(tmp/x) for x in ('host.png','watermark.png','marked.png','flags.txt','recovered.png','attacked.png')]
            assert cv2.imwrite(hp,host[:,:,::-1])
            for wn,wm in wms.items():
                assert cv2.imwrite(wp,np.asarray(wm))
                w=binary_watermark(wm,32);diag=[]
                z,f=p.embed(host,w,KEY,ITERATIONS,diagnostics=diag)
                zr=ref.embed(hp,wp,zp,fp,ITERATIONS)
                fr=np.loadtxt(fp,dtype=np.uint8)
                assert np.array_equal(z,zr[:,:,::-1]),(h,wn,'watermarked pixels')
                assert np.array_equal(f,fr),(h,wn,'flags')
                assert f.shape==(5120,) and len(diag)==5120
                assert np.array_equal(z[:,:,:2],host[:,:,:2])
                assert all(r['d_selected']==min(r['d_q'],r['d_h']) for r in diag)
                assert max(r['d_h'] for r in diag)<=p.DEFAULT.q**2/4+1e-7
                got=p.extract(z,f,32,KEY,ITERATIONS)
                rr=ref.extract(zp,fp,rp,arnold_iter=ITERATIONS)
                assert np.array_equal(got*255,rr),(h,wn,'clean recovery')
                # Validate diagnostics-free execution and representative attacks on first pair.
                if count==0:
                    plain,pf=p.embed(host,w,KEY,ITERATIONS)
                    assert np.array_equal(z,plain) and np.array_equal(f,pf)
                    for attack in ('jpeg90','blur1','randomloss50','cornerloss_tl_25'):
                        at=apply_attack(z,attack,42)
                        assert cv2.imwrite(ap,at[:,:,::-1])
                        rr=ref.extract(ap,fp,rp,arnold_iter=ITERATIONS)
                        assert np.array_equal(p.extract(at,f,32,KEY,ITERATIONS)*255,rr),attack
                        attacked+=1
                count+=1
                print(h,wn,'exact pixels/flags/recovery',binary_scores(w,got),flush=True)
    print(f'PASS: {count} exact clean pairs and {attacked} attacked extraction comparisons.')
    # Variable size is an experimental adapter, not a change to 32x32 defaults.
    for n in (16,57):
        w=rng.integers(0,2,(n,n),dtype=np.uint8)
        z,f=p.embed(host,w)
        assert len(f)==5*n*n and p.extract(z,f,n).shape==(n,n)
    try:p.embed(host,np.zeros((58,58),dtype=np.uint8))
    except ValueError:pass
    else:raise AssertionError('Over-capacity payload accepted')
    print('PASS: capacity checks.')
if __name__=='__main__':run_tests()

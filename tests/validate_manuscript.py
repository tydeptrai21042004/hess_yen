from pathlib import Path
import numpy as np
from methods import proposed as p
from framework.dataset import load
from framework.manuscript_benchmark import binary_watermark, binary_scores, KEY, ITERATIONS, PAPER_HOSTS


def run_tests(data='data'):
    print(p.self_test())
    hosts,wms=load(data)
    for h in PAPER_HOSTS:
        for wn,wm in wms.items():
            w=binary_watermark(wm,32);diag=[];z,f=p.embed(hosts[h],w,KEY,ITERATIONS,diagnostics=diag)
            plain,pf=p.embed(hosts[h],w,KEY,ITERATIONS)
            assert np.array_equal(z,plain) and np.array_equal(f,pf)
            assert np.array_equal(z[:,:,:2],hosts[h][:,:,:2])
            assert all(r['d_selected']==min(r['d_q'],r['d_h']) for r in diag)
            assert max(r['d_h'] for r in diag)<=p.DEFAULT.q**2/4+1e-7
            got=p.extract(z,f,32,KEY,ITERATIONS)
            print(h,wn,binary_scores(w,got),'Q/H',int((f==0).sum()),int((f==1).sum()))
    print('PASS structural checks; nonzero decoding errors are reported, not suppressed.')
if __name__=='__main__':run_tests()

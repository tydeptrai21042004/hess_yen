"""Exact separable worst-bit cost minimization over six rotation planes."""
import numpy as np
from methods.geometry import rgb,iw,unblocks
PLANES=np.array([(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)])

def carrier_indices(ids):
    ids=np.asarray(ids); return np.where(ids>=1024,(ids-1024)//6,ids)

def carrier_planes(ids):
    ids=np.asarray(ids);return PLANES[np.where(ids>=1024,(ids-1024)%6,3)]

def plan(g,rho,gap_min=40.,radius_min=.25):
    from methods.authentication import perturbation_bound
    a=g[4];u,s,_=np.linalg.svd(a);p,q=PLANES.T
    x,z=u[:,p,0],u[:,q,0];r=np.hypot(x,z);th=np.arctan2(abs(z),abs(x))
    en=np.sum(a[:,p,:]**2+a[:,q,:]**2,axis=2);bound=perturbation_bound(s,rho)
    margin=np.maximum(.03,1.01*bound[:,None]/np.maximum(r,1e-12));beta=np.arcsin(np.minimum(margin,.99)/np.sqrt(2))
    cost=4*en*np.sin((abs(th-np.pi/4)+beta)/2)**2
    idx=np.arange(len(a));rr,cc=idx//32,idx%32
    valid=(r>=radius_min)&((s[:,0]-s[:,1])[:,None]>=gap_min)&(margin<=.25)&((rr>=2)&(rr<30)&(cc>=2)&(cc<30))[:,None]
    cost=np.where(valid,cost,np.inf)
    best=cost.argmin(axis=1);return cost,best,x,z,r,th,en,bound,margin,beta,s

def embed_adaptive(g,k,rec,code,cap,rho,key,diagnostics=None):
    from methods.authentication import expected,enc
    y,c,b1,b2,a,*_=g
    cost,best,x,z,r,th,en,bound,margin,beta,s=plan(g,rho)
    val=cost[np.arange(len(a)),best];eligible=np.flatnonzero(np.isfinite(val));L=len(enc(np.zeros(128,np.uint8),code))
    if len(eligible)<L:raise ValueError(f'capacity: {len(eligible)} eligible, {L} required')
    ids=eligible[np.argsort(val[eligible],kind='stable')[:L]];ids=ids[np.random.default_rng(81023).permutation(L)];j=best[ids];p,q=PLANES[j].T;packed=1024+6*ids+j
    bits=np.unpackbits(np.frombuffer(expected(k,rec,packed,code,cap,rho,key),dtype=np.uint8));coded=enc(bits,code)
    xx,zz,rr,tt,bb=x[ids,j],z[ids,j],r[ids,j],th[ids,j],beta[ids,j]
    target=np.where(coded==1,np.minimum(tt,np.pi/4-bb),np.maximum(tt,np.pi/4+bb));tx=np.copysign(rr*np.cos(target),xx);tz=np.copysign(rr*np.sin(target),zz)
    phi=np.arctan2(xx*tz-zz*tx,xx*tx+zz*tz);co=np.cos(phi)[:,None];si=np.sin(phi)[:,None];out=a.copy();out[ids,p]=co*a[ids,p]-si*a[ids,q];out[ids,q]=si*a[ids,p]+co*a[ids,q]
    if diagnostics is not None:
        actual=np.sum((out[ids]-a[ids])**2,axis=(1,2));pred=4*np.sin(phi/2)**2*en[ids,j];sm=(2*coded.astype(float)-1)*(np.cos(target)-np.sin(target))
        diagnostics.update(pre_rounding_min_signed_margin=float(sm.min()),pre_rounding_mean_signed_margin=float(sm.mean()),eligible=len(eligible),pool=len(eligible),orth_max=float(np.max(abs(co**2+si**2-1))),spectrum_rel_max=float(np.max(np.linalg.norm(np.linalg.svd(out[ids],compute_uv=False)-s[ids],axis=1)/np.maximum(np.linalg.norm(a[ids],axis=(1,2)),1e-12))),distortion_residual_max=float(np.max(abs(actual-pred))),cost_sum=float(actual.sum()),worst_bit_cost_sum=float(val[ids].sum()),certified_epsilon=float(rho),certified_slack_min=float(np.min(rr*margin[ids,j]-bound[ids])),gap_min_selected=float(np.min(s[ids,0]-s[ids,1])),stability_min_selected=float(np.min((s[ids,0]-s[ids,1])*rr)),stability_mean_selected=float(np.mean((s[ids,0]-s[ids,1])*rr)))
    return rgb(iw((iw((unblocks(out),*b2[1:]),False),*b1[1:]),False),c),packed,bits,coded

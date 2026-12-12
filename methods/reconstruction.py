"""Bounded reference-assisted registration and payload reconstruction (V5).
Reference pixels never enter the authentication decoder.
"""
import base64
import cv2
import numpy as np
from methods.transforms import color,rgb,extract
cv2.setNumThreads(1)
SIDE=128

def thumbnail(im):
    return cv2.resize(color(im)[0].astype(np.float32),(SIDE,SIDE),interpolation=cv2.INTER_AREA).round().clip(0,255).astype(np.uint8)

def encode_reference(im):return base64.b64encode(thumbnail(im).tobytes()).decode('ascii')
def reference(fields):
    try:
        raw=base64.b64decode(fields['reference'],validate=True)
        if len(raw)!=SIDE**2:return None
        return np.frombuffer(raw,np.uint8).reshape(SIDE,SIDE).astype(np.float32)
    except (KeyError,TypeError,ValueError):return None

def _warp(im,A):
    mat=A.copy();mat[:,2]*=4
    flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP
    z=cv2.warpAffine(im,mat,(512,512),flags=flags,borderMode=cv2.BORDER_CONSTANT)
    support=cv2.warpAffine(np.ones((512,512),np.float32),mat,(512,512),flags=flags,borderMode=cv2.BORDER_CONSTANT)>=.999
    return z,support

def _corr(a,b,mask):
    if mask.sum()<100:return -1.
    x=a[mask].astype(float);y=b[mask].astype(float);x-=x.mean();y-=y.mean()
    return float(x@y/max(np.linalg.norm(x)*np.linalg.norm(y),1e-9))

def registration(im,ref):
    """ECC uses only the received thumbnail and authenticated reference.
    Accept only bounded, correlation-improving transformations.
    """
    if ref is None:return None
    obs=thumbnail(im).astype(np.float32);mask=(obs>2)|(ref<8)
    baseline=_corr(ref,obs,mask)
    if baseline>.995:return None
    best=None;best_score=baseline+.006
    for scale in (1.,1.12):
        A=np.array([[scale,0,(1-scale)*63.5],[0,scale,(1-scale)*63.5]],np.float32)
        try:
            _,A=cv2.findTransformECC(ref/255.,obs/255.,A,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,65,1e-5),None,5)
        except cv2.error:continue
        s=np.linalg.svd(A[:,:2],compute_uv=False);center=A[:,:2]@np.array([63.5,63.5])+A[:,2]-63.5
        if not np.isfinite(A).all() or s.min()<.72 or s.max()>1.32 or np.linalg.det(A[:,:2])<=0 or np.max(abs(center))>15 or np.max(abs(A[:,:2]-np.diag(np.diag(A[:,:2]))))>.20:continue
        al=cv2.warpAffine(obs,A,(SIDE,SIDE),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP);support=cv2.warpAffine(np.ones_like(obs),A,(SIDE,SIDE),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)>.999
        if support.mean()<.60:continue
        score=_corr(ref,al,support & ((al>2)|(ref<8)))
        if score>best_score:best_score=score;best=A.copy()
    if best is None:return None
    z,mask=_warp(im,best);return z,mask,best,best_score

def observed_mask(im,ref,support=None):
    """Conservative zero-region detection. This is a heuristic, not integrity proof."""
    if support is None:support=np.ones(im.shape[:2],bool)
    if ref is None:return support
    ref_full=cv2.resize(ref,(512,512),interpolation=cv2.INTER_LINEAR)
    black=(im.max(axis=2)<=2).astype(np.uint8)
    black=cv2.morphologyEx(black,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(black,8)
    missing=np.zeros_like(support)
    for i in range(1,count):
        if stats[i,cv2.CC_STAT_AREA]<256:continue
        region=labels==i
        if np.mean(ref_full[region]>12)>.65:missing|=region
    return support & ~missing

def compensate(im,ref,mask):
    """Paired monotone intensity calibration on observed low-frequency samples."""
    y,c=color(im);y=y.astype(np.float32)
    if ref is None:return im
    obs=cv2.resize(y,(SIDE,SIDE),interpolation=cv2.INTER_AREA);valid=cv2.resize(mask.astype(np.float32),(SIDE,SIDE),interpolation=cv2.INTER_AREA)>.99
    x=obs[valid];t=ref[valid]
    if len(x)>256 and np.mean(abs(x-t))>1.5 and np.std(x)>5:
        # Monotone piecewise-linear map using median pairs in equal-frequency bins.
        order=np.argsort(x);parts=np.array_split(order,16);xp=np.array([np.median(x[p]) for p in parts]);yp=np.maximum.accumulate([np.median(t[p]) for p in parts]);xp,unique=np.unique(xp,return_index=True);yp=yp[unique]
        if len(xp)>=4:
            fit=np.interp(x,xp,yp);base=np.mean(abs(x-t));err=np.mean(abs(fit-t))
            if err<.80*base and base-err>1.0 and np.corrcoef(x,t)[0,1]>.80:
                # Linear extrapolation with bounded slopes; preserve local high frequencies.
                left=np.clip((yp[1]-yp[0])/max(xp[1]-xp[0],1e-6),.25,4);right=np.clip((yp[-1]-yp[-2])/max(xp[-1]-xp[-2],1e-6),.25,4)
                y=np.interp(y,xp,yp);original=color(im)[0];y=np.where(original<xp[0],yp[0]+left*(original-xp[0]),y);y=np.where(original>xp[-1],yp[-1]+right*(original-xp[-1]),y)
    if not mask.all():y=np.where(mask,y,cv2.resize(ref,(512,512),interpolation=cv2.INTER_CUBIC))
    # Chroma does not enter the spectral estimator; use replicated rounded luminance
    # to avoid RGB clipping introducing an additional color-dependent error.
    if mask.all() and np.array_equal(y,color(im)[0]):return im
    return np.repeat(np.rint(y).clip(0,255).astype(np.uint8)[...,None],3,axis=2)

def raw_payload(im,k,record,angle=None,aligned=None,support=None,sync=True,arnold=True,compensation=True):
    from methods.authentication import record_fields
    from methods.geometry import rot
    fields=record_fields(record);ref=reference(fields or {})
    if aligned is None:
        aligned=rot(im,angle) if angle else im
        if angle:support=rot(np.full_like(im,255),angle).min(axis=2)==255
        elif sync and ref is not None:
            trial=registration(im,ref)
            if trial is not None:aligned,support,_,_=trial
    if compensation and ref is not None:
        mask=observed_mask(aligned,ref,support);aligned=compensate(aligned,ref,mask)
    return extract(aligned,k,arnold=arnold)

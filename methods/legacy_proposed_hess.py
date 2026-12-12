"""Distributed, original-reference-assisted IWT–Hessenberg–SVD (V6).

Each 256x256 tile carries an independently keyed full grayscale/packed payload.
No original watermark, second-SVD watermark factors, or target bits are stored.
Hessenberg structural weighting is deliberately nonuniform so it is not merely
an orthogonal similarity preceding a singular-values-only embedding.
"""
from dataclasses import dataclass, asdict
import hashlib, hmac, json
from functools import lru_cache
import numpy as np
import scipy.linalg as la
import cv2
from methods.transforms import color, rgb, wave, iw, blocks, unblocks, arn
from methods.adaptive import PLANES, plan, carrier_indices, carrier_planes
from methods.authentication import enc, decoded_candidates, tag_matches
from methods.reconstruction import observed_mask, registration
from methods.erasure import decode_erasures

METHOD = 'proposed_hess'
VARIANTS = ('hess_global', 'distributed_no_hess', 'distributed_no_redundancy',
            'distributed_uniform_fusion', 'distributed_fixed_alpha')
VERSION = 'D-IWT-Hess-SVD-v1'

@dataclass(frozen=True)
class HessConfig:
    alpha: float = 1.2  # wavelet coefficient units, NOT the V5 alpha
    tau: float = .5     # local Givens perturbation parameter
    threshold: float = .12
    margin: float = .035
    def __post_init__(self):
        if not (np.isfinite(self.alpha) and 0 < self.alpha <= 100 and
                np.isfinite(self.tau) and 0 < self.tau <= 20 and
                0 < self.threshold < 1 and 0 < self.margin <= .25):
            raise ValueError('Invalid Hess configuration')


def default_config(n):
    if n not in (64,128,256): raise ValueError("Unsupported payload size")
    return HessConfig(alpha=1.2 if n<256 else .65)


def _key(key):
    if not isinstance(key, bytes) or len(key) < 16:
        raise ValueError('Use a secret key of at least 16 bytes')


def _tiles(method):
    if method == 'hess_global':
        return [(0, 512, 0, 512)]
    if method == 'distributed_no_redundancy':
        # Same local full payload mechanism, but only one spatial copy.
        return [(0, 256, 0, 256)]
    return [(i, i+256, j, j+256) for i in (0,256) for j in (0,256)]


def _slice(a, tile):
    y,Y,x,X = tile
    return a[y:Y,x:X]


def _rng(key, record, tile):
    msg = json.dumps([VERSION, record, list(tile)], separators=(',',':')).encode()
    return np.random.default_rng(int.from_bytes(hmac.digest(key,msg,'sha256')[:16], 'little'))


def _indices(n, side):
    # Keep payload out of LL whenever the detail bands have sufficient space.
    return (1,2,3) if 3*side*side >= n*n else (0,1,2,3)


def _basis(a, method):
    # All basis inputs are original-host bands; cache by exact contents, not
    # image name or mutable metadata. Never cache watermark or target bits.
    a=np.ascontiguousarray(a,dtype='<f8')
    return _cached_basis(a.shape,a.tobytes(),method=='distributed_no_hess')


@lru_cache(maxsize=48)
def _cached_basis(shape, raw, no_hess):
    a=np.frombuffer(raw,dtype='<f8').reshape(shape)
    m = len(a)
    if no_hess:
        H, Q = a, np.eye(m)
        gain = np.ones_like(H)
    else:
        H, Q = la.hessenberg(a, calc_q=True)
        # Zero-structure-aware weighting in Hessenberg coordinates. Bounded
        # gains prevent unstable division. Normalize energy across positions.
        ii,jj = np.indices(H.shape)
        gain = np.where(ii > jj+1, 1.15, .85)
        gain /= np.sqrt(np.mean(gain**2))
    U,s,V = la.svd(H, full_matrices=False)
    return Q,U,s,V,gain


def _strength(alpha, s, m, method):
    if method == 'distributed_fixed_alpha': return alpha
    # Bounded host-adaptive modulation using RMS singular value per entry.
    texture = np.linalg.norm(s)/m
    return alpha*float(np.clip(np.sqrt((texture+5.)/20.), .8, 1.3))


def _payload_map(n, m, count, key, record, tile):
    # Uniformly repeated samples, keyed across all selected coefficient slots.
    total = count*m*m
    rng = _rng(key,record,tile)
    index = np.resize(rng.permutation(n*n), total)
    index = index[rng.permutation(total)]
    sign = rng.choice(np.array([-1.,1.]), size=total)
    return index, sign


def _embed_tile(y, w, key, record, tile, conf, method):
    n=len(w); bands=list(wave(y)); m=len(bands[0]); selected=_indices(n,m)
    idx, sign=_payload_map(n,m,len(selected),key,record,tile)
    # Center pixel values; Arnold scrambling plus keyed interleaving/signs.
    p=(arn(w).ravel()-127.5)/127.5
    for j,b in enumerate(selected):
        Q,U,s,V,G=_basis(bands[b],method)
        a=_strength(conf.alpha,s,m,method)
        sl=slice(j*m*m,(j+1)*m*m)
        X=(p[idx[sl]]*sign[sl]).reshape(m,m)
        delta=Q@(G*(U@X@V))@Q.T
        bands[b]=np.rint(bands[b]+a*delta).astype(np.int64)
    return iw(bands)


def _extract_tile(y, ref, n, key, record, tile, conf, method):
    bands=wave(ref.astype(np.int64)); observed=wave(y.astype(np.int64)); m=len(bands[0]); selected=_indices(n,m)
    idx, sign=_payload_map(n,m,len(selected),key,record,tile)
    values=np.empty(len(idx))
    for j,b in enumerate(selected):
        Q,U,s,V,G=_basis(bands[b],method)
        a=_strength(conf.alpha,s,m,method)
        delta=observed[b].astype(float)-bands[b]
        X=U.T@((Q.T@delta@Q)/G)@V.T/a
        sl=slice(j*m*m,(j+1)*m*m)
        values[sl]=X.ravel()*sign[sl]
    p=np.bincount(idx,weights=values,minlength=n*n)/np.bincount(idx,minlength=n*n)
    return arn((127.5*(p+1)).reshape(n,n),inv=True)


def _auth_geometry(y):
    # Exactly 1024 independent 4x4 blocks on a 128x128 DWT LL band.
    # Local tiles use one DWT level; the 512 global control uses two.
    from methods.transforms import dwt
    if len(y)==256:
        b=wave(y.astype(float),False)
        return blocks(b[0]), lambda out: iw((unblocks(out),*b[1:]),False)
    b1,b2=dwt(y)
    return blocks(b2[0]), lambda out: iw((iw((unblocks(out),*b2[1:]),False),*b1[1:]),False)


def _manifest(meta):
    return dict(version=VERSION, n=meta['n'], record=meta['record'], layout=meta['layout'],
                method=meta['method'], conf=asdict(meta['conf']),
                reference_sha256=hashlib.sha256(np.ascontiguousarray(meta['reference']).tobytes()).hexdigest(),
                ids=[x.tolist() for x in meta['ids']])


def _tag(manifest, i, key):
    return hmac.digest(key, json.dumps([manifest,i], sort_keys=True,separators=(',',':')).encode(), 'sha256')[:16]


def _auth_plan(y, conf, rng):
    a,_=_auth_geometry(y)
    # Same V5 six-plane cost/perturbation model, on local carrier geometry.
    # Low texture may cause a capacity failure: never silently claim certification.
    cost,best,x,z,r,th,en,bound,margin,beta,s=plan((None,None,None,None,a),conf.tau,gap_min=12.)
    margin=np.maximum(margin,conf.margin)
    beta=np.arcsin(np.minimum(margin,.99)/np.sqrt(2))
    cost=np.where(np.isfinite(cost),4*en*np.sin((abs(th-np.pi/4)+beta)/2)**2,np.inf)
    best=cost.argmin(axis=1);val=cost[np.arange(len(a)),best]
    eligible=np.flatnonzero(np.isfinite(val))
    if len(eligible)<255:
        raise ValueError(f'Local authentication capacity {len(eligible)}/255')
    ids=eligible[np.argsort(val[eligible],kind='stable')[:255]]
    ids=ids[rng.permutation(255)]
    return (1024+6*ids+best[ids]).astype(np.int32), (x,z,r,th,beta)


def _auth_embed(y, ids, state, tag):
    a,rebuild=_auth_geometry(y);x,z,r,th,beta=state
    i=carrier_indices(ids);j=(ids-1024)%6;p,q=PLANES[j].T
    coded=enc(np.unpackbits(np.frombuffer(tag,np.uint8)),'bch')
    xx,zz,rr,tt,bb=x[i,j],z[i,j],r[i,j],th[i,j],beta[i,j]
    target=np.where(coded==1,np.minimum(tt,np.pi/4-bb),np.maximum(tt,np.pi/4+bb))
    tx=np.copysign(rr*np.cos(target),xx);tz=np.copysign(rr*np.sin(target),zz)
    phi=np.arctan2(xx*tz-zz*tx,xx*tx+zz*tz);co=np.cos(phi)[:,None];si=np.sin(phi)[:,None]
    out=a.copy();out[i,p]=co*a[i,p]-si*a[i,q];out[i,q]=si*a[i,p]+co*a[i,q]
    return rebuild(out)


def _auth_scores(y,ids):
    a,_=_auth_geometry(y);u,_,_=np.linalg.svd(a[carrier_indices(ids)])
    p,q=carrier_planes(ids).T;i=np.arange(len(ids));x,z=abs(u[i,p,0]),abs(u[i,q,0])
    return (x-z)/np.maximum(np.hypot(x,z),1e-12)


def embed_image(host,w,key,record,conf=None,method=METHOD,layout='gray'):
    _key(key);host=np.asarray(host);w=np.asarray(w,float);conf=conf or default_config(len(w))
    if host.shape!=(512,512,3) or host.dtype!=np.uint8 or w.shape not in ((64,64),(128,128),(256,256)) or not np.isfinite(w).all() or np.any((w<0)|(w>255)):
        raise ValueError('Expected uint8 RGB 512x512 and finite square 64/128/256 watermark')
    if method not in (METHOD,*VARIANTS) or layout not in ('gray','rgb_packed') or not isinstance(record,str):raise ValueError('Invalid method/layout/record')
    ref,c=color(host);out=ref.copy();tiles=_tiles(method)
    for tile in tiles:
        _slice(out,tile)[:]=_embed_tile(_slice(ref,tile),w,key,record,tile,conf,method)
    base=rgb(out,c);base_y,_=color(base)
    plans=[_auth_plan(_slice(base_y,tile),conf,_rng(key,record,tile)) for tile in tiles]
    meta=dict(reference=ref.astype(np.uint8),n=len(w),record=record,layout=layout,method=method,conf=conf,ids=[p[0] for p in plans])
    manifest=_manifest(meta);z=base_y.astype(float)
    for i,(tile,(ids,state)) in enumerate(zip(tiles,plans)):
        _slice(z,tile)[:]=_auth_embed(_slice(base_y,tile),ids,state,_tag(manifest,i,key))
    return rgb(z,c),meta,base


def _check_meta(meta):
    if meta['method'] not in (METHOD,*VARIANTS) or meta['layout'] not in ('gray','rgb_packed') or meta['n'] not in (64,128,256) or not isinstance(meta['record'],str):raise ValueError('Invalid metadata')
    if meta['reference'].shape!=(512,512) or meta['reference'].dtype!=np.uint8 or not isinstance(meta['conf'],HessConfig):raise ValueError('Invalid reference/config')
    if len(meta['ids'])!=len(_tiles(meta['method'])):raise ValueError('Invalid region count')
    for ids in meta['ids']:
        if ids.shape!=(255,) or not np.issubdtype(ids.dtype,np.integer) or np.any((ids<1024)|(ids>=7168)) or len(np.unique(carrier_indices(ids)))!=255:raise ValueError('Invalid carrier IDs')


def _alignment(im,ref):
    # Same received pixels for verification; no reference pixels inserted into tags.
    r=cv2.resize(ref.astype(np.float32),(128,128),interpolation=cv2.INTER_AREA)
    mask=observed_mask(im,r)
    if mask.mean()<.98: return im,mask,'direct_missing'
    reg=registration(im,r)
    if reg is not None:
        z,support,*_=reg
        return z,observed_mask(z,r,support),'affine'
    obs=cv2.resize(color(im)[0].astype(np.float32),(128,128),interpolation=cv2.INTER_AREA)
    def corr(a,b):
        a=a.ravel()-a.mean();b=b.ravel()-b.mean()
        return float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-9))
    baseline=corr(r,obs);best=(max(.93,baseline+.04),None)
    for side in range(90,127,2):
        small=cv2.resize(obs,(side,side),interpolation=cv2.INTER_AREA)
        score=cv2.matchTemplate(r,small,cv2.TM_CCOEFF_NORMED)
        _,v,_,loc=cv2.minMaxLoc(score)
        if v>best[0]:best=(v,(side,loc))
    if best[1] is not None:
        side,(x,y)=best[1];z=np.zeros_like(im);support=np.zeros(im.shape[:2],bool)
        z[y*4:(y+side)*4,x*4:(x+side)*4]=cv2.resize(im,(side*4,side*4),interpolation=cv2.INTER_LINEAR)
        support[y*4:(y+side)*4,x*4:(x+side)*4]=True
        return z,observed_mask(z,r,support),'crop_search'
    return im,mask,'direct'


def analyze(im,meta,key):
    """Raw diagnostic recovery + authenticated release, never uses target watermark.

    Missing tiles are discarded if full tiles survive. Partial tiles may supply
    diagnostic estimates only; reference fill is never used as authentication.
    """
    _key(key);_check_meta(meta)
    im=np.asarray(im)
    if im.shape!=(512,512,3) or im.dtype!=np.uint8:raise ValueError('Expected registered-size RGB input')
    ref=meta['reference'];conf=meta['conf'];method=meta['method'];n=meta['n'];tiles=_tiles(method)
    aligned,mask,mode=_alignment(im,ref);y,_=color(aligned);manifest=_manifest(meta)
    raw=[];weights=[];auth=[];auth_weights=[];support=[];bers=[];distances=[]
    # Try direct first for tile authentication when affine is only a hypothesis.
    direct_y,_=color(im);direct_mask=observed_mask(im,cv2.resize(ref.astype(np.float32),(128,128),interpolation=cv2.INTER_AREA))
    for i,tile in enumerate(tiles):
        rr=_slice(ref,tile);yy=_slice(y,tile);mm=_slice(mask,tile);fraction=float(mm.mean());support.append(fraction)
        if fraction<.10:continue
        # Content mismatch proxy uses block means (not per-pixel integrity).
        def evidence(ty,tm):
            valid=float(tm.mean());a=cv2.resize(ty.astype(np.float32),(8,8),interpolation=cv2.INTER_AREA);b=cv2.resize(rr.astype(np.float32),(8,8),interpolation=cv2.INTER_AREA)
            complete=cv2.resize(tm.astype(np.float32),(8,8),interpolation=cv2.INTER_AREA)>=.999
            d=float(np.mean(abs(a[complete]-b[complete]))/255) if complete.any() else 1.
            if valid<.80 or d>conf.threshold:return False,d,np.nan
            ids=meta['ids'][i];step=len(ty)//32
            good=tm.reshape(32,step,32,step).all(axis=(1,3)).ravel()[carrier_indices(ids)]
            erased=np.flatnonzero(~good)
            if len(erased)>36:return False,d,np.nan
            scores=_auth_scores(ty,ids);want=_tag(manifest,i,key)
            truth=enc(np.unpackbits(np.frombuffer(want,np.uint8)),'bch')
            ber=float(np.mean((scores[good]>0)!=truth[good]))
            if len(erased):
                order=np.argsort(abs(scores),kind='stable');order=order[good[order]]
                candidates=(decode_erasures(scores,np.r_[erased,order[:k-len(erased)]]) for k in sorted(set([len(erased),max(len(erased),16),max(len(erased),24),36])))
                ok=tag_matches((b for b in candidates if b is not None),want)
            else:ok=tag_matches(decoded_candidates(scores,'bch'),want)
            return ok,d,ber
        ok,d,ber=evidence(yy,mm);ty,tm=yy,mm
        if not ok and mode in ('affine','crop_search'):
            dy,dm=_slice(direct_y,tile),_slice(direct_mask,tile);o2,d2,b2=evidence(dy,dm)
            if o2:ok,d,ber,ty,tm=o2,d2,b2,dy,dm
        distances.append(d);bers.append(ber)
        # Fill only for raw estimate of partial tile; original reference is not a watermark.
        pred=_extract_tile(np.where(mm,yy,rr),rr,n,key,meta['record'],tile,conf,method)
        if fraction<.98:pred=127.5+(pred-127.5)/max(fraction,.35)
        weight=fraction**4/(1+20*d)
        raw.append((pred,fraction));weights.append(weight)
        if ok:
            if ty is yy and tm is mm:ap=pred
            else:
                ap=_extract_tile(np.where(tm,ty,rr),rr,n,key,meta['record'],tile,conf,method)
                if tm.mean()<.98:ap=127.5+(ap-127.5)/max(float(tm.mean()),.35)
            auth.append(ap);auth_weights.append(float(tm.mean())**4/(1+20*d))
    if raw:
        full=[j for j,(_,f) in enumerate(raw) if f>=.98];use=full or list(range(len(raw)))
        raw_w=np.average([raw[j][0] for j in use],axis=0,weights=None if method=='distributed_uniform_fusion' else [weights[j] for j in use])
    else:raw_w=np.zeros((n,n))
    authorized=np.clip(np.average(auth,axis=0,weights=None if method=='distributed_uniform_fusion' else auth_weights),0,255) if auth else None
    finite=[b for b in bers if np.isfinite(b)]
    return dict(raw=raw_w,authorized=authorized,asr=int(bool(auth)),authenticated_tiles=len(auth),observed_tiles=sum(s>=.98 for s in support),support=support,alignment_mode=mode,raw_ber=float(np.mean(finite)) if finite else None,content_distance=min(distances) if distances else None)


def recover(im,meta,key):
    r=analyze(im,meta,key);w=r['authorized']
    if w is not None and meta['layout']=='rgb_packed':
        from methods.color_payload import unpack_rgb
        w=unpack_rgb(w)
    return w,bool(r['asr']),r['alignment_mode']


def save_meta(path,meta):
    _check_meta(meta);np.savez_compressed(path,reference=meta['reference'],ids=np.stack(meta['ids']),manifest=json.dumps(_manifest(meta),sort_keys=True))


def load_meta(path):
    with np.load(path,allow_pickle=False) as d:
        m=json.loads(str(d['manifest']));meta=dict(reference=d['reference'],ids=list(d['ids']),n=int(m['n']),record=m['record'],layout=m['layout'],method=m['method'],conf=HessConfig(**m['conf']))
    _check_meta(meta)
    if _manifest(meta)!=m:raise ValueError('Metadata manifest mismatch')
    return meta

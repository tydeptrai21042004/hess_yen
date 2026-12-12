from methods.geometry import *
from methods import bch
from methods.fastbch import fast
from methods.adaptive import carrier_indices,carrier_planes
from methods.erasure import decode_erasures
ANGLES=np.arange(-5,5.01,.5).tolist()

def decoded_candidates(scores, code, reliable=True, erased=None, erasure=True):
    """Bounded Chase-I list, independent of the secret and true tag.

    Hard decision plus all nonempty flip subsets of the three least reliable
    bits. Every returned tag must still be checked using HMAC.
    """
    scores=np.asarray(scores, dtype=float)
    first=dec(scores,code)
    if first is not None: yield first
    if code!='bch' or not reliable: return
    if erasure:
        known=np.asarray([] if erased is None else erased,dtype=int)
        if len(known)>36:return
        order=np.argsort(np.abs(scores),kind="stable");order=order[~np.isin(order,known)]
        for n in sorted(set([len(known),max(len(known),8),max(len(known),16),max(len(known),24),36])):
            if not n:continue
            b=decode_erasures(scores,np.r_[known,order[:n-len(known)]])
            if b is not None:yield b
    weak=np.argsort(np.abs(scores),kind='stable')[:3]
    for mask in range(1,1<<len(weak)):
        z=scores.copy();idx=weak[[bool(mask & (1<<j)) for j in range(len(weak))]]
        z[idx]=np.where(z[idx]>0,-1.,1.)
        b=dec(z,code)
        if b is not None and (first is None or not np.array_equal(b,first)): yield b

def tag_matches(candidates,want):
    return any(hmac.compare_digest(np.packbits(b).tobytes(),want) for b in candidates)

def enc(bits,code):return bch.encode(bits) if code=='bch' else bits.copy() if code=='raw' else encode(bits,4)
def dec(s,code):return fast(s) if code=='bch' else (s>0).astype(np.uint8) if code=='raw' else decode(s,4)
def expected(k,rec,ids,code,cap,rho,key=KEY):
 U,V,S,alpha,n=k;pack=lambda a:np.ascontiguousarray(a,dtype='<f8').tobytes()
 msg=(b'IWT-SVD-Givens-v5|' if np.any(np.asarray(ids)>=1024) else b'IWT-SVD-Certified-Givens-v4|')+pack(U)+pack(V)+pack(S)+json.dumps([alpha,n,rec,code,cap,rho]).encode()+np.asarray(ids,dtype='<i4').tobytes()
 return hmac.digest(key,msg,'sha256')[:16]
def embed_sig(g,k,rec,code,cap,rho,key=KEY,direct_update=False,gap_min=40.,radius_min=.25,diagnostics=None,selection="optimal",margin_model="certified"):
 y,c,b1,b2,a,x,z,r,th,gap,std,energy,singular=g
 L=len(enc(np.zeros(128,dtype=np.uint8),code))
 sigma=singular[:,0]
 stability=np.maximum(gap*r,1e-12)
 denominator=stability if margin_model=='gap' else np.maximum(sigma*r,1e-12)
 # The absolute decision |u_2|-|u_3| changes by at most 2 delta/(g-delta).
 # The normalized margin must exceed that bound divided by the original radius.
 bound=perturbation_bound(singular,rho) if margin_model=='certified' else np.zeros(len(a))
 if margin_model=='certified':
  margin=np.maximum(.03,1.01*bound/np.maximum(r,1e-12))
 else:
  margin=np.maximum(.03,rho/denominator) if rho>1 else np.full(len(a),rho)
 beta=np.arcsin(np.minimum(margin,.99)/np.sqrt(2))
 cost=4*np.sin((abs(th-np.pi/4)+beta)/2)**2*energy
 p=np.arange(len(a));rr,cc=p//32,p%32
 valid=(r>=radius_min)&(gap>=gap_min)&(margin<=.25)&(rr>=2)&(rr<30)&(cc>=2)&(cc<30)
 eligible=np.flatnonzero(valid)
 pool=eligible[np.argsort(cost[eligible],kind='stable')[:max(L,int(np.ceil(cap*len(eligible))))]]
 # Uniform perturbation model: gap*radius is the stability proxy. The
 # low-cost pool bounds the worst-bit rotation cost. No true bits used.
 if selection=='optimal':
  rank=-cost[pool]
 elif selection=='stable':
  scale=max(float(np.median(cost[pool])),1e-12) if len(pool) else 1.
  norm=max(float(np.median(stability[pool])),1e-12) if len(pool) else 1.
  rank=stability[pool]/norm-cost[pool]/scale
 else: rank=std[pool]
 ids=pool[np.argsort(-rank,kind='stable')[:L]]
 if len(ids)!=L:raise ValueError(f'capacity: {len(ids)} eligible, {L} required')
 ids=ids[np.random.default_rng(81023).permutation(L)]
 bits=np.unpackbits(np.frombuffer(expected(k,rec,ids,code,cap,rho,key),dtype=np.uint8));coded=enc(bits,code);t=np.where(coded==1,np.minimum(th[ids],np.pi/4-beta[ids]),np.maximum(th[ids],np.pi/4+beta[ids]));tx=np.copysign(r[ids]*np.cos(t),x[ids]);tz=np.copysign(r[ids]*np.sin(t),z[ids]);phi=np.arctan2(x[ids]*tz-z[ids]*tx,x[ids]*tx+z[ids]*tz);co=np.cos(phi)[:,None];si=np.sin(phi)[:,None];out=a.copy();out[ids,1]=co*a[ids,1]-si*a[ids,2];out[ids,2]=si*a[ids,1]+co*a[ids,2];
 if direct_update:
  uu,ss,vv=np.linalg.svd(a[ids]);uu[:,1,0]=tx;uu[:,2,0]=tz;out[ids]=(uu*ss[:,None,:])@vv
 if diagnostics is not None:
  G=np.broadcast_to(np.eye(4),(L,4,4)).copy();G[:,1,1]=G[:,2,2]=co[:,0];G[:,1,2]=-si[:,0];G[:,2,1]=si[:,0]
  actual=np.sum((out[ids]-a[ids])**2,axis=(1,2));pred=4*np.sin(phi/2)**2*energy[ids]
  diagnostics.update(pre_rounding_min_signed_margin=float(np.min((2*coded.astype(float)-1)*(np.cos(t)-np.sin(t)))),pre_rounding_mean_signed_margin=float(np.mean((2*coded.astype(float)-1)*(np.cos(t)-np.sin(t)))),eligible=len(eligible),pool=len(pool),orth_max=float(np.max(np.linalg.norm(G.transpose(0,2,1)@G-np.eye(4),axis=(1,2)))),spectrum_rel_max=float(np.max(np.linalg.norm(np.linalg.svd(out[ids],compute_uv=False)-np.linalg.svd(a[ids],compute_uv=False),axis=1)/np.maximum(np.linalg.norm(a[ids],axis=(1,2)),1e-12))),distortion_residual_max=float(np.max(abs(actual-pred))),cost_sum=float(actual.sum()),worst_bit_cost_sum=float(cost[ids].sum()),certified_epsilon=float(rho) if margin_model=='certified' else None,certified_slack_min=float(np.min(r[ids]*margin[ids]-bound[ids])) if margin_model=='certified' else None,stability_min_selected=float(stability[ids].min()),stability_mean_selected=float(stability[ids].mean()),gap_min_selected=float(gap[ids].min()))
 im=rgb(iw((iw((unblocks(out),*b2[1:]),False),*b1[1:]),False),c);return im,ids,bits,coded
def perturbation_bound(singular,epsilon):
    """Absolute sign-invariant decision bound for a spectral-norm disturbance.

    Weyl + projection onto the orthogonal complement of the leading left
    singular vector of A (Gram matrix AA^T). No claim about RGB attacks
    satisfying epsilon is made here.
    """
    g=singular[:,0]**2-singular[:,1]**2
    delta=2*singular[:,0]*epsilon+epsilon**2
    out=np.full(len(g),np.inf)
    np.divide(2*delta,g-delta,out=out,where=g>delta)
    return out

CONTENT_PREFIX='content-v1:'

def descriptor(im):
    # Spatially anchored, low-frequency RGB descriptor, exact 8x8 block means.
    return np.rint(np.asarray(im,dtype=float).reshape(8,64,8,64,3).mean(axis=(1,3))).astype(np.uint8)

def bind_record(record,im,threshold=.12,layout='gray',host=None):
    if not 0<threshold<1:raise ValueError('Invalid content threshold')
    if layout not in ('gray','rgb_packed'):raise ValueError('Invalid payload layout')
    d=dict(record=record,descriptor=descriptor(im).ravel().tolist(),threshold=float(threshold),layout=layout)
    if host is not None:
        from methods.reconstruction import encode_reference
        d['reference']=encode_reference(host)
    return CONTENT_PREFIX+json.dumps(d,sort_keys=True,separators=(',',':'))

def record_fields(record):
    if not isinstance(record,str) or not record.startswith(CONTENT_PREFIX):return None
    try:
        d=json.loads(record[len(CONTENT_PREFIX):]);v=np.asarray(d['descriptor'],dtype=float)
        if v.shape!=(192,) or not np.isfinite(v).all() or np.any((v<0)|(v>255)) or not 0<float(d['threshold'])<1 or d['layout'] not in ('gray','rgb_packed'):return None
        if 'reference' in d:
            from methods.reconstruction import reference
            if reference(d) is None:return None
        return d
    except (ValueError,TypeError,KeyError):return None

def content_distance(im,record):
    d=record_fields(record)
    if d is None:return float('inf')
    return float(np.mean(np.abs(descriptor(im).ravel().astype(float)-np.asarray(d['descriptor'])))/255.)

def content_matches(im,record):
    d=record_fields(record)
    return d is not None and content_distance(im,record)<=float(d['threshold'])

def scores_from_y(y,ids):
    ll=np.asarray(y,dtype=float).reshape(128,4,128,4).sum(axis=(1,3))/4
    u,_,_=np.linalg.svd(blocks(ll)[carrier_indices(ids)]);p,q=carrier_planes(ids).T;j=np.arange(len(ids));x,v=abs(u[j,p,0]),abs(u[j,q,0]);return (x-v)/np.maximum(np.hypot(x,v),1e-12)

def score_iter(im,ids,angles):
    y=Image.fromarray(color(im)[0].clip(0,255).astype(np.uint8))
    for angle in angles:
        yield angle,scores_from_y(y if angle==0 else y.rotate(angle,resample=Image.Resampling.BILINEAR),ids)

def score_grid(im,ids,angles=ANGLES):
    return np.stack([z for _,z in score_iter(im,ids,angles)])

def search(im,ids,code,want,record,angles=ANGLES,reliable=True,exhaustive=False,require_content=True,erasure=True):
    """Direct, then bounded affine, then rotation hypotheses. No reference fill in authentication."""
    from methods.reconstruction import reference,registration,observed_mask
    fields=record_fields(record);ref=reference(fields or {});evaluated=[];accepted=[]
    direct_mask=observed_mask(im,ref) if ref is not None else None
    angles=sorted(angles,key=lambda a:(abs(a),a))
    def evaluate(angle,z,image,mask=None,mode='rotation'):
        first=matched=None
        erased=None
        if mask is not None:
            good=mask.reshape(32,16,32,16).all(axis=(1,3)).ravel()[carrier_indices(ids)]
            erased=np.flatnonzero(~good)
        # Erased samples are not evidence: never run a hard decoder on missing carriers.
        if erased is not None and len(erased):
            def candidates():
                if code!='bch' or not reliable or not erasure or len(erased)>36:return
                order=np.argsort(abs(z),kind='stable');order=order[~np.isin(order,erased)]
                for n in sorted(set([len(erased),max(len(erased),16),max(len(erased),24),36])):
                    b=decode_erasures(z,np.r_[erased,order[:n-len(erased)]])
                    if b is not None:yield b
            it=candidates()
        else:it=decoded_candidates(z,code,reliable,erasure=erasure)
        for b in it:
            if first is None:first=b
            if hmac.compare_digest(np.packbits(b).tobytes(),want):matched=b;break
        tag_ok=matched is not None
        distance=content_distance(image,record) if tag_ok and require_content else None
        ok=tag_ok and (not require_content or (distance is not None and fields is not None and distance<=float(fields['threshold'])))
        evaluated.append(dict(angle=angle,scores=z,decoded=matched if tag_ok else first,tag_ok=tag_ok,content_distance=distance,ok=ok,alignment=mode,image=image if mode=='affine' else None,mask=mask))
        if ok:accepted.append(angle)
        return ok
    for angle,z in score_iter(im,ids,angles):
        image=im if angle==0 else rot(im,angle)
        mask=direct_mask
        if angle and direct_mask is not None:
            mask=rot(np.repeat((direct_mask.astype(np.uint8)*255)[...,None],3,axis=2),angle).min(axis=2)==255
        if evaluate(angle,z,image,mask,'direct' if angle==0 else 'rotation') and not exhaustive:break
        if angle==0 and len(angles)>1 and ref is not None and not exhaustive:
            trial=registration(im,ref)
            if trial is not None:
                aligned,support,A,_=trial;mask=observed_mask(aligned,ref,support)
                # Numeric angle is diagnostic only; alignment mode identifies the affine transform.
                correction=float(np.degrees(np.arctan2(A[1,0],A[0,0])))
                if evaluate(correction,scores_from_y(color(aligned)[0],ids),aligned,mask,'affine'):break
    return (accepted[0] if accepted else None),evaluated

def verify_grid(im,ids,code,want,coded=None,record=None,exhaustive=False):
    angle,rows=search(im,ids,code,want,record,exhaustive=exhaustive,require_content=True)
    raw={r['angle']:float(np.mean((r['scores']>0)!=coded)) for r in rows} if coded is not None else {}
    return angle,raw.get(0),raw.get(angle),sum(r['ok'] for r in rows)

def verify(im,k,rec,ids,key,code="bch",cap=.4,tau=10):
    angle,_,_,_=verify_grid(im,ids,code,expected(k,rec,ids,code,cap,tau,key),record=rec)
    return angle is not None,angle

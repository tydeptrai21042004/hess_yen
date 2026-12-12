"""One proposal: direct IWT–SVD and certified minimum-cost Givens authentication."""
from methods.authentication import *
from methods.fastbch import fast
from methods.adaptive import embed_adaptive
from methods.reconstruction import raw_payload
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    alpha: float
    cap: float=.4
    tau: float=5.
    code: str='bch'
    content_threshold: float=.12


def embed_image(host,w,key,record,conf,prepared=None, diagnostics=None,layout="gray",check=True):
    if not isinstance(key,bytes) or len(key)<16: raise ValueError('Use a secret key of at least 16 bytes')
    base,k,checks=embed(host,w,conf.alpha,prep(host) if prepared is None else prepared,check)
    record=bind_record(record,base,conf.content_threshold,layout,host=host)
    im,ids=embed_authentication(base,k,key,record,conf,diagnostics=diagnostics)
    return im,dict(k=k,record=record,ids=ids,conf=conf),base,checks


def embed_authentication(base,k,key,record,conf,diagnostics=None,prepared_geometry=None):
    g=geometry(base) if prepared_geometry is None else prepared_geometry
    im,ids,_,_=embed_adaptive(g,k,record,conf.code,conf.cap,conf.tau,key,diagnostics=diagnostics)
    return im,ids

def authenticate(im,meta,key):
    k,rec,ids,conf=(meta[x] for x in ('k','record','ids','conf'))
    want=expected(k,rec,ids,conf.code,conf.cap,conf.tau,key)
    angle,_,_,count=verify_grid(im,ids,conf.code,want,record=rec)
    return angle is not None,angle,count


def recover(im,meta,key):
    k,rec,ids,conf=(meta[x] for x in ("k","record","ids","conf"))
    want=expected(k,rec,ids,conf.code,conf.cap,conf.tau,key)
    angle,rows=search(im,ids,conf.code,want,rec)
    if angle is None:return None,False,None
    row=next(r for r in rows if r["ok"])
    w=raw_payload(im,k,rec,angle,aligned=row["image"],support=row["mask"],sync=False)
    w=np.clip(w,0,255)
    if record_fields(meta['record'])['layout']=='rgb_packed':
        from methods.color_payload import unpack_rgb
        w=unpack_rgb(w)
    return w,True,angle


def save_meta(path,meta):
    u,v,s,a,n=meta['k'];c=meta['conf'];np.savez_compressed(path,U=u,Vt=v,S11=s,alpha=a,n=n,ids=meta['ids'],record=meta['record'],cap=c.cap,tau=c.tau,code=c.code,content_threshold=c.content_threshold)


def load_meta(path):
    with np.load(path,allow_pickle=False) as d:
        n=int(d['n']);a=float(d['alpha']);u,v,s=d['U'],d['Vt'],d['S11'];ids=d['ids'];cap,tau=float(d['cap']),float(d['tau']);code=str(d['code']);threshold=float(d['content_threshold']);record=str(d['record'])
        if n not in (64,128,256) or u.shape!=(256,256) or v.shape!=(256,256) or s.shape!=(n,n) or not all(np.isfinite(x).all() for x in (u,v,s)) or not np.isfinite(a) or a<=0: raise ValueError('Invalid metadata')
        if code!='bch' or ids.shape!=(255,) or not np.issubdtype(ids.dtype,np.integer) or len(np.unique(carrier_indices(ids)))!=255 or np.any((ids<0)|(ids>=7168)) or (np.any(ids>=1024) and not np.all(ids>=1024)) or not 0<cap<=1 or not 0<tau<=1000 or record_fields(record) is None or threshold!=float(record_fields(record)['threshold']): raise ValueError('Invalid signature configuration')
        return dict(k=(u,v,s,a,n),record=record,ids=ids,conf=Config(a,cap,tau,code,threshold))

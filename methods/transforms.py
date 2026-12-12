import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np, scipy.linalg as la, scipy.ndimage as nd, hashlib,hmac,io,zipfile,csv,json,time,sys
from PIL import Image
from pathlib import Path
KEY=b'test-only-key';MASK=167

def color(a):
 r,g,b=a.astype(float).transpose(2,0,1);y=.299*r+.587*g+.114*b;return np.rint(y).astype(np.int64),np.stack([(b-y)/1.772,(r-y)/1.402],-1)
def rgb(y,c):
 cb,cr=c.transpose(2,0,1);r=y+1.402*cr;b=y+1.772*cb;g=(y-.299*r-.114*b)/.587;return np.rint(np.clip(np.stack([r,g,b],-1),0,255)).astype(np.uint8)
def split(a,axis,i):
 e=np.take(a,np.arange(0,a.shape[axis],2),axis);o=np.take(a,np.arange(1,a.shape[axis],2),axis);d=o-e;return (e+d//2,d) if i else ((e+o)/np.sqrt(2),d/np.sqrt(2))
def merge(l,h,axis,i):
 e=l-h//2 if i else (l-h)/np.sqrt(2);o=e+h if i else (l+h)/np.sqrt(2);shape=list(e.shape);shape[axis]*=2;a=np.empty(shape,dtype=e.dtype);ix=[slice(None)]*2;ix[axis]=slice(0,None,2);a[tuple(ix)]=e;ix[axis]=slice(1,None,2);a[tuple(ix)]=o;return a
def wave(a,i=True):
 l,h=split(a,1,i);ll,lh=split(l,0,i);hl,hh=split(h,0,i);return ll,lh,hl,hh
def iw(b,i=True):
 ll,lh,hl,hh=b;return merge(merge(ll,lh,0,i),merge(hl,hh,0,i),1,i)
def arn(w,inv=False):
 n=len(w);y,x=np.indices(w.shape);a=w.copy();iy=(x+y)%n;ix=(2*x+y)%n
 for _ in range(5):
  if inv:a=a[iy,ix]
  else:
   out=np.empty_like(a);out[iy,ix]=a;a=out
 return a
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-15))
def nc(a,b):return float(np.sum(a*b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-15))
def psnr(a,b):return 10*np.log10(255**2/max(np.mean((a.astype(float)-b.astype(float))**2),1e-15))
def prep(im,schur=False):
 y,c=color(im);bands=wave(y);D,Q=la.schur(bands[0].astype(float),output='real') if schur else (bands[0].astype(float),None);U,s,V=la.svd(D);return y,c,bands,D,Q,U,s,V
def embed(im,w,alpha,p,check=False,arnold=True):
 y,c,bands,D,Q,U,s,V=p;n=len(w);S=np.diag(s);B=S.copy();wa=arn(w) if arnold else w;B[:n,:n]+=alpha*wa;Uw,sw,Vw=la.svd(B);Dp=(U*sw)@V;Lp=Dp if Q is None else Q@Dp@Q.T;k=(Uw,Vw,S[:n,:n].copy(),alpha,n);Lr=np.rint(Lp).astype(np.int64);out=rgb(iw((Lr,*bands[1:])),c);log={}
 if check:
  ideal=(((Uw*sw)@Vw-S)[:n,:n])/alpha;ideal=arn(ideal,True) if arnold else ideal;log=dict(iwt_exact=np.array_equal(iw(bands),y),color_roundtrip_psnr=psnr(im,rgb(y,c)),schur_rel=0. if Q is None else rel(bands[0],Q@D@Q.T),schur_orth=0. if Q is None else rel(np.eye(len(Q)),Q.T@Q),svd_rel=rel(D,(U*s)@V),partition_rel=rel(S,np.block([[S[:n,:n],S[:n,n:]],[S[n:,:n],S[n:,n:]]])),arnold_exact=np.array_equal(arn(wa,True) if arnold else wa,w),second_svd_rel=rel(B,(Uw*sw)@Vw),rebuild_spectrum_rel=rel(sw,la.svdvals(Lp)),ideal_w_rel=rel(w,ideal),ll_round_rmse=np.sqrt(np.mean((Lr-Lp)**2)),direct_schur_spectrum_rel=rel(s,la.svdvals(bands[0])))
 return out,k,log
def extract(im,k,schur=True,arnold=True):
 U,V,S,alpha,n=k;D=wave(color(im)[0])[0].astype(float);s=la.svdvals(D) # orthogonal Schur similarity preserves singular values
 w=((U[:n,:]*s)@V[:,:n]-S)/alpha;return arn(w,True) if arnold else w
def tag(k,mode,L,ids,rec):
 U,V,S,alpha,n=k;pack=lambda a:np.ascontiguousarray(a,dtype='<f8').tobytes()
 if mode!='givens':return np.unpackbits(np.array([hashlib.sha1(pack(U)).digest()[0]^hashlib.sha1(pack(V.T)).digest()[0]^MASK],dtype=np.uint8))
 msg=b'BT601|IWT-Haar|Arnold-1-1-5|DWT-Haar2|'+pack(U)+pack(V)+pack(S)+json.dumps([alpha,n,rec]).encode()+np.asarray(ids,dtype='<i4').tobytes();return np.unpackbits(np.frombuffer(hmac.digest(KEY,msg,'sha256'),dtype=np.uint8))[:L]
def dwt(y):
 b1=wave(y.astype(float),False);return b1,wave(b1[0],False)
def blocks(ll):return ll.reshape(32,4,32,4).transpose(0,2,1,3).reshape(-1,4,4).copy()
def unblocks(a):return a.reshape(32,32,4,4).transpose(0,2,1,3).reshape(128,128)
def gray_watermark(im):
 if 'A' in im.getbands():
  im=Image.alpha_composite(Image.new('RGBA',im.size,'white'),im.convert('RGBA'))
 return im.convert('L')

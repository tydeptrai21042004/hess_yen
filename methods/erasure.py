"""Binary BCH error-and-erasure recovery; no reference tag used by decoder."""
import numpy as np
from numba import njit
from methods import bch

@njit(cache=True)
def _decode(scores, erased, S, EXP, LOG, r):
    v=(scores>0).astype(np.uint8)
    for i in erased: v[i]=0
    s=np.zeros(36,np.int64)
    for j in range(36):
        for i in range(255):
            if v[i]: s[j]^=S[j,i]
    f=s.copy(); n=36
    for i in erased:
        x=EXP[i]
        for j in range(n-1):
            f[j]=f[j+1]^(EXP[LOG[x]+LOG[f[j]]] if f[j] else 0)
        n-=1
    C=np.zeros(37,np.int64); C[0]=1; B=C.copy(); L=0; m=1; b=1
    for j in range(n):
        d=f[j]
        for i in range(1,L+1):
            if C[i] and f[j-i]: d^=EXP[LOG[C[i]]+LOG[f[j-i]]]
        if not d: m+=1; continue
        T=C.copy(); q=EXP[(LOG[d]-LOG[b])%255]
        for i in range(37-m):
            if B[i]: C[i+m]^=EXP[LOG[q]+LOG[B[i]]]
        if 2*L<=j: L=j+1-L; B=T; b=d; m=1
        else: m+=1
    if 2*L+len(erased)>36: return np.zeros(0,np.uint8)
    cnt=0
    for i in range(255):
        z=0
        for j in range(L+1):
            if C[j]: z^=EXP[(LOG[C[j]]-i*j)%255]
        if z==0:
            for e in erased:
                if i==e: return np.zeros(0,np.uint8)
            cnt+=1; v[i]^=1
    if cnt!=L: return np.zeros(0,np.uint8)
    # Vandermonde system for erased symbols over GF(256).
    k=len(erased); A=np.zeros((k,k+1),np.int64)
    for j in range(k):
        for i in range(k): A[j,i]=S[j,erased[i]]
        for i in range(255):
            if v[i]: A[j,k]^=S[j,i]
    for j in range(k):
        p=j
        while p<k and A[p,j]==0: p+=1
        if p==k: return np.zeros(0,np.uint8)
        for l in range(j,k+1): A[p,l],A[j,l]=A[j,l],A[p,l]
        q=A[j,j]
        for l in range(j,k+1):
            if A[j,l]: A[j,l]=EXP[(LOG[A[j,l]]-LOG[q])%255]
        for i in range(k):
            if i==j or A[i,j]==0: continue
            q=A[i,j]
            for l in range(j,k+1):
                if A[j,l]: A[i,l]^=EXP[LOG[q]+LOG[A[j,l]]]
    for j in range(k):
        if A[j,k]>1: return np.zeros(0,np.uint8)
        v[erased[j]]=A[j,k]
    for j in range(36):
        z=0
        for i in range(255):
            if v[i]: z^=S[j,i]
        if z: return np.zeros(0,np.uint8)
    for i in range(r+128,255):
        if v[i]: return np.zeros(0,np.uint8)
    return v[r:r+128]

def decode_erasures(scores, erased):
    erased=np.asarray(erased,dtype=np.int64)
    if len(erased)>36 or len(np.unique(erased))!=len(erased) or np.any((erased<0)|(erased>=255)): return None
    _,r,_,S,_=bch.setup(18)
    z=_decode(np.asarray(scores,float),erased,S,bch.EXP,bch.LOG,r)
    return z if len(z) else None

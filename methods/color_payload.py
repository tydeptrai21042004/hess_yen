"""Lossless square packing of three RGB payload channels; not a new embedding."""
import numpy as np
from PIL import Image

def pack_rgb(w):
    w=np.asarray(w)
    if w.ndim!=3 or w.shape[2]!=3 or w.shape[0]!=w.shape[1]:raise ValueError('Expected square RGB watermark')
    r,g,b=w.transpose(2,0,1)
    return np.block([[r,g],[b,np.zeros_like(r)]])

def unpack_rgb(w):
    w=np.asarray(w)
    if w.ndim!=2 or w.shape[0]!=w.shape[1] or w.shape[0]%2:raise ValueError('Expected even square packed matrix')
    n=len(w)//2
    return np.stack((w[:n,:n],w[:n,n:],w[n:,:n]),axis=-1)

def resize_rgb(im,n):
    if 'A' in im.getbands():im=Image.alpha_composite(Image.new('RGBA',im.size,'white'),im.convert('RGBA'))
    return np.asarray(im.convert('RGB').resize((n,n),Image.Resampling.BICUBIC),dtype=float)

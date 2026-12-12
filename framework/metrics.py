import numpy as np
from methods.transforms import psnr,nc
from skimage.metrics import structural_similarity
def quality(im,out):return float(psnr(im,out)),float(structural_similarity(im,out,channel_axis=2,data_range=255))
def metrics(w,ws):
 ns=[nc(w,z) for z in ws];cl=[nc(w,np.clip(z,0,255)) for z in ws]
 return dict(watermark_psnr=float(np.mean([psnr(w,np.clip(z,0,255)) for z in ws])),watermark_ssim=float(np.mean([structural_similarity(w,np.clip(z,0,255),data_range=255) for z in ws])),ber_threshold=float(np.mean([np.mean((w>=128)!=(z>=128)) for z in ws])),mae=float(np.mean([np.mean(abs(w-np.clip(z,0,255))) for z in ws])),nc=float(np.mean(ns)),nc_clipped=float(np.mean(cl)),rmse=float(np.mean([np.sqrt(np.mean((w-z)**2)) for z in ws])),**{f'nc_{name}':v for name,v in zip(('LL','LH','HL','HH') if len(ws)==4 else ('single',),ns)})

def payload_metrics(w,ws,color_payload=False):
    """Raw/clipped RGB metrics; exclude the unused fourth quadrant."""
    if not color_payload:return metrics(w,ws)
    from methods.color_payload import unpack_rgb
    from skimage.color import rgb2lab,deltaE_ciede2000
    ref=unpack_rgb(w).astype(float);raw=[unpack_rgb(z).astype(float) for z in ws];clip=[np.clip(z,0,255) for z in raw]
    lab=rgb2lab(ref/255.)
    avg=lambda f:float(np.mean([f(z) for z in clip]))
    out=dict(nc=float(np.mean([nc(ref,z) for z in raw])),nc_clipped=avg(lambda z:nc(ref,z)),ber_threshold=avg(lambda z:np.mean((ref>=128)!=(z>=128))),mae=avg(lambda z:np.mean(np.abs(ref-z))),rmse=float(np.mean([np.sqrt(np.mean((ref-z)**2)) for z in raw])),watermark_psnr=avg(lambda z:psnr(ref,z)),watermark_ssim=avg(lambda z:structural_similarity(ref,z,data_range=255,channel_axis=2)),delta_e00=avg(lambda z:np.mean(deltaE_ciede2000(lab,rgb2lab(z/255.)))))
    for i,ch in enumerate('RGB'):out['nc_'+ch]=float(np.mean([nc(ref[:,:,i],z[:,:,i]) for z in raw]))
    for name,z in zip(('LL','LH','HL','HH') if len(raw)==4 else ('single',),raw):out['nc_'+name]=nc(ref,z)
    return out


def payload_nc(w,ws,color_payload=False):
    if color_payload:
        from methods.color_payload import unpack_rgb
        w=unpack_rgb(w);ws=[unpack_rgb(z) for z in ws]
    return float(np.mean([nc(w,z) for z in ws]))

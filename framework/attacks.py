"""Exactly 60 attacked conditions plus clean. Shared deterministic realizations."""
import io
import numpy as np
from PIL import Image
from methods.geometry import rot
import cv2
from PIL import ImageEnhance, ImageFilter, ImageOps
cv2.setNumThreads(1)
GROUPS={
 'JPEG':[f'jpeg{q}' for q in (90,70,50)],
 'JPEG2000':[f'jp2_{q}' for q in (3,7,10)],
 'WebP':[f'webp{q}' for q in (90,70,50)],
 'Bit depth':[f'bit{q}' for q in (7,6,5)],
 'Gaussian noise':[f'gn_{q}' for q in (.001,.005,.05)],
 'Impulse noise':[f'sp_{q}' for q in (.001,.005,.01)],
 'Speckle':[f'spkl_{q}' for q in (.001,.005,.01)],
 'Poisson':[f'poisson{q}' for q in (255,128,64)],
 'Median':['median3','median5','median7'],
 'Average':['average3','average5'],
 'Lowpass':['lowpass5'],
 'Motion':['motion3','motion5','motion7'],
 'Gaussian blur':['blur0.5','blur1','blur1.5'],
 'Rotation':[f'rotation{q}' for q in (-5,-3,-1,1,3,5)],
 'Scaling':['scale0.5','scale0.8','scale2'],
 'Crop':['crop10','crop20','crop30'],
 'Shear':['shear0.03','shear0.10'],
 'Translation':['translate5_5','translate10_0'],
 'Occlusion':['occlude25','border16'],
 'Photometric':['sharp1.5','brightness0.9','contrast0.9','hist_eq','gamma0.8'],
 'Combined':['jp2_7+rotation5'],
}
ATTACKS=['clean']+[a for g in GROUPS.values() for a in g]
assert len(ATTACKS)==61 and len(set(ATTACKS))==61
# E22 only: old attack registry is intentionally unchanged.
CROP_POSITIONS=('tl','tr','bl','br','center')
CROP_LEVELS=(10,20,25,30,50)
SPATIAL_CROPS=[f'{mode}_{pos}_{p}' for mode in ('cornerloss','windowcrop') for pos in CROP_POSITIONS for p in CROP_LEVELS]

def spatial_family(name):
    if name.startswith('cornerloss_'):return 'Spatial deletion (fixed canvas)'
    if name.startswith('windowcrop_'):return 'Anchored crop and resize'
    return next((g for g,aa in GROUPS.items() if name in aa),'clean')

TRAIN={'fruits','NB0001','NB0025','NB0196','NB0215','NB0232','NB0688','NB1353','seaport'}
TEST={'airplane','athens','baboon','butfly','Girl','house','lenna','manhatan','milkdrop','pepper','safari','sailboat','tiffany'}
def distort(a,name,seed=1234):
 if '+' in name:
  for i,part in enumerate(name.split('+')):a=distort(a,part,seed+i)
  return a
 if name=='clean':return a.copy()
 if name in SPATIAL_CROPS:
  mode,pos,p=name.split('_');h,w=a.shape[:2];f=np.sqrt(int(p)/100 if mode=='cornerloss' else 1-int(p)/100)
  hh,ww=round(h*f),round(w*f)
  y=0 if pos[0]=='t' else h-hh if pos[0]=='b' else (h-hh)//2
  x=0 if pos=='tl' or pos=='bl' else w-ww if pos=='tr' or pos=='br' else (w-ww)//2
  if mode=='cornerloss':
   z=a.copy();z[y:y+hh,x:x+ww]=0;return z
  # The named corner is the side from which pixels are removed; keep the opposite corner.
  if pos!='center':y=h-hh-y;x=w-ww-x
  return np.asarray(Image.fromarray(a[y:y+hh,x:x+ww]).resize((w,h),Image.Resampling.BICUBIC))

 im=Image.fromarray(a); rng=np.random.default_rng(seed); R=Image.Resampling; h,w=a.shape[:2]
 if name.startswith(('jpeg','jp2_','webp')):
  f=io.BytesIO()
  if name.startswith('jpeg'):im.save(f,format='JPEG',quality=int(name[4:]))
  elif name.startswith('jp2_'):im.save(f,format='JPEG2000',quality_mode='rates',quality_layers=[float(name[4:])])
  else:im.save(f,format='WEBP',quality=int(name[4:]))
  f.seek(0);return np.array(Image.open(f).convert('RGB'))
 def quant(z):return np.rint(np.clip(z,0,255)).astype(np.uint8)
 if name.startswith('bit'):
  levels=2**int(name[3:])-1;return quant(np.rint(a.astype(float)*levels/255)*255/levels)
 if name.startswith('gn_'):return quant(a+255*rng.normal(0,np.sqrt(float(name[3:])),a.shape))
 if name.startswith('sp_'):
  p=float(name[3:]);u=rng.random(a.shape[:2]);z=a.copy();z[u<p/2]=0;z[u>1-p/2]=255;return z
 if name.startswith('spkl_'):return quant(a*(1+rng.normal(0,np.sqrt(float(name[5:])),a.shape)))
 if name.startswith('poisson'):
  q=int(name[7:]);return quant(rng.poisson(a.astype(float)*q/255)*255/q)
 if name.startswith('median'):return cv2.medianBlur(a,int(name[6:]))
 if name.startswith('average'):return cv2.blur(a,(int(name[7:]),)*2)
 if name=='lowpass5':return cv2.sepFilter2D(a,-1,np.array([1,4,6,4,1])/16,np.array([1,4,6,4,1])/16)
 if name.startswith('motion'):
  k=int(name[6:]);kernel=np.zeros((k,k));kernel[k//2,:]=1/k;return cv2.filter2D(a,-1,kernel)
 if name.startswith('rotation'):return rot(a,float(name[8:]))
 if name.startswith('translate'):
  x,y=map(int,name[9:].split('_'));return np.array(im.transform(im.size,Image.Transform.AFFINE,(1,0,-x,0,1,-y),resample=R.BILINEAR))
 if name.startswith('scale'):
  f=float(name[5:]);return np.array(im.resize((round(w*f),round(h*f)),R.BICUBIC).resize((w,h),R.BICUBIC))
 if name=='occlude25':z=a.copy();z[h//4:3*h//4,w//4:3*w//4]=0;return z
 if name=='border16':z=a.copy();z[:16]=z[-16:]=0;z[:,:16]=z[:,-16:]=0;return z
 if name.startswith('crop'):
  f=np.sqrt(1-int(name[4:])/100);sw,sh=round(w*f),round(h*f);x,y=(w-sw)//2,(h-sh)//2;return np.array(im.crop((x,y,x+sw,y+sh)).resize((w,h),R.BICUBIC))
 if name.startswith('shear'):
  t=float(name[5:]);return np.array(im.transform(im.size,Image.Transform.AFFINE,(1,-t,t*h/2,0,1,0),resample=R.BILINEAR))
 if name.startswith('blur'):return np.array(im.filter(ImageFilter.GaussianBlur(float(name[4:]))))
 if name.startswith('sharp'):return np.array(ImageEnhance.Sharpness(im).enhance(1+float(name[5:])))
 if name.startswith('brightness'):return np.array(ImageEnhance.Brightness(im).enhance(float(name[10:])))
 if name.startswith('contrast'):return np.array(ImageEnhance.Contrast(im).enhance(float(name[8:])))
 if name.startswith('gamma'):return quant(255*(a.astype(float)/255)**float(name[5:]))
 if name=='hist_eq':
  y,c,b=im.convert('YCbCr').split();return np.array(Image.merge('YCbCr',(ImageOps.equalize(y),c,b)).convert('RGB'))
 raise ValueError(name)


def case_seed(host, watermark, size, attack):
    """Stable independent per-case realization shared across all methods."""
    import hashlib
    return int.from_bytes(hashlib.sha256(f'1234|{host}|{watermark}|{size}|{attack}'.encode()).digest()[:4], 'little')

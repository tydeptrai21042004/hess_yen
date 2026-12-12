"""Embed/extract the manuscript binary watermark with auxiliary flags."""
import argparse,os
import numpy as np
from PIL import Image
from methods import proposed as p
from methods.transforms import gray_watermark
from framework.manuscript_benchmark import binary_watermark

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('operation',choices=['embed','extract']);a.add_argument('--image',required=True);a.add_argument('--watermark');a.add_argument('--metadata',required=True);a.add_argument('--output',required=True);a.add_argument('--key');a.add_argument('--size',type=int,default=32);a.add_argument('--iterations',type=int,default=7);a.add_argument('--method',choices=['proposed'],default='proposed');args=a.parse_args()
    key=args.key or os.environ.get('WATERMARK_KEY_HEX')
    if not key:a.error('Supply --key or WATERMARK_KEY_HEX (used as text)')
    im=p.read_rgb(args.image)
    if args.operation=='embed':
        if not args.watermark:a.error('--watermark required')
        with Image.open(args.watermark) as f:w=binary_watermark(gray_watermark(f),args.size)
        z,flags=p.embed(im,w,key,args.iterations);p.save_rgb(args.output,z)
        with open(args.metadata,'wb') as f:np.savez_compressed(f,flags=flags,n=args.size,iterations=args.iterations,q=p.DEFAULT.q,m_Q=p.DEFAULT.m_Q,m_H=p.DEFAULT.m_H,height=im.shape[0],width=im.shape[1])
    else:
        with np.load(args.metadata,allow_pickle=False) as m:
            if im.shape[:2]!=(int(m['height']),int(m['width'])):raise ValueError('Attacked image must be on original canvas')
            w=p.extract(im,m['flags'],int(m['n']),key,int(m['iterations']),p.Parameters(float(m['q']),float(m['m_Q']),float(m['m_H'])))
        p.save_watermark(args.output,w)
if __name__=='__main__':main()

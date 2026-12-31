"""Estimate the physical surface under ordinary type before considering effects."""
from dataclasses import dataclass
import numpy as np
import cv2 as cv
from text_regions import distance
import lettering as lt
import print_layout


class Label(tuple):
    poster=True
    solid_label=True


@dataclass
class Surface:
    mask: np.ndarray
    ink: np.ndarray
    ground: np.ndarray
    color: tuple
    area: tuple


def _middle_run(active):
    edges=np.diff(np.pad(active.astype('int8'),1))
    for start,stop in zip(np.flatnonzero(edges>0),np.flatnonzero(edges<0)):
        if start<=len(active)*.5<stop:return int(start),int(stop)
    return 0,0


def _estimate(crop,seed):
    h,w=crop.shape[:2]
    # Look for a common colour which spans both sides of the text, even when
    # recognition padding includes the paper outside the strip.
    near=distance(crop,seed)<42
    t,b=_middle_run(cv.dilate((near.mean(1)>.115).astype('uint8'),np.ones((max(2,h//11)|1,1),np.uint8))[:,0])
    if b-t<.44*h:return
    band=near[t:b]
    valid=band.mean(0)>.08
    active=np.flatnonzero(valid)
    if len(active)<w*.64:return
    x,r=int(active[0]),int(active[-1]+1)
    if r-x<w*.65 or x>w*.27 or w-r>w*.27:return
    # Edges defined by the colour itself. A thin saturated outline cannot
    # have long continuous runs above and below the same line of text.
    row=band[:,x:r].mean(1)
    if min(row[:max(2,len(row)//4)].max(),row[-max(2,len(row)//4):].max())<.63:return
    if row.mean()<.33:return
    # Retain a pixel of the original bevel, rule, or rounded corner.
    while t<b and near[t,x:r].mean()<.5:t+=1
    while b>t and near[b-1,x:r].mean()<.5:b-=1
    if b-t<.42*h:return
    patch=crop[t:b,x:r]
    ht,wd=patch.shape[:2]
    canvas=near[t:b,x:r]
    yy,xx=np.where(canvas)
    stride=max(1,len(xx)//4096)
    yy,xx=yy[::stride],xx[::stride]
    design=np.column_stack((np.ones(len(xx)),xx,yy))
    values=patch[yy,xx].astype('float32')
    coeff=np.linalg.lstsq(design,values,rcond=None)[0]
    ok=np.max(abs(design@coeff-values),1)<15
    if ok.mean()<.80:return
    coeff=np.linalg.lstsq(design[ok],values[ok],rcond=None)[0]
    ground=coeff[0]+np.arange(wd)[None,:,None]*coeff[1]+np.arange(ht)[:,None,None]*coeff[2]
    err=np.abs(patch-ground).max(2)
    peak=np.percentile(err,94)
    if peak<30:return
    raw=(err>peak*.44).astype('uint8')
    n,labels,stats,_=cv.connectedComponentsWithStats(raw)
    keep=np.zeros(n,np.uint8)
    for i,(u,v,a,d,m) in enumerate(stats[1:].tolist(),1):
        if (m<max(2,ht*ht*.001) or a>.64*wd or
                (u==0 or u+a==wd) and (d>.8*ht or a<.09*ht) or
                d<ht*.1 and (v==0 or v+d>=ht)):continue
        keep[i]=1
    ink=keep[labels]
    l,j,u,d=cv.boundingRect(ink)
    if d<.34*ht or u<wd*.50 or not .045<ink.mean()<.62:return
    if (raw>ink).mean()>.048:return
    solid=(ink>0)&(err>peak*.8)
    if not solid.any():return
    fg=np.median(patch[solid],0)
    # A true two-colour print has antialias pixels on the line between
    # foreground and substrate. Reject gradients of the ink, rims and art.
    vec=fg-ground
    delta=patch-ground
    alpha=((delta*vec).sum(2)/np.maximum(1,(vec*vec).sum(2))).clip(0,1)
    residual=np.abs(delta-alpha[:,:,None]*vec).max(2)
    if np.mean(residual>29)>.045 or np.mean(residual[solid]>26)>.13:return
    if np.median(np.abs(vec).max(2))<30:return
    grow=cv.dilate(ink,np.ones((max(3,round(ht*.12)|1),)*2,'uint8'))
    clear=(grow>0)&(raw==ink)&(residual<max(43,.27*peak))
    if (clear&(ink>0)).sum()<.95*ink.sum():return
    mask=np.zeros((h,w),np.uint8)
    mask[t:b,x:r]=clear
    core=np.zeros_like(mask);core[t:b,x:r]=ink
    base=crop.copy()
    base[t:b,x:r]=ground.round().clip(0,255).astype('uint8')
    return Surface(mask,core,base,tuple(map(int,fg)),(x+l,t+j,u,d))


def measure(crop):
    h,w=crop.shape[:2]
    if h<12 or w<1.65*h or w*h>3500000:return
    sample=crop.reshape(-1,3)
    sample=sample[::max(1,len(sample)//12000)]
    bins=(sample.astype('int32')//24)@np.array([121,11,1])
    hist=np.bincount(bins)
    for i in np.argsort(hist)[::-1][:5]:
        if hist[i]<.052*len(sample):break
        color=np.median(sample[bins==i],0)
        # Plain paper has its own path, unless a visibly separate ink field
        # lies inside the recognition margins.
        if np.ptp(color)<24:
            sides=np.concatenate((crop[:2],crop[-2:]))
            if (distance(sides,color)>42).mean()<.5:continue
        candidate=_estimate(crop,color)
        if candidate is not None:return candidate


def plan(info,source,text,box,family,scale,align):
    x,y,w,h=info.area
    density=info.ink.sum()/(w*h)
    weight=int(np.interp(density,[.12,.23,.36,.46],[350,550,750,900]))
    default=lt.choose(family or lt.SANS,weight,text)
    spec=print_layout.horizontal(info.ink,source,text,default,family)
    f=lt.face(max(48,min(240,round(2*h))),spec)
    glyph=print_layout.glyph(text,f)
    if not glyph:return
    aspect=glyph.width/glyph.height
    th=min(h,w/(aspect*.74))
    if th<max(6,h*.58):return
    tw=min(w,th*aspect*1.10)
    offset={'left':0,'right':1,'center':.5}[align]
    pos=(round((box[0]+x+(w-tw)*offset)*scale),round((box[1]+y+(h-th)*.5)*scale))
    alpha=glyph.resize((max(1,round(tw*scale)),max(1,round(th*scale))),1)
    return (alpha,pos),info.color,None

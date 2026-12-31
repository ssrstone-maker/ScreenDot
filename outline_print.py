"""Separate a printed line into its face, contrasting stroke and substrate."""
import cv2 as cv
import numpy as np
from text_regions import distance
import print_runs


def _palette(pixels,count=5):
    a=pixels.reshape(-1,3)
    if not a.size:return
    a=a[::max(1,len(a)//16000)]
    bins=(a.astype('int32')//24)@np.array([121,11,1])
    hist=np.bincount(bins)
    for k in np.argsort(-hist)[:count]:
        if hist[k]<.055*len(a):break
        yield np.median(a[bins==k],0).astype('int32')


def _grow(ink,r):
    return cv.dilate(ink,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2))>0


def _badge(tile,bounds):
    # A gradient face often consists of two nearby colours, both
    # surrounded by the same dark/light keyline on a patterned field.
    h,w=tile.shape[:2]
    for face in _palette(tile):
        if np.ptp(face)<52:continue
        raw=(distance(tile,face)<46).astype('uint8')
        _,lab,stats,_=cv.connectedComponentsWithStats(raw)
        a,c,u,v,area=stats.T
        ok=(area>.002*h*h)&(v<h*.95)&(u<.7*w)&(c>0)&(c+v<h)&(a>0)&(a+u<w)
        ok[0]=False
        ink=ok[lab].astype('uint8')
        l,t,z,d=cv.boundingRect(ink)
        if z<.62*w or d<.40*h or ink.any(0).mean()<.52 or not .11<ink.mean()<.51:continue
        radius=max(3,round(.095*h))
        ring=_grow(ink,radius)&~_grow(ink,1)
        rim=next(_palette(tile[ring],1),None)
        if rim is None or max(abs(rim-face))<120:continue
        if (distance(tile,rim)[ring]<55).mean()<.69:continue
        clear=_grow(ink,max(2,round(.05*h)))
        return bounds,ink,clear,tuple(map(int,rim)),tuple(map(int,face)),tuple(map(int,rim))


def measure(src,box,boxes):
    x,y,r,b=box
    if b-y<22 or r-x<1.6*(b-y) or (r-x)*(b-y)>750000:return
    lo,hi=print_runs._axis(box,boxes)
    if hi-lo<.60*(b-y):return
    tile=src[lo:hi,x:r]
    h,w=tile.shape[:2]
    m=max(2,h//11)
    bg=next(_palette(np.vstack((tile[:m],tile[-m:])),1),None)
    if bg is None:return
    edge=distance(tile,bg)<23
    flat=np.vstack((edge[:m],edge[-m:])).mean()>.58
    if not flat:
        return _badge(tile,(x,lo,r,hi))
    for face in _palette(tile):
        if np.ptp(face)<40 or max(abs(face-bg))<29:continue
        raw=(distance(tile,face)<27).astype('uint8')
        if not .085<raw.mean()<.46:continue
        _,lab,stats,_=cv.connectedComponentsWithStats(raw)
        a,c,u,v,area=stats.T
        take=(area>max(3,.001*h*h))&(v<h*.94)&(u<min(.75*w,2*h))&(c>0)&(c+v<h)
        take[0]=False
        ink=take[lab].astype('uint8')
        l,t,z,d=cv.boundingRect(ink)
        if z<.69*w or d<.35*h or ink.any(0).mean()<.58 or ink.mean()<.085:continue
        if raw.sum()>1.15*ink.sum():continue
        radius=max(2,round(.072*h))
        ring=_grow(ink,radius)&~_grow(ink,1)
        rim=next(_palette(tile[ring],1),None)
        if rim is None or max(abs(rim-face))<105 or max(abs(rim-bg))<29:continue
        stroke=distance(tile,rim)
        if (stroke[ring]<38).mean()<.73:continue
        envelope=_grow(ink,round(.19*h))
        # A decorative curve can share the face colour and continue out
        # through the border. Never erase its connected exterior strokes.
        valid=(stroke<59)|(distance(tile,face)<53)
        clear=envelope&(_grow(ink,radius)|valid)
        clear=_grow(clear.astype('uint8'),1)&envelope
        if (envelope&~clear&~edge).sum()>.11*ink.sum():continue
        clear&=~_grow(raw-ink,1)
        fill=bg
        return (x,lo,r,hi),ink,clear,tuple(map(int,fill)),tuple(map(int,face)),tuple(map(int,rim))


def plan(src,box,boxes,text,family,scale):
    import lettering,composite
    info=measure(src,box,boxes)
    if info is None:return
    bounds,ink,clear,bg,face,rim=info
    spec=lettering.choose(family or lettering.SANS,900,text)
    band=composite._letterband(text,spec,ink,bounds,scale)
    if band is None and bg==rim:
        # A very short badge may need a condensed line.
        import print_layout
        from PIL import Image
        x,y,r,b=bounds
        a,c,w,h=cv.boundingRect(ink)
        glyph=print_layout.glyph(text,lettering.face(128,spec))
        if not glyph or w<6*len(text):return
        height=min(h,round(w*glyph.height/glyph.width*1.38))
        if height<max(8,.42*h):return
        band=(glyph.resize((w*scale,height*scale),Image.Resampling.LANCZOS),
              ((x+a)*scale,round((y+c+(h-height)/2)*scale)))
    if band is None:return
    return bounds,clear,bg,(band,face,(rim,'rim',0,0))

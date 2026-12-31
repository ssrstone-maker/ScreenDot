"""Local masks for verified knockout labels and connected outline lettering."""
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw
import lettering
import page_evidence as pe

class Label(tuple):
    local_ink=True

def disk(radius):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)

def dominant(colors):
    if not len(colors):return None
    codes=(colors//24)@np.array([144,12,1],np.int32)
    k=np.bincount(codes).argmax()
    return np.median(colors[codes==k],axis=0).astype(int)

def make(origin,m,ink,bg,rim=False):
    x,y=origin
    u,v,w,h=cv.boundingRect(m)
    q=Label((x+u,y+v,x+u+w,y+v+h))
    q.alpha=m[v:v+h,u:u+w].copy()
    q.fg=tuple(map(int,ink))
    q.bg=tuple(map(int,bg)) if bg is not None else None
    q.outlined=rim
    return q

def identify(src,box,text):
    x,y,r,b=box
    w,h=r-x,b-y
    if not (18<=h<=w<=7*h and w*h<=1500000 and len(pe.key(text))<=12):return
    x0,y0,r0,b0=pe.expand(box,(src.shape[1],src.shape[0]),.52)
    crop=src[y0:b0,x0:r0]
    a=src[y:b,x:r]
    if h>=44 and w>=1.8*h and (a.max(2)<68).mean()>.135:
        # Break thin illustration lines attached to a thick text outline.
        dark=(crop.max(2)<82).astype('uint8')
        m=cv.morphologyEx(dark,cv.MORPH_OPEN,disk(max(1,round(h*.014))))
        for curve in sorted(cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],key=cv.contourArea,reverse=True)[:3]:
            u,v,d,k=cv.boundingRect(curve)
            if not (.72*w<d<1.10*w and .61*h<k<1.26*h and .37*w*h<cv.contourArea(curve)<.83*w*h):continue
            if abs(x0+u+d/2-x-w/2)>.15*w or abs(y0+v+k/2-y-h/2)>.19*h:continue
            inside=cv.drawContours(np.zeros_like(m),[curve],0,1,-1)
            fill=crop[(inside>0)&(crop.min(2)>110)]
            if len(fill)<.25*inside.sum() or (inside*dark).sum()<.19*inside.sum():continue
            fg=dominant(fill)
            if (np.abs(fill-fg).max(1)<38).mean()<.76:continue
            ink=cv.dilate(inside,disk(max(2,round(h*.028))))
            return make((x0,y0),ink,fg,None,True)
    # Saturated display type with a second, offset ink on flat white.
    # Retain all separate glyphs even when the first is far from the others.
    chroma=np.ptp(a,axis=2)
    if (w>2*h and h>=30 and (a.min(2)>242).mean()>.26 and (chroma>85).mean()>.14):
        fg=dominant(a[chroma>85])
        primary=(np.abs(crop.astype(np.int16)-fg).max(2)<50).astype('uint8')
        candidate=np.zeros_like(primary)
        n,ids,stats,centers=cv.connectedComponentsWithStats(primary)
        for i,(u,v,d,k,area) in enumerate(stats[1:],1):
            cx,cy=centers[i]
            if (x<x0+cx<r and y<y0+cy<b and area>w*h*.00038
                    and k<=h*1.16 and d<=w*1.06):
                sl=np.s_[v:v+k,u:u+d]
                candidate[sl]|=(ids[sl]==i).astype('uint8')
        u,v,d,k=cv.boundingRect(candidate)
        if .84*w<=d<=1.05*w and .63*h<k<=h*1.3 and .12*w*h<candidate.sum()<.63*w*h:
            radius=max(2,round(h*.055))
            spread=cv.dilate(candidate,disk(radius))
            extra=(spread!=0)&(np.ptp(crop,axis=2)>45)&(primary==0)&(crop.min(2)>105)
            if extra.sum()>.015*w*h:
                shadow=dominant(crop[extra])
                colored=np.abs(crop.astype(np.int16)-shadow).max(2)<38
                support=(spread>0)&colored
                if (support.sum()>.015*w*h and np.max(abs(shadow-fg))>80
                        and (a.min(2)>232).mean()+(candidate.sum()+support.sum())/(w*h)>.79):
                    candidate|=support.astype('uint8')
                    candidate=cv.dilate(candidate,disk(max(2,min(5,round(.023*h)))))
                    candidate[v+k+radius+1:]=0
                    result=make((x0,y0),candidate,fg,(255,255,255))
                    result.shadow=tuple(map(int,shadow))
                    return result
    # White ink has to form closed islands on the same chromatic substrate.
    if (a.min(2)>210).mean()<.09 or (np.ptp(a,axis=2)>75).mean()<.22:return
    bg=dominant(a[np.ptp(a,axis=2)>75])
    near=np.abs(crop.astype(np.int16)-bg).max(2)<46
    if near[y-y0:b-y0,x-x0:r-x0].mean()<.21:return
    white=(crop.min(2)>204).astype('uint8')
    _,ids,stats,centers=cv.connectedComponentsWithStats(white)
    mask=np.zeros_like(white)
    pad=max(2,round(h*.045))
    for i,(u,v,d,k,n) in enumerate(stats[1:],1):
        if n<max(6,w*h*.0009) or u==0 or v==0 or u+d>=white.shape[1] or v+k>=white.shape[0]:continue
        cx,cy=centers[i]
        if not (x-.025*w<=x0+cx<=r+.025*w and y-.06*h<=y0+cy<=b+.06*h):continue
        sl=np.s_[max(0,v-pad):v+k+pad,max(0,u-pad):u+d+pad]
        island=(ids[sl]==i).astype('uint8')
        ring=cv.dilate(island,disk(pad))>0
        if near[sl][ring & (white[sl]==0)].sum()<.36*(ring & (white[sl]==0)).sum():continue
        mask[sl]|=island
    u,v,d,k=cv.boundingRect(mask)
    if not (.57*w<=d<=1.24*w and .42*h<=k<=1.55*h and .085*w*h<mask.sum()<.65*w*h):return
    fg=np.median(crop[mask>0],axis=0)
    mask=cv.dilate(mask,disk(max(2,min(5,round(h*.038)))))
    label=make((x0,y0),mask,fg,bg)
    u,v,d,k=cv.boundingRect(mask)
    label.safe=(near|(mask>0))[v:v+k,u:u+d].copy()
    return label

def paint(canvas,src,q,text,scale,family):
    x,y,r,b=q
    w,h=r-x,b-y
    mask=q.alpha
    if q.outlined:
        a,c,e,f=pe.expand(q,(src.shape[1],src.shape[0]),.10)
        hole=np.zeros((f-c,e-a),np.uint8)
        hole[y-c:b-c,x-a:r-a]=mask
        tile=cv.inpaint(src[c:f,a:e],hole,max(3,round(h*.035)),cv.INPAINT_NS)[y-c:b-c,x-a:r-a]
        base=Image.fromarray(tile)
    else:
        base=Image.new('RGB',(w,h),q.bg)
    rect=tuple(k*scale for k in q)
    size=(w*scale,h*scale)
    canvas.paste(base.resize(size),rect,Image.fromarray(mask*255).resize(size,Image.Resampling.NEAREST))
    font=lettering.face(144,lettering.choose(family or lettering.SANS,900,text))
    left,top,right,bot=font.getbbox(text)
    alpha=Image.new('L',(right-left+8,bot-top+8))
    ImageDraw.Draw(alpha).text((4-left,4-top),text,font=font,fill=255)
    alpha=alpha.crop(alpha.getbbox())
    rim=max(2,round(h*.063*scale)) if q.outlined else 0
    width,height=size
    # Fit actual ink, including punctuation and the rim, inside its own box.
    tilt=0
    cx,cy=width/2,height/2
    shadow=getattr(q,'shadow',None)
    if q.outlined:
        width*=.94
        height*=.86
    elif shadow:
        width*=.97
        height*=.86
    else:
        center,dims,angle=cv.minAreaRect(cv.findNonZero(mask))
        if angle>45:angle-=90
        if 4<abs(angle)<23:
            tilt=angle
            width=max(dims)*scale*.93
            height=min(dims)*scale*.86
            cx,cy=[v*scale for v in center]
        else:
            width*=.94
            height*=.90
    width,height=round(width),round(height)
    ratio=min((width-2*rim)/alpha.width,(height-2*rim)/alpha.height)
    tw=min(width-2*rim,round(alpha.width*ratio*1.14))
    th=min(height-2*rim,round(alpha.height*ratio*1.22))
    alpha=alpha.resize((max(tw,1),max(th,1)),Image.Resampling.LANCZOS)
    if rim:
        alpha=Image.fromarray(np.pad(np.asarray(alpha),rim))
    if tilt:
        alpha=alpha.rotate(-tilt,resample=Image.Resampling.BICUBIC,expand=True)
    u=x*scale+round(cx-alpha.width/2)
    v=y*scale+round(cy-alpha.height/2)
    target=(u,v,u+alpha.width,v+alpha.height)
    # Avoid white-on-white spill at sloped or concave borders. Fit the
    # whole outline, never clip individual strokes to the substrate.
    if hasattr(q,'safe'):
        safe=cv.resize(q.safe.astype('uint8'),size,interpolation=cv.INTER_NEAREST)
        original=alpha
        for step in range(8):
            iw,ih=alpha.size
            sx,sy=u-x*scale,v-y*scale
            if 0<=sx<=size[0]-iw and 0<=sy<=size[1]-ih:
                ink=np.asarray(alpha)>100
                if safe[sy:sy+ih,sx:sx+iw][ink].mean()>.998:break
            if step==7:break
            factor=1-.045*(step+1)
            alpha=original.resize(tuple(max(1,round(z*factor)) for z in original.size),Image.Resampling.LANCZOS)
            u=x*scale+round(cx-alpha.width/2)
            v=y*scale+round(cy-alpha.height/2)
        target=(u,v,u+alpha.width,v+alpha.height)
    if shadow:
        offset=max(1,round(height*.036))
        canvas.paste(shadow,tuple(a+offset for a in target),alpha)
    if rim:
        canvas.paste((10,8,14),target,Image.fromarray(cv.dilate(np.asarray(alpha),disk(rim))))
    canvas.paste(q.fg,target,alpha)

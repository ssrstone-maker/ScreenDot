"""Recover flat-colour print using detector cores, not padded OCR rectangles."""
import re
import cv2 as cv
import numpy as np
from PIL import Image
import text_regions as tx

class Ink(tuple):
    pigment=True

def isolate(rgb,core):
    x,y,r,b=map(round,core)
    h,w=b-y,r-x
    if min(h,w)<16 or w<.65*h or w*h<.0015*rgb.shape[0]*rgb.shape[1]:return
    pad=round(min(w,h)*1.2)
    l,t=max(0,x-pad),max(0,y-pad)
    a=rgb[t:b+pad,l:r+pad]
    roi=rgb[y:b,x:r].reshape(-1,3)
    codes=(roi.astype(np.int32)//32)@[64,8,1]
    counts=np.bincount(codes)
    for k in counts.argsort()[:-7:-1]:
        if counts[k]<len(roi)*.04:break
        color=np.median(roi[codes==k],axis=0).astype(np.int16)
        if np.ptp(color)<75:continue
        same=(np.abs(a.astype(np.int16)-color).max(2)<54).astype('uint8')
        center=np.s_[y-t:b-t,x-l:r-l]
        inside=same[center].sum()
        if not .075*w*h<inside<.58*w*h:continue
        # Reject coloured paper, backgrounds and borders.
        if same.sum()-inside>.75*inside:continue
        n,labels,stats,_=cv.connectedComponentsWithStats(same)
        seen=np.bincount(labels[center].ravel(),minlength=n)
        keep=(stats[:,4]>=max(4,h*w*.00015))&(seen>0)
        keep[0]=False
        if not 2<=keep.sum()<=90:continue
        mask=keep[labels].astype('uint8')*255
        i,j,u,v=cv.boundingRect(mask)
        if not (.84*w<=u<=1.6*w and .75*h<=v<=2.55*h and
                .09<=cv.countNonZero(mask)/(u*v)<=.55):continue
        if np.mean(mask.any(0)[i:i+u])<.54:continue
        # Only admit islands from the same type run near the detected baseline.
        radius=max(2,round(min(v,u)*.1))
        vicinity=cv.dilate(mask,np.ones((2*radius+1,)*2,'uint8'))
        extra=np.unique(labels[vicinity>0])
        extra=extra[(extra!=0)&(stats[extra,4]<u*v*.04)]
        keep[extra]=True
        mask=keep[labels].astype('uint8')*255
        i,j,u,v=cv.boundingRect(mask)
        gap=max(4,min(10,round(v*.05)))
        left,top=max(0,i-gap),max(0,j-gap)
        crop=mask[top:j+v+gap,left:i+u+gap].copy()
        xx,yy=left+l,top+t
        box=Ink((xx,yy,xx+crop.shape[1],yy+crop.shape[0]))
        box.mask=crop
        box.color=tuple(map(int,np.median(a[mask>0],axis=0)))
        return box

def reconcile(pic,cores,rows,mode):
    if mode not in ('일본어','자동'):return rows
    import vision
    rgb=np.asarray(pic)
    out=list(rows)
    for core in sorted(cores,key=lambda p:(p[2]-p[0])*(p[3]-p[1]),reverse=True):
        box=isolate(rgb,core)
        if box is None:continue
        x,y,r,b=box
        def touches(other):
            a,c,u,d=other
            if max(x,a)>=min(r,u) or max(y,c)>=min(b,d):return False
            patch=box.mask[max(0,c-y):d-y,max(0,a-x):u-x]
            return cv.countNonZero(patch)>.035*min(cv.countNonZero(box.mask),(d-c)*(u-a))
        overlap=[i for i,(other,s,lang) in enumerate(out) if touches(other)]
        if overlap:
            if len(overlap)!=1:continue
            i=overlap[0]
            other,s,lang=out[i]
            if lang!='일본어' or not re.search('[ぁ-ヺ一-鿿]',s) or re.search('[A-Za-z]',s):continue
            if tx.covered(box,other)<.75:continue
            if not (getattr(other,'evidence_note',False) or
                    (type(other)==tuple and tx.covered(other,box)<.68)):continue
            out[i]=[box,s,lang]
        elif r-x>1.8*(b-y) and len(out)<160:
            pad=max(3,round((b-y)*.08))
            clean=np.repeat(np.pad(255-box.mask,pad,constant_values=255)[:,:,None],3,axis=2)
            s,q=vision.read(clean,'japan')
            if not re.fullmatch('[ぁ-ヺ一-鿿ー・]{3,}',s):continue
            if q<.5:continue
            alt=vision.vertical(clean)
            if len(alt)==len(s)+1 and any(c in 'っッ' and alt[:i]+alt[i+1:]==s for i,c in enumerate(alt)):
                s=alt
            if q<.92 and alt!=s:continue
            out.append([box,s,'일본어'])
    return _adjacent(rgb,_stacked(rgb,out,cores))

def _neutral(rgb,other,core):
    """Look for light/dark title strokes that form a single coherent row."""
    import vision
    x,y,r,b=other
    l,t,u,d=map(round,core)
    tile=rgb[y:b,x:r]
    h,w=tile.shape[:2]
    for light in (True,False):
        seed=tile.min(2)>210 if light else tile.max(2)<46
        n,labels,stats,_=cv.connectedComponentsWithStats(seed.astype('uint8'))
        if n>3500:continue
        center=labels[t-y:d-y,l-x:u-x]
        hit=np.bincount(center.ravel(),minlength=n)
        keep=(hit>0)&(stats[:,4]>.00035*w*h)&(stats[:,3]>.06*h)
        keep[0]=False
        if not 3<=keep.sum()<=80:continue
        m=keep[labels].astype('uint8')*255
        i,j,p,q=cv.boundingRect(m)
        if (p<.74*w or not .30*h<q<.8*h or p<2.4*q or
                not .075<cv.countNonZero(m)/(p*q)<.5 or m.any(0).mean()<.57):continue
        pad=max(3,round(q*.085))
        left,top=max(0,i-pad),max(0,j-pad)
        crop=m[top:j+q+pad,left:i+p+pad]
        clean=np.repeat((255-crop)[:,:,None],3,axis=2)
        s,conf=vision.read(clean,'japan')
        if conf<.84 or not re.fullmatch('[ぁ-ヺ一-鿿ー・]{3,}',s) or vision.vertical(clean)!=s:continue
        box=Ink((x+left,y+top,x+left+crop.shape[1],y+top+crop.shape[0]))
        box.mask=crop.copy()
        # Detached radicals above/below the detector core can be as white
        # as the main strokes but too far away for a fixed dilation.
        inside=seed[j:j+q,i:i+p]
        local=box.mask[j-top:j-top+q,i-left:i-left+p]
        near=cv.dilate(local,np.ones((max(3,round(.29*q)),)*2,'uint8'))
        islands=np.unique(labels[j:j+q,i:i+p][(near>0)&inside])
        islands=islands[(stats[islands,4]<.045*q*p)&(islands!=0)]
        local[np.isin(labels[j:j+q,i:i+p],islands)]=255
        box.color=tuple(map(int,np.median(tile[m>0],axis=0)))
        box.neutral=True
        return box,s

def _stacked(rgb,rows,cores):
    out=list(rows)
    for i,(other,s,lang) in enumerate(rows):
        if type(other)!=tuple or lang!='일본어' or re.search('[a-zA-Z0-9]',s):continue
        x,y,r,b=other
        h,w=b-y,r-x
        if w<1.65*h or h<38 or w*h<.035*rgb.shape[0]*rgb.shape[1]:continue
        neighbours=[q for q,_,_ in rows if q!=other and tx.covered(q,other)>.4 and q[3]-q[1]<.37*h]
        if not neighbours:continue
        for core in cores:
            l,t,u,d=core
            if u-l<.6*w or not x<=l<u<=r or not y<=t<d<=b:continue
            found=_neutral(rgb,other,core)
            if not found:continue
            box,word=found
            if any(tx.covered(q,box)>.45 for q in neighbours):continue
            out[i]=[box,word,lang]
            break
    return out

def _adjacent(rgb,out):
    """Recover a contrasting line where the coloured baseline overhangs it."""
    import print_surface
    for box,_,_ in out:
        if not isinstance(box,Ink):continue
        x,y,r,b=box
        if r-x<1.8*(b-y):continue
        for i,(other,s,lang) in enumerate(out):
            if type(other) not in (tuple,print_surface.Label) or lang!='일본어':continue
            a,c,u,d=other
            if u-a<2*(d-c) or d-c<12 or d-c>.7*(b-y):continue
            if min(u,r)-max(x,a)<.55*(u-a):continue
            if not y+.60*(b-y)<c<b:continue
            tile=rgb[c:d,a:u]
            paper=np.median(tile.reshape(-1,3),axis=0)
            if np.ptp(paper)<55:continue
            mask=(tile.min(2)>211) if paper.mean()<178 else (tile.max(2)<52)
            if not .055<mask.mean()<.4 or mask.any(0).mean()<.5:continue
            m=mask.astype('uint8')*255
            l,t,w,h=cv.boundingRect(m)
            if w<.76*(u-a) or h<.36*(d-c) or h>.89*(d-c):continue
            if c+t>y+.64*(b-y):
                label=Ink(tuple(other))
                label.color=tuple(map(int,np.median(tile[mask],axis=0)))
                label.mask=m
                out[i]=[label,s,lang]
                box.bottom=c+t-3
    return out

def plan(tile,box,text,scale,family):
    import composite,lettering,print_layout
    x,y,r,b=box
    mask=box.mask
    l,t,w,h=cv.boundingRect(mask)
    spec=lettering.choose(family or 'Noto Serif KR',700,text)
    band=None
    if w>1.8*h:
        available=mask[:box.bottom-y] if hasattr(box,'bottom') else mask
        band=composite._letterband(text,spec,available,box,scale)
        h=min(h,available.shape[0]-t)
    if not band:
        face,lines=composite.layout(text,w*scale,h*scale,True,cap=h*scale,spec=spec)
        if not face or face.size<7*scale:return
        alpha=Image.new('L',(w*scale,h*scale))
        for i,s in enumerate(lines):
            glyph=print_layout.glyph(s,face)
            if not glyph:return
            cy=alpha.height/2+(i-(len(lines)-1)*.5)*face.size*1.14
            alpha.paste(glyph,((alpha.width-glyph.width)//2,round(cy-glyph.height/2)))
        band=alpha,((x+l)*scale,(y+t)*scale)
    def grow(n):
        return cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,)*2))
    ring=tile[(grow(3)>0)&(grow(1)==0)]
    rim=None
    if len(ring) and np.mean(ring.max(1)<110)>.5:
        rim=(tuple(map(int,np.median(ring,axis=0))),'rim',0,0)
    clean=grow(min(6,max(3,round(h*.04))) if rim else 2)
    if getattr(box,'neutral',False):
        # Preserve a saturated drop shadow only where the same pigment
        # follows many different edges of the high-contrast glyphs.
        outer=(grow(5)>0)&(grow(2)==0)
        samples=tile[outer].astype('int32')
        if len(samples):
            codes=(samples//32)@[64,8,1]
            common=np.bincount(codes).argmax()
            shade=np.median(samples[codes==common],axis=0)
            if np.ptp(shade)>35 and (codes==common).mean()>.14:
                shadow=(np.abs(tile-shade).max(2)<46)&(grow(min(10,max(5,round(h*.075))))>0)
                clean[shadow]=255
                clean=cv.dilate(clean,np.ones((3,3),'uint8'))
                rim=(tuple(map(int,shade)),'shadow',1,1)
    return clean,(band,box.color,rim)

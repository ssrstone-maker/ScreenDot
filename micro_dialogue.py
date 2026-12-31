"""Supplement small vertical type from larger detector/recognizer views.

Keep all final coordinates and paint decisions in the original pixel grid.
"""
import cv2 as cv
import numpy as np
import re
from difflib import SequenceMatcher
import text_regions as tx
import quality

def _key(s):
    return ''.join(c for c in quality.norm(s) if c.isalnum())

def _eligible(rgb,raw):
    h,w=rgb.shape[:2]
    vertical=[p for p in raw if p[3]-p[1]>=max(12,2.1*(p[2]-p[0])) and 1.6<=p[2]-p[0]<=10]
    if len(vertical)<2 or len(raw)>185:return
    if max(w,h)>1350 or w*h>800000:return
    if not any(p[3]-p[1]>24 for p in vertical):return
    if np.median([p[2]-p[0] for p in vertical])>8.5:return
    if (rgb.min(2)>185).mean()<.14:return
    return min(3,1560/max(w,h))

def _native(rgb,box,sx,sy):
    x,y,r,b=box
    l,t=int(x/sx),int(y/sy)
    u,d=round(np.ceil(r/sx)),round(np.ceil(b/sy))
    if u-l<4 or d-t<14 or d-t<1.13*(u-l):return
    tile=rgb[t:d,l:u]
    if min(tile.shape[:2])<3:return
    mat=np.float32([[1/sx,0,(x+.5)/sx-l-.5],[0,1/sy,(y+.5)/sy-t-.5]])
    raw=cv.dilate(box.mask.astype('uint8'),np.ones((3,3),'uint8'))
    mask=cv.warpAffine(raw,mat,(tile.shape[1],tile.shape[0]),flags=cv.INTER_NEAREST)
    if not mask.any():return
    bg=box.bg
    delta=tx.distance(tile,bg)
    target=(delta>50)&(mask>0)
    if target.mean()<.044 or target.mean()>.62:return
    if (delta<33).mean()<.34:return
    if ((delta>55)&(mask==0)).mean()>.19:return
    # Require support down the line, not just a blot at one end.
    if np.mean(target.any(1))<.48:return
    return tx.Speech((l,t,l+tile.shape[1],t+tile.shape[0]),mask,bg,max(6,box.pitch/sx))

def recover(rgb,raw,rows,mode,progress):
    if mode not in ('자동','일본어'):return rows
    factor=_eligible(rgb,raw)
    if not factor or factor<1.3:return rows
    import vision
    progress('작은 세로 대사와 빠진 열을 확대해 대조하는 중…')
    view=cv.resize(rgb,None,fx=factor,fy=factor,interpolation=cv.INTER_CUBIC)
    sx,sy=view.shape[1]/rgb.shape[1],view.shape[0]/rgb.shape[0]
    proposals=vision._detections(view)
    def local(s):progress(s)
    local.no_visual=True
    local.precise=False
    large=tx.speech_rows(view,proposals,vision.session,vision.vertical,local,mode)
    out=list(rows)
    for box,s,lang in large:
        key=_key(s)
        if len(key)<3 or quality.has_latin(s) or getattr(box,'effect',False):continue
        new=_native(rgb,box,sx,sy)
        if not new:continue
        x,y,r,b=new
        if not 1.8<=((r-x)*(b-y)/len(key))**.5<27:continue
        hits=[i for i,(q,_,_) in enumerate(out) if max(tx.covered(new,q),tx.covered(q,new))>.23]
        if not hits:
            if not re.search('[ぁ-ヺ]',s):continue
            # A second binarized crop rules out most picture fragments.
            a,c,u,d=box
            gray=cv.cvtColor(view[c:d,a:u],cv.COLOR_RGB2GRAY)
            gray[box.mask==0]=round(float(np.mean(box.bg)))
            _,bw=cv.threshold(gray,0,255,cv.THRESH_BINARY|cv.THRESH_OTSU)
            pad=max(2,round(box.pitch*.10))
            alt=vision.vertical(cv.cvtColor(np.pad(bw,pad,constant_values=255),cv.COLOR_GRAY2RGB))
            if SequenceMatcher(None,key,_key(alt)).ratio()<.61:continue
        else:
            if len(hits)>2:continue
            if any(getattr(out[i][0],'effect',False) for i in hits):continue
            prev=''.join(_key(out[i][1]) for i in sorted(hits,key=lambda i:-out[i][0][0]))
            if prev==key or len(key)<.91*len(prev):continue
            if re.findall(r'\d+',prev)!=re.findall(r'\d+',key):continue
            if any(tx.covered(out[i][0],new)<.73 for i in hits):continue
            if SequenceMatcher(None,key,prev).ratio()<.50:continue
            # At unchanged coverage a substitution is not evidence of recovery.
            if len(key)<=len(prev):continue
            # Never sacrifice separate, disjoint balloons to one large box.
            if len(hits)>1 and any(tx.area(out[i][0])>.77*tx.area(new) for i in hits):continue
        out=[row for i,row in enumerate(out) if i not in hits]
        out.append([new,s,lang])
    return out

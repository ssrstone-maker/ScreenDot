"""Retry unreadable overlays using the final pixels, not the plan's success flag."""
import re
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw
import lettering,text_regions as tx

def residual(raw,drawn):
    before=cv.cvtColor(raw,cv.COLOR_RGB2GRAY)
    after=cv.cvtColor(drawn,cv.COLOR_RGB2GRAY)
    edges=cv.Canny(before,55,135)
    other=cv.Canny(after,55,135)
    diff=np.max(np.abs(raw.astype(np.int16)-drawn),axis=2)
    old=np.count_nonzero((edges>0)&(diff<20)&(other>0))
    total=max(1,np.count_nonzero(edges))
    return old/total,np.count_nonzero((other>0)&(diff>25))/total,(diff>20).mean(),total/edges.size

def split_edges(a,b):
    x,y,r,d=a
    l,t,u,v=b
    if x>=u or l>=r or d<=t or v<=y:return a
    # Partition padded lines at a shared baseline boundary, never through a nested caption.
    if (min(d,v)-max(y,t)<.5*min(v-t,d-y) or
            (min(r-x,u-l)>1.7*max(d-y,v-t) and abs(t+v-y-d)>.64*max(d-y,v-t))):
        if y<t:d=(d+t)//2
        else:y=(v+y)//2
    elif min(r,u)-max(x,l)<.38*min(u-l,r-x):
        if x<l:r=(r+l)//2
        else:x=(u+x)//2
    else:return None
    return x,y,r,d

def patch(src,text,family,scale,speech,vertical):
    import composite
    h,w=src.shape[:2]
    rim=max(1,min(w,h)//15)
    edge=np.vstack([src[:rim].reshape(-1,3),src[-rim:].reshape(-1,3),
                    src[:,:rim].reshape(-1,3),src[:,-rim:].reshape(-1,3)])
    bg=np.median(edge,axis=0)
    flat=(np.max(np.abs(edge-bg),axis=1)<24).mean()>.56
    pixels=src.reshape(-1,3)
    if speech:
        bg=np.median(pixels,axis=0)
        if (np.abs(pixels-bg).max(1)<25).mean()<.49:return
        flat=True
    # Sample dominant chroma instead of applying a black subtitle to bright art.
    gray=np.array([.299,.587,.114])
    if not flat:
        chroma=np.ptp(pixels,axis=1)
        saturated=pixels[chroma>max(48,np.percentile(chroma,60))]
        if len(saturated)>.10*len(pixels):
            bg=np.median(saturated,axis=0)
        bg=bg*.67 if bg@gray<173 else bg*.36+159
    light=bg@gray>145
    brightness=pixels@gray
    fg=np.median(pixels[brightness<=np.percentile(brightness,9)] if light
                 else pixels[brightness>=np.percentile(brightness,91)],axis=0)
    if abs((fg-bg)@gray)<120:fg=np.array([32,27,35] if light else [255,255,255])
    bg=tuple(np.clip(bg,0,255).astype(int).tolist())
    fg=tuple(np.clip(fg,0,255).astype(int).tolist())
    pad=max(1,int(min(h,w)*.06))
    spec=lettering.choose(family or lettering.SANS,600 if speech else 800,text)
    f,lines=composite.layout(text,w-2*pad,h-2*pad,True,min(175,round(h*.79)),speech,spec)
    if not f or f.size<7:return
    if not vertical and len(lines)>2:return
    if speech and max(map(len,lines))==1 and w>22:return
    size=w*scale,h*scale
    tile=Image.new('L',size,0)
    pen=ImageDraw.Draw(tile)
    step=f.size*(1.24 if speech else 1.14)*scale
    face=lettering.face(f.size*scale,spec)
    for i,line in enumerate(lines):
        l,t,z,b=face.getbbox(line)
        x=round((size[0]-l-z)/2)
        y=round((size[1]-t-b)/2+(i-(len(lines)-1)*.5)*step)
        if x+l<0 or y+t<0 or x+z>size[0] or y+b>size[1]:return
        pen.text((x,y),line,fill=255,font=face)
    if np.asarray(tile).std(axis=(0,1)).max()<10:return
    import ink_repair
    return ink_repair.compose(src,tile,scale,fg)

def repair(src,canvas,rows,tr,scale,family,unplaced,skip):
    H,W=src.shape[:2]
    bands=None
    for i,((q,s,lang),value) in enumerate(zip(rows,tr)):
        if (i in skip or lang!='일본어' or not value or not re.search('[가-힣]',value)
                or re.search('[A-Za-z]',s) or not re.search('[ぁ-ヺ一-鿿]',s)
                or len(value)>80 or getattr(q,'effect',False)):continue
        if getattr(q,'display',False) and i not in unplaced:continue
        speech=isinstance(q,tx.Speech)
        if not (type(q)==tuple or getattr(q,'typeset_block',False) or speech or getattr(q,'evidence_note',False) or getattr(q,'pigment',False)
                or (getattr(q,'isolated_type',False) and not q.caption and not q.column)
                or getattr(q,'subtitle',False) or getattr(q,'solid_label',False)
                or (getattr(q,'display',False) and not getattr(q,'caption',False))):continue
        x,y,r,b=q
        w,h=r-x,b-y
        if (not (0<=x<r<=W and 0<=y<b<=H) or min(w,h)<12 or max(w,h)<38
                or w*h>min(W*H*.41,2000000)):continue
        if not speech and len(re.findall('[ぁ-ヺ一-鿿]',s))<2:continue
        if w*h>.13*W*H and max(w,h)/min(w,h)<1.6:continue
        raw=src[y:b,x:r]
        crop=canvas.crop(tuple(n*scale for n in q))
        if scale>1:crop=crop.resize((w,h))
        rendered=np.asarray(crop)
        keep,new,changed,density=residual(raw,rendered)
        # A thick dark drop shadow can survive even after most white glyph
        # edges disappeared. Require matching dark cores on multitone type.
        shadow=(h>=30 and w>2*h and (raw.min(2)>215).mean()>.17
                and (np.ptp(raw,axis=2)>60).mean()>.15
                and ((raw.max(2)<48)&(rendered.max(2)<48)).mean()>.10)
        if density<.018 or density>.44:continue
        if i in unplaced and getattr(q,'evidence_note',False):
            # A single shape boundary is not sufficient evidence of glyphs.
            edges=cv.Canny(cv.cvtColor(raw,cv.COLOR_RGB2GRAY),55,135)
            _,_,stats,_=cv.connectedComponentsWithStats(edges)
            if density<.035 or (stats[1:,cv.CC_STAT_AREA]>=5).sum()<3:continue
        # A centered caption can leave the beginnings and ends exposed
        # while the global mean suggests that all glyphs were removed.
        ends=False
        if not speech and w>=5*h and h<=52 and keep>.14 and density>.08:
            band=max(h,w//6)
            sides=[residual(raw[:,sl],rendered[:,sl]) for sl in (slice(0,band),slice(-band,None))]
            ends=all(k>.36 and d>.07 for k,_,_,d in sides) or (
                keep>.24 and any(k>.33 and d>.12 for k,_,_,d in sides))
        if h>2*w and w>=15 and keep>.10 and density>.05:
            band=max(w,h//5)
            for sl in (slice(0,band),slice(-band,None)):
                k,n,c,e=residual(raw[sl],rendered[sl])
                if k>.34 and n<.10 and e>.055 and c<.13:
                    ends=True
        stack=(getattr(q,'isolated_type',False) and w>2*h and h>=30
               and (np.ptp(raw,axis=2)>65).mean()>.25
               and any(j!=i and tr[j] and p[1]<y<p[3]<b and tx.covered(q,p)>.15
                       for j,(p,_,_) in enumerate(rows)))
        verified=(speech and getattr(q,'verified_title',False) and keep>.16 and changed<.50
                  and (np.abs(raw.astype(float)-np.median(raw.reshape(-1,3),axis=0)).max(2)<24).mean()>.54)
        if not (verified or stack or ends or shadow or keep>.33 or (keep>.16 and new<.42 and changed<.42)
                or (keep>.23 and new<.52 and speech) or (new<.11 and changed<.18)):continue
        # Avoid replacing a large unverified photograph, even if the page model claimed text.
        if i in unplaced and w*h>W*H*.2 and not speech:continue
        if not speech and min(h,w)>40 and len(s)<min(w,h)/max(w,h)*3:continue
        if (i in unplaced and not speech and max(w,h)<min(w,h)*2
                and not getattr(q,'evidence_note',False)):continue
        rect=tuple(q)
        for j,(p,other,_) in enumerate(rows):
            if j==i or j in skip or not tx.covered(rect,p):continue
            if not tr[j]:
                if tx.covered(rect,p)>.01:rect=None;break
                continue
            rect=split_edges(rect,p)
            if not rect:break
        if not rect or tx.area(rect)<.55*w*h:continue
        l,t,z,d=rect
        if min(z-l,d-t)<12:continue
        # A compact heading above a broader title often overlaps it in
        # detector space. Do not paint over a successfully composed heading.
        for j,(other,_,_) in enumerate(rows):
            if j==i or not tr[j] or j in skip:continue
            a,c,u,v=other
            if (c<y<v<b and u-a<.84*w and h>1.5*(v-c) and t<v
                    and tx.covered(other,q)>.25 and b-v>=.55*h):
                t=v
        # Layout models often put the lower edge of tightly stacked
        # lettering at the detector core. Extend through its stroke ends,
        # capped at the next row and only with independent pixel evidence.
        if (h>36 and w>=2*h and (getattr(q,'evidence_note',False) or getattr(q,'isolated_type',False))
                and any(j!=i and p[1]<y<p[3]<b and tx.covered(p,q)>.12
                        for j,(p,_,_) in enumerate(rows))):
            if bands is None:
                import vision
                bands=vision._detections(src)
            for a,c,u,v in bands:
                if not (.5*w<u-a<1.25*w and abs((u+a)-(x+r))<.42*w and .34*h<v-c<.86*h
                        and abs(b-v)<.16*h):continue
                limit=min([H]+[p[1] for j,(p,_,_) in enumerate(rows) if j!=i and p[1]>=d and p[0]<z and p[2]>l])
                end=min(limit,round(v+.46*(v-c)))
                if end>d and not any(p[1]<end and p[3]>d and p[0]<z and p[2]>l
                                    for j,(p,_,_) in enumerate(rows) if j!=i):
                    d=end
        # Keep straight separators touching a padded OCR rectangle intact.
        # Look for a colour jump across most of the row, not just text edges.
        if z-l>3*(d-t) and d-t>=12:
            sub=src[t:d,l:z].astype(np.int16)
            jump=(np.abs(np.diff(sub,axis=0)).max(2)>55).mean(1)
            lines=np.flatnonzero(jump>.86)+1
            trim=max(2,(d-t)//4)
            start=max([0]+[int(v) for v in lines if v<=trim])
            stop=min([d-t]+[int(v) for v in lines if v>=d-t-trim])
            t,d=t+start,t+stop
        if d-t<12:continue
        tile=patch(src[t:d,l:z],' '.join(value.split()),family,scale,speech,h>w)
        if tile is None:continue
        canvas.paste(tile,(l*scale,t*scale))
        if i in unplaced:unplaced.remove(i)

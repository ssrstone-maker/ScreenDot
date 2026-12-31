"""A localized callout when text cannot safely be erased.

Draw inside the source bounds only. A distinct backing separates the
subtitle from embedded art. Where even that won't fit, keep the footer.
"""
import re
import numpy as np
import cv2 as cv
from PIL import Image,ImageDraw
import text_regions as tx

def _busy(tile):
    g=cv.cvtColor(tile,cv.COLOR_RGB2GRAY)
    h,w=g.shape
    if np.percentile(g,96)-np.percentile(g,4)<52:return False
    e=cv.Canny(g,60,130)
    m=e[h//6:h-h//6,w//6:w-w//6]
    if not 4.2<m.mean()<92:return False
    v=m.T if h>w else m
    return (v.any(0).mean()>.42 and np.percentile((v>0).sum(1),75)>=5)

def _fit(w,h,t,spec,max_px):
    import composite
    pad=max(2,min(7,round(max_px*.16)))
    face,lines=composite.layout(t,w-pad*2,h-pad*2,True,cap=max_px,spec=spec)
    if not face or face.size<11 or len(lines)>4:return
    if len(lines)>1 and any(len(line.strip())<2 for line in lines):return
    boxes=[face.getbbox(s) for s in lines]
    heights=[b-y for x,y,r,b in boxes]
    width=max(r-x for x,y,r,b in boxes)+pad*2
    gap=max(2,round(face.size*.22))
    height=sum(heights)+gap*(len(lines)-1)+pad*2
    if width>w or height>h or min(heights)<7:return
    return width,height,face,lines,gap,pad

def _smooth_band(raw,occupied):
    """Estimate the whole background behind a horizontal label from its rim."""
    h,w=raw.shape[:2]
    if w<2*h or h<18 or occupied.any():return
    k=max(2,min(6,h//18))
    left=np.median(raw[:,:k],axis=1)
    right=np.median(raw[:,-k:],axis=1)
    if np.percentile(abs(left-right),95)>15:return
    base=(left+right)/2
    if np.percentile(abs(np.diff(base,axis=0)),95)>6:return
    if np.ptp(base,axis=0).max()>80:return
    estimate=np.tile(base[:,None,:],(1,w,1))
    delta=np.max(abs(raw-estimate),axis=2)
    if max(np.percentile(delta[:k],92),np.percentile(delta[-k:],92))>14:return
    hi=np.min(raw,axis=2)>240
    if not .04<hi.mean()<.62 or np.max(base.mean(0))<100:return
    if np.mean(base)>223 or (hi & (delta>32)).mean()<.04:return
    return Image.fromarray(estimate.astype('uint8'))

def apply(pic,canvas,records,missing,scale=1,family=None):
    if not missing:return []
    import lettering,composite
    W,H=pic.size
    if min(W,H)<120:return []
    done=[]
    for i in sorted(set(missing)):
        q,s,t,kind=records[i]
        if kind not in ('tuple','Label','Note','Subtitle'):continue
        if not t or s==t or len(t)>70 or not re.search('[가-힣]',t):continue
        if re.search('[ぁ-ヺ一-鿿]',t) or re.search('[A-Za-z]',s):continue
        if len(re.findall('[ぁ-ヺ一-鿿]',s))<2 or re.search(r'(.)\1{3}',s):continue
        x,y,r,b=q
        w,h=r-x,b-y
        if not (0<=x<r<=W and 0<=y<b<=H) or w<30 or h<15 or w*h>.43*W*H:continue
        if w*h>3000000:continue
        raw=np.asarray(pic.crop(q))
        if not _busy(raw):continue
        # Conflicting translations of a nested reading must remain reviewable
        # together. Never imply one of them is authoritative by drawing it.
        if any(j!=i and j in missing and alt and
               (s in other or other in s) and t not in alt and alt not in t and
               max(tx.covered(q,z),tx.covered(z,q))>.85
               for j,(z,other,alt,_) in enumerate(records)):continue
        clip=canvas.crop((x*scale,y*scale,r*scale,b*scale))
        if scale>1:clip=clip.resize((w,h))
        occupied=np.abs(np.asarray(clip).astype('int16')-raw).max(2)>(32 if scale>1 else 0)
        for j,(other,src,translated,_) in enumerate(records):
            if i==j or not tx.covered(other,q):continue
            if j in missing and j not in done and not re.search('[A-Za-z]',src):continue
            a,c,u,d=other
            occupied[max(0,c-y):d-y,max(0,a-x):u-x]=True
        # Search within the source rectangle, preferring a clear bottom edge.
        text=' '.join(t.split())
        spec=lettering.choose(family or 'Noto Sans KR',700,text)
        cap=min(60,max(14,round(min(W,H)*.064)),round(h*.79))
        if cap<11:continue
        chosen=None
        integral=cv.integral(occupied.astype('uint8'),sdepth=cv.CV_32S)
        for sz in sorted({cap,round(cap*.80),max(11,round(cap*.62)),max(11,round(cap*.48))},reverse=True):
            layout=_fit(w,h,text,spec,sz)
            if not layout:continue
            u,d,face,lines,gap,pad=layout
            if u*d>.09*W*H:continue
            if w>=h and u<w*.12 and len(s)>8:continue
            # OCR rectangles often overlap above and below. Scan every legal
            # top-left, with constant-time collision checks per candidate.
            collides=integral[d:,u:]-integral[:-d,u:]-integral[d:,:-u]+integral[:-d,:-u]
            free=np.flatnonzero((collides==0).any(1))
            if not free.size:continue
            top=int(free[-1])
            cols=np.flatnonzero(collides[top]==0)
            left=int(cols[np.argmin(abs(2*cols+u-w))])
            chosen=left,top
            break
        if not chosen:continue
        left,top=chosen
        # For smooth UI bands the Korean line may be shorter than the
        # original. Reconstruct the full band, not just the new text width.
        band=_smooth_band(raw,occupied) if len(lines)==1 else None
        if band is not None:
            f=composite.font(face.size*scale,True,spec)
            a,c,z,v=f.getbbox(text)
            stroke=max(1,round(face.size*scale*.082))
            if z-a+2*stroke<w*scale and v-c+2*stroke<h*scale:
                patch=band.resize((w*scale,h*scale))
                shade=tuple(int(k*.63) for k in np.median(raw[:,:3],axis=(0,1)))
                ImageDraw.Draw(patch).text(((patch.width-z-a)//2,(patch.height-v-c)//2),text,
                    font=f,fill='white',stroke_width=stroke,stroke_fill=shade)
                canvas.paste(patch,(x*scale,y*scale))
                done.append(i)
                continue
        # Keep high contrast even against outlines and multicolour display type.
        rgb=raw[top:top+d,left:left+u]
        bright=np.percentile(rgb.reshape(-1,3),85,axis=0)
        dark=np.percentile(rgb.reshape(-1,3),18,axis=0)
        ink=tuple(map(int,np.maximum(bright,228)))
        bg=tuple(map(int,np.clip(dark*.66,18,58)))
        caption=Image.new('RGBA',(u*scale,d*scale))
        pen=ImageDraw.Draw(caption)
        pen.rounded_rectangle((0,0,caption.width-1,caption.height-1),
                radius=min(6,pad)*scale,fill=bg,outline=(146,155,162),width=scale)
        f=composite.font(face.size*scale,True,spec)
        cy=pad*scale
        for line in lines:
            l0,t0,r0,b0=f.getbbox(line)
            if r0-l0>caption.width-2*scale or cy+b0-t0>caption.height-scale:break
            pen.text(((caption.width-l0-r0)//2,cy-t0),line,font=f,fill=ink)
            cy+=b0-t0+gap*scale
        else:
            canvas.paste(caption,((x+left)*scale,(y+top)*scale),caption)
            done.append(i)
    return done

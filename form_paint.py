"""Render bounded text on uniform or slowly shaded table surfaces.
Measure the colour and the ink band for each field in the unmodified frame.
"""
import re
import numpy as np
import cv2 as cv
from PIL import Image,ImageDraw
import lettering,coverage_log as log
from form_text import height,width,center,JP,rating

def glyphs(text,w,h,family,weight):
    font=lettering.face(max(32,min(190,h*3)),lettering.choose(family or lettering.SANS,weight,text))
    l,t,r,b=font.getbbox(text)
    if r<=l or b<=t or (r-l)*(b-t)>12000000:return
    img=Image.new('L',(r-l+6,b-t+6))
    ImageDraw.Draw(img).text((3-l,3-t),text,font=font,fill=255)
    if not img.getbbox():return
    img=img.crop(img.getbbox())
    scale=min(w/img.width,h/img.height)
    size=(min(w,round(img.width*scale*1.08)),min(h,round(img.height*scale*1.22)))
    if min(size)<4:return
    return img.resize(size,Image.Resampling.LANCZOS)

def bounds(q,rows,i,pic,s):
    x,y,r,b=map(int,q)
    h=b-y
    if h<.017*max(pic.size) and h<23 and ((r-x)<8*h or h<=15 and not s.startswith('※')):
        y=max(0,y-max(1,h//5));b=min(pic.height,b+max(1,h//5))
        x=max(0,x-max(1,h//5));r=min(pic.width,r+max(1,h//5))
    if s.endswith(('!','！','?','？','。')):r=min(pic.width,r+round(.73*h))
    if rating.match(s):x=max(0,x-round(h*1.1))
    for j,(p,_,_) in enumerate(rows):
        if i==j:continue
        if height(q)>1.6*height(p) and y<center(p)<b:
            if x<p[2]<x+.18*width(q) and p[0]<x:x=p[2]
            if r-.18*width(q)<p[0]<r and p[2]>r:r=p[0]
        if abs(center(q)-center(p))<.43*min(h,height(p)):
            if p[0]>=q[2]:r=min(r,p[0])
            if p[2]<=q[0]:x=max(x,p[2])
        elif min(r,p[2])-max(x,p[0])>.18*min(width(q),width(p)):
            split=round((center(p)*h+center(q)*height(p))/(height(p)+h))
            if center(p)<center(q):y=max(y,split)
            else:b=min(b,split)
    return x,y,r,b

def paint(pic,rows,i,target,family):
    q,s,l=rows[i]
    if l!='일본어' or not JP.search(s) or not re.search('[가-힣]',target) or '\n' in target:return
    if getattr(q,'effect',False) or height(q)<7 or width(q)<1.65*height(q):return
    if height(q)>.18*pic.height and not re.search(r'\d',s):return
    x,y,r,b=bounds(q,rows,i,pic,s)
    w,h=r-x,b-y
    if h<6 or h<.58*height(q) or min(x,y)<0 or r>pic.width or b>pic.height or w*h>1500000:return
    raw=np.asarray(pic.crop((x,y,r,b))).astype('float32')
    # A median taken over the entire field resists rules on all four edges.
    bg=np.median(raw.reshape(-1,3),axis=0)
    diff=np.abs(raw-bg).max(2)
    if h<=32 and (diff<30).mean()<.71:
        edge=np.concatenate([raw[:max(1,h//7)],raw[-max(1,h//7):]])
        bg=np.median(edge.reshape(-1,3),axis=0)
        diff=np.abs(raw-bg).max(2)
    sides=np.concatenate((raw[:,:max(1,h//10)],raw[:,-max(1,h//10):]),axis=1)
    ground=np.median(sides.reshape(-1,3),axis=0)
    if (diff<30).mean()<.6 and (np.abs(sides-ground).max(2)<22).mean()>.78:
        bg=ground
        diff=np.abs(raw-bg).max(2)
    elif (diff<30).mean()<.49:
        bins=(raw.astype('int32')//16)@np.array([256,16,1])
        mode=np.bincount(bins.ravel()).argmax()
        bg=np.median(raw[bins==mode],axis=0)
        diff=np.abs(raw-bg).max(2)
    if (diff<30).mean()<.33:return
    strength=np.percentile(diff,97)
    if strength<48:return
    fg=np.median(raw[diff>=strength*.92],axis=0)
    axis=fg-bg
    length=np.linalg.norm(axis)
    if length<50:return
    shade=((raw-bg)@axis)/(length**2)
    error=np.abs(raw-bg-shade[:,:,None]*axis).max(2)
    if (error>42).mean()>.065:return
    ink=(shade>.33)&(error<45)
    rule=ink.mean(1)>.82
    # A partial-width horizontal panel can start just inside OCR padding.
    long=cv.morphologyEx(ink.astype('uint8'),cv.MORPH_OPEN,np.ones((1,max(5,w//4)),'uint8'))
    rule|=(long.mean(1)>.28)&(np.abs(np.arange(h)-h/2)>.39*h)&(w>h*5)
    ink[rule]=False
    # A component truncated by an OCR boundary and off the ink colour
    # axis is usually an adjacent illustration. Do not erase across its gap.
    edge_art=(error>42).mean(0)>.09
    for rev in (False,True):
        a=edge_art[::-1] if rev else edge_art
        row=ink[:,::-1] if rev else ink
        stop=min(w//6,max(2,round(h*.58)))
        if a[:max(1,h//8)].any():
            gap=np.flatnonzero(~a[:stop] & ~row[:,:stop].any(0))
            if len(gap):row[:,:int(gap[0])+1]=False
    density=ink.mean(1)
    bands=np.flatnonzero(density>.035)
    if not len(bands):return
    # Select the band near the nominal baseline; reject a neighbouring title or border.
    spans=np.split(bands,np.where(np.diff(bands)>max(1,h*.12))[0]+1)
    band=max(spans,key=lambda v:len(v)-abs(np.mean(v)-.5*h)*.68)
    top,bottom=int(band[0]),int(band[-1])+1
    if bottom-top<.25*h:return
    while top and density[top-1]>.002:top-=1
    while bottom<h and density[bottom]>.002:bottom+=1
    ink[:top]=False;ink[bottom:]=False
    xs=np.flatnonzero(ink.sum(0)>=max(1,int((bottom-top)*.05)))
    if not len(xs):return
    left,right=int(xs[0]),int(xs[-1])+1
    if right-left<.39*width(q) or ink.mean()<.038:return
    if s.startswith('◆') and target.startswith('◆') and left<.4*h:
        # A marker outside the text detection is already present in the original.
        if x>h:
            ext=np.asarray(pic.crop((x-h,y,x,b))).astype(float)
            if (np.abs(ext-fg).max(2)<42).mean()>.1:target=target[1:].strip()
    thick=ink[top:bottom,left:right].mean()
    weight=800 if thick>.37 else 680 if thick>.26 else 520
    if bottom-top<=15:weight=max(550,min(700,weight))
    # Keep a separate small baseline under a logotype (e.g. a Latin imprint).
    keep=None
    if type(q).__name__=='Brand' and not re.search('[A-Za-z]',s):
        parts=cv.connectedComponentsWithStats((shade>.49).astype('uint8'))[2][1:]
        fine=[(a,c,u,v) for a,c,u,v,n in parts if c>.56*h and .045*h<v<.22*h and n>3]
        if len(fine)>=5:
            base_y=np.median([c+v for a,c,u,v in fine])
            line=[(a,c,u,v) for a,c,u,v in fine if abs(c+v-base_y)<.045*h]
            if len(line)>=5:
                u=min(a for a,c,e,g in line);v=max(a+e for a,c,e,g in line)
                t=min(c for a,c,e,g in line)
                if .25*w<v-u<.88*w and t>top+.4*(bottom-top):
                    keep=(slice(max(0,t-1),h),slice(max(0,u-2),min(v+2,w)))
                    bottom=t-2
    if getattr(q,'subline',None):
        a,t,u,v=q.subline
        if t-y>top+(bottom-top)*.42:
            keep=(slice(t-y,v-y),slice(max(0,a-x),u-x))
            bottom=min(bottom,t-y-1)
    # Leave a gutter after a reverse-colour field. Its outside rule can
    # extend beyond the connected interior used for foreground sampling.
    for j,(other,_,_) in enumerate(rows):
        if i==j or type(other).__name__!='Reverse':continue
        if abs(center(q)-center(other))>.4*h or not 0<=x+left-other[2]<.48*h:continue
        left=min(left+round(h*.23),max(left,other[2]-x+round(h*.38)))
    if right-left<4:return
    mask=glyphs(target,right-left,bottom-top,family,weight)
    if mask is None:return
    # Limit background restoration to strokes, leaving adjacent pictograms intact.
    radius=max(1,round(.065*(bottom-top)))
    wipe=cv.dilate(ink.astype('uint8'),np.ones((2*radius+1,2*radius+1),'uint8'))>0
    # Dense miniature lettering and outlined titles leave anti-aliased
    # remnants even between the brighter strokes.
    if h<=32 or (shade<-.22).mean()>.02:
        wipe[max(0,top-radius):bottom+radius,max(0,left-radius):right+radius]=True
    wipe[rule]=False
    wipe[error>50]=False
    if h>32 and (shade<-.22).mean()>.02 and (error>50).mean()<.025:
        wipe|=cv.dilate(ink.astype('uint8'),np.ones((2*radius+1,2*radius+1),'uint8'))>0
        wipe[rule]=False
    if not wipe.any():return
    base=raw.astype('uint8')
    if (diff<9).mean()>.53 or h<=32:
        base[wipe]=np.round(bg).astype('uint8')
    else:
        # Interpolate pixels sampled from the background, excluding the glyph interiors.
        good=(diff<min(35,strength*.3)).astype('float32')
        sigma=max(1,h*.16)
        blur=lambda x:cv.GaussianBlur(x,(0,0),sigma)
        mass=blur(good)
        colors=blur(raw*good[:,:,None])/np.maximum(.001,mass[:,:,None])
        colors[mass<.025]=bg
        base[wipe]=np.clip(colors[wipe]+.5,0,255).astype('uint8')
    if h>=24 and w>2*h:
        background(raw,base,wipe,ink,error,bg,diff,rule)
    tile=Image.fromarray(base)
    align=not rating.match(s) and any(j!=i and abs(p[0]-q[0])<.28*height(q) and abs(center(q)-center(p))<6*height(q)
              and .6<height(p)/height(q)<1.5 for j,(p,_,_) in enumerate(rows))
    dx=left if align else (left+right-mask.width)//2
    dy=(top+bottom-mask.height)//2
    color=tuple(map(int,fg))
    tile.paste(color,(dx,dy,dx+mask.width,dy+mask.height),mask)
    opaque=wipe.copy()
    opaque[dy:dy+mask.height,dx:dx+mask.width]|=np.asarray(mask)>0
    if rule.any():opaque[rule]=False
    if keep:opaque[keep]=False
    return (x,y,r,b),tile,Image.fromarray(opaque),color,(x+left,y+top,x+right,y+bottom)

def plan(pic,rows,visible,family):
    import row_delivery
    patches={}
    for i,t in enumerate(visible):
        if not t or isinstance(t,row_delivery.Pending):continue
        patch=paint(pic,rows,i,t,family)
        if patch:
            patches[i]=patch
            log.event('cell_paint',index=i,ink=patch[4],color=patch[3])
    return patches

def apply(image,patches,fallback):
    for box,tile,mask,_,_ in patches.values():image.paste(tile,box,mask)
    fallback[:]=[i for i in fallback if i not in patches]


def background(raw,base,wipe,ink,error,bg,diff,rule):
    # Continue a solid marker stripe under lettering, from the visible parts
    # in each horizontal scan line. Only replace pixels covered by the type.
    h,w=diff.shape
    if min(bg)>220:
        accent=(error>32)&(np.ptp(raw,axis=2)>38)&(raw.mean(2)>165)&(raw.max(2)>220)
        if accent.mean()>.008:
            col=np.median(raw[accent],0)
            hit=accent&(abs(raw-col).max(2)<30)
            inside=(hit.sum(1)>.045*w)&~rule
            indices=np.flatnonzero(inside)
            if len(indices)>.12*h:
                left=np.argmax(hit[inside],axis=1)
                right=w-np.argmax(hit[inside,::-1],axis=1)
                if np.std(left)<.08*w and np.std(right)<.08*w:
                    start,stop=int(np.percentile(left,10)),int(np.percentile(right,90))
                    if stop-start>.13*w:
                        zone=wipe.copy()|((error<48)&(diff<40))
                        zone[~inside]=False
                        zone[:,:start]=False;zone[:,stop:]=False
                        wipe[zone]=True
                        base[zone]=col
        return
    if h<30 or np.ptp(bg)<45 or diff.size>1600000:return
    # Detect coherent diagonal pattern from background pixels alone. Accept
    # a direction only if it predicts unseen samples on alternating rows.
    known=(diff<29)&~ink&~rule[:,None]
    if known.mean()<.18:return
    gray=raw.mean(2)
    if gray[known].std()<3:return
    y,x=np.indices((h,w))
    learn=known&(y%2==0)
    test=known&~learn
    if not test.any():return
    best=.65
    chosen=None
    for slope in (1,-1,.5,-.5,2,-2):
        phase=np.rint(x+slope*y).astype('int32')
        phase-=phase.min()
        count=np.bincount(phase[learn],minlength=phase.max()+1)
        total=np.bincount(phase[learn],weights=gray[learn],minlength=len(count))
        ok=test&(count[phase]>=4)
        if ok.sum()<.6*test.sum():continue
        predicted=(total/np.maximum(1,count))[phase[ok]]
        score=abs(predicted-gray[ok]).mean()/max(1,np.std(gray[ok]))
        if score<best:best,chosen=score,phase
    if chosen is None:return
    count=np.bincount(chosen[known],minlength=chosen.max()+1)
    take=wipe&(count[chosen]>4)
    for i in range(3):
        total=np.bincount(chosen[known],weights=raw[:,:,i][known],minlength=len(count))
        base[:,:,i][take]=np.rint((total/np.maximum(1,count))[chosen[take]])

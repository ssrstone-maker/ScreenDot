"""Recover stroke interiors and local contrast before applying general inpainting."""
import re
import cv2 as cv
import numpy as np
from PIL import Image
import print_geometry as geo

def expand(m,n):
    return cv.dilate(m.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,)*2))

def nearby(a,c,d):
    return np.max(np.abs(a-c),axis=2)<d

def spaces(mask):
    ys,xs=np.nonzero(mask)
    return (int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)) if len(xs) else None

def accents(tile,mask,run,ink,vertical=False):
    """Quantize color boundaries to spaces between whole target glyphs."""
    a=tile.astype('float32')
    if vertical:a=a.transpose(1,0,2);mask=mask.T
    h,w=mask.shape
    if min(h,w)<20 or w<1.9*h:return run
    chosen=a[mask]
    if not len(chosen):return run
    bins=(chosen//40).astype(int)
    bins=(bins[:,0]*7+bins[:,1])*7+bins[:,2]
    count=np.bincount(bins)
    palette=[ink]
    for idx in count.argsort()[::-1][:12]:
        if count[idx]<.02*len(chosen):break
        c=np.median(chosen[bins==idx],axis=0)
        if any(np.linalg.norm(c-p)<104 for p in palette):continue
        palette.append(c)
    if len(palette)<2:return run
    rgb=np.array(run)
    if vertical:rgb=rgb.transpose(1,0,2)
    core=nearby(rgb[:,:,:3].astype('float32'),ink,64)&(rgb[:,:,3]>90)
    spans=np.flatnonzero(core.sum(0)>.035*core.shape[0])
    if not len(spans):return run
    for group in np.split(spans,np.where(np.diff(spans)>1)[0]+1):
        l,r=group[0],group[-1]+1
        x,z=int(l*w/core.shape[1]),max(int(l*w/core.shape[1])+1,round(r*w/core.shape[1]))
        samples=a[:,x:z][mask[:,x:z]]
        if len(samples)<.018*h*(z-x):continue
        support=[(np.max(abs(samples-c),axis=1)<56).sum() for c in palette]
        use=np.argmax(support)
        if not use or support[use]<.4*len(samples):continue
        rgb[:,l:r,:3][core[:,l:r]]=palette[use]
    return Image.fromarray(rgb.transpose(1,0,2) if vertical else rgb)

def ribbon(tile,text,family,draw):
    """Thin light letters on a narrow saturated ribbon, including accent glyphs."""
    a=tile.astype('float32')
    h,w=a.shape[:2]
    if not (h>=2.9*w and 19<=w<=90):return
    bg=np.median(a.reshape(-1,3),axis=0)
    if np.ptp(bg)<65:return
    v=a.mean(2)
    light=(v>bg.mean()+55)&(a.min(2)>173)
    dark=v<bg.mean()-98
    if bg.mean()>172 and .055<dark.mean()<.38:
        key=dark
        extra=(np.max(abs(a-bg),axis=2)>115)&(v<bg.mean()-44)
    elif bg.mean()<165 and .055<light.mean()<.34:
        key=light
        extra=(v>bg.mean()+55)&(a.max(2)>215)
    else:return
    if min(k.mean() for k in np.array_split(extra,3))<.016:return
    if np.std(a[~extra],axis=0).max()>45:return
    ink=np.median(a[key],axis=0)
    mask=expand(extra,1)
    # Keep punctuation inside a narrow track without consuming one full
    # square per mark or repeating adjacent punctuation in the translation.
    word=re.sub(r'([?!.,])[、。]+',r'\1',text).replace('、',',').replace('。','.')
    layer=draw(word,(w,h),ink,bg,None,family or 'Noto Serif KR',False,weight=600,outline=False,axis=True,fit=True)
    if not layer:return
    layer=accents(tile,extra,layer,ink,True)
    result=Image.new('RGBA',(w,h))
    geo.place(result,layer,(0,0,w,h))
    return mask,result

def mixed_title(tile,src,text,family,draw):
    """Strongly keyed display type with a black keyline on a photographic background."""
    a=tile.astype('float32')
    h,w=a.shape[:2]
    if h<25 or w<5*h:return
    black=a.max(2)<52
    if black.mean()<.26:return
    colors=(a.max(2)>210)&((np.ptp(a,axis=2)>155)|(a.min(2)>208))
    if not .12<colors.mean()<.54:return
    if min(z.mean() for z in np.array_split(colors,5,1))<.06:return
    if (np.ptp(a[colors],axis=1)>120).mean()<.2:return
    # Discard unrelated white highlights over the art in a single-ink band.
    vivid=colors & (a.min(2)<70)
    vivid_only=vivid.sum()>.71*colors.sum() and all(z.mean()>.07 for z in np.array_split(vivid,6,1))
    vivid_only=vivid_only and np.std(a[vivid],axis=0).max()<40
    if vivid_only:colors=vivid
    near=expand(black,max(2,round(.12*h)))>0
    if near[colors].mean()<.7:return
    ink=np.median(a[colors],axis=0)
    if np.ptp(ink)<90 and ink.min()<200:ink=np.full(3,255.)
    bg=np.zeros(3)
    lines=[(0,0,w,h,text)]
    if src.startswith(('「','『')) and src.endswith(('」','』')) and text.startswith('"') and text.endswith('"'):
        text=src[0]+text[1:-1].strip()+src[-1]
    split=re.match(r'^[「『"]?([A-Za-z]+[-\d]+)',text)
    if split and split[1] in src and len(text)>len(split[0])+2:
        count=np.flatnonzero(vivid[:h//4].sum(0)>.08*h)
        if len(count) and .09*w<count.max()<.45*w:
            cut=int(count[-1])+1
            gaps=colors[:,cut:cut+round(.23*h)].sum(0)
            if len(gaps):cut+=int(gaps.argmin())
            y0=np.where(vivid[:,cut:].mean(1)>.09)[0]
            if len(y0) and y0[0]>.15*h:
                lines=[(0,0,cut,h,text[:split.end()]),(cut,int(y0[0]),w,h,text[split.end():].strip())]
    if len(lines)==1 and len(text.replace(' ',''))>1.65*w/h and h>43:
        # Two baseline groups are separated by a pronounced horizontal valley.
        lo,hi=int(h*.35),int(h*.65)
        sample=colors[:,w//3:]
        y=lo+int(sample[lo:hi].sum(1).argmin())
        if sample[y].mean()<.1 and min(colors[:y].mean(),colors[y:].mean())>.15:
            cut=min((m.start() for m in re.finditer(' ',text)),key=lambda i:abs(i-len(text)/2),default=len(text)//2)
            if .3*len(text)<cut<.7*len(text):lines=[(0,0,w,y,text[:cut]),(0,y,w,h,text[cut:].strip())]
    result=Image.new('RGBA',(w,h))
    for x,y,r,b,word in lines:
        part=draw(word,(r-x,b-y),ink,bg,bg,family,True,weight=900,axis=False,rim=.095,fit=True)
        if not part:return
        if not vivid_only:part=accents(tile[y:b,x:r],colors[y:b,x:r],part,ink)
        geo.place(result,part,(x,y,r,b))
    return expand(colors,max(2,round(.095*h))),result

def refine(tile,ink,bg,tone,mask,plain):
    """Avoid filling rectangular OCR regions with unrelated illustration strokes."""
    a=tile.astype('float32')
    h,w=a.shape[:2]
    if plain or h<15 or w<1.55*h or (mask>0).mean()<.63:return mask,None
    core=nearby(a,ink,49)
    if not .055<core.mean()<.45 or np.linalg.norm(ink-bg)<105:return mask,None
    if min(z.mean() for z in np.array_split(core,4,axis=1))<.022:return mask,None
    if np.ptp(ink)<56 and ink.max()>72 and ink.min()<195:return mask,None
    smooth=(a.min(2)>210).mean()>.44 and bg.min()>219 and ink.min()<125
    rad=max(1,min(7,round(.029*h if smooth else .068*h)))
    # Stay close to the ink. Strongly textured art between letters is not a counter.
    if smooth:
        edge=nearby(a,ink,122)
        core|=edge&(expand(core,2)>0)
    elif tone is not None:
        core|=nearby(a,tone,46)&(expand(core,rad)>0)
    clean=expand(core,rad)
    if clean.mean()>.89:return mask,None
    return clean,smooth


def chroma_label(tile,text,family,draw):
    """Small, high-saturation type over shadows. Keep the dark picture between strokes."""
    a=tile.astype('float32')
    h,w=a.shape[:2]
    if not 16<=h<=65 or w<3*h or np.median(a.mean(2))>105:return
    fg=(a.max(2)>169)&(np.ptp(a,axis=2)>134)
    if not .055<fg.mean()<.28 or min(z.mean() for z in np.array_split(fg,5,1))<.022:return
    ink=np.median(a[fg],axis=0)
    if np.ptp(ink)<124 or np.std(a[fg],axis=0).max()>48:return
    if (a.min(2)>180).mean()>.04:return
    bg=np.median(a[~fg],axis=0)
    run=draw(text,(w,h),ink,bg,None,family or 'Noto Serif KR',False,weight=650,outline=False,fit=True)
    if not run:return
    canvas=Image.new('RGBA',(w,h))
    geo.place(canvas,run,(0,0,w,h))
    return expand(fg,max(1,round(.06*h))),canvas

def reversed_badge(tile,text,family,draw):
    a=tile.astype('float32')
    h,w=a.shape[:2]
    if not 1.25*w<h<2.75*w or len(text)!=2 or w<25:return
    fg=a.min(2)>212
    rest=a[~fg]
    if not .12<fg.mean()<.39 or not len(rest):return
    bg=np.median(rest,axis=0)
    if np.ptp(bg)<130 or (nearby(a,bg,43)).mean()<.38:return
    if min(z.mean() for z in np.array_split(fg,2))<.06:return
    layer=draw(text,(w,h),[255]*3,bg,None,family,False,weight=800,outline=False,axis=True)
    if not layer:return
    result=Image.new('RGBA',(w,h))
    geo.place(result,layer,(0,0,w,h))
    # Repaint white strokes only, never the curved edges of the badge.
    return expand(fg,1)&(expand(nearby(a,bg,62),2)>0),result,bg


def line_effect(tile,ink):
    """Find pale centers repeatedly enclosed by a colored keyline."""
    a=tile.astype('float32')
    h,w=a.shape[:2]
    if h<32 or w<2.3*h or np.ptp(ink)<130:return
    edge=nearby(a,ink,48)
    if not .09<edge.mean()<.43:return
    # A fill has colored pixels on opposite sides of each stroke.
    reach=max(3,round(.115*h))
    sandwich=np.zeros(edge.shape,bool)
    for rot in (0,1):
        m=np.rot90(edge,rot).astype('uint8')
        kernel=np.ones((1,reach+1),'uint8')
        between=cv.dilate(m,kernel,anchor=(0,0)) & cv.dilate(m,kernel,anchor=(reach,0))
        sandwich|=np.rot90(between>0,-rot)
    center=sandwich&~edge
    bright=(a.min(2)>226)
    if ink[2]-ink[0]>115:
        warm=(a[:,:,0]>212)&(a[:,:,1]>213)&(a[:,:,2]<200)
        if (warm&center).mean()>.026 and (warm&center).sum()>.4*warm.sum():
            return np.median(a[warm&center],axis=0)
    if (bright&center).mean()<.11 or (bright&center).sum()<.51*bright.sum():return
    if np.ptp(np.median(a.reshape(-1,3),axis=0))>150:return
    return np.full(3,255.)


def column(src,box,text,family,draw,others):
    """Fit a baseline to repeated colored or dark strokes on white paper."""
    x,y,r,b=box
    h,w=b-y,r-x
    if h<1.34*w or w<18:return
    tile=src[y:b,x:r]
    white=tile.min(2)>224
    if white.mean()<.34:return
    black=(tile.max(2)<100).mean()>.072 and (np.ptp(tile,axis=2)>22).mean()<.05
    if black:
        rim=src[max(0,y-4):b+4,max(0,x-4):r+4]
        if (rim.min(2)>223).mean()<.40:return
    if not black and not (white.mean()>.46 and w>=50 and 2.1*w<h<7*w and h>.23*src.shape[0]):return
    pad=round(w*(.32 if black else 1.03))
    l,t,z,d=max(0,x-pad),max(0,y-pad),min(src.shape[1],r+pad),min(src.shape[0],b+pad)
    if not black:
        for xx,yy,rr,bb in others:
            if min(rr,r)-max(xx,x)<.53*w:continue
            if bb<=y:t=max(t,bb)
            if yy>=b:d=min(d,yy)
    a=src[t:d,l:z].astype('float32')
    white=a.min(2)>224
    core=(a.max(2)<195) if black else (np.ptp(a,axis=2)>81)&(a.max(2)>155)&(expand(white,5)>0)
    n,ids,stats,centers=cv.connectedComponentsWithStats(core.astype("uint8"))
    if black:
        counts=np.bincount(ids[y-t:b-t,x-l:r-l].ravel(),minlength=n)
        keep=((counts>=stats[:,4]*.27)&(stats[:,3]<.9*h)&(stats[:,2]<1.1*w))
        keep[0]=False
        for j,(u,v,ww,hh,count) in enumerate(stats):
            if j and ww<.34*w and hh<.46*w and r-1<=l+u<=r+.15*w and y<=t+v<=b-hh and u+ww<z-l:keep[j]=True
        mask=expand(keep[ids],1)
        for a0,f,a1,g in others:
            if a1>l and a0<z and f<d and g>t:mask[max(0,f-t):g-t,max(0,a0-l):a1-l]=0
        rect=spaces(mask)
        if not rect:return
        u,v,c,k=rect
        if k-v<.75*h or c-u<.47*w:return
        run=draw(text,(c-u,k-v),[8]*3,[255]*3,None,family,False,weight=750,outline=False,axis=True,fit=False)
        if not run:return
        result=Image.new('RGBA',(c-u,k-v))
        geo.place(result,run,(0,0,c-u,k-v))
        return (u+l,v+t,c+l,k+t),mask[v:k,u:c],result
    points=[]
    for j,(u,v,ww,hh,count) in enumerate(stats):
        if not j or not .12*w<hh<1.2*w or ww>1.18*w or count<.009*w*w:continue
        region=ids[v:v+hh,u:u+ww]==j
        rgb=a[v:v+hh,u:u+ww][region & core[v:v+hh,u:u+ww]]
        if not len(rgb) or np.percentile(abs(rgb-np.median(rgb,axis=0)).max(1),60)>47:continue
        if white[max(0,v-2):v+hh+2,max(0,u-2):u+ww+2].mean()<.245:continue
        points.append((j,centers[j][0],centers[j][1],np.median(rgb,axis=0)))
    if not 4<=len(points)<=90:return
    cy=(y+b)/2-t
    candidates=[]
    window=min(.36*w,.68*np.percentile([stats[j,2] for j,*_ in points],75))
    for k in np.arange(-.25,.251,.025):
        projected=np.array([cx-k*(v-cy) for _,cx,v,_ in points])
        for cx in projected:
            error=abs(cx-((x+r)/2-l))
            if error>.32*w:continue
            chosen=np.where(abs(projected-cx)<window)[0]
            if len(chosen)<4:continue
            vs=[points[j][2] for j in chosen]
            if max(vs)-min(vs)<.55*h:continue
            value=len(set(int(v/(w*.45)) for v in vs))
            score=value+2.8*(max(vs)-min(vs))/h-1.0*error/w-.32*abs(k)-2*np.mean(abs(projected[chosen]-cx))/window
            candidates.append((score,k,cx,chosen))
    if not candidates:return
    _,k,cx,chosen=max(candidates,key=lambda p:p[0])
    picked=[points[j] for j in chosen]
    # Outside the detected line, accept only ink supported inside it.
    # A similarly aligned ribbon or sleeve can otherwise extend the caption.
    palette=[rgb for _,_,mid,rgb in picked if y<=mid+t<b]
    if not palette:return
    picked=[p for p in picked if any(np.max(abs(p[3]-rgb))<45 for rgb in palette)]
    if len(picked)<4:return
    # Refit using all supports, not just the seed component.
    yy=np.array([p[2] for p in picked])
    xx=np.array([p[1] for p in picked])
    k,cx=np.polyfit(yy-cy,xx,1)
    if abs(k)>.32:return
    near=np.isin(ids,[p[0] for p in picked])
    u,v,c,f=spaces(near)
    if f-v<.78*h or f-v>1.6*h or c-u>1.28*w+abs(k)*(f-v):return
    width=int(np.clip(np.percentile([stats[j,2] for j,*_ in picked],85)*1.15,.35*w,.96*w))
    dist=np.abs(np.arange(z-l)[None,:]-cx-k*(np.arange(d-t)[:,None]-cy))
    support=np.zeros_like(core)
    for _,_,_,ink in picked:support|=nearby(a,ink,52)
    line=core&support&(dist<width*.66)
    line[:max(0,v-int(.23*w))]=False
    line[max(f+int(.24*w),b-t+int(.90*w)):]=False
    mask=expand(near|line,2)
    u,v,c,f=spaces(mask)
    letters=''.join(text.split())
    if not letters or len(letters)>2.3*(f-v)/width:return
    result=Image.new('RGBA',(z-l,d-t))
    step=(f-v)/len(letters)
    if step<12:return
    for j,ch in enumerate(letters):
        mid=v+(j+.5)*step
        ink=min(picked,key=lambda p:abs(p[2]-mid))[3]
        xx=cx+(mid-cy)*k
        run=draw(ch,(width,round(step)),ink,np.full(3,255),None,family or ('Noto Serif KR' if width>60 else 'Noto Sans KR'),
                 False,weight=600 if width>60 else 800,outline=False)
        if not run:return
        if abs(k)>.04:run=run.rotate(np.degrees(np.arctan(k)),resample=Image.Resampling.BICUBIC,expand=True)
        if run.width>result.width or run.height>result.height:return
        left=max(0,min(result.width-run.width,round(xx-run.width/2)))
        top=max(0,min(result.height-run.height,round(mid-run.height/2)))
        result.alpha_composite(run,(left,top))
    if not result.getbbox():return
    l0,t0,r0,d0=result.getbbox()
    u,v,c,f=min(u,l0),min(v,t0),max(c,r0),max(f,d0)
    return (u+l,v+t,c+l,f+t),mask[v:f,u:c],result.crop((u,v,c,f))

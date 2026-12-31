"""Infer text geometry from ink and independently detected components."""
import re
import cv2 as cv
import numpy as np
from PIL import Image
import lettering

def face(mask,family):
    if min(mask.shape)<15:return family,600
    thick,straight,contrast,variation=lettering.features(mask.astype('uint8'))
    weight=int(np.interp(thick,[.035,.055,.09,.13,.16],[400,500,650,800,900]))
    if contrast>1.42 and variation>.38 and thick<.132:
        return family or 'Noto Serif KR',min(700,weight+80)
    if straight<.52 and thick>.105:return family or 'Jua',weight
    return family,weight

def place(layer,run,box):
    x,y,r,b=box
    layer.alpha_composite(run,((x+r-run.width)//2,(y+b-run.height)//2))

def plain_runs(tile,source,text,ink,bg,family,draw):
    """Preserve reversed labels and existing date numerals on flat signs."""
    h,w=tile.shape[:2]
    if w<2*h or h<14 or np.linalg.norm(ink-bg)<130:return
    core=(np.max(abs(tile.astype('float32')-ink),2)<83).astype('uint8')
    if not .07<core.mean()<.5:return
    layer=Image.new('RGBA',(w,h))
    contours=cv.findContours(core,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    if h>28 and ' ' in text:
        for c in contours:
            x,y,u,v=cv.boundingRect(c)
            if x<.5*w or x+u<.89*w or not .27*h<v<.78*h or u<1.3*v:continue
            if cv.contourArea(c)<.8*u*v or not .39<core[y:y+v,x:x+u].mean()<.84:continue
            primary,sub=text.rsplit(None,1)
            if not 1<=len(sub)<=round(1.55*u/v):continue
            major=core[:,:x-1]
            l,t,r,b=cv.boundingRect(major)
            if b<1.2*v:continue
            font,weight=face(major,family)
            title=draw(primary,(r,b),ink,bg,None,font,False,weight=weight+100,outline=False)
            label=draw(sub,(u-3,v-2),bg,ink,None,font,False,weight=weight+100,outline=False)
            if title is None or label is None:return
            # Only fill the original printed tag, never extend it.
            layer.paste(tuple(map(int,ink))+(255,),(x,y,x+u,y+v))
            place(layer,label,(x,y,x+u,y+v))
            place(layer,title,(l,t,l+r,t+b))
            return cv.dilate(core,np.ones((3,3),'uint8')),layer
    date=re.fullmatch(r'(\d{1,4}(?:[./-]\d{1,2}){1,2})\s*\([月火水木金土日]\)\s*(\d{1,2}(?::\d\d)?)([^0-9]+)',source)
    if not date:return
    target=re.fullmatch(re.escape(date[1])+r'\s*(\([월화수목금토일]\))\s*'+re.escape(date[2])+r'([^\d]+)',text)
    if not target:return
    # Confirm the measured digit groups before exempting their pixels.
    spans=sorted(cv.boundingRect(c) for c in contours if cv.boundingRect(c)[3]>=.7*h)
    n1=len(date[1])
    n2=len(date[2].replace(':',''))
    if len(spans)<n1+n2 or ':' in date[2]:return
    l=spans[n1-1][0]+spans[n1-1][2]+1
    r=spans[n1][0]
    z=spans[n1+n2-1][0]+spans[n1+n2-1][2]
    if r-l<h*.54 or w-z<.52*h*len(target[2]):return
    if not core[:,l:r].any() or not core[:,z:].any():return
    label=draw(target[1],(r-l,round(h*.61)),ink,bg,None,family or 'Noto Serif KR',False,weight=700,outline=False)
    tail=draw(target[2],(w-z,round(h*.85)),ink,bg,None,family or 'Noto Serif KR',False,weight=700,outline=False)
    if not label or not tail:return
    place(layer,label,(l,0,r,h))
    place(layer,tail,(z,0,w,h))
    mask=cv.dilate(core,np.ones((3,3),'uint8'))
    mask[:,:l]=0
    mask[:,r:z]=0
    return mask,layer,((0,l),(r,z))

def bands(tile):
    """Look for different recurring inks on successive parts of a headline."""
    h,w=tile.shape[:2]
    if h<23 or w<2.1*h:return
    a=tile.astype('int16')
    bins=a//32
    ids=bins[:,:,0]*64+bins[:,:,1]*8+bins[:,:,2]
    counts=np.bincount(ids.ravel())
    colors=[]
    for k in counts.argsort()[::-1][:10]:
        if counts[k]<.056*h*w:break
        c=np.median(a[ids==k],0)
        if np.ptp(c)<110 or max(c)<165 or any(np.linalg.norm(c-v)<112 for v in colors):continue
        colors.append(c)
    if len(colors)<2:return
    freq=np.stack([(np.max(abs(a-c),2)<35).mean(0) for c in colors])
    curves=cv.blur(freq,(max(2,round(.38*h)),1))
    active=np.argmax(curves,0)
    segments=[]
    for i in range(len(colors)):
        if ((active==i)&(curves[i]>.13)).sum()<.14*w:return
    for x in np.flatnonzero(curves.max(0)>.1):
        if not segments or active[x]!=segments[-1][1]:
            segments.append((int(x),active[x]))
    if len(segments)>5:return
    if any(b[0]-a[0]<.07*w for a,b in zip(segments,segments[1:])):return
    segments[0]=(0,segments[0][1])
    return [(x/w,colors[k]) for x,k in segments]

def banded_run(run,segments,ink):
    rgba=np.array(run)
    interior=(np.max(abs(rgba[:,:,:3].astype('float32')-ink),2)<64)&(rgba[:,:,3]>90)
    trough=interior.sum(0)
    for fraction,c in segments:
        x=round(fraction*run.width)
        if x:
            span=max(1,round(.115*run.width))
            lo=max(0,x-span)
            candidates=np.arange(lo,min(x+span+1,run.width))
            if not len(candidates):continue
            x=int(candidates[np.argmin(trough[candidates]+np.abs(candidates-x)*.055)])
        rgba[:,x:,:3][interior[:,x:]]=c
    return Image.fromarray(rgba)

def columns(tile,q,ink,bg,text,family,draw):
    h,w=tile.shape[:2]
    if h<1.38*w or len(q.parts)<3 or w<50 or np.ptp(ink)<80:return
    # The detector may return glyphs, ruby and subsets instead of full lines.
    # Build tracks from substantial glyphs, then find endpoints in image space.
    parts=[(x-q[0],y-q[1],r-q[0],b-q[1]) for x,y,r,b in q.parts
           if .15*w<r-x<.66*w and .36*(r-x)<b-y]
    clusters=[]
    for x,y,r,b in sorted(parts,reverse=True):
        mid=(x+r)/2
        if not clusters or abs(np.median(clusters[-1])-mid)>.24*w:clusters.append([])
        clusters[-1].append(mid)
    if not 2<=len(clusters)<=4:return
    axis=sorted(np.median(g) for g in clusters)
    cuts=[0]+[round((a+b)/2) for a,b in zip(axis,axis[1:])]+[w]
    if min(np.diff(cuts))<.18*w:return
    a=tile.astype('float32')
    near=(np.max(abs(a-ink),2)<50).astype('uint8')
    if not .045<near.mean()<.36:return
    rects=[]
    for l,r in reversed(list(zip(cuts,cuts[1:]))):
        sub=near[:,l:r]
        ys=np.where(sub.sum(1)>.045*(r-l))[0]
        if not len(ys) or np.ptp(ys)<.44*h:return
        rects.append((l,int(ys.min()),r,int(ys.max()+1)))
    compact=''.join(text.split())
    units=np.array([(b-y)/(r-x) for x,y,r,b in rects])
    borders=[round(v) for v in np.cumsum(units)/units.sum()*len(compact)]
    if min(np.diff([0]+borders))<2:return
    result=Image.new('RGBA',(w,h))
    start=0
    badges=[]
    for index,((x,y,r,b),stop) in enumerate(zip(rects,borders)):
        # A reversed glyph inside a terminal medallion occupies a separate
        # slot. Match the nearest word break before the following column.
        patch=near[y:b,x:r]
        contours=cv.findContours(patch,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            l,t,u,v=cv.boundingRect(c)
            if u<.29*(r-x) or u>.81*(r-x) or not .69<u/v<1.34 or t+v<.92*(b-y):continue
            if cv.contourArea(c)*12.566<.63*cv.arcLength(c,True)**2:continue
            center=x+l+u//2,y+t+v-u//2
            cx,cy=center
            inner=tile[cy-u//3:cy+u//3,cx-u//3:cx+u//3]
            if inner.size==0 or (inner.min(2)>205).mean()<.09:continue
            if index+1<len(borders):
                breaks=np.cumsum([len(z) for z in text.split()])[:-1]
                stop=min((p for p in breaks if abs(p-stop)<=1.35 and p>start+2
                          and p<borders[index+1]-1),key=lambda p:abs(p-stop),default=stop)
            badges.append((cx,cy,u,compact[stop-1]))
            b=cy-u//2
            break
        word=compact[start:stop]
        if badges and x<=badges[-1][0]<r:word=word[:-1]
        start=stop
        if not word or b<=y:return
        binary=near[y:b,x:r]
        profiles=[lettering.features(z) for z in np.array_split(binary,max(1,round((b-y)/(r-x)))) if z.any()]
        thickness=np.median([s[0] for s in profiles])
        serif=thickness<.081 or np.median([s[2] for s in profiles])>1.4
        font=family or ('Noto Serif KR' if serif else lettering.SANS)
        weight=600 if serif else 700
        xs=np.flatnonzero(binary.mean(0)>.064)
        slot=r-x if not xs.size else min(r-x,max(round(.72*(r-x)),int(np.ptp(xs))+1))
        run=draw(word,(slot,b-y),ink,bg,None,font,False,weight=weight,outline=False,axis=True,fit=True)
        if not run:return
        place(result,run,(x,y,r,b))
    if badges:
        from PIL import ImageDraw
        for cx,cy,u,ch in badges:
            radius=u//2
            ImageDraw.Draw(result).ellipse((cx-radius,cy-radius,cx+radius,cy+radius),fill=tuple(map(int,ink)))
            run=draw(ch,(round(.63*u),round(.63*u)),[255]*3,ink,None,family or 'Noto Serif KR',
                     False,weight=700,outline=False)
            if run is not None:place(result,run,(cx-radius,cy-radius,cx+radius,cy+radius))
    # Eliminate small displaced pronunciation marks, but leave illustration
    # between or above unequal columns intact.
    # A small detached Latin credit aligned just below a title can share
    # its colour. Do not extend the stroke mask to those components.
    _,labels,stats,_=cv.connectedComponentsWithStats(near)
    tail=(stats[:,1]>.94*h)&(stats[:,3]<.052*h)
    near[tail[labels]]=0
    touched=cv.dilate(near,np.ones((3,3),'uint8'))
    ruby=(a.min(2)>175)&(cv.dilate(touched,np.ones((15,15),'uint8'))>0)
    mask=cv.dilate((ruby|(touched>0)).astype('uint8'),np.ones((3,3),'uint8'))
    return mask,result

def tag(tile,text,family,draw):
    """Find an enclosed light paper tag, preserving its corners and pointer."""
    h,w=tile.shape[:2]
    if h<1.55*w or w<22 or len(text)>8:return
    white=(tile.min(2)>210).astype('uint8')
    if not .52<white.mean()<.91:return
    contours=cv.findContours(white,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:return
    c=max(contours,key=cv.contourArea)
    if cv.contourArea(c)<.62*h*w:return
    hull=cv.convexHull(c)
    poly=cv.approxPolyDP(hull,.038*cv.arcLength(hull,True),True)
    if not 4<=len(poly)<=6:return
    vx,vy,_,_=cv.fitLine(poly,cv.DIST_L2,0,.01,.01).ravel()
    tilt=float(np.degrees(np.arctan(vx/vy))) if abs(vy)>.1 else 0
    if not 2<abs(tilt)<22:return
    inside=cv.drawContours(np.zeros_like(white),[c],0,1,-1)
    inside=cv.erode(inside,np.ones((5,5),'uint8'),borderType=cv.BORDER_CONSTANT,borderValue=0)
    dark=(tile.max(2)<144)&(inside>0)
    if not .035<dark.mean()<.31:return
    ink=np.percentile(tile[dark],17,axis=0)
    bg=np.median(tile[white>0],axis=0)
    font,weight=face(dark,family)
    run=draw(text,(round(w*.59),round(h*.85)),ink,bg,None,font,False,weight=weight,outline=False,axis=True)
    if not run:return
    layer=Image.new('RGBA',(w,h))
    place(layer,run.rotate(tilt,Image.Resampling.BICUBIC,expand=True),(0,0,w,h))
    return cv.dilate(dark.astype('uint8'),np.ones((5,5),'uint8'))&inside,layer,bg

def number_prefix(q,s,text,candidates):
    """Keep the original number when a separate OCR observation locates it."""
    found=re.match(r'^(\d[\d,]*)(?=[ぁ-ヺ一-鿿])',s)
    if not found or not text.startswith(found[1]) or len(text)==len(found[1]):return
    num=found[1]
    x,y,r,b=q
    for v in candidates:
        if 'ground' not in v.get('stages',()) or v.get('source')!=num or not v.get('box'):continue
        l,t,z,d=v['box']
        if (abs(x-l)<.14*(b-y) and min(b,d)-max(y,t)>.6*(b-y) and
                .17*(r-x)<z-l<.78*(r-x) and v.get('confidence',0)>.88):
            return z,text[len(num):].strip()

def luminous(tile,text,family,draw):
    """Sample the tops and bottoms of bright letters on a dark or glowing field."""
    h,w=tile.shape[:2]
    if h<36 or w<1.4*h:return
    a=tile.astype('int16')
    lit=(a.max(2)>222)&(a.min(2)>99)&(np.sort(a,axis=2)[:,:,1]>215)
    if not .065<lit.mean()<.53:return
    ys=np.where(lit.sum(1)>.05*w)[0]
    if not len(ys) or np.ptp(ys)<.6*h:return
    t,b=int(ys.min()),int(ys.max()+1)
    bands=[np.median(z[m],0) for z,m in ((a[t:t+(b-t)//3],lit[t:t+(b-t)//3]),
                                         (a[b-(b-t)//3:b],lit[b-(b-t)//3:b])) if m.any()]
    if len(bands)!=2:return
    top,bottom=bands
    if top.min()<222 or np.ptp(bottom)<65 or np.linalg.norm(top-bottom)<64:return
    bg=np.median(a[~lit],axis=0)
    if bg.min()>145 and np.ptp(bg)<45:return
    font,weight=face(lit,family)
    result=Image.new('RGBA',(w,h))
    words=text.split()
    spans=[(0,w,t,b,text)]
    if len(words)>1 and len(words[0])==1:
        # Counter glyphs are frequently smaller than the adjoining label.
        target=round(w/sum(map(len,words)))
        lo=max(1,round(.63*target))
        end=lo+int(np.argmin(lit[:,lo:target+3].sum(0)))
        first=np.flatnonzero(lit[:,:end].sum(1)>.10*end)
        if len(first) and first[0]>t+.12*h and first[-1]>t+.70*h:
            spans=[(0,end,int(first[0]),b,words[0]),(end,w,t,b,''.join(words[1:]))]
    for l,r,y,d,s in spans:
        run=draw(s,(r-l,d-y),top,bg,None,font,False,weight=max(weight,650),outline=False,fit=True)
        if not run:return
        rgba=np.array(run)
        rows=a[y:d,l:r]
        bright=lit[y:d,l:r]
        ramp=np.array([np.median(v[m],axis=0) if m.sum()>.04*(r-l) else c
                       for v,m,c in zip(rows,bright,np.linspace(top,bottom,d-y))],dtype='float32')
        rgba[:,:,:3]=cv.resize(ramp[:,None,:],(1,run.height))
        place(result,Image.fromarray(rgba),(l,y,r,d))
    alpha=np.array(result.getchannel('A'))
    shadow=Image.new('RGBA',(w,h))
    shift=max(1,round(.022*h))
    displaced=np.zeros_like(alpha)
    displaced[shift:,shift:]=alpha[:-shift,:-shift]
    shadow.putalpha(Image.fromarray((displaced*.78).astype('uint8')))
    shadow.alpha_composite(result)
    mask=cv.dilate(lit.astype('uint8'),np.ones((7,7),'uint8'))
    return mask,shadow

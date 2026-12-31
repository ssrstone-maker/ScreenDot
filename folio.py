"""Infer the physical reading direction and restore photo texture under press ink."""
import re
import numpy as np
from PIL import Image
import cv2 as cv

def measure(tile,a,color):
    if (not a.get('auto_margin') or a.get('role') not in ('caption','text')
            or a.get('outline') or a['angle'] or a['vertical']):return a
    w,h=tile.size
    lines=a['source'].splitlines()
    if not (3<=len(lines)<=12 and h>w*1.35 and w>=len(lines)*8 and w*h<900000):return a
    if any(not re.search('[ぁ-ヿ一-鿿]',line) for line in lines):return a
    ink=color(a['ink'])
    if not ink:return a
    dist=np.max(abs(np.asarray(tile).astype('int16')-ink),2)
    mark=dist<59
    if not .043<mark.mean()<.43:return a
    # Look for approximately one gutter per Japanese line, testing both
    # writing axes so a narrow horizontal listing is not mistaken for columns.
    def score(v):
        n=len(lines)
        cuts=np.linspace(0,len(v),n+1)
        p=len(v)/n
        lo=np.array([min(v[int(c-.32*p):round(c+.32*p)]) for c in cuts[1:-1]])
        mid=np.array([max(v[int(c+.21*p):round(c+.79*p)]) for c in cuts[:-1]])
        return np.mean(lo)/max(.001,np.mean(mid))+.5*np.mean(mid<.08)
    # A grid of evenly spaced glyphs can have gaps on both axes. Compare
    # the number of occupied bands with the supplied transcription too.
    def error(v):
        runs=np.flatnonzero(np.diff(np.r_[False,v>.08,False])).reshape(-1,2)
        return abs(sum(d-t>len(v)/len(lines)*.14 for t,d in runs)-len(lines))
    col,row=mark.mean(0),mark.mean(1)
    if score(col)>.27 or (score(col)+.05>=score(row) and error(col)>=error(row)):return a
    return dict(a,vertical=True,measured=True)

def restore(tile,a,color,texture,rect):
    if (not a.get('auto_margin') or a['angle'] or a.get('outline')
            or a.get('role') not in ('title','caption','text','logo')):return
    w,h=tile.size
    if not (h>=100 and w>=13 and w*h<580000 and (h>1.5*w or w>1.5*h)):return
    c=color(a['ink'])
    if not c:return
    data=np.asarray(tile)
    gray=cv.cvtColor(data,cv.COLOR_RGB2GRAY)
    hi,lo=int(np.argmax(c)),int(np.argmin(c))
    if c[hi]-c[lo]>=112 and h>w*1.5:
        # Grow toward the local edge of the printed colour. On photographs
        # JPEG subsampling makes the colour bleed beyond the hard stroke.
        d=data.astype('int16')
        sat=d[:,:,hi]-d[:,:,lo]
        if np.median(sat)>38 or np.median(gray)>136:return
        core=(sat>.48*(c[hi]-c[lo]))&(np.max(abs(d-c),2)<82)
        if not .055<core.mean()<.62:return
        k=max(5,min(15,round(min(w,h)*.14)|1))
        edge=(sat>max(19,.12*(c[hi]-c[lo])))&(cv.dilate(np.uint8(core),np.ones((k,k),np.uint8))>0)
        if edge.mean()>min(.83,2.7*core.mean()):return
        mask=cv.dilate(np.uint8(core|edge),np.ones((3,3),np.uint8))
    elif a.get('measured') and min(c)>194 and np.median(gray)<98:
        mask=cv.dilate(np.uint8(gray>111),np.ones((3,3),np.uint8))
    else:return
    if mask.mean()>.84 or mask.mean()<.04:return
    base=cv.inpaint(data,mask,3,cv.INPAINT_NS)
    if texture and rect and min(w,h)>=38 and a.get('measured'):
        base=texture.apply(rect,mask*255,base)
    # Transfer high frequencies only from intact substrate at a nearby
    # luminance. Retain all unmasked pixels exactly, including the grain.
    if rect and texture:
        x,y,r,b=rect
        pad=min(40,max(12,min(w,h)//4))
        l,t=max(0,x-pad),max(0,y-pad)
        ctx=np.asarray(texture.pic.crop((l,t,min(texture.pic.width,r+pad),min(texture.pic.height,b+pad))))
        g=cv.cvtColor(ctx,cv.COLOR_RGB2GRAY)
        noise=g.astype('int16')-cv.GaussianBlur(g,(5,5),1.1)
        keep=np.ones_like(g)
        keep[y-t:b-t,x-l:r-l]=0
        samples=noise[(keep>0)&(g<110)&(abs(noise)<30)]
        if len(samples)>180 and samples.std()>4:
            patch=base.astype('int16')
            dark=(mask>0)&(base.max(2)<130)
            patch[dark]+=np.resize(samples-samples.mean(),dark.sum()).astype('int16')[:,None]
            base=np.uint8(np.clip(patch,0,255))
    return Image.fromarray(np.where(mask[:,:,None]>0,base,data))


def subtitles(pic,regions,blocked,skip):
    """Separate faint secondary captions and a large title sharing a dark ribbon."""
    import api_typeset as ts
    for i,a in enumerate(regions):
        l,t,r,b=a['box']
        w,h=r-l,b-t
        if (i in skip or not a.get('auto_margin') or ts.preserve(a) or a.get('role')!='title'
                or a['outline'] or a['angle'] or min(ts.color(a['ink']) or (0,))<205
                or w<4*h or not 18<=h<=142 or w*h>340000):continue
        captions=[]
        for j,z in enumerate(regions):
            if j==i or j in skip or ts.preserve(z) or not z.get('auto_margin'):continue
            x,y,u,v=z['box']
            if (x>=r or u<=l or not t-.71*h<=y<t+.24*h or not 6<=v-y<.59*h
                    or z.get('role') not in ('text','caption','dialogue') or z['angle']
                    or z['outline'] or max(ts.color(z['ink']) or (255,))>105):continue
            captions.append((j,z))
        if not captions or len(captions)>4 or not any(ts.overlap(a['box'],z['box']) for j,z in captions):continue
        ids={i}|{j for j,z in captions}
        top=min(t,min(z['box'][1] for _,z in captions))
        left=min(l,min(z['box'][0] for _,z in captions))
        right=max(r,max(z['box'][2] for _,z in captions))
        pad=max(3,h//9)
        rect=(max(0,left-pad),max(0,top-2),min(pic.width,right+pad),min(pic.height,b+pad))
        if not 0<=left<right<=pic.width or not 0<=top<b<=pic.height:continue
        if any(ts.overlap(rect,q) for q in blocked) or any(
                ts.overlap(rect,z['box']) for j,z in enumerate(regions) if j not in ids):continue
        rgb=np.asarray(pic.crop(rect))
        mono=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
        if (mono<100).mean()<.58 or (np.ptp(rgb,2)<32).mean()<.82:continue
        x0,y0,x1,y1=rect
        bright=mono>133
        if not .045<bright.mean()<.39 or bright[0].mean()>.08:continue
        cut=cv.dilate(np.uint8(bright),np.ones((3,3),np.uint8))
        for j,z in captions:
            x,y,u,v=z['box']
            cut[y-y0:v-y0,x-x0:u-x0]=1
        if cut.mean()>.70:continue
        panel=Image.fromarray(cv.inpaint(rgb,cut,3,cv.INPAINT_NS))
        # Use a second baseline. Preserve order on shared lines and leave an
        # explicit gap before the dominant line, including at export scale.
        cap=max(11,round((y1-y0)*.31))
        gap=max(2,h//11)
        parts=[]
        for j,z in sorted(captions,key=lambda p:(p[1]['box'][1],p[1]['box'][0])):
            parts.append(z['ko'].strip())
        caption=dict(captions[0][1],ko='  '.join(parts),ink='#D1D1D1',outline='',align='center',single_line=True)
        title=dict(a,align='center',single_line=True)
        labels=[((left,y0,right,y0+cap),captions[0][0],caption),
                ((l,y0+cap+gap,r,y1),i,title)]
        if y1-y0-cap-gap<.67*h:continue
        yield ids,rect,panel,labels

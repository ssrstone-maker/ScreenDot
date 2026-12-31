"""Separable, uniform high-chroma pen strokes over competing background hues."""
import numpy as np
import cv2 as cv
from PIL import Image
from print_accents import expand,nearby,spaces
from print_geometry import place

def marker(src,rect,text,family,draw,neighbors=()):
    x,y,r,b=rect
    w,h=r-x,b-y
    if min(w,h)<95 or not .7<w/h<2.35 or len(text)<3:return
    tile=src[y:b,x:r].astype('float32')
    vivid=(np.ptp(tile,axis=2)>167)&(tile.max(2)>203)
    if vivid.mean()<.3:return
    pts=tile[vivid]
    bins=(pts//32).astype(int)
    bins=bins@np.array([64,8,1])
    hist=np.bincount(bins)
    for code in hist.argsort()[::-1][:4]:
        if hist[code]<.018*h*w:return
        ink=np.median(pts[bins==code],axis=0)
        binary=nearby(tile,ink,51)
        if not .044<binary.mean()<.18:continue
        dt=cv.distanceTransform(binary.astype('uint8'),cv.DIST_L2,5)
        peaks=dt[(dt>=cv.dilate(dt,np.ones((3,3),'uint8')))&(dt>0)]
        if len(peaks)<25 or np.median(peaks)<2:continue
        radius=np.percentile(peaks,67)
        if np.std(peaks)>radius*.59 or radius>.045*h:continue
        l,t=max(0,x-round(.45*w)),max(0,y-round(.43*h))
        z,d=min(src.shape[1],r+round(.45*w)),min(src.shape[0],b+round(.43*h))
        patch=src[t:d,l:z].astype('float32')
        raw=nearby(patch,ink,66)
        n,ids,stats,_=cv.connectedComponentsWithStats(raw.astype('uint8'))
        selected=np.bincount(ids[y-t:b-t,x-l:r-l].ravel(),minlength=n)>0
        long=(stats[:,4]>radius**2*2)&(stats[:,4]<.045*h*w)
        # Neighbouring strap lettering can share the marker's hue.
        for x0,y0,x1,y1 in neighbors:
            if x0>=z or y0>=d or x1<=l or y1<=t or y1-y0>2*(x1-x0):continue
            protected=ids[max(y0-t,0):y1-t,max(x0-l,0):x1-l]
            long[np.unique(protected)]=False
        selected&=long
        if selected.sum()<4:continue
        for step in range(3):
            chain=expand(selected[ids],max(2,int(.18*h)))
            connected=long&(np.bincount(ids[chain>0],minlength=n)>0)
            if not (connected&~selected).any():break
            selected|=connected
        selected[0]=False
        mask=selected[ids]
        u,v,c,f=spaces(mask)
        if c-u<.74*w or f-v<.75*h or (c-u)*(f-v)>2.75*w*h:continue
        # Preserve an isolated loop ornament in the gap between the two
        # text lines if the pen encloses a substantial non-convex opening.
        ornaments=[]
        for key in np.flatnonzero(selected):
            px,py,pw,ph,count=stats[key]
            if not (.38<(py+.5*ph-v)/(f-v)<.62 and .085*(f-v)<ph<.25*(f-v) and .58<pw/ph<1.38):continue
            component=(ids[py:py+ph,px:px+pw]==key).astype('uint8')
            curves=cv.findContours(component,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]
            if len(curves)<2:continue
            inner=sorted(curves,key=cv.contourArea)[-2]
            if cv.contourArea(inner)>.14*pw*ph and cv.contourArea(inner)<.94*cv.contourArea(cv.convexHull(inner)):
                ornaments.append((key,py,py+ph))
        if len(ornaments)==1:mask[ids==ornaments[0][0]]=False
        parts=text.split()
        point=min(range(1,len(parts)),key=lambda j:abs(j-len(parts)*.5),default=0)
        if not point:continue
        rows=[' '.join(parts[:point]),' '.join(parts[point:])]
        layer=Image.new('RGBA',(z-l,d-t))
        # Leave a gap for the existing opposite-colour strap between the lines.
        lo,hi=v+int(.42*(f-v)),v+int(.66*(f-v))
        cost=cv.blur(mask.astype('float32'),(1,max(1,int(radius*2)))).sum(1)
        split=lo+int(cost[lo:hi].argmin())
        for word,a,e in zip(rows,(v,split),(split,f)):
            xs=np.flatnonzero(mask[a:e].any(0))
            if not len(xs):return
            first,last=int(xs[0]),int(xs[-1]+1)
            if a==v:
                last=min(last,int(u+.79*(c-u)))
                for x0,y0,x1,y1 in neighbors:
                    if first+l<x1 and x0<last+l and 0<=y1-t<=v+.12*(f-v):
                        a=max(a,y1-t+round(.065*(f-v)))
                e-=round(.08*(f-v))
                if len(ornaments)==1:e=min(e,ornaments[0][1]-3)
            else:
                first=max(first,int(u+.09*(c-u)))
                a=max(a+round(.056*(f-v)),v+round(.66*(f-v)))
            if last-first<30:return
            run=draw(word,(last-first,e-a),ink,[0]*3,None,family or 'Nanum Pen Script',
                     False,weight=400,outline=False,fit=True,axis=False)
            if not run:return
            place(layer,run,(first,a,last,e))
        return (l,t,z,d),expand(mask,2),layer

def inset(src,rect,text,family,draw):
    """Small white phonetic column next to a large coloured display title."""
    x,y,r,b=rect
    w,h=r-x,b-y
    if h<3*w or len(text)<4 or w<12:return
    last=min(len(src),b+round(.32*h))
    strip=src[y:last,x:r]
    bg=np.median(strip.reshape(-1,3),axis=0)
    if np.ptp(bg)<145:return
    white=(strip.min(2)>155)&(strip.mean(2)>197)
    if not .013<white.mean()<.16:return
    active=np.flatnonzero(white[:h].sum(0)>.04*h)
    if not len(active) or np.ptp(active)>.65*w:return
    xs=np.flatnonzero(white.sum(0)>.008*h)
    if not len(xs) or np.ptp(xs)>.69*w:return
    ys=np.flatnonzero(white.any(1))
    if ys[-1]<.72*h or max(np.diff(ys))>.65*w:return
    l,z=int(xs[0]),int(xs[-1]+1)
    t,d=int(ys[0]),int(ys[-1]+1)
    if l<1 or z>w-1 or z-l<6:return
    run=draw(text,(min(w-2,max(z-l,round((d-t)/len(text)*.82))),d-t),[255]*3,bg,None,family,False,weight=700,outline=False,axis=True,fit=True)
    if not run:return
    layer=Image.new('RGBA',(w,last-y))
    place(layer,run,(l,t,z,d))
    return (x,y,r,last),expand(white,2),layer

def taper(src,rect,text,family,draw):
    """Keep the diagonal panel boundary intact beside clipped balloon type."""
    x,y,r,b=rect
    w,h=r-x,b-y
    if not (11<w<48 and 1.4*w<h<3.8*w and len(text)<=4 and x>=w):return
    l=x-w//2
    z=min(src.shape[1],r+2*w)
    a=src[y:b,l:z]
    dark=(a.max(2)<48).astype('uint8')
    n,ids,stats,_=cv.connectedComponentsWithStats(dark)
    for j,(u,v,c,d,size) in enumerate(stats[1:],1):
        if d!=h or u<.86*w or size<.42*w*h:continue
        # Left edge may be joined to ink, so fit the opposite side.
        right=z-l-1-(ids[:,::-1]==j).argmax(1)
        left=(ids==j).argmax(1)
        m,p=np.polyfit(np.arange(h),right,1)
        if not -.58<m<-.15 or np.std(right-np.arange(h)*m)>1:continue
        boundary=np.rint(np.arange(h)*m+p-np.percentile(right-left,19)).astype(int)
        cols=np.arange(z-l)[None,:]-boundary[:,None]
        keep=(cols<-1)&(cols>-1.39*w)
        if (a.min(2)[keep]>227).mean()<.58:continue
        mask=(a.min(2)<222)&keep
        if mask.sum()<.04*w*h:continue
        run=draw(text,(w,h),[0]*3,[255]*3,None,family,False,weight=650,axis=True,fit=True,outline=False)
        if not run:continue
        result=Image.new('RGBA',(z-l,h))
        dx=max(0,int(boundary.min())-run.width-2)
        result.alpha_composite(run,(dx,(h-run.height)//2))
        return (l,y,z,b),mask.astype('uint8'),result

def effect(src,rect,text,family,draw,peers):
    """Isolated black pen shapes in a luminous margin between comic panels."""
    x,y,r,b=rect
    w,h=r-x,b-y
    compact=''.join(text.split())
    if min(w,h)<64 or not 1.55*w<h<4*w or not 2<=len(compact)<=6:return
    tile=src[y:b,x:r]
    if (tile.min(2)>220).mean()<.47 or (np.ptp(tile,2)>34).mean()<.045:return
    bottom=min([b+round(.22*h),len(src)]+[v for u,v,z,d in peers if v>=b and u<r and z>x])
    a=src[y:bottom,x:r]
    core=(a.max(2)<65).astype('uint8')
    if not .035<core.mean()<.27:return
    n,ids,stats,centers=cv.connectedComponentsWithStats(core)
    keep=[]
    for i,(l,t,u,v,count) in enumerate(stats):
        if i and count>.004*w*h and u<.77*w and v<.49*h and min(l,t,w-l-u)>1:
            band=(ids==i)
            border=(expand(band,3)>0)&~band
            if (a[border].min(1)>208).mean()>.54:keep.append(i)
    if len(keep)<len(compact):return
    keep.sort(key=lambda j:centers[j][1])
    ys=centers[keep,1]
    xs=centers[keep,0]
    k,c=np.polyfit(ys,xs,1)
    if np.ptp(ys)<.63*h or abs(k)>.42 or np.std(xs-k*ys)>.17*w:return
    if compact[-1] in '~〜～' and len(keep)>len(compact):
        end=stats[keep[-1]]
        if end[3]>1.65*end[2] and end[1]>.69*h:
            # The tail is a drawn elongation mark shared by the translation.
            # Keep the original path and typeset only the preceding letters.
            keep.pop()
            compact=compact[:-1]
    active=np.isin(ids,keep)
    left,start,right,end=spaces(active)
    if end-start<h*.61:return
    splits=np.linspace(start,end,len(compact)+1).round().astype(int)
    result=Image.new('RGBA',(w,len(a)))
    for ch,top,base in zip(compact,splits,splits[1:]):
        cx=round(k*(top+base)*.5+c)
        slot=round(min(.49*w,base-top))
        if ch in '~〜～':
            # Wave dashes are horizontal glyphs. Rotate the undistorted glyph.
            run=draw('~',(base-top,slot*2),[0]*3,[255]*3,None,family,False,weight=580,axis=False,outline=False)
            if run:
                place(result,run.transpose(Image.Transpose.ROTATE_90),(cx-slot//2,top,cx+slot//2,base))
                continue
        run=draw(ch,(slot,round(.83*(base-top))),[0]*3,[255]*3,None,family or 'Nanum Pen Script',False,weight=490,axis=True,fit=True,outline=False)
        if not run:return
        place(result,run,(cx-slot//2,top,cx+slot//2,base))
    return (x,y,r,bottom),expand(active,2),result

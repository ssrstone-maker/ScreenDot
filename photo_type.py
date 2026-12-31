"""Separate inverse headline lettering from a dark object crossing the line."""
import cv2 as cv
import numpy as np
from PIL import Image


def _edge(rgb, origin, direction, height, paper):
    # Trace outwards from the bright heading. An adjacent dark glyph may
    # temporarily extend the silhouette, so interpolate from both shoulders.
    cols=origin+direction*np.arange(round(.72*height))
    if cols.min()<0 or cols.max()>=rgb.shape[1]:return
    strip=rgb[:,cols].astype(np.int16)
    ground=np.max(abs(strip-paper),2)<47
    run=max(3,round(.025*height))
    sustained=cv.erode(ground.astype('uint8'),np.ones((1,run),'uint8'),anchor=(0,0))
    depth=np.argmax(sustained,axis=1).astype('float32')
    depth[~sustained.any(1)]=len(cols)
    smooth=cv.medianBlur(depth.reshape(-1,1),5)
    width=2*round(.33*height)+1
    baseline=cv.morphologyEx(smooth,cv.MORPH_OPEN,np.ones((width,1),'uint8')).ravel()
    valid=(depth<=baseline+2)&(depth<len(cols)-run)
    near=np.abs(np.arange(len(cols))-baseline[:,None])<.055*height
    valid&=~(near&(strip.min(2)>195)).any(1)
    # The first and last rows of a crossing may show only a narrow tip.
    gaps=cv.dilate(np.uint8(~valid),np.ones((7,1),'uint8')).ravel()
    valid&=~gaps.astype(bool)
    idx=np.flatnonzero(valid)
    if len(idx)<.52*len(depth):return
    fit=np.interp(np.arange(len(depth)),idx,depth[idx])
    if np.max(np.diff(idx),initial=0)>.78*height:return
    return origin+direction*fit


def _paint(raw,mask,support):
    # Normalized interpolation excludes text and the opposite side of the
    # boundary from the colour estimate. Copy fine grain from nearby stock.
    weights=support.astype('float32')
    signal=raw.astype('float32')*weights[:,:,None]
    # A broad estimate supports thick stems. Narrow samples retain local
    # shading without propagating seams from the closest single pixel.
    colour=np.median(raw[support],axis=0)
    for sigma in (29,9,3):
        count=cv.GaussianBlur(weights,(0,0),sigma)
        field=cv.GaussianBlur(signal,(0,0),sigma)
        colour=(field[mask]+.08*colour)/(count[mask,None]+.08)
    solid=cv.erode(np.uint8(support),np.ones((5,5),'uint8'))>0
    if solid.sum()>64:
        grain=raw[solid].astype('float32')-cv.GaussianBlur(raw,(5,5),1)[solid]
        grain=np.clip(grain,-10,10)
        colour+=np.random.default_rng(0).choice(grain,size=len(colour))
    return np.uint8(np.rint(np.clip(colour,0,255)))


def plan(pic,boxes,active,protected=()):
    """Return a cleared patch, ownership mask and safe lettering slots, or None."""
    if len(active)<2:return
    for i in sorted(active):
        x,y,r,b=boxes[i]
        w,h=r-x,b-y
        if not (52<=h<=460 and 1.1*h<w<5*h and w>.16*pic.width and w*h<=690000):continue
        peers=[]
        for j in active:
            if j==i:continue
            l,t,u,d=boxes[j]
            if not (.31*h<d-t<1.2*h and 1.08*(d-t)<u-l<5*(d-t)):continue
            if min(d,b)-max(t,y)<-.12*h:continue
            if min(abs(u-x),abs(l-r))<.28*h:peers.append(j)
        if not peers:continue
        ink=np.asarray(pic.crop((x,y,r,b)))
        white=ink.min(2)>207
        if not .20<white.mean()<.8 or (ink.max(2)<89).mean()<.18:continue
        stats=cv.connectedComponentsWithStats(np.uint8(white))[2][1:]
        glyphs=[(l,t,l+u,t+d) for l,t,u,d,n in stats if d>.54*h and .34*d<u<1.48*d and n>.24*u*d]
        if len(glyphs)<2:continue
        l,t,u,d=[int(fn(col)) for col,fn in zip(zip(*glyphs),(min,min,max,max))]
        if u-l<.68*w or min(v-z for _,z,_,v in glyphs)<.72*(d-t):continue
        group=_restore(pic,boxes,i,peers,(l+x,t+y,u+x,d+y),protected)
        if group:return group


def _restore(pic,boxes,i,peers,center,protected):
    x,y,r,b=center
    h=b-y
    slots={i:center}
    sides={}
    for j in sorted(peers):
        l,t,u,d=boxes[j]
        direction=-1 if u<=x+.08*h else 1 if l>=r-.08*h else 0
        if not direction or direction in sides:continue
        if abs((u-x) if direction<0 else (l-r))>.3*h:continue
        tile=np.asarray(pic.crop((l,t,u,d)))
        dark=tile.max(2)<88
        if not .11<dark.mean()<.68:continue
        paper=np.median(tile[~dark],axis=0)
        if min(paper)<88 or max(paper)>218:continue
        if (np.abs(tile-paper).max(2)<36).mean()<.29:continue
        sides[direction]=(j,paper)
    if not sides:return
    members={i,*(j for j,_ in sides.values())}
    pad=max(6,round(.06*h))
    left=max(0,min(boxes[j][0] for j in members)-pad)
    right=min(pic.width,max(boxes[j][2] for j in members)+pad)
    top=max(0,min(boxes[j][1] for j in members)-round(.4*h))
    end=min(pic.height,max(boxes[j][3] for j in members)+round(.4*h))
    if (right-left)*(end-top)>2200000:return
    rect=(left,top,right,end)
    raw=np.asarray(pic.crop(rect))
    yy,xx=np.ogrid[top:end,left:right]
    patch=raw.copy()
    inside=(xx>=x-2)&(xx<r+2)&(yy>=y-2)&(yy<b+2)
    work=np.zeros(raw.shape[:2],bool)
    def window(q,k=0):
        a,c,e,f=q
        return (xx>=a-k)&(xx<e+k)&(yy>=c-k)&(yy<f+k)
    for j in members:work|=window(boxes[j],pad)
    work|=window(center,pad)
    for q in list(protected)+[q for j,q in enumerate(boxes) if j not in members]:
        if any(min(q[2],p[2])-max(q[0],p[0])>0 and min(q[3],p[3])-max(q[1],p[1])>0
               for p in (center,*[boxes[j] for j,_ in sides.values()])):return
        if q[0]<right and q[2]>left and q[1]<end and q[3]>top:
            work&=~window(q,2)
    light=raw.min(2)>205
    dark=raw.max(2)<88
    seams=[]
    for direction,(j,paper) in sides.items():
        l,t,u,d=boxes[j]
        origin=x if direction<0 else r-1
        edge=_edge(raw,origin-left,direction,h,paper)
        if edge is None:return
        edge+=left
        profile=edge[y-top:b-top]
        depth=(profile-origin)*direction
        if (depth>.025*h).mean()<.78 or np.ptp(profile)>.36*h:return
        side=(xx-origin)*direction>=0
        outer=(xx-edge[:,None])*direction>=0
        band=window((min(l,origin),t,max(u,origin+1),d),pad)&side
        inside|=side&~outer&band&((xx-origin)*direction>0)
        support=np.abs(raw.astype(np.int16)-paper).max(2)<40
        # Keep the contour itself intact except where the original lettering
        # actually crosses it. Use the source, never a flattened first pass.
        distance=(xx-edge[:,None])*direction
        # Ignore isolated antialiasing along an otherwise intact boundary.
        # At a crossing the same stroke has an inverted, bright portion.
        inverse=band&light&(np.abs(distance)<.055*h)
        bridge=cv.dilate(np.uint8(inverse.any(1)),np.ones((5,1),'uint8')).reshape(-1,1)>0
        # The inverse part of a tapered stroke may finish before the dark
        # part. Follow it until a visible gap separates it from the edge.
        attached=band&dark&(distance>=0)&(distance<.06*h)
        bridge|=attached.sum(1,keepdims=True)>=max(4,.043*h)
        erase=band&outer&dark&((distance>3)|bridge)
        if erase.sum()<.07*(u-l)*(d-t):return
        cover=cv.dilate(np.uint8(erase),np.ones((9,9),'uint8'))>0
        cover&=outer&side&work&((distance>1)|bridge)
        cover&=~support|bridge|(distance>.075*h)
        source=support&side&outer&~cover
        if source.sum()<100:return
        patch[cover]=_paint(raw,cover,source)
        seams.append((distance,band&bridge))
        line=edge[t-top:d-top]
        if direction<0:u=min(u,int(line.min())-3)
        else:l=max(l,int(line.max())+3)
        if u-l<.64*(boxes[j][2]-boxes[j][0]):return
        slots[j]=(l,t,u,d)
    erase=light&inside
    for distance,band in seams:
        erase|=band&(distance<0)&(distance>-3)&(raw.max(2)>75)
    cover=cv.dilate(np.uint8(erase),np.ones((5,5),'uint8'))>0
    cover&=inside&work
    source=dark&inside&~cover
    if source.sum()<.12*(r-x)*h:return
    patch[cover]=_paint(raw,cover,source)
    for distance,band in seams:
        # Feather only the occluded crossing, never the exposed contour.
        fringe=band&work&(np.abs(distance)<1.3)
        if fringe.any():
            softened=cv.GaussianBlur(patch,(5,1),.65)
            patch[fringe]=softened[fringe]
    return rect,Image.fromarray(patch),Image.fromarray(work),slots


def local(pic,rows,visible,family):
    """Lay out the cleared group before committing any change to the page."""
    from poster_ink import lettering_layer
    from row_delivery import Pending
    active={i for i,(q,s,l) in enumerate(rows)
            if visible[i] and visible[i]!=s and not isinstance(visible[i],Pending)
            and not getattr(q,'parallel_read',False) and not getattr(q,'panel',False)}
    group=plan(pic,[q for q,_,_ in rows],active)
    if not group:return
    rect,patch,mask,slots=group
    center=next(iter(slots))
    for i,(l,t,r,b) in slots.items():
        ink=np.full(3,250 if i==center else 28)
        layer=lettering_layer(visible[i],(r-l,b-t),ink,255-ink,None,family,False,weight=900,outline=False)
        if not layer or min(layer.size)<10:return
        dx=(l+r-layer.width)//2-rect[0]
        dy=(t+b-layer.height)//2-rect[1]
        if not np.asarray(mask.crop((dx,dy,dx+layer.width,dy+layer.height))).all():return
        patch.paste(layer,(dx,dy),layer)
    return rect,patch,mask,slots

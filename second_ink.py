"""Last-resort placement for a strongly separated, single print colour.

Operate only on unplaced rows. The decision takes the source, existing output,
row geometry and strings, so saved QA runs can also be replayed losslessly.
"""
import re
import numpy as np
import cv2 as cv
from PIL import Image
import text_regions as tx

def clipped(i,records):
    (x,y,r,b),s,t,kind=records[i]
    w,h=r-x,b-y
    if min(w,h)<15 or max(w,h)<50 or max(w,h)<1.75*min(w,h):return
    vertical=h>w
    for j,(q,_,_,_) in enumerate(records):
        if i==j:continue
        a,c,u,d=q
        if max(x,a)>=min(r,u) or max(y,c)>=min(b,d):continue
        if vertical:
            if x<a<r<u and r-a<w*.41:r=(a+r)//2
            elif a<x<u<r and u-x<w*.41:x=(x+u)//2
            elif y<c<b<d and b-c<h*.2:b=(c+b)//2
            elif c<y<d<b and d-y<h*.2:y=d if d-c<h*.35 else (d+y)//2
        else:
            if y<c<b<d and b-c<h*.41:b=(c+b)//2
            elif c<y<d<b and d-y<h*.41:y=(d+y)//2
            elif x<a<r<u and r-a<w*.2:r=(a+r)//2
            elif a<x<u<r and u-x<w*.2:x=(x+u)//2
    if min(r-x,b-y)<14:return
    return x,y,r,b

def isolate(tile):
    h,w=tile.shape[:2]
    a=min(w,h)
    q=tile.astype('int32')
    codes=(q//32)@[64,8,1]
    counts=np.bincount(codes.ravel())
    best=None
    for k in counts.argsort()[:-11:-1]:
        if counts[k]<w*h*.023:break
        col=np.median(tile[codes==k],axis=0)
        near=(np.abs(tile-col).max(2)<48).astype('uint8')
        if not .072<near.mean()<.54:continue
        n,labels,stats,_=cv.connectedComponentsWithStats(near)
        keep=(stats[:,4]>=max(5,.0013*a*a))&(stats[:,2]<w*.75)&(stats[:,3]<h*.88 if h>w else stats[:,3]<=h)
        if h>w:keep=(stats[:,4]>=max(5,.0013*a*a))&(stats[:,3]<h*.65)
        keep[0]=False
        if not 2<=keep.sum()<=90:continue
        m=keep[labels].astype('uint8')
        if m.sum()<near.sum()*.80:continue
        x,y,u,v=cv.boundingRect(m)
        if w>h:
            if not .52*w<=u or v<.42*h or u<1.6*v:continue
            lines=m[y:y+v,x:x+u]
        else:
            if not .55*h<=v or u<.43*w or v<1.6*u:continue
            lines=m[y:y+v,x:x+u].T
        if not .11<lines.mean()<.61:continue
        if lines.any(0).mean()<.58 or lines.any(1).mean()<.70:continue
        # Reject border decorations, high-frequency texture and underlines.
        if min(m[:2].mean()+m[-2:].mean(),m[:,:2].mean()+m[:,-2:].mean())>.22:continue
        if (lines.mean(0)>.97).mean()>.07:continue
        if max(m[:2].mean(),m[-2:].mean(),m[:,:2].mean(),m[:,-2:].mean())>.34:continue
        outer=cv.dilate(m,np.ones((7,7),'uint8'))>0
        inner=cv.dilate(m,np.ones((3,3),'uint8'))>0
        ring=tile[outer & ~inner]
        if len(ring)<25:continue
        contrast=np.median(np.abs(ring-col).max(1))
        if contrast<105:continue
        if np.mean(np.abs(ring-col).max(1)>70)<.70:continue
        rank=contrast*min(.24,m.mean())*lines.any(0).mean()
        if best is None or best[0]<rank:best=rank,m,tuple(map(int,col))
    if best:return best[1:]

def fit_band(mask,tile):
    """Reject masks assembled from unrelated foreground or adjacent lines."""
    x,y,w,h=cv.boundingRect(mask)
    H,W=mask.shape
    if min(w,h)<10:return
    # A gradient face can cross quantisation bins. Include hues of the
    # same saturation along the line, but never grow into other columns.
    hue=cv.cvtColor(tile,cv.COLOR_RGB2HSV).astype('int16')
    tone,sat,val=np.median(hue[mask>0],axis=0)
    if sat>=100 and val>115:
        dist=np.abs(hue[:,:,0]-tone)
        match=((np.minimum(dist,180-dist)<=9)&(hue[:,:,1]>sat*.54)&(hue[:,:,2]>val*.48))
        new=np.zeros_like(mask)
        if H>W:new[:,x:x+w]=match[:,x:x+w]
        else:new[y:y+h]=match[y:y+h]
        if new.sum()<1.55*mask.sum():mask|=new
    if W>=H:
        if w<.6*W or h<.42*H or abs(x+w*.5-W*.5)>.185*W:return
        if max(mask[:1].mean(),mask[-1:].mean())>.075:return
    elif max(mask[:,:1].mean(),mask[:,-1:].mean())>.075:return
    # A consistent perimeter is necessary before using stroke-only paint.
    ring=(cv.dilate(mask,np.ones((11,11),'uint8'))>0)&(cv.dilate(mask,np.ones((3,3),'uint8'))==0)
    if ring.sum()<25:return
    samples=tile[ring].astype('int16')
    bg=np.median(samples,axis=0)
    if np.mean(np.abs(samples-bg).max(1)<50)<.86:
        if W>H and sat>95:
            # For the inner edge of a two-tone face use the outer substrate.
            ring=(cv.dilate(mask,np.ones((19,19),'uint8'))>0)&(cv.dilate(mask,np.ones((9,9),'uint8'))==0)
            if ring.sum()>30 and np.mean(tile[ring].min(1)>207)>.83:return True
        if H<=W:return
        # Check the substrate outside the light outline on narrow columns.
        ring=(cv.dilate(mask,np.ones((17,17),'uint8'))>0)&(cv.dilate(mask,np.ones((9,9),'uint8'))==0)
        samples=tile[ring].astype('int16')
        if len(samples)<30:return
        bg=np.median(samples,axis=0)
        if np.mean(np.abs(samples-bg).max(1)<60)<.82:return
        if np.max(np.abs(bg-np.median(tile[mask>0],axis=0)))<112:return
    return True

def plate(tile,t,family,scale):
    """Back an outlined line on busy art with an opaque, contrast-checked caption.
    Demand repeated ink transitions and aligned bounds (not one solid shape)."""
    import composite,lettering
    # No painting beyond the validated bounds.
    h,w=tile.shape[:2]
    a=min(w,h)
    if min(w,h)<21 or max(w,h)<72:return
    vertical=h>w
    g=cv.cvtColor(tile,cv.COLOR_RGB2GRAY)
    edges=cv.Canny(cv.GaussianBlur(g,(3,3),0),65,145)
    if not .018<edges.mean()/255<.225:return
    line_edges=edges.T if vertical else edges
    # Filled shapes and empty speech balloons only cross a scanline twice.
    if np.percentile((line_edges>0).sum(1),70)<6:return
    if edges[h//5:h*4//5,w//5:w*4//5].mean()<4:return
    if (edges.any(0)).mean()<.56 or edges.any(1).mean()<.51:return
    # At least two spatially repeated colors with a useful luminance gap.
    codes=(tile.astype('int32')//32)@[64,8,1]
    counts=np.bincount(codes.ravel())
    candidates=[]
    for code in counts.argsort()[:-10:-1]:
        if counts[code]<.037*w*h:break
        col=np.median(tile[codes==code],axis=0)
        m=(np.abs(tile-col).max(2)<42).astype('uint8')
        if m.mean()<.05 or m.any(1 if vertical else 0).mean()<.48:continue
        count,labels,stats,_=cv.connectedComponentsWithStats(m)
        n=int(((stats[1:,4]>.004*a*a)&(stats[1:,3 if vertical else 2]<max(w,h)*.58)&(stats[1:,2 if vertical else 3]>.16*a)).sum())
        candidates.append((col,np.median(g[m>0]),n,m.mean()))
    if not candidates:return
    fg=max(candidates,key=lambda p:(min(p[2],6)*p[3]**.4))
    if fg[2]<2:return
    options=[c for c in candidates if abs(c[1]-fg[1])>=92]
    if not options:return
    bg=max(options,key=lambda p:p[3])
    ink,back=[tuple(map(int,c[0])) for c in (fg,bg)]
    spec=lettering.choose(family or 'Noto Sans KR',700,t)
    alpha=np.zeros((h,w),'uint8')
    pad=max(3,round(a*.12))
    alpha[pad:-pad,pad:-pad]=255
    if vertical:
        from PIL import ImageDraw
        face,lines=composite.layout(t,(w-2*pad)*scale,(h-2*pad)*scale,True,cap=w*scale,spec=spec)
        if not face or face.size<max(10,w*.34)*scale:return
        base=Image.new('RGB',(w*scale,h*scale),back)
        pen=ImageDraw.Draw(base)
        for j,line in enumerate(lines):
            l,u,r,d=face.getbbox(line)
            cy=h*.5*scale+(j-(len(lines)-1)*.5)*face.size*1.14
            if r-l>w*scale or d-u>face.size*1.14:return
            pen.text((round((w*scale-l-r)/2),round(cy-(u+d)/2)),line,font=face,fill=ink)
        return base
    result=composite._letterband(t,spec,alpha,(0,0,w,h),scale)
    if not result:return
    glyph,(x,y)=result
    if glyph.height<max(11,.44*h)*scale or glyph.width<.28*w*scale:return
    base=Image.new('RGB',(w*scale,h*scale),back)
    base.paste(ink,(x,y,x+glyph.width,y+glyph.height),glyph)
    return base

def recover(pic,canvas,records,missing,scale=1,family=None):
    import pigment
    if not missing:return []
    src=np.asarray(pic)
    placed=[]
    for i in sorted(set(missing)):
        q,s,t,kind=records[i]
        if not t or t==s or not re.search('[가-힣]',t) or re.search('[ぁ-ヺ一-鿿]',t):continue
        if kind not in ('tuple','Label','Note') or len(t)>42 or len(s)<2:continue
        if re.search('[A-Za-z]',s) or len(re.findall('[ぁ-ヺ一-鿿]',s))<2:continue
        if re.search(r'(.)\1{3}',s):continue
        area=clipped(i,records)
        if not area:continue
        x,y,r,b=area
        if not (0<=x<r<=pic.width and 0<=y<b<=pic.height):continue
        if tx.area(area)>.32*pic.width*pic.height:continue
        if any(j!=i and max(tx.covered(other,area),tx.covered(area,other))>.30 for j,(other,*_) in enumerate(records)):continue
        tile=src[y:b,x:r]
        if not tile.size or tile.size>4000000:continue
        paint=canvas.crop((x*scale,y*scale,r*scale,b*scale))
        native=np.asarray(paint.resize((r-x,b-y))) if scale!=1 else np.asarray(paint)
        changed=np.abs(native.astype('int16')-tile).max(2)>(28 if scale!=1 else 0)
        if changed.mean()>.012:continue
        group=isolate(tile)
        if not group or not fit_band(group[0],tile):
            if changed.mean()>.002 or min(pic.size)<215:continue
            if tx.area(area)>.145*pic.width*pic.height:continue
            if not .38<len(s)*min(r-x,b-y)/max(r-x,b-y)<2.6:continue
            if kind=='Note':continue
            import block_type
            panel=block_type.fit(tile,' '.join(t.split()),scale,family)
            if panel is None:continue
            canvas.paste(panel,(x*scale,y*scale))
            placed.append(i)
            continue
        mask,col=group
        if np.mean(changed[mask>0])>.01:continue
        roi=pigment.Ink(area)
        roi.color=col
        roi.mask=mask*255
        result=pigment.plan(tile,roi,' '.join(t.split()),scale,family)
        if not result:continue
        clean,((alpha,(ax,ay)),ink,rim)=result
        if min(alpha.size)<8*scale or np.mean(clean>0)>.68:continue
        if b-y>r-x:
            clean=cv.dilate(clean,np.ones((5,5),'uint8'))
            if changed[clean>0].mean()>.005:continue
        if ax<x*scale or ay<y*scale or ax+alpha.width>r*scale or ay+alpha.height>b*scale:continue
        # Restore only verified strokes in the absence of an opaque plate.
        repaired=cv.inpaint(tile,clean,3,cv.INPAINT_TELEA)
        if b-y>r-x:
            margin=cv.dilate(clean,np.ones((9,9),'uint8'))
            edge=tile[margin==0]
            if len(edge)>30:
                bg=np.median(edge,axis=0)
                if np.mean(np.abs(edge-bg).max(1)<22)>.85:
                    clean=margin
                    repaired[clean>0]=bg
        if scale>1:
            repaired=cv.resize(repaired,paint.size,interpolation=cv.INTER_CUBIC)
            clean=cv.resize(clean,paint.size,interpolation=cv.INTER_NEAREST)
        paint.paste(Image.fromarray(repaired),(0,0),Image.fromarray(clean))
        pos=(ax-x*scale,ay-y*scale)
        if rim and max(abs(i-j) for i,j in zip(ink,rim[0]))>=75:
            radius=max(1,round(min(alpha.size)*.04))
            border=cv.dilate(np.asarray(alpha),np.ones((2*radius+1,)*2,'uint8'))
            paint.paste(rim[0],(*pos,pos[0]+alpha.width,pos[1]+alpha.height),Image.fromarray(border))
        paint.paste(ink,(*pos,pos[0]+alpha.width,pos[1]+alpha.height),alpha)
        canvas.paste(paint,(x*scale,y*scale))
        placed.append(i)
    return placed

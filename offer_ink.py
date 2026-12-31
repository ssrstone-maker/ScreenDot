"""Recover clipped outer strokes of labels on solid price and duration badges."""
import re
import cv2
import numpy as np
import offer_pairs as op,block_type

def target(q,s):
    k=op.norm(s)
    return ((getattr(q,'typeset_block',False) and (k in op.PERIOD or k in op.TERM or
              re.fullmatch(op.COUNTER+'|'+op.BENEFIT+'|'+op.VALUE,k))) or op.fixed(k))

def reach(src,rect,extend_line):
    x,y,r,b=rect
    w,h=r-x,b-y
    if min(w,h)<15 or max(w,h)>7*min(w,h):return
    raw=src[y:b,x:r]
    colors=block_type.palette(raw)
    if colors is None:return
    bg,fg=colors
    panel=np.array(bg,dtype=np.int16)
    # Require a dominant plate. Repeated characters on a photo cannot
    # justify painting over the intervening background.
    if (abs(raw-panel).max(2)<30).mean()<.43:return
    if min(bg)>195 and max(fg)-min(fg)>46:
        ink=np.array(fg)
    elif max(bg)-min(bg)>62 and (raw.min(2)>207).mean()>.10:
        ink=np.array([255]*3)
    else:return
    dx=round(min(w,h)*.46)
    dy=round(h*(1.07 if extend_line else .45))
    l,t=max(0,x-dx),max(0,y-dy)
    patch=src[t:b+dy,l:r+dx]
    match=(np.max(abs(patch-ink),axis=2)<52).astype('uint8')
    _,ids,stats,_=cv2.connectedComponentsWithStats(match,8)
    local=ids[y-t:b-t,x-l:r-l]
    seen=np.bincount(local.ravel(),minlength=len(stats))
    good=[]
    for i,(a,c,u,v,n) in enumerate(stats[1:],1):
        if n<max(4,.001*w*h) or u>.99*w or v>1.32*h:continue
        if a==0 or c==0 or a+u==patch.shape[1] or c+v==patch.shape[0]:continue
        if seen[i]<n*.22 and not (extend_line and x<a+l+u*.5<r and c+t<b+.4*h and c+t+v>y-.4*h):continue
        good.append((int(a+l),int(c+t),int(a+l+u),int(c+t+v)))
    if not good:return
    a=max(0,min(p[0] for p in good)-2)
    c=max(0,min(p[1] for p in good)-2)
    e=min(src.shape[1],max(p[2] for p in good)+2)
    f=min(src.shape[0],max(p[3] for p in good)+2)
    if e-a<.52*w or f-c<.52*h or (e-a)*(f-c)>2.55*w*h:return
    return (a,c,e,f),(bg,tuple(map(int,ink)))

def pair_tiles(src,canvas,rows,values,scale,family,skip):
    done=set(skip)
    for i,(a,s,l) in enumerate(rows):
        if (i in done or l!='일본어' or not getattr(a,'typeset_block',False)
                or not re.fullmatch(op.COUNTER+'|'+op.VALUE,op.norm(s))):continue
        for j,(p,t,m) in enumerate(rows):
            if (j in done or l!=m or not getattr(p,'typeset_block',False)
                    or not re.fullmatch(op.BENEFIT,op.norm(t)) or not op.stacked(a,p)):continue
            if not all(re.search('[가-힣]',values[z] or '') for z in (i,j)):continue
            top,base=a[1],p[3]
            left,right=min(a[0],p[0]),max(a[2],p[2])
            mid=(a[3]+p[1])//2
            if min(right-left,base-mid,mid-top)<14:continue
            rect=(left,top,right,base)
            if any(z not in (i,j) and op.within(rect,q)>0 for z,(q,_,_) in enumerate(rows)):continue
            # Use the main chromatic background, excluding the light and dark outlines.
            region=src[top:base,left:right].reshape(-1,3).astype(np.int16)
            sat=region.max(1)-region.min(1)>60
            if sat.mean()<.18:continue
            bg=np.median(region[sat],axis=0)
            if (abs(region-bg).max(1)<46).mean()<.18:continue
            lum=bg@[.299,.587,.114]
            fg=(31,24,40) if lum>=144 else (255,255,255)
            # Leading edges of large digits can reach the recognised counter.
            # Find the separating strip in the source before drawing over them.
            gap=None
            if re.fullmatch(op.COUNTER,op.norm(s)):
                band=src[top:top+max(2,(mid-top)//4),left:right]
                ratio=(np.max(abs(band-bg),axis=2)<43).mean(1)
                if ratio[0]<.82 and ratio.max()>.88:
                    gap=top
                    top+=int(ratio.argmax())
            outline=None
            if (region.min(1)>207).mean()>.08 and (region.max(1)<112).mean()>.04:
                outline=tuple(map(int,np.median(region[region.max(1)<112],axis=0)))
                fg=tuple(map(int,np.median(region[region.min(1)>207],axis=0)))
            colors=tuple(map(int,bg)),fg
            tiles=[block_type.fit(src[y:b,left:right],values[z],scale,family,colors,outline)
                   for z,y,b in ((i,top,mid),(j,mid,base))]
            if any(tile is None for tile in tiles):continue
            if gap is not None and top>gap:
                from PIL import Image
                prior=Image.fromarray(src[gap:top,left:right])
                canvas.paste(prior.resize((prior.width*scale,prior.height*scale)),(left*scale,gap*scale))
            for tile,y in zip(tiles,(top,mid)):canvas.paste(tile,(left*scale,y*scale))
            done.update({i,j})
            break
    return done

def finish(src,canvas,rows,values,scale,family,skip):
    skip=pair_tiles(src,canvas,rows,values,scale,family,skip)
    for i,((q,s,l),v) in enumerate(zip(rows,values)):
        if i in skip or not v or l!='일본어' or not re.search('[가-힣]',v):continue
        if not target(q,s):continue
        found=reach(src,q,op.fixed(s) is not None)
        if not found:continue
        (a,c,e,f),colors=found
        if getattr(q,'typeset_block',False):
            a,c,e,f=min(a,q[0]),min(c,q[1]),max(e,q[2]),max(f,q[3])
        if any(j!=i and op.within((a,c,e,f),p)>0 for j,(p,_,_) in enumerate(rows)):
            ink=found[0]
            for j,((x,y,r,b),_,_) in enumerate(rows):
                if j==i or not op.within((a,c,e,f),(x,y,r,b)):continue
                if b<=ink[1]:c=max(c,b)
                elif y>=ink[3]:f=min(f,y)
                elif r<=ink[0]:a=max(a,r)
                elif x>=ink[2]:e=min(e,x)
            if any(j!=i and op.within((a,c,e,f),p)>0 for j,(p,_,_) in enumerate(rows)):continue
        tile=block_type.fit(src[c:f,a:e],' '.join(v.split()),scale,family,colors)
        if tile is not None:canvas.paste(tile,(a*scale,c*scale))


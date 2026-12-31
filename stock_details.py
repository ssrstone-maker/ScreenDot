"""Separate label ink from the border, symbols and colour of the substrate."""
import cv2 as cv
import numpy as np
from PIL import Image

from stroke_ownership import window, stencil, dilate


def label_icon(pic, page, a):
    """Look for a detached, round hollow icon beside a short label on a vertical ramp."""
    if (a.get('surface')!='gradient' or a.get('outline') or a.get('vertical')
            or a.get('angle') or a.get('role') not in ('text','caption')):return
    x,y,r,b=a['box']
    w,h=r-x,b-y
    if not 11<=h<=140 or not 2.1*h<w<12*h:return
    src=np.asarray(pic.crop(a['box']))
    light=src.min(2)>168
    if not .045<light.mean()<.44:return
    n,idx,stats,_=cv.connectedComponentsWithStats(np.uint8(light))
    for k,(l,t,u,v,size) in enumerate(stats[1:],1):
        if not (.46*h<=v<=h and .77*v<u<1.15*v and .18<size/(u*v)<.57):continue
        edge=l+u
        if l<.54*w and edge>.46*w:continue
        shape=np.uint8(idx[t:t+v,l:edge]==k)
        contours,links=cv.findContours(shape,cv.RETR_CCOMP,cv.CHAIN_APPROX_NONE)
        if not any(z[3]>=0 and cv.contourArea(c)>.19*u*v and
                   4*np.pi*cv.contourArea(c)>.72*cv.arcLength(c,True)**2
                   for c,z in zip(contours,links[0])):continue
        # Reject a neighbouring letter. A detached icon needs a gap and
        # more than one source glyph on the text side.
        left=l>.5*w
        others=light&(idx!=k)
        yy,xx=np.nonzero(others)
        if len(xx)<.21*h*h or np.ptp(xx)<1.04*h:continue
        if (l-1-xx.max() if left else xx.min()-edge)<.21*h:continue
        # Recover the row colour from unprinted samples independently of
        # the previous fill. The icon and its antialiasing are copied intact.
        free=~dilate(light,max(1,round(h*.045)))
        if free.sum(1).min()<w*.08:continue
        ramp=np.array([np.median(row[m],axis=0) for row,m in zip(src,free)])
        if np.ptp(ramp.mean(1))<22 or np.median(np.abs(src-ramp[:,None])[free])>6:continue
        if np.percentile(np.abs(np.diff(ramp,axis=0)),90)>13:continue
        cut=round((l+xx.max())/2) if left else round((edge+xx.min())/2)
        box=(x,y,x+cut,b) if left else (x+cut,y,r,b)
        repaired=src.copy()
        mask=dilate(others,max(2,round(h*.085)))&~dilate(idx==k,1)
        repaired[mask]=np.broadcast_to(np.uint8(ramp[:,None]),src.shape)[mask]
        page.paste(Image.fromarray(repaired),a['box'])
        return box


def stamp(pic,page,a,blocked):
    """Reconstruct only the interior of a small, oblique ink stamp."""
    if not (a.get('_pen') and a.get('vertical') and a.get('surface')=='plain'
            and a.get('role')=='text' and not a.get('outline') and abs(a.get('angle',0))<=18):return
    from api_typeset import color
    pigment=color(a['ink'])
    if not pigment or np.ptp(pigment)<68:return
    x,y,r,b=a['box']
    w,h=r-x,b-y
    if not (9<=w<=68 and 1.4*w<h<3.5*w and len(a['ko'])<=5):return
    q=window(pic,a['box'],max(5,round(w*.4)))
    src=np.asarray(pic.crop(q),dtype='int16')
    axis=np.argmax(pigment)
    mark=(src[:,:,axis]-src.min(2)>16)&(src.min(2)<192)
    shape=cv.morphologyEx(np.uint8(mark),cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    for c in cv.findContours(shape,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        (u,v),(p,s),angle=cv.minAreaRect(c)
        if p>s:angle,p,s=angle-90,s,p
        if not (.82*w<p<1.55*w and .85*h<s<1.42*h and abs(angle)<20):continue
        if abs(u+q[0]-(x+r)/2)>w*.27 or abs(v+q[1]-(y+b)/2)>h*.18:continue
        yy,xx=np.ogrid[:src.shape[0],:src.shape[1]]
        sn,cs=np.sin(np.radians(angle)),np.cos(np.radians(angle))
        dx=p/2-abs((xx-u)*cs+(yy-v)*sn)
        dy=s/2-abs((yy-v)*cs-(xx-u)*sn)
        dist=np.minimum(dx,dy)
        shell=(dist>=-1)&(dist<=1.4)
        if mark[shell].mean()<.41 or (stencil(q,blocked)&(dist>=-1)).any():continue
        paper=src[(dist>1.7)&(src.min(2)>222)]
        if len(paper)<.12*p*s:continue
        clean=np.array(page.crop(q))
        # Keep the measured frame and its antialiased margins.
        frame=dist>=-1.8
        clean[frame]=src[frame]
        inside=dist>max(1.85,p*.106)
        clean[inside]=np.median(paper,axis=0)
        page.paste(Image.fromarray(clean),q)
        return (x+1,y+2,r-1,b-1)


def separate(pic,page,items,rows,protected):
    for k,(box,i,style) in enumerate(items):
        a=rows[i]
        if not a.get('auto_margin') or a.get('ko')!=style.get('ko') or a.get('guards'):continue
        if sum(j==i for _,j,_ in items)!=1:continue
        if not (a.get('surface')=='gradient' or (a.get('_pen') and a.get('vertical'))):continue
        blocked=protected+[b['box'] for b in rows if b is not a]
        x,y,r,b=a['box']
        if any(l<r and t<b and u>x and v>y for l,t,u,v in blocked):continue
        new=label_icon(pic,page,a)
        if new:
            style=dict(style,inset=0,align='center',single_line=True)
        else:
            new=stamp(pic,page,a,blocked)
            if new:style=dict(style,inset=0,weight=7,_family='Gaegu')
        if new:
            items[k]=(new,i,style)
            a['text_interior']=new

def paper_grain(pic,page,rows,blocked):
    """Remove tiny pinholes from the repaired paper, not the drawing."""
    cols=[a for a in rows if a.get('vertical') and a.get('_pen') and a.get('auto_margin')]
    if len(cols)<5 or pic.width*pic.height>2700000:return
    q=(0,0,*pic.size)
    scope=stencil(q,[a['box'] for a in rows if a.get('auto_margin') and
                     (a.get('_pen') or a.get('role')=='caption') and a.get('surface')!='art'])
    skip=[a['box'] for a in rows if not a.get('auto_margin') or a.get('text_interior')]
    for a in rows:skip.extend(a.get('guards',[]))
    src=np.asarray(pic,dtype='int16')
    out=np.array(page)
    dirty=np.abs(src-out).max(2)>10
    protected=stencil(q,[*skip,*blocked])
    inside=dilate(dirty&scope,4)&~protected
    if not inside.any():return
    minimum=out.min(2)
    flat=(minimum>189)&(np.ptp(out,axis=2)<72)
    # Continuous brush marks and bright painted objects stay pixel-exact.
    ink=(minimum<178)|(np.ptp(out,axis=2)>78)
    allowed=inside&flat&~dilate(ink,2)
    smooth=cv.medianBlur(out,7)
    close=np.abs(out.astype('int16')-smooth).max(2)
    apply=allowed&(close<=38)
    out[apply]=smooth[apply]
    # In neutral interiors, fit small residual dirt to the local level.
    # Do not cross a change from coloured paper to a white inset.
    avg=cv.GaussianBlur(out,(9,9),2.3)
    delta=np.abs(out.astype('int16')-avg).max(2)
    apply=allowed&(delta<=9)
    out[apply]=avg[apply]
    # Only correct faint colour spill when independent samples on both
    # sides agree. Retain the local paper texture outside removed strokes.
    for a in rows:
        if (not a.get('auto_margin') or a.get('vertical') or a.get('angle')
                or a.get('surface')!='plain' or a.get('role')!='caption'):continue
        l,t,r,b=a['box']
        if not (0<=t<b<=pic.height and 5<=l<r<=pic.width-5 and
                8<=b-t<=32 and r-l>=6*(b-t)):continue
        ends=[out[t:b,max(0,l-20):l],out[t:b,r:r+20]]
        tone=np.median(np.concatenate(ends,axis=1).reshape(-1,3),axis=0)
        if tone.min()<180 or np.ptp(tone)<18:continue
        if any((np.abs(x-tone).max(2)<6).mean()<.80 for x in ends):continue
        area=out[t:b,l:r]
        near=np.abs(area-tone).max(2)<42
        if near.mean()<.93:continue
        refine=near&allowed[t:b,l:r]
        area[refine]=np.rint(.94*tone+.06*area[refine])
    # A small signature seal is separate ink. Identify compact warm
    # pigment on neutral paper near the foot of a dark vertical caption.
    for a in cols:
        if a.get('role')!='caption' or a.get('angle') or a.get('surface')!='plain':continue
        l,t,r,b=a['box']
        if not 12<=r-l<=90 or b-t<2*(r-l):continue
        t=max(t,b-(r-l))
        rgb=src[t:b,l:r]
        warm=(rgb[:,:,0]-rgb[:,:,1]>26)&(rgb[:,:,2]-rgb[:,:,1]>-8)
        n,idx,stats,_=cv.connectedComponentsWithStats(np.uint8(warm))
        for k,(xx,yy,ww,hh,count) in enumerate(stats[1:],1):
            if not (4<=ww<.5*(r-l) and .55*ww<hh<1.6*ww and count>=.44*ww*hh):continue
            shape=dilate(idx==k,2)
            if np.median(rgb[shape].min(1))<134:continue
            shape&=~protected[t:b,l:r]
            out[t:b,l:r][shape]=rgb[shape]
    page.paste(Image.fromarray(out))


def pale_fringe(pic,page,a,blocked):
    """Remove weak coloured ghosts on white paper near confirmed removed pigment."""
    if not (a.get('auto_margin') and a.get('surface')=='plain' and a.get('angle')
            and a.get('role')=='title' and a.get('emphasis')):return
    from api_typeset import color
    rgb=color(a.get('ink',''))
    if not rgb or np.ptp(rgb)<110:return
    q=window(pic,a['box'],min(32,round((a.get('em') or 20)*.45)))
    if (q[2]-q[0])*(q[3]-q[1])>1600000:return
    src=np.asarray(pic.crop(q),dtype='int16')
    out=np.array(page.crop(q))
    changed=(np.abs(src-rgb).max(2)<70)&(out.min(2)>226)
    if changed.mean()<.03 or (out.min(2)>248).mean()<.79:return
    blank=dilate(changed,4)&~stencil(q,blocked)&(out.min(2)>214)
    blank&=(out[:,:,np.argmax(rgb)]>248)
    out[blank]=255
    page.paste(Image.fromarray(out),q)


def dividing_stroke(pic, page, rows, protected):
    """Find a narrow continuous pen line running through multiple rotated notes."""
    notes=[a for a in rows if a.get('_pen') and a.get('role')=='text'
           and a.get('auto_margin') and a.get('surface')=='art' and a.get('angle')]
    w,h=pic.size
    if len(notes)<4 or min(w,h)<130 or w*h>1600000:return
    em=int(np.median([a.get('em') or 20 for a in notes]))
    if not 14<=em<80:return
    src=np.asarray(pic)
    dst=np.array(page)
    g=cv.cvtColor(src,cv.COLOR_RGB2GRAY)
    shade=float(np.median(g))
    if not 105<=shade<=205:return
    # Score thin trails on mid-tone paper. Thick ink and other artwork
    # are costly so that a path cannot cut across silhouettes.
    radius=max(3,round(em*.11))
    high=cv.dilate(g,np.ones((1,2*radius+1),np.uint8))
    band=g<shade-34
    contrast=high.astype(float)-g
    thin=band&(contrast>31)&(np.ptp(src,axis=2)<58)
    cost=np.where(thin,1.-.08*abs(2-cv.distanceTransform(np.uint8(band),cv.DIST_L2,3)),
                  np.where(band,-.55,-2.25))
    score=np.zeros_like(cost)
    prev=np.zeros_like(g,dtype=np.int8)
    for j in range(1,h):
        last=np.pad(score[j-1],3)
        steps=np.stack([last[3+t:3+t+w]-.115*abs(t) for t in range(-3,4)])
        prev[j]=steps.argmax(0)-3
        score[j]=np.maximum(0,steps.max(0)+cost[j])
    changed=(dst.min(2).astype(float)-g)>39
    edited=dilate(changed,1)
    allowed=~stencil((0,0,w,h),protected+[a['box'] for a in rows if not a.get('auto_margin')])
    for _ in range(8):
        j,i=np.unravel_index(score.argmax(),score.shape)
        if score[j,i]<max(2.9*em,.26*h):break
        path=[]
        while j>0 and score[j,i]>0:
            path.append((j,i))
            i+=prev[j,i]
            j-=1
        y,x=np.array(path).T
        line=np.zeros_like(g)
        cv.polylines(line,[np.int32(np.column_stack([x,y]))],False,1)
        score[dilate(line,em//2)]=0
        if len(x)<max(4.15*em,.32*h) or edited[y,x].mean()<.25:continue
        if np.ptp(x)>len(x)*.66 or thin[y,x].mean()<.81:continue
        hits=0
        for a in notes:
            l,t,r,b=a['box']
            if ((x>=l-em*.3)&(x<r+em*.3)&(y>=t)&(y<b)&edited[y,x]).sum()>=.52*em:hits+=1
        if hits<2:continue
        # Avoid restoring a chain of letters. A true divider has relatively
        # blank paper on both flanks and a continuation beyond the erase.
        side=np.concatenate([band[y,(x+d).clip(0,w-1)] for d in (-radius,radius)])
        if side.mean()>.27 or not (~changed[y,x]).any():continue
        edge=dilate(line,1)&allowed&(g<shade-14)&(np.ptp(src,axis=2)<62)
        dst[edge]=src[edge]
        page.paste(Image.fromarray(dst))
        return line

def place_notes(stage,patches,rows,line,scale):
    """Keep actual note strokes clear of a restored ink divider."""
    from column_flow import fit_clear
    if line is None:return
    thick=dilate(line,2)
    for patch,index in patches:
        if len(patch.members)!=1:continue
        a=rows[patch.members[0]]
        if (not a.get('_pen') or not a.get('auto_margin') or a.get('surface')!='art'
                or a.get('guards') or a.get('ink_runs')):continue
        x,y,r,b=a['box']
        room=np.uint8(~thick[y:b,x:r])
        if room.all() or not room.size:continue
        image,at=stage.overlays[index]
        if scale>1:room=cv.resize(room,((r-x)*scale,(b-y)*scale),interpolation=cv.INTER_NEAREST)
        if a.get('role')=='title' and not a.get('angle') and not a.get('emphasis'):
            # A large heading should not straddle a boundary between two panels.
            cuts=np.flatnonzero(np.diff(np.r_[0,room.all(0),0])).reshape(-1,2)
            if len(cuts):
                start,end=max(cuts,key=lambda q:q[1]-q[0])
                width=int(end-start)-4*scale
                if width>image.width*.5:
                    words=a['ko'].split()
                    if len(words)>1 and width<image.width:
                        j=min(range(1,len(words)),key=lambda i:abs(len(' '.join(words[:i]))-len(' '.join(words[i:]))))
                        text=' '.join(words[:j])+'\n'+' '.join(words[j:])
                        try:layer=stage.fit(dict(a,ko=text,align='center',single_line=False),width,room.shape[0]-4*scale)
                        except (ValueError,OSError,cv.error):layer=None
                        if layer and layer.width<=width and layer.height<room.shape[0]:
                            stage.overlays[index]=layer,(int(x*scale+(start+end-layer.width)//2),
                                                          int(y*scale+(room.shape[0]-layer.height)//2))
                            continue
        for shrink in (1,.96,.92,.88,.84,.8,.76,.72,.68,.64,.6):
            layer=image if shrink==1 else image.resize(tuple(max(1,round(s*shrink)) for s in image.size),
                                                      Image.Resampling.LANCZOS)
            offset=fit_clear(layer,room)
            if offset is None:continue
            stage.overlays[index]=layer,(x*scale+offset[0],y*scale+offset[1])
            break


def adjacent_keyline(pic,page,a,blocked):
    """Protect a light border on a differently coloured neighbouring object."""
    from api_typeset import color
    fx=a.get('fx') or {}
    face=color(a.get('ink') or '')
    edge=color(a.get('outline') or '')
    if not (a.get('auto_margin') and face and edge and min(edge)>218
            and a.get('role')=='title' and fx.get('rim') and fx.get('gradient')
            and np.ptp(face)>80 and not a.get('angle')):return
    base=color(fx['rim'][0])
    l,t,r,b=a['box']
    h=b-t
    if not (base and 30<=h<=180 and 2.5*h<r-l<14*h):return
    radius=max(3,min(9,round(.078*h)))
    q=window(pic,a['box'],3*radius)
    src=np.asarray(pic.crop(q),dtype='int16')
    out=np.array(page.crop(q))
    x=np.arange(q[0],q[2])[None,:]
    y=np.arange(q[1],q[3])[:,None]
    side=((abs(x-r)<2*radius)|(abs(x-l)<2*radius))&(y>=t)&(y<b)
    # Require a strong change of hue, independently visible outside the box.
    axis=np.argmin(face)
    other=(src[:,:,axis]-src[:,:,np.argmax(face)]>38)&(src.max(2)>178)
    other&=(np.abs(src-base).max(2)>80)&((x>=r)|(x<l))
    if (other&side).sum()<radius*radius:return
    dist=cv.distanceTransform(np.uint8(~other),cv.DIST_L2,5)
    band=side&(dist<=radius)&(src.min(2)>185)
    lost=band&(np.abs(out.astype('int16')-base).max(2)<32)
    if band.sum()<3*radius or (band&~lost).sum()<.32*band.sum():return
    guard=stencil(q,blocked)
    take=lost&~guard
    out[take]=src[take]
    # Retain antialiasing on the ornament side of the shared edge.
    tip=other&side&~guard&dilate(take,2)
    tip&=np.abs(out.astype('int16')-base).max(2)<32
    out[tip]=src[tip]
    page.paste(Image.fromarray(out),q)


def strands(pic,page,a,blocked):
    """Use the original connected pigment on both sides of a protected ornament."""
    from api_typeset import color
    ink=color(a.get('ink') or '')
    edge=color(a.get('outline') or '')
    if not (a.get('auto_margin') and a.get('role')=='title' and a.get('guards')
            and ink and edge and min(edge)>145 and np.ptp(ink)>85):return
    x,y,r,b=a['box']
    h=b-y
    if not 26<=h<=180 or not 2.5*h<r-x<12*h:return
    q=window(pic,a['box'],round(h*.74))
    raw=np.asarray(pic.crop(q),dtype='int16')
    out=np.array(page.crop(q))
    guard=stencil(q,a['guards'])
    hold=stencil(q,blocked)
    if (guard&hold).any() or not guard.any():return
    # A stroke of coloured thread on a dark field has dark neighbours
    # on both sides. Keylines of the title have a light neighbour.
    target=raw[:,:,np.argmax(ink)]
    shade=raw.min(2)
    core=(target-shade>64)&(shade<53)&(target>75)
    pale=shade>103
    zone=~dilate(pale,2)
    local=dilate(guard,round(.95*h))
    secure=core&zone&local
    count,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(secure))
    for k in range(1,count):
        part=labels==k
        _,_,u,v,size=stats[k]
        if size<.35*h or min(u,v)>.7*h:continue
        if not (part&dilate(guard,max(3,h//7))).any():continue
        if max(u,v)<.26*h or size>.54*u*v and u<2.7*v:continue
        take=dilate(part,1)&~pale&~hold
        out[take]=raw[take]
    # Reconnect the two narrow suspension points above an inset when
    # a fine horizontal strand passes immediately above it.
    for l,t,u,v in a['guards']:
        width=u-l
        depth=v-t
        if width<1.45*depth or depth<8:continue
        l-=q[0]
        u-=q[0]
        t-=q[1]
        v-=q[1]
        if l<6 or u+6>out.shape[1] or t<depth or v>out.shape[0]:continue
        section=raw[t:v,l:u]
        if not (section.min(2)>210).any() or not (np.ptp(section,axis=2)>175).any():continue
        rows=np.flatnonzero(core[t-depth:t,l:u].mean(1)>.49)
        if not len(rows):continue
        anchor=t-depth+int(rows[-1])
        # Probe just outside the guard for thin contrasting posts that
        # lead from the strand to the inset. Wide letter stems are excluded.
        for start,sign in ((l,-1),(u-1,1)):
            positions=np.arange(start-2*sign,start+6*sign,sign)
            strip=raw[anchor:t+2,positions]
            weights=strip.min(2).astype(float)
            best=int(weights.mean(0).argmax())
            if weights[:,best].mean()<85:continue
            j=int(positions[best])
            yy,xx=np.ogrid[:out.shape[0],:out.shape[1]]
            reach=(yy>=anchor-1)&(yy<=t+depth*.22)&(abs(xx-j)<2)
            bridge=(yy>=t)&(yy<=t+depth*.35)&(abs(xx-start)<3)
            take=(reach|bridge)&(shade>70)&~hold
            out[take]=raw[take]
    page.paste(Image.fromarray(out),q)

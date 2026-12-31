"""Reconcile a proposed repair with the original strokes, before drawing text.

Work on a padded crop. A model's text box is a seed, never a cut line.
All sampling and pixel ownership decisions use the immutable source.
"""
import cv2 as cv
import numpy as np
from PIL import Image


def near(rgb,color,tol):
    return np.abs(rgb-color).max(2)<tol


def dilate(m,r):
    return cv.dilate(m.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2))>0


def window(pic,box,pad):
    x,y,u,v=box
    return max(0,x-pad),max(0,y-pad),min(pic.width,u+pad),min(pic.height,v+pad)


def stencil(q,boxes):
    l,t,r,b=q
    mask=np.zeros((b-t,r-l),bool)
    for x,y,u,v in boxes:
        if x<r and y<b and u>l and v>t:
            mask[max(y-t,0):v-t,max(x-l,0):u-l]=True
    return mask


def smooth(raw,anchors,base,sigma):
    # Normalized convolution. Pixels from a clipped letter or adjacent art
    # never contribute to the estimated background.
    wt=anchors.astype('float32')
    low=cv.GaussianBlur(wt,(0,0),sigma)
    rgb=cv.GaussianBlur(raw.astype('float32')*wt[:,:,None],(0,0),sigma)
    return np.uint8(np.clip((rgb+.008*np.array(base))/(low[:,:,None]+.008)+.5,0,255))


def outline(pic,page,a,blocked):
    """Reconstruct the backing within the letter silhouette, including its rim."""
    from api_typeset import color
    fx=a.get('fx') or {}
    if 'rim' not in fx or 'gradient' not in fx:return
    front,end,edge,base=map(color,[a['ink'],fx['gradient'][0],a.get('outline',''),fx['rim'][0]])
    if not all((front,end,edge,base)) or np.max(np.abs(np.subtract(front,base)))<74:return
    x,y,r,b=a['box']
    h=b-y
    if not 20<=h<=420 or r-x<1.7*h or (r-x)*h>1100000:return
    width=max(2,min(18,round(h*(a.get('rim') or 6)/100)))
    q=window(pic,a['box'],width*3+3)
    src=np.asarray(pic.crop(q),dtype='int16')
    dst=np.array(page.crop(q))
    anchors=near(src,base,26)
    inside=stencil(q,[a['box']])
    guard=stencil(q,blocked)
    if anchors.sum()<.03*inside.sum() or (near(dst.astype('int16'),base,35)&inside).sum()<.62*inside.sum():return
    # Segment the colour ramp by distance to the line segment in RGB.
    v=np.subtract(end,front).astype('float32')
    delta=src-front
    ratio=np.clip((delta@v)/max(v@v,1),0,1)
    fill=(np.abs(delta-ratio[:,:,None]*v).max(2)<53)&~anchors
    edge_mask=near(src,edge,56)&~anchors
    core=fill&inside&~guard&near(dst.astype('int16'),base,35)
    if core.sum()<.17*inside.sum():return
    if (edge_mask&dilate(core,width+2)).sum()<.04*inside.sum():return
    # Follow outlines only across a connected stroke, never across
    # the dark substrate or another saturated illustration.
    reach=(fill|edge_mask|near(src,edge,101))&~anchors&~guard
    m=core.copy()
    for _ in range(width+3):m=dilate(m,1)&reach
    # Reject neighbouring ornaments. A crossing rule with a colour outside
    # both the gradient and the keyline must remain pixel-identical.
    trim=(src.min(2)>135)&(np.ptp(src,axis=2)<96)
    m=dilate(m,1)&~guard&(fill|trim|anchors)
    outlier=~(fill|trim|anchors)
    # Protect unrelated saturated decoration by chromatic distance.
    rim_delta=np.subtract(edge,base)
    path=src-base
    error=np.abs(path-np.clip(path@rim_delta/max(rim_delta@rim_delta,1),0,1)[:,:,None]*rim_delta).max(2)
    outside=dilate((src.max(2)<75)|((error>95)&~fill&~anchors),width+1)&~inside
    m|=dilate(m,2)&(error<44)&~guard
    m &= ~outside
    mx=near(dst.astype('int16'),base,35)
    changes=inside&mx&outlier&~guard
    line=np.maximum(cv.morphologyEx(np.uint8(outlier),cv.MORPH_OPEN,np.ones((1,max(12,h)),np.uint8)),
                    cv.morphologyEx(np.uint8(outlier),cv.MORPH_OPEN,np.ones((max(12,h),1),np.uint8)))
    dst[changes&(line>0)]=src[changes&(line>0)]
    shade=np.median(src[anchors],axis=0)
    samples=near(src,shade,9)
    if samples.sum()<64:return
    new=smooth(src,samples,shade,max(4,width*1.8))
    # Exterior edits on the support must not turn a rectangular crop
    # into a plate. Keep already-restored strokes enclosed by the rim.
    dst[m]=new[m]
    # Where two neighbouring glyphs/icons share a white contour, assign
    # the contour to the nearest pigment, including the antialiased edge.
    decoration=(error>95)&~fill&(src.max(2)>160)&(np.ptp(src,axis=2)>65)
    icons=(error>65)&(src.max(2)>170)&(np.ptp(src,axis=2)>85)&~inside&~fill
    if decoration.any() or icons.any():
        dist=cv.distanceTransform(np.uint8(~decoration),cv.DIST_L2,5)
        lettering=cv.distanceTransform(np.uint8(~core),cv.DIST_L2,5)
        keep=(dist<width+1)&(dist<=lettering+.7)&~guard&~fill&~dilate(line>0,2)
        dst[keep]=src[keep]
        # A long rule on the adjacent panel must not clip the backing
        # of a separate coloured icon on this side of the rule.
        islands=cv.morphologyEx(np.uint8(icons),
                                cv.MORPH_OPEN,np.ones((5,5),np.uint8))
        if islands.any() and min(edge)>218:
            distance=cv.distanceTransform(1-islands,cv.DIST_L2,5)
            follow=(distance<=width+.6)&~guard
            follow&=(trim|decoration)&~fill&~dilate(src.max(2)<65,1)
            dst[follow]=src[follow]
    page.paste(Image.fromarray(dst),q)
    a['outline_pixels']=int(m.sum())


def field(src,usable,step):
    """Estimate slow paper variation from robust local colour samples."""
    h,w=usable.shape
    dy,dx=(-h)%step,(-w)%step
    # Non-overlapping cells prevent individual letters from weighting the fit.
    pixels=np.pad(src,((0,dy),(0,dx),(0,0)),constant_values=0)
    valid=np.pad(usable,((0,dy),(0,dx)))
    def blocks(arr):
        return arr.reshape((h+dy)//step,step,(w+dx)//step,step,-1).transpose(0,2,1,3,4).reshape((h+dy)//step,(w+dx)//step,step*step,-1)
    cells=blocks(pixels)
    known=blocks(valid)[:,:,:,0]
    count=known.sum(2)
    idx=(known.shape[2]-1-np.int32(count*.42))[:,:,None,None]
    samples=np.take_along_axis(np.sort(cells*known[:,:,:,None],axis=2),idx,axis=2)[:,:,0]
    sure=count>=max(5,.14*step*step)
    if not sure.any():return
    _,labels=cv.distanceTransformWithLabels(np.uint8(~sure),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
    lookup=np.zeros((int(labels.max())+1,3),np.float32)
    lookup[labels[sure]]=samples[sure]
    grid=lookup[labels]
    grid=cv.medianBlur(grid,3)
    return np.uint8(np.clip(cv.resize(grid,(w+dx,h+dy),interpolation=cv.INTER_LINEAR)[:h,:w]+.5,0,255))


def paper(pic,page,a,blocked):
    from api_typeset import color
    x,y,r,b=a['box']
    w,h=r-x,b-y
    ink=color(a.get('ink',''))
    if not ink or max(ink)>130 or a.get('outline') or a.get('angle'):return
    vertical=a.get('_pen') and a.get('vertical')
    if not vertical and a.get('role')!='caption':return
    if min(w,h)<9 or w*h>230000:return
    radius=min(16,max(4,round(min(w,h)*.34)))
    q=window(pic,a['box'],radius+3)
    src=np.asarray(pic.crop(q),dtype='int16')
    dst=np.array(page.crop(q))
    inside=stencil(q,[a['box']])
    blocked=stencil(q,blocked)
    pixels=src[inside]
    tone=np.percentile(pixels,72,axis=0)
    if min(tone)<195 or np.ptp(tone)>65:return
    paper=near(src,tone,15)
    if (src[inside].min(1)>199).mean()<.28:return
    changed=np.abs(src-dst).max(2)>8
    dark=(np.max(src,axis=2)<min(tone)-43)&(np.ptp(src,axis=2)<48)
    seed=inside&changed&dark
    if seed.sum()<.015*inside.sum():return
    # Components crossing a loose crop are accepted by area and proximity.
    # Exclude strokes continuing into drawings and closed panel boundaries.
    n,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(dark))
    u,v,ww,hh,k=stats.T
    size=max(12,min(w,h))
    eligible=(ww<=size*1.3)&(hh<=size*1.7)&(k<.58*size**2)
    eligible&=(u>0)&(v>0)&(u+ww<src.shape[1])&(v+hh<src.shape[0])
    hit=np.bincount(labels[inside],minlength=n)
    around=np.bincount(labels[dilate(seed,radius)],minlength=n)
    eligible&=((hit>=.44*k)|((hit>0)&(around>=.48*k)))&(k>=2)
    eligible[0]=False
    owned=eligible[labels]
    extra=dilate(owned,2)&~blocked
    # Smooth only on confirmed paper. Keep new strokes away from
    # non-neutral paint, unclaimed neighbouring text and frame lines.
    extra &= ~dilate(dark&~owned&~changed,1)
    extra &= (np.ptp(src,axis=2)<52)|paper
    edits=extra&~paper
    if not edits.any() and not changed.any():return
    clean=(src.min(2)>199)&(np.ptp(src,axis=2)<70)&near(src,tone,58)
    clean&=np.ptp(src-tone,axis=2)<45
    new=field(src,clean,min(15,max(6,size//3)))
    if new is None:return
    edits |= changed&~blocked&~clean&near(dst.astype('int16'),tone,52)&dilate(inside,3)
    edits &= (dst.min(2)>174)|extra
    dst[edits]=new[edits]
    # Restore unprinted paper on both sides of the actual mask. A
    # repaired strip must not export a white halo onto a tinted margin.
    background=changed&~blocked&~edits&(src.min(2)>190)&~dilate(dark,2)
    dst[background]=src[background]
    if vertical:
        close=dilate(owned,3)&~blocked&clean
        flat=np.abs(src-new.astype('int16')).max(2)<32
        dst[close&flat]=new[close&flat]
    if not vertical and a.get('surface')=='plain' and w>6*h:
        # On flat caption stock avoid copying JPEG freckles through the ink.
        samples=src[inside&clean]
        if len(samples)>.19*w*h:
            base=np.median(samples,axis=0)
            if (np.abs(samples-base).max(1)<9).mean()>.68:
                refine=dilate(seed,4)&~blocked&near(dst.astype('int16'),base,40)
                if np.ptp(base)>20:
                    refine|=inside&~blocked&near(dst.astype('int16'),base,24)
                dst[refine]=base
    page.paste(Image.fromarray(dst),q)
    a['paper_pixels']=int(edits.sum())


def stripes(pic,page,a,blocked):
    """Fit the background in the direction of least colour variation."""
    from api_typeset import color
    ink=color(a.get('ink',''))
    if not ink or a.get('outline') or np.ptp(ink)<80:return
    x,y,r,b=a['box']
    if not 10<=min(b-y,r-x)<=170 or max(b-y,r-x)>420:return
    q=window(pic,a['box'],min(54,max(14,min(b-y,r-x))))
    raw=np.asarray(pic.crop(q),dtype='int16')
    dst=np.array(page.crop(q))
    inside=stencil(q,[a['box']])
    # Known pixels exclude all lettering, including adjacent lines sharing the field.
    strong=near(raw,ink,86)
    focus=strong&inside
    if focus.sum()<.03*inside.sum():return
    bright=(raw.min(2)>187)&(np.ptp(raw,axis=2)<58)
    # Do not learn from paper or highlights beyond the panel border.
    n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(bright|strong))
    overlap=np.bincount(ids[inside&bright],minlength=n)
    if not overlap.any():return
    field=ids==overlap.argmax()
    known=field&bright&~dilate(strong,2)
    if known.sum()<.24*bright.size:return
    channel=int(np.ptp(np.percentile(raw[known],[10,98],axis=0),axis=0).argmax())
    yy,xx=np.nonzero(known)
    values=raw[known].astype('float32')
    measured=values[:,channel]
    variance=measured.var()
    if variance<18:return
    def line(angle,x,y):
        rad=np.radians(angle)
        return np.rint(x*np.cos(rad)+y*np.sin(rad)).astype('int32')+raw.shape[1]+1
    best=None
    for angle in range(0,180,2):
        bins=line(angle,xx,yy)
        n=np.bincount(bins)
        sums=np.bincount(bins,weights=measured)
        pred=(sums/np.maximum(n,1))[bins]
        err=np.mean((pred-measured)**2)
        if not best or err<best[0]:best=err,angle
    if best[0]>.32*variance:return
    bins=line(best[1],xx,yy)
    count=np.bincount(bins)
    anchors=np.flatnonzero(count>=5)
    if len(anchors)<10:return
    eligible=(dilate(focus,5)|(inside&bright))&(bright|near(raw,ink,185)|near(dst.astype('int16'),[232]*3,45))
    eligible&=~stencil(q,blocked)&dilate(field,1)
    v,u=np.nonzero(eligible)
    ix=line(best[1],u,v)
    for j in range(3):
        mean=np.bincount(bins,weights=values[:,j])/np.maximum(1,count)
        dst[v,u,j]=np.rint(np.interp(ix,anchors,mean[anchors]))
    page.paste(Image.fromarray(dst),q)
    a['stripe_angle']=best[1]


def emphasis_edge(pic,page,a,blocked):
    """Follow a fading ink-to-paper transition only from erased emphasis."""
    if not a.get('emphasis'):return
    q=window(pic,a['box'],3)
    raw=np.asarray(pic.crop(q),dtype='int16')
    dst=np.array(page.crop(q))
    white=(raw.min(2)>245)&(np.ptp(raw,axis=2)<6)
    if white.mean()<.55:return
    paper=np.median(raw[white],axis=0)
    possible=(dst.min(2)>165)&(np.ptp(dst,axis=2)>6)
    possible &= ~dilate(dst.min(2)<160,2)&~stencil(q,blocked)
    changed=np.zeros_like(possible)
    for _,color in a['emphasis']:
        if not isinstance(color,str) or len(color)!=7:continue
        try:ink=np.array(list(bytes.fromhex(color[1:])),dtype=float)
        except ValueError:continue
        if ink.size!=3 or np.ptp(ink)<80:continue
        core=near(raw,ink,54)&near(dst,paper,12)
        # Inpainting can smear a source colour onto previously white paper.
        paper_side=near(raw,paper,12)|near(raw,ink,76)
        bleed=paper_side&stencil(q,[a['box']])&dilate(core,max(3,min(14,round((a.get('em') or 18)*.54))))
        y,x=np.where(possible&(dilate(core,2)|bleed))
        tone=paper-ink
        alpha=(paper-dst[y,x])@tone/(tone@tone)
        error=np.abs(paper-dst[y,x]-alpha[:,None]*tone).max(1)
        changed[y,x]|=(error<8)&(alpha>0)&(alpha<.45)
    if changed.any():
        dst[changed]=paper
        page.paste(Image.fromarray(dst),q)
        a['tint_pixels']=int(changed.sum())


def connected_art(pic,page,a,blocked):
    # Black line art can protrude into a white balloon. Only restore
    # components connected to substantial linework beyond the OCR strip.
    x,y,u,v=a['box']
    em=a.get('em') or 18
    if not 9<=em<=75 or (u-x)*(v-y)>250000:return
    pad=max(16,round(2.2*em))
    q=window(pic,a['box'],pad)
    raw=np.asarray(pic.crop(q),dtype='int16')
    dst=np.array(page.crop(q))
    inside=stencil(q,[a['box']])
    if (raw[inside].min(1)>230).mean()<.48:return
    black=(raw.max(2)<145)&(np.ptp(raw,axis=2)<40)
    wiped=black&(dst.max(2)>211)
    if not wiped.any():return
    n,ids,st,_=cv.connectedComponentsWithStats(np.uint8(black))
    mass=st[:,4]
    outer=np.bincount(ids[~inside],minlength=n)
    lost=np.bincount(ids[wiped],minlength=n)
    attached=(mass>em*6)&(outer>.64*mass)&(lost>0)&(lost<.21*mass)
    if v-y<=1.3*(u-x):
        # A broad bounding box may cross a curved balloon edge at a corner.
        attached&=(mass>14*em)&(outer>.82*mass)&(lost<.10*mass)
    attached[0]=False
    if not attached.any():return
    edge=cv.distanceTransform(np.uint8(inside),cv.DIST_L2,5)
    affected=wiped&attached[ids]&dilate(inside,max(2,round(.43*em)))
    if not affected.any():return
    if np.max(edge[affected])>.68*em:return
    restore=dilate(affected,1)&~stencil(q,blocked)
    dst[restore]=raw[restore]
    page.paste(Image.fromarray(dst),q)
    a['linework_pixels']=int(restore.sum())


def ornament(pic,page,row,block,others):
    """A protection box can end halfway through an enclosed coloured drawing."""
    x,y,r,b=block
    side=max(r-x,b-y)
    if not row.get('_pen') or not row.get('auto_margin') or not 8<=side<=180:return
    q=window(pic,block,side)
    src=np.asarray(pic.crop(q))
    binary=np.uint8((src.min(2)<157)|(np.ptp(src,axis=2)>60))
    contours=cv.findContours(binary,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    gate=stencil(q,[block])
    for contour in contours:
        l,t,w,h=cv.boundingRect(contour)
        if l==0 or t==0 or l+w>=src.shape[1] or t+h>=src.shape[0]:continue
        if not .48<w/h<2.1 or max(w,h)>1.75*side:continue
        if cv.contourArea(contour)<.43*w*h:continue
        obj=cv.drawContours(np.zeros_like(binary),[contour],-1,1,-1)>0
        if (obj&gate).sum()<max(.29*gate.sum(),.36*obj.sum()):continue
        if (np.ptp(src[obj],axis=1)>55).mean()<.08:continue
        shape=dilate(obj,1)&~stencil(q,others)
        if (shape&~gate).any():
            page.paste(pic.crop(q),q,Image.fromarray(np.uint8(shape)*255))
            row['ornament_pixels']=int((shape&~gate).sum())


def reconcile(pic,page,rows,protected,issues):
    from api_typeset import preserve
    import backing_repair
    bank=sum(bool(a.get('_pen') and a.get('vertical')) for a in rows)>=3
    fixed=list(protected)+[q for a in rows for q in a.get('guards',[])]
    for i,a in enumerate(rows):
        for key in ('outline_pixels','paper_pixels','linework_pixels','stripe_angle','ornament_pixels','tint_pixels'):a.pop(key,None)
        if i in issues or not a.get('auto_margin') or preserve(a):continue
        blocked=fixed+[z['box'] for z in rows if z is not a]
        if a.get('role') in ('title','logo'):outline(pic,page,a,blocked)
        if a.get('role')=='dialogue' and a.get('surface')=='plain':
            connected_art(pic,page,a,blocked)
            emphasis_edge(pic,page,a,blocked)
        if a.get('surface')=='pattern':
            neighbours=[z['box'] for z in rows if z is not a and not (
                z.get('auto_margin') and z.get('surface')=='pattern' and z.get('ink')==a.get('ink')
                and z.get('style_group')==a.get('style_group') and not preserve(z))]
            stripes(pic,page,a,fixed+neighbours)
        if bank:paper(pic,page,a,blocked)
        a.pop('_bridged',None)
        backing_repair.bridge_balloon(pic,page,a,blocked)
        backing_repair.open_ring(pic,page,a,blocked)
        backing_repair.keyline(pic,page,a,blocked)
    backing_repair.fibre(pic,page,[a for i,a in enumerate(rows) if i not in issues and not preserve(a)],fixed)
    for i,a in enumerate(rows):
        if i in issues or preserve(a):continue
        for box in a.get('guards',[]):
            ornament(pic,page,a,box,[z['box'] for z in rows if z is not a])

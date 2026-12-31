"""Restore adjoining display lettering before fitting any replacement glyphs."""
import re
import cv2 as cv
import numpy as np
from PIL import Image
import letter_pass
from paper_layout import Patch
from source_map import common, union


def ink(value):
    if re.fullmatch('#[a-fA-F0-9]{6}',value):
        return tuple(bytes.fromhex(value[1:]))


def grow(mask,r):
    return cv.dilate(np.uint8(mask),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2))>0


def supported(tile,color,margin):
    return np.abs(tile.astype(np.int16)-color).max(2)<margin


def restore(pic,box,holes,texture):
    # Use context around the combined mask so that one text row doesn't
    # provide source pixels for the row next to it.
    x,y,r,b=box
    pad=min(96,max(16,(b-y)//2))
    l,t=max(0,x-pad),max(0,y-pad)
    tile=np.asarray(pic.crop((l,t,min(pic.width,r+pad),min(pic.height,b+pad))))
    window=np.s_[y-t:b-t,x-l:r-l]
    mask=np.zeros(tile.shape[:2],np.uint8)
    mask[window]=np.uint8(holes)*255
    import repair_candidates
    candidates=list(repair_candidates.fills(tile,mask>0))
    neural=False
    if texture is not None and texture.remaining and max(tile.shape[:2])<850:
        import pc_specs,surface
        if not pc_specs.advice('restore',pc_specs.machine()):
            texture.remaining-=1
            try:
                proposal=surface.neural(tile,mask)
                if proposal.shape==tile.shape:
                    candidate=tile.copy()
                    candidate[mask>0]=proposal[mask>0]
                    candidates.append(candidate)
                    neural=True
            except Exception:
                texture.remaining=0
    # Large missing portions require long-range context. Avoid the
    # straight boundaries produced by diffusion through a dense wordmark.
    base=(candidates[-1] if holes.mean()>.42 and neural
          else repair_candidates.choose(tile,mask>0,candidates))
    result=tile[window].copy()
    result[holes]=base[window][holes]
    return Image.fromarray(result)


def rebuild_trim(raw,tile,holes,mask):
    h,w=mask.shape
    band=max(3,h//8)
    if w<1.4*h or band<7:return
    src=raw[-band:][::-1]
    detail=np.abs(cv.Laplacian(cv.cvtColor(src,cv.COLOR_RGB2GRAY),cv.CV_32F))
    valid=(np.ptp(src,axis=2)<30)&(src.mean(2)>75)&(detail>31)&~mask[-band:][::-1]
    cols=valid.sum(0)>.47*band
    if cols.mean()<.21:return
    xx=np.flatnonzero(cols)
    if len(xx)<8:return
    # Require a matching fragment of trim on the damaged side.
    anchor=raw[:band]
    edge=np.abs(cv.Laplacian(cv.cvtColor(anchor,cv.COLOR_RGB2GRAY),cv.CV_32F))
    # Infer the missing edge using fine neutral texture on the source side.
    # A large erasure can cover almost the entire decorative strip.
    neutral=(np.ptp(anchor,axis=2)<27)&(anchor.mean(2)>90)
    evidence=(edge>32)&neutral
    points=np.flatnonzero(evidence.sum(0)>=3)
    if len(points)<w*.15 or np.ptp(points)<w*.45:return
    offsets=np.array([np.median(np.flatnonzero(evidence[:,i])) for i in points])
    yi=np.interp(np.arange(w),points,offsets)
    yi=cv.GaussianBlur(yi[None,:],(25,1),5)[0]
    # Preserve the horizontal phase of the lace rather than concatenating
    # unrelated high-contrast columns. Fill invalid spans from a clean run.
    ok=(~mask[-band:][::-1]).all(0)&((np.ptp(src,axis=2)<43).mean(0)>.75)&(valid.sum(0)>=2)
    # A single dark seam in the sampled strip repeats across the entire repair.
    # Disallow donor columns whose middle is dominated by solid backing.
    middle=src[band//5:band-band//5].mean(2)
    reliable=ok&(np.mean(middle<75,axis=0)<.24)&(np.mean(middle,axis=0)>112)
    if reliable.sum()>=max(10,band):ok=reliable
    runs=np.flatnonzero(np.diff(np.r_[0,ok.astype(np.int8),0])).reshape(-1,2)
    longest=max(runs,key=lambda p:p[1]-p[0],default=(0,0))
    start,stop=longest
    if stop-start>=max(10,band):
        step=stop-start-1
        donor_index=stop-1-np.abs((np.arange(w)-start)%(step*2)-step)
        copy=src[:,donor_index]
    else:
        good=xx[(middle[:,xx]<75).mean(0)<.24]
        if len(good)>=10:xx=good
        copy=src[:,xx[np.arange(w)%len(xx)]]
    out=np.array(tile)
    # Recover dark stock only if visible neutral stock borders the hole.
    gray=raw.mean(2)
    stock=(gray<62)&(np.ptp(raw,axis=2)<20)&~mask
    if stock.mean()<.025:return
    rows=np.arange(h)[:,None]
    donor=np.median(raw[stock],axis=0)
    boundary=yi+.46*band
    field=np.clip((rows-boundary+.35*band)/(.38*band),0,1)*np.clip((h*.48-rows)/(.17*h),0,1)
    # Keep legitimate saturated crossing lines on the panel.
    low_chroma=np.clip((64.-np.ptp(out,axis=2))/30,0,1)
    light=np.clip((out.mean(2)-47)/25,0,1)
    interior=cv.GaussianBlur(np.float32(mask),(7,7),1.5)
    strength=field*mask*interior*np.maximum(low_chroma,light)
    # Stop pale and gold type from bleeding through just below the trim.
    amber=(out[:,:,0].astype(float)-out[:,:,2]>18)&(out.mean(2)>70)
    seam=mask&(rows>=yi+.35*band)&(rows<=yi+band)&amber
    strength[seam]=np.maximum(strength[seam],.93)
    # Retain the diagonal outside silhouette even where the initial mask grew beyond it.
    left=np.argmax((gray<78)|(np.ptp(raw,axis=2)<24),axis=1)
    limits=np.minimum(left[:,None],.06*w)
    outside=(np.arange(w)<limits)&(gray>137)&(rows<h*.50)
    strength[outside]=0
    out[outside]=raw[outside]
    out=np.uint8(out*(1-strength[:,:,None])+donor*strength[:,:,None])
    y,x=np.nonzero(mask & ~outside & (rows<yi+band*.85))
    if not len(y):return
    row=np.clip(np.rint(y-yi[x]+band/2).astype(int),0,band-1)
    weight=np.clip((.70-abs(y-yi[x])/band)*3,0,1)[:,None]
    out[y,x]=weight*copy[row,x]+(1-weight)*out[y,x]
    tile.paste(Image.fromarray(out))
def metallic(pic,regions,protect,render,available,texture):
    for i,j in zip(available,available[1:]):
        a,b=regions[i],regions[j]
        if a['role']!='title' or b['role']!='title':
            continue
        q,z=a['box'],b['box']
        x,y,r,v=q
        l,t,s,d=z
        h=v-y
        if not (22<h<148 and 2.8*h<r-x<10*h and .5*h<d-t<1.6*h and
                -.32*h<t-v<.4*h and min(s,r)-max(l,x)>.65*min(s-l,r-x)):
            continue
        colors=[ink(a['ink']),ink(a['outline']),ink(b['ink']),ink(b['outline'])]
        if not all(colors) or min(colors[2])>95 or np.ptp(colors[2])<90:
            continue
        gold,dark=sorted(colors[:2],key=sum,reverse=True)
        if min(gold)<128 or max(dark)>90 or min(colors[3])<120 or np.ptp(gold)<18:
            continue
        rect=union([q,z])
        if any(common(rect,p) for p in protect):
            continue
        left,top,right,bottom=rect
        rect=(max(0,left-4),max(0,top-5),min(pic.width,right+4),min(pic.height,bottom+5))
        if any(common(rect,p) for p in protect):
            continue
        xx,yy,_,_=rect
        raw=np.asarray(pic.crop(rect))
        holes=np.zeros(raw.shape[:2],bool)
        layers=[]
        for k,(u,f,g,o) in enumerate((q,z)):
            crop=np.asarray(pic.crop((u,f,g,o)))
            pale=supported(crop,gold if k==0 else colors[3],64)
            outline=supported(crop,dark if k==0 else colors[2],65)
            if pale.mean()<.075 or outline.mean()<.06:
                break
            body=pale&grow(outline,4)
            body |= grow(body,4)&outline
            body=cv.morphologyEx(np.uint8(body),cv.MORPH_CLOSE,np.ones((7,7),np.uint8))>0
            if body.mean()<.19:
                break
            holes[f-yy:o-yy,u-xx:g-xx]|=body
            style=dict((a,b)[k],align='center',single_line=True,weight=9,spacing='tight')
            style['rim']=max(5,min(8,style.get('rim',0)))
            if not k:
                # Keep measured high-contrast lettering on the dark stock. A dark
                # gradient intended for the rim must not replace the light fill.
                fx={name:v for name,v in style.get('fx',{}).items() if name not in ('gradient','rim')}
                style.update(ink='#%02X%02X%02X'%gold,outline='#%02X%02X%02X'%dark,fx=fx)
            try:
                layer=render(style,g-u-4,o-f-4)
                if layer.height<(o-f)*.72:
                    # Compare slightly condensed display faces at the same line width.
                    larger=render(style,round(1.19*(g-u-4)),o-f-4)
                    if larger.height>layer.height:
                        layer=larger.resize((min(g-u-4,larger.width),larger.height),Image.Resampling.LANCZOS)
            except (ValueError,OSError,cv.error):
                break
            # Reserve headroom for a badge overlapping the upper edge.
            start=max([f]+[p[3]+1 for p in style.get('guards',[])
                          if p[1]<f+.25*(o-f) and f<p[3]<f+.45*(o-f)
                          and p[0]<g and p[2]>u])
            if layer.height>o-start:
                layer=layer.resize((layer.width,o-start),Image.Resampling.LANCZOS)
            elif layer.height<.86*(o-start) and layer.width>.88*(g-u):
                layer=layer.resize((layer.width,min(round((o-start)*.87),round(layer.height*1.12))),
                                   Image.Resampling.LANCZOS)
            layers.append((layer,((u+g-layer.width)//2-xx,(start+o-layer.height)//2-yy)))
        if len(layers)!=2:
            continue
        mask=grow(holes,max(3,round(h*.08)))
        if mask.mean()>.87:
            continue
        tile=restore(pic,rect,mask,texture)
        # If a textured trim survives on the opposite long edge, align
        # its local samples along the missing edge of the same substrate.
        rebuild_trim(raw,tile,holes,mask)
        for layer,at in layers:
            letter_pass.place(render,tile,layer,at)
        yield Patch([i,j],rect,None,tile)


def plan(pic,regions,protect,render,claimed,texture):
    if sum(4<=abs(a.get('angle',0))<=38 and a.get('role')=='text' for a in regions)>=3:
        for i,a in enumerate(regions):
            if i in claimed:
                continue
            try:
                result=wash(pic,a,render,texture,protect,regions)
            except (ValueError,OSError,cv.error):
                continue
            if result:
                q,tile=result
                yield Patch([i],q,None,tile)
    available=[i for i,a in enumerate(regions) if i not in claimed and a.get('auto_margin')
               and not a.get('vertical') and not a.get('angle') and a.get('role') in ('text','title','logo')
               and re.search('[가-힣]',a['ko']) and a.get('outline')]
    taken=set()
    for patch in metallic(pic,regions,protect,render,available,texture):
        if not taken.intersection(patch.members):
            taken.update(patch.members)
            yield patch
    for i in available:
        if i in taken:
            continue
        a=regions[i]
        q=a['box']
        if any(common(q,p) for p in protect):
            continue
        try:
            isolated=badge_context(pic,a,protect+[z['box'] for z in regions if z is not a])
            if isolated:
                rect,style=isolated
                tile=medallion(pic,style,render)
                if tile:
                    yield Patch([i],rect,None,tile)
                    continue
            tile=medallion(pic,a,render) or reverse_face(pic,a,render) or block_face(pic,a,render)
        except (ValueError,OSError,cv.error):
            continue
        if tile:
            yield Patch([i],q,None,tile)


def badge_context(pic,a,guards):
    """Recover a two-tone backing when the returned box includes only a white glyph."""
    face,edge=ink(a['ink']),ink(a['outline'])
    l,t,r,b=a['box']
    w,h=r-l,b-t
    if (not face or not edge or min(face)<218 or np.ptp(edge)<60 or min(edge)>110
        or len(a['ko'])>2 or not 22<=min(h,w)<=170 or not .65<w/h<1.52):return
    pad=max(7,round(.27*min(w,h)))
    rect=max(0,l-pad),max(0,t-pad),min(pic.width,r+pad),min(pic.height,b+pad)
    if any(common(rect,q) for q in guards):return
    raw=np.asarray(pic.crop(rect))
    # Require a consistent colored band beyond the outline, not white paper.
    ring=np.ones(raw.shape[:2],bool)
    ring[t-rect[1]:b-rect[1],l-rect[0]:r-rect[0]]=False
    field=ring&(np.ptp(raw,axis=2)>45)&(raw.max(2)>210)&~supported(raw,edge,47)
    if field.sum()<.35*ring.sum():return
    base=np.median(raw[field],axis=0)
    if min(base)<80 or supported(raw,base,32)[field].mean()<.76:return
    return rect,dict(a,box=rect,ink='#%02x%02x%02x'%tuple(map(int,base)))


def medallion(pic,a,render):
    """A single pale glyph inside a chromatic badge can be mistaken for its rim."""
    l,t,r,b=a['box']
    w,h=r-l,b-t
    face,edge=ink(a['ink']),ink(a['outline'])
    if edge and min(edge)>210 and a.get('fx',{}).get('rim'):
        edge=ink(a['fx']['rim'][0]) or edge
    if not face or not edge or min(face)<74 or np.ptp(face)<40 or min(edge)>112:
        return
    if h<=0 or not .62<w/h<1.55 or not 30<=w<=260 or len(a['ko'])>2:
        return
    raw=np.asarray(pic.crop(a['box']))
    white=np.uint8(raw.min(2)>211)
    _,labels,st,_=cv.connectedComponentsWithStats(white)
    selected=[]
    for j,(x,y,u,v,count) in enumerate(st[1:].tolist(),1):
        if (count>.09*w*h and .35*w<x+u/2<.65*w and .33*h<y+v/2<.67*h
                and x>2 and y>2 and x+u<w-2 and y+v<h-2):
            selected.append(j)
    if len(selected)!=1:
        return
    j=selected[0]
    x,y,u,v,_=st[j]
    body=labels==j
    radius=max(4,round(.13*min(u,v)))
    keyline=grow(body,radius)&supported(raw,edge,62)
    if keyline.sum()<body.sum()*.2:
        return
    behind=supported(raw,face,38)&~body&~keyline
    if behind.mean()<.15:
        return
    base=np.median(raw[behind],axis=0)
    out=raw.copy()
    mask=grow(keyline|body,1)
    out[mask]=base
    tile=Image.fromarray(out)
    style=dict(a,ink='#FFFFFF',outline='#%02x%02x%02x'%edge,fx={},align='center',single_line=True)
    layer=render(style,u+4,v+4)
    letter_pass.place(render,tile,layer,((2*x+u-layer.width)//2,(2*y+v-layer.height)//2))
    return tile


def reverse_face(pic,a,render):
    """White gradient type enclosed by a continuous colored shadow."""
    l,t,r,b=a['box']
    w,h=r-l,b-t
    face,edge=ink(a['ink']),ink(a['outline'])
    if not face or not edge or min(face)<217 or np.ptp(edge)<74 or max(edge)>193:
        return
    if not 5*h<w or not 17<=h<=135:
        return
    raw=np.asarray(pic.crop(a['box']))
    stock=supported(raw,edge,52)
    if stock.mean()<.22:
        return
    closed=cv.morphologyEx(np.uint8(stock),cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours=cv.findContours(closed,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return
    shape=max(contours,key=cv.contourArea)
    x,y,u,v=cv.boundingRect(shape)
    if u<.74*w:
        return
    core=cv.drawContours(np.zeros_like(closed),[shape],-1,1,-1)>0
    if (core&(raw.min(2)>152)).mean()<.095:
        return
    base=np.median(raw[stock],axis=0)
    out=raw.copy()
    # A clipped keyline is open at the crop edge. Bridge its two
    # sides along the same column, without filling the outside border.
    rows=np.arange(h)[:,None]
    spans=(rows>=core.argmax(0))&(rows<h-core[::-1].argmax(0))&core.any(0)
    # Require support below and on both sides for open tops.
    hits=cv.dilate(np.uint8(core),np.ones((1,max(3,h//2)),np.uint8))>0
    inner=(rows>=hits.argmax(0))&(rows<h-hits[::-1].argmax(0))&hits.any(0)
    bridge=(inner|spans)&(raw.min(2)>95)&(np.arange(w)>=x+3)&(np.arange(w)<x+u-3)
    wipe=core|bridge|((raw.min(2)>76)&grow(core|bridge,1))
    # Keep the outer keyline of the substrate when the crop grazes it.
    top=hits.argmax(0)
    bottom=h-hits[::-1].argmax(0)
    wipe&=(rows>=top)&(rows<bottom)&hits.any(0)
    # Reconstruct from surviving pixels of the colored keyline. A clipped
    # outline must not bleed into the frame or form a rectangular plate.
    stock&=supported(raw,base,14)
    holes=wipe&~stock
    if stock.any() and holes.any():
        _,labels=cv.distanceTransformWithLabels(np.uint8(~stock),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
        sample=np.zeros((int(labels.max())+1,3),np.uint8)
        sample[labels[stock]]=raw[stock]
        inferred=sample[labels]
        silhouette=cv.morphologyEx(np.uint8(stock),cv.MORPH_CLOSE,np.ones((7,5),np.uint8))>0
        holes&=(silhouette|core|spans|grow(core,3))
        out[holes]=cv.GaussianBlur(inferred,(5,5),1.2)[holes]
    # Remove clipped tips only where a bright remnant is backed on two
    # sides by the measured outline. Retain its external white keyline.
    bright=out.min(2)>160
    support=supported(out,base,39)
    sides=cv.filter2D(np.float32(support),-1,np.ones((3,7),np.float32))
    tips=bright&(sides>7)&grow(holes,2)&(rows>0)&(rows<h-1)
    # Only remove highlights enclosed by the stock. Preserve the outside border.
    count,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(bright))
    l,t,ww,hh,p=stats.T
    tips&=((l>0)&(t>0)&(l+ww<w)&(t+hh<h))[ids]
    out[tips]=base.astype(np.uint8)
    tile=Image.fromarray(out)
    style=dict(a,align='center',single_line=True)
    if 'rim' in a.get('fx',{}) and min(face)>215:
        style['fx']={k:v for k,v in a['fx'].items() if k!='rim'}
    style['rim']=min(9,style.get('rim',0))
    style['fx']={k:v for k,v in style.get('fx',{}).items() if k!='curve' or abs(v[1])<14}
    layer=render(style,u-4,max(8,v-2))
    if layer.width<.80*u and a.get('face')!='pen':
        wider=render(dict(style,spacing='loose'),u-4,max(8,v-2))
        if wider.width>layer.width:layer=wider
    # Preserve the measured span of a tightly packed headline. Scale the
    # complete glyph layer, including its outline, without clipping the ends.
    if .68*u<layer.width<.93*u and layer.height>.7*v and style.get('role')=='title':
        layer=layer.resize((min(round(.95*u),round(layer.width*1.15)),layer.height),
                           Image.Resampling.LANCZOS)
    letter_pass.place(render,tile,layer,((2*x+u-layer.width)//2,(2*y+v-layer.height)//2))
    return tile


def close_keyline(layer,edge,radius):
    """Cover gaps around disconnected colour strokes, without closing counters."""
    if radius<2 or layer.mode!='RGBA':return layer
    pix=np.asarray(layer)
    opaque=pix[:,:,3]>180
    interior=opaque&(np.ptp(pix[:,:,:3],axis=2)>68)
    if not interior.any() or (opaque&~interior).sum()<.14*interior.sum():return layer
    dist=cv.distanceTransform(np.uint8(~interior),cv.DIST_L2,5)
    # Enclosed narrow counters retain their original alpha.
    _,cc=cv.connectedComponents(np.uint8(~opaque))
    exterior=np.unique(np.r_[cc[0],cc[-1],cc[:,0],cc[:,-1]])
    gap=~opaque&np.isin(cc,exterior)&(dist<=radius+.5)
    if not gap.any() or gap.sum()>.21*interior.sum():return layer
    under=np.zeros_like(pix)
    fringe=gap|(grow(gap,1)&(pix[:,:,3]>0)&(pix[:,:,3]<255)&(dist<radius))
    under[fringe,:3]=edge
    under[fringe,3]=np.uint8(255*np.clip(radius+.5-dist[fringe],0,1))
    return Image.alpha_composite(Image.fromarray(under),layer)


def block_face(pic,a,render):
    """Stop at the bright outer keyline, keeping adjoining decoration."""
    l,t,r,b=a['box']
    w,h=r-l,b-t
    face,edge=ink(a['ink']),ink(a['outline'])
    if not face or not edge or min(edge)<215 or np.ptp(face)<80 or not 2*w>5*h or h<36:
        return
    raw=np.asarray(pic.crop(a['box']))
    core=supported(raw,face,67)
    gradient=a.get('fx',{}).get('gradient')
    if gradient:
        end=ink(gradient[0])
        if end:
            core|=supported(raw,end,64)&grow(core,max(7,h//2))
            core&=np.ptp(raw,axis=2)>38
    dark=(np.ptp(raw,axis=2)>64)&(raw.max(2)<182)&~grow(core,2)
    rim=a.get('fx',{}).get('rim')
    shade=ink(rim[0]) if rim and gradient else None
    verified=False
    if shade and np.ptp(shade)>48:
        # A tight crop may exclude most of the backing. Require matching
        # color in multiple independent sections before using sparse samples.
        evidence=dark&supported(raw,shade,32)
        verified=(evidence.sum()>=max(32,.009*core.size)
                  and sum(part.sum()>8 for part in np.array_split(evidence,5,axis=1))>=3)
        if verified:dark=evidence
    if not .18<core.mean()<(.86 if verified else .74):return
    if dark.mean()<.025 and not verified:return
    base=np.median(raw[dark],axis=0)
    if (np.abs(raw[dark]-base).max(1)<34).mean()<.8:
        return
    white=(raw.min(2)>172)&(np.ptp(raw,axis=2)<70)
    body=(core|supported(raw,face,102))&grow(core,6)
    mask=body|(grow(body,max(5,round(h*.092)))&white)
    mask=grow(mask,1)&(raw.max(2)>146)
    _,ids,st,_=cv.connectedComponentsWithStats(np.uint8(mask))
    keep=(np.bincount(ids[core],minlength=len(st))>=.02*h*h)
    keep[0]=False
    mask=keep[ids]
    if gradient:
        # Follow the full color ramp at clipped lower/upper edges.
        mask|=grow(mask,4)&(raw.max(2)>188)&(white|grow(core,5))
    if mask.sum()<core.sum()*.93:
        return
    out=raw.copy()
    dark&=supported(raw,base,10)
    if gradient and dark.any():
        _,labels=cv.distanceTransformWithLabels(np.uint8(~dark),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
        sample=np.zeros((int(labels.max())+1,3),np.uint8)
        sample[labels[dark]]=raw[dark]
        out[mask]=cv.GaussianBlur(sample[labels],(7,7),2)[mask]
    else:out[mask]=base
    tile=Image.fromarray(out)
    style=dict(a,align='center',single_line=True)
    if gradient:
        style['rim']=min(7,a.get('rim',0))
        style['fx']={k:v for k,v in a['fx'].items() if k!='rim' or not supported(np.uint8(base)[None,None,:],ink(v[0]),48).any()}
    style.update(spacing='loose',_size_limit=h)
    layer=render(style,w-2,h-1)
    if .52*w<layer.width<.9*w:
        import type_candidates
        layer=type_candidates.spread(layer,w-3)
        if layer.width<w*.88:
            layer=layer.resize((min(round(layer.width*1.14),round(w*.90)),layer.height),Image.Resampling.LANCZOS)
    if verified and gradient:
        layer=close_keyline(layer,edge,min(round(.067*h),style['rim']))
    letter_pass.place(render,tile,layer,((w-layer.width)//2,(h-layer.height)//2))
    return tile


def wash(pic,a,render,texture,protect,regions=()):
    """Thin dark pen strokes over uneven paper. Keep the grain between strokes."""
    if a.get('vertical') or not a.get('auto_margin'):
        return
    color=ink(a['ink'])
    edge=ink(a.get('outline',''))
    accent=color and edge and np.ptp(color)>72 and max(edge)<75 and abs(a['angle'])>0
    if not color or ((a.get('outline') or max(color)>82) and not accent) or a.get('role') not in ('title','text'):
        return
    l,t,r,b=a['box']
    w,h=r-l,b-t
    if not 18<=h<=240 or w<45 or w>580 or not re.search('[가-힣]',a['ko']):
        return
    pad=max(4,min(18,h//4))
    tail=min(34,h//2) if w>3*h else pad
    q=(max(0,l-pad),max(0,t-pad),min(pic.width,r+tail),min(pic.height,b+pad))
    if any(common(q,z) for z in protect):
        return
    raw=np.asarray(pic.crop(q))
    gray=cv.cvtColor(raw,cv.COLOR_RGB2GRAY)
    shade=np.median(gray)
    if not 115<shade<211 or np.percentile(gray,92)-shade>57 or np.median(np.ptp(raw,axis=2))>54:
        return
    delta=cv.morphologyEx(gray,cv.MORPH_CLOSE,np.ones((11,11),np.uint8))-gray
    dark=((gray<shade-41)&(delta>21))|(gray<shade-68)
    dark &= np.ptp(raw,axis=2)<62
    if not .018<dark.mean()<.255:
        return
    if accent:
        seed=supported(raw,color,55)
        seed[:t-q[1]]=False
        seed[b-q[1]:]=False
        if seed.mean()<.018:
            return
        dark=(dark&grow(seed,5))|seed
    n,ids,st,_=cv.connectedComponentsWithStats(np.uint8(dark))
    good=np.zeros(n,bool)
    for j,(x,y,u,v,count) in enumerate(st[1:].tolist(),1):
        if count<3 or count>(.22 if accent else .085)*w*h or min(u,v)>1.15*min(w,h):
            continue
        if x+u<=l-q[0]-min(4,pad//2) or x>=r-q[0]+min(8,pad//2) or y+v<=t-q[1] or y>=b-q[1]:
            continue
        if (u>.70*w and not accent) or (v>h and u<.14*w):
            continue
        if count>200 and count>.68*u*v and min(u,v)>=14:
            continue
        good[j]=True
    holes=good[ids]
    if holes.sum()<.44*dark.sum():
        return
    mask=grow(holes,2)
    if mask.mean()>.59:
        return
    tile=restore(pic,q,mask,None)
    style=dict(a,align='center')
    layer=render(style,w-3,h-3)
    if a.get('_pen') and a.get('auto_margin') and not accent and not a.get('guards'):
        # Rotated marginal notes can be much smaller than the ink that was
        # removed. Scale all strokes together around the original baseline.
        # Reserve the contested strip between two slanted rows. Its
        # bounding boxes can overlap even when the ink is disjoint.
        clearance=h-4
        for item in regions:
            if item is a:continue
            left,top,right,bottom=item['box']
            if min(r,right)-max(l,left)<.22*w:continue
            if top>t:clearance=min(clearance,2*top-t-b-4)
            if bottom<b:clearance=min(clearance,t+b-2*bottom-4)
        ratio=min((w-4)/layer.width,clearance/layer.height,1.24)
        if ratio>1.05:
            layer=layer.resize((round(layer.width*ratio),round(layer.height*ratio)),Image.Resampling.LANCZOS)
    letter_pass.place(render,tile,layer,((r+l-layer.width)//2-q[0],(t+b-layer.height)//2-q[1]))
    return q,tile

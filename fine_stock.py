"""Repair isolated ink specks in antialiased, lightly textured printed blocks."""
import numpy as np
import letter_pass
import cv2 as cv
from PIL import Image

def ribbons(pic):
    """Find a sloped, coloured strip on white stock with dark type inside."""
    if min(pic.size)<23 or pic.width*pic.height>5000000:return
    raw=np.asarray(pic)
    chroma=(np.ptp(raw,2)>24)&(raw.max(2)>140)
    if chroma.mean()<.0006:return
    binary=cv.morphologyEx(np.uint8(chroma),cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    _,labels,stats,_=cv.connectedComponentsWithStats(binary)
    for i,(x,y,w,h,count) in enumerate(stats.tolist()[1:],1):
        if w<115 or not 3.2*h<=w<=19*h or h<14 or w*h>340000 or count<.17*w*h:continue
        (cx,cy),(long,short),deg=cv.minAreaRect(cv.findNonZero(np.uint8(labels[y:y+h,x:x+w]==i)))
        if long<short:long,short,deg=short,long,deg-90
        if not 2<=abs(deg)<=15 or not 11<short<80 or count<.67*short*long:continue
        l,t,u,v=max(0,x-5),max(0,y-6),min(pic.width,x+w+5),min(pic.height,y+h+6)
        rgb=raw[t:v,l:u]
        yy,xx=np.indices(rgb.shape[:2])
        dx=xx-(cx+x-l)
        dy=yy-(cy+y-t)
        sn,cs=np.sin(np.radians(deg)),np.cos(np.radians(deg))
        along=abs(dx*cs+dy*sn)
        across=abs(dy*cs-dx*sn)
        outside=(across>.62*short)&(along<.46*long)
        if outside.sum()<35 or (rgb[outside].min(1)>219).mean()<.82:continue
        middle=(along<.45*long)&(across<.34*short)
        dark=rgb.max(2)<120
        if not .085<dark[middle].mean()<.54:continue
        dyed=rgb[middle&~dark&(rgb.max(2)>192)]
        if len(dyed)<.2*middle.sum():continue
        bg=np.median(dyed,0)
        if np.ptp(bg)<36 or (np.max(abs(dyed-bg),1)<32).mean()<.56:continue
        yield (l,t,u,v),(cx+x-l,cy+y-t),long,short,deg,bg

def ribbon_label(pic,a,others,scale,fit):
    import api_typeset as ts
    x,y,r,b=a['box']
    if (not a.get('auto_margin') or a['vertical'] or a['outline'] or len(a['source'])<6
            or r-x<110 or r-x<3*(b-y) or abs(a['angle'])>16):return
    # Crop first, so a page of small credits is linear in their combined area.
    pad=min(55,max(18,(b-y)//2))
    l,t,u,v=max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)
    tile=pic.crop((l,t,u,v))
    for bounds,(cx,cy),w,h,deg,bg in ribbons(tile):
        i,j,k,d=bounds
        rect=l+i,t+j,l+k,t+d
        if (abs(x+r-2*(l+i+cx))>.18*w or abs(y+b-2*(t+j+cy))>.88*h
            or not .72*w<=r-x<=1.24*w or any(ts.overlap(rect,z) for z in others)):continue
        src=np.asarray(pic.crop(rect))
        yy,xx=np.indices(src.shape[:2])
        sn,cs=np.sin(np.radians(deg)),np.cos(np.radians(deg))
        along=abs((xx-cx)*cs+(yy-cy)*sn)
        across=abs((yy-cy)*cs-(xx-cx)*sn)
        # Keep the outer printed rule and both rounded ends.
        zone=(along<w*.482)&(across<h*.395)
        core=zone&(src.max(2)<135)
        if not core.any():continue
        fixed=src.copy()
        wipe=zone&(cv.dilate(np.uint8(core),np.ones((5,5),np.uint8))>0)
        fixed[wipe]=bg
        panel=Image.fromarray(fixed)
        if isinstance(fit,letter_pass.LetterPass):scale=1
        else:panel=panel.resize((panel.width*scale,panel.height*scale),Image.Resampling.LANCZOS)
        style=dict(a,angle=0,align='center',bold=True,single_line=True)
        layer=fit(style,round((w-h)*scale),round(.83*h*scale))
        layer=layer.rotate(-deg,expand=True,resample=Image.Resampling.BICUBIC)
        at=round(cx*scale-layer.width/2),round(cy*scale-layer.height/2)
        letter_pass.place(fit,panel,layer,at)
        return rect,panel

def shaded_title(tile,a,ink):
    """Recover both the pigment and offset dark print on light paper."""
    w,h=tile.size
    if (not a.get('auto_margin') or a.get('angle') or not ink or np.ptp(ink)<50
            or not a.get('vertical') or not 20<=w<=110 or not 4*w<h<=2200):return
    raw=np.asarray(tile)
    light=raw.min(2)>220
    if light.mean()<.47:return
    close=np.max(abs(raw.astype(float)-ink),axis=2)<55
    if not .055<close.mean()<.4:return
    near=cv.dilate(np.uint8(close),np.ones((9,9),np.uint8))>0
    shadow=(raw.max(2)<162)&near
    if shadow.mean()<.021 or (near|light).mean()<.97:return
    key=near&(raw.min(2)<217)
    if cv.morphologyEx(np.uint8(key),cv.MORPH_OPEN,np.ones((h//4,1),np.uint8)).any():return
    mask=cv.dilate(np.uint8(key),np.ones((5,5),np.uint8))
    bg=np.median(raw[light&~near],0) if (light&~near).any() else np.median(raw[light],0)
    if min(bg)<241:return
    out=raw.copy()
    out[mask>0]=np.uint8(bg)
    # Use the measured shadow colour as a narrow edge for pale lettering.
    if min(ink)>109 and not a.get('outline'):
        a['outline']='#%02x%02x%02x'%tuple(np.uint8(np.median(raw[shadow],0)))
    return Image.fromarray(out)

def flank_stamp(tile,style,box,protected):
    """Two vertical banks separated by an inset Latin inscription."""
    x,y,r,b=box
    w,h=tile.size
    text=''.join(style['ko'].split())
    if (style['role']!='logo' or not style.get('auto_margin') or not style['vertical']
            or style['angle'] or not 2<=len(text)<=10 or not 58<=w<=510 or not .65*w<=h<=2*w):return
    keep=[z for z in protected if x<z[0]<z[2]<r and y<z[1]<z[3]<b]
    if len(keep)!=1:return
    l,t,u,v=keep[0]
    if abs((l+u)-(x+r))>.14*w or u-l>.28*w or v-t<.29*h:return
    raw=np.asarray(tile)
    base=np.median(raw.reshape(-1,3),0)
    if np.ptp(base)<54 or min(base)<93:return
    plate=np.max(abs(raw-base),axis=2)<31
    if plate.mean()<.54:return
    dark=raw.max(2)<100
    mid=round((l+u)/2)-x
    if not (dark[:,max(0,mid-5):mid+5].any(axis=1)).mean()>.26:return
    out=raw.copy()
    parts=[]
    n=(len(text)+1)//2
    for a,d,word in [(u-x,w,text[:n]),(0,l-x,text[n:])]:
        area=dark[:,a:d]
        if not .061<area.mean()<.46:return
        parts.append(((x+a+3,y+5,x+d-3,b-5),dict(style,ko=word,align='center',vertical=True)))
    # Exclude the thin inscription. Large shapes that cross into its
    # bounding box still belong to the two banks of brush lettering.
    _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(raw.max(2)<118))
    xx,yy,ww,hh,area=stats.T
    erase=((xx+ww<=l-x)|(xx>=u-x)|(ww>.17*w)|(hh>.28*h))&(area>3)
    erase[0]=False
    core=erase[ids]
    strip=np.zeros_like(core)
    strip[:,l-x:u-x]=True
    center=np.zeros_like(strip)
    center[t-y:v-y,l-x+round(.26*(u-l)):u-x-round(.10*(u-l))]=True
    saved=(strip&~core&(raw.min(2)<76))|center
    mask=cv.dilate(np.uint8(core),np.ones((7,7),np.uint8))
    mask[cv.dilate(np.uint8(saved),np.ones((3,3),np.uint8))>0]=0
    # Sample original bare paper. Excluding the dark glyphs avoids
    # reconstructing the characters as a slightly darker silhouette.
    sample=plate&(mask==0)&~strip
    if sample.mean()<.08:return
    # Smoothly interpolate the hue of the surrounding stock. Do not use
    # the centre stroke or the press border as a colour sample.
    good=np.float32(sample)
    sigma=max(4,w/10)
    mass=cv.GaussianBlur(good,(0,0),sigma)
    mix=cv.GaussianBlur(raw*good[:,:,None],(0,0),sigma)
    field=mix/np.maximum(.001,mass[:,:,None])
    field[mass<.01]=np.median(raw[sample],0)
    out[mask>0]=np.uint8(np.clip(field[mask>0],0,255))
    return Image.fromarray(out),parts,Image.fromarray(255*mask)

def light_banks(tile,style,ink):
    """Narrow columns of light type on a shaded photograph."""
    w,h=tile.size
    if (not style.get('auto_margin') or not style['vertical'] or style['angle']
            or style['role'] not in ('text','caption') or style['outline'] or min(ink)<203
            or not 18<=w<=110 or h<3*w or h>900 or style['source'].count('\n')!=1
            or len(style['ko'].split())<2 or len(''.join(style['ko'].split()))<13):return
    raw=np.asarray(tile)
    light=raw.min(2)>208
    shade=np.median(raw.reshape(-1,3),0)
    if not .04<light.mean()<.45 or not 80<min(shade)<185 or np.ptp(shade)<24:return
    mono=cv.cvtColor(raw,cv.COLOR_RGB2GRAY)
    stroke=cv.morphologyEx(mono,cv.MORPH_TOPHAT,np.ones((7,7),np.uint8))
    core=(stroke>18)&(raw.min(2)>174)
    if not .065<core.mean()<.45:return
    mask=cv.dilate(np.uint8(core),np.ones((3,3),np.uint8))
    style.update(measured=True,paired_columns=True,outline='#%02x%02x%02x'%tuple(np.uint8(shade*.62)),bold=True)
    return Image.fromarray(cv.inpaint(raw,mask,3,cv.INPAINT_NS))


def caption_bank(pic,regions,color):
    """Look for recurring narrow credits across a textured photographic strip."""
    eligible=[]
    for a in regions:
        x,y,r,b=a['box']
        w,h=r-x,b-y
        if (a.get('role') not in ('text','caption') or not a.get('auto_margin') or
                a.get('angle') or a.get('outline') or not 7<=w<=41 or
                not 2.6*w<h<420 or min(color(a['ink']) or (0,))<195 or
                not 0<=x<r<=pic.width or not 0<=y<b<=pic.height):continue
        rgb=np.asarray(pic.crop(a['box']))
        if (np.ptp(rgb,2)>41).mean()>.11:continue
        low,mid,high=np.percentile(rgb.min(2),[10,50,96])
        if low<12 or mid>135 or high<178 or mid-low<16:continue
        eligible.append((x,y,r,b))
    return {q for q in eligible if sum(abs(q[3]-b)<=max(q[2]-q[0],r-x)
              or abs(q[1]-y)<=max(q[2]-q[0],r-x) for x,y,r,b in eligible)>=3}

def texture_column(tile,ink):
    """Keep the grain of a dark background between light glyphs."""
    raw=np.asarray(tile)
    lum=raw.min(2)
    low=np.percentile(lum,18)
    bright=lum>max(124,low+69)
    if not .055<bright.mean()<.57:return
    # Restrict both the stroke fringe and the donors to this credit.
    zone=cv.dilate(np.uint8(bright),np.ones((3,3),np.uint8))>0
    mask=bright|(zone&(lum>low+36))
    if mask.mean()>.78:return
    base=cv.inpaint(raw,np.uint8(mask),3,cv.INPAINT_NS)
    # Sample high-frequency residuals only from dark, intact background.
    delta=raw.astype(float)-cv.GaussianBlur(base,(5,5),1.3)
    safe=(lum<low+31)&~mask
    if safe.mean()<.10:return
    donors=delta[safe]
    yy,xx=np.nonzero(mask)
    offsets=(yy*37+xx*11+xx*yy)%len(donors)
    jitter=np.clip(donors[offsets]-np.median(donors,0),-22,22)
    base[mask]=np.uint8(np.clip(base[mask]+jitter,0,255))
    return Image.fromarray(base)

def pale_column(tile,a,ink):
    """Remove pale print including low-contrast keylines on dark, matte stock."""
    w,h=tile.size
    if (not ink or max(ink)<158 or not a.get('auto_margin') or a.get('outline')
         or a.get('angle') or not 7<=min(w,h)<=32 or not 3*min(w,h)<max(w,h)<=1200
         or a.get('role') not in ('text','caption','title')):return
    rgb=np.asarray(tile)
    across=w>h
    if across:
        if a.get('role')=='title' or len(a.get('source',''))<5:return
        rgb=rgb.transpose(1,0,2)
        w,h=h,w
    floor=np.percentile(rgb,20,axis=(0,1))
    if floor.max()>75 or np.ptp(floor)>32:return
    projected=np.float32(ink)-floor
    diff=rgb-floor
    mix=(diff@projected)/(projected@projected)
    if not .038<(mix>.45).mean()<.47:return
    residual=np.abs(diff-mix[:,:,None]*projected).max(2)
    if min(ink)<158:
        # JPEG chroma subsampling desaturates the edges of gold on black.
        if not (ink[0]>=ink[1]>ink[2]+45 and ink[1]>140):return
        if (residual>86).mean()>.018 or (residual>45).mean()>.14:return
        if (abs(diff[:,:,0]-diff[:,:,1])>66).mean()>.01:return
    elif (residual>33).mean()>.012:return
    # Reject gradients and long rules. Retain small punctuation and rings.
    thin=mix>.165
    _,cc,st,_=cv.connectedComponentsWithStats(np.uint8(thin))
    if len(st)<6 or np.any(st[1:,3]>max(3*w,.59*h)):return
    if cv.morphologyEx(np.uint8(thin),cv.MORPH_OPEN,np.ones((max(16,h//3),1),np.uint8)).any():return
    if (np.max(np.percentile(rgb,22,axis=1)-floor,axis=1)>48).mean()>.14:return
    fixed=rgb.copy()
    paper=mix<.075
    if paper.mean()<.34:return
    # Estimate dark paper per scanline, reverting to the neighbours if the
    # stroke covers the entire scanline.
    ids=np.where(paper.sum(1)>=max(3,w//4))[0]
    if len(ids)<.52*h:return
    reference=np.array([np.median(rgb[j,paper[j]],axis=0) for j in ids])
    band=np.stack([np.interp(np.arange(h),ids,row) for row in reference.T],axis=1)
    # Include the dark overshoot either side of a JPEG-compressed stroke.
    ink_mask=cv.dilate(np.uint8(thin),np.ones((3,3),np.uint8))>0
    band=cv.GaussianBlur(band[:,None,:],(1,7),1.4)[:,0,:]
    yy,xx=np.nonzero(ink_mask)
    fixed[yy,xx]=np.uint8(band[yy])
    return Image.fromarray(fixed.transpose(1,0,2) if across else fixed)

def recover(tile,a,ink):
    w,h=tile.size
    if (not ink or a.get('outline') or not a.get('auto_margin') or a.get('angle') or a.get('vertical')
            or a.get('role') not in ('text','caption') or w<80 or h<8 or h*w>650000
            or len(a['source'])<7):return
    rgb=np.asarray(tile)
    src=rgb.astype('float32')
    base=np.float32(np.median(src.reshape(-1,3),axis=0))
    if np.ptp(base)>34:return
    v=np.float32(ink)-base
    if abs(v).max()<128:return
    delta=src-base
    diff=np.max(abs(delta),2)
    if np.mean(diff<16)<.53:return
    if np.percentile(diff[diff<45],80)>12:return
    alpha=(delta@v)/(v@v)
    residual=np.max(abs(delta-alpha[:,:,None]*v),2)
    if (residual>38).mean()>.008:return
    high=(alpha>.15)&(residual<39)
    ratio=high.mean()
    if not .018<ratio<.38:return
    _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(high))
    left,top,width,height,num=stats.T
    alive=num>2
    alive[0]=False
    if alive.sum()<8 or (width[alive]>.45*w).any():return
    # Crossings from adjacent fields and long separator rules stay untouched.
    unit=min(h,1.1*h/max(a['source'].count('\n')+1,1))
    if (height[alive]>unit*1.5).any():return
    holes=(alpha>.064)&(residual<48)
    mask=cv.dilate(np.uint8(holes),np.ones((3,3),np.uint8))
    if mask.mean()>.79:return
    fixed=cv.inpaint(rgb,mask,3,cv.INPAINT_NS)
    return Image.fromarray(fixed)

def outlined_column(tile,style,ink,outline):
    """Segment a gradient and its light outline against uniform coloured stock."""
    w,h=tile.size
    if (not ink or not outline or min(outline)<215 or not style.get('auto_margin')
            or not style.get('vertical') or style.get('angle') or style.get('role')!='title'
            or w<48 or h<1.6*w or w*h>1200000):return
    rgb=np.asarray(tile)
    # Estimate the substrate from both margins, not from the centre of
    # dense type. Require a stable mode that is well separated from the ink.
    gutter=max(3,w//18)
    side=np.concatenate([rgb[:,:gutter],rgb[:,-gutter:]],axis=1).reshape(-1,3)
    base=np.median(side,0)
    if np.ptp(base)<48 or max(abs(base-ink))<105:return
    distance=np.max(abs(rgb-base),2)
    ground=distance<32
    if not .14<ground.mean()<.76 or (distance[:,[0,-1]]<40).mean()<.62:return
    rim=rgb.min(2)>212
    bright=(distance>100)&(np.ptp(rgb,axis=2)>54)&(np.max(abs(rgb-np.float32(ink)),2)<155)
    if rim.mean()<.045 or bright.mean()<.13:return
    # Measure the fill colour down the page. Reject irregular changes
    # from illustrations or adjacent artwork.
    ys=np.flatnonzero(bright.sum(1)>.10*w)
    if len(ys)<.55*h:return
    sample=np.array([np.median(rgb[y,bright[y]],0) for y in ys])
    # A narrow tip may contain mostly mixed outline pixels. Estimate the
    # fill at those heights from the nearest substantial strokes.
    reliable=bright.sum(1)[ys]>.20*w
    if reliable.sum()<.38*h:return
    ys,sample=ys[reliable],sample[reliable]
    if np.ptp(sample,0).max()<65:return
    ramp=np.stack([np.interp(np.arange(h),ys,v) for v in sample.T],axis=1)
    ramp=cv.GaussianBlur(ramp[:,None,:],(1,25),5)
    match=np.max(abs(rgb-ramp),2)<39
    if match.sum()<.85*bright.sum() or np.abs(np.diff(ramp,axis=0)).max()>12:return
    _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(distance>52))
    filled=np.bincount(ids[match],minlength=len(stats))
    edges=np.bincount(ids[rim],minlength=len(stats))
    selected=(filled>.003*w*h)&(edges>.04*filled)
    selected[0]=False
    mask=selected[ids]
    if (mask&match).sum()<.94*match.sum() or (mask&~(rim|match)).sum()>.16*mask.sum():return
    mask=cv.dilate(np.uint8(mask),np.ones((5,5),np.uint8))>0
    # Only replace lettering. Interpolate nearby clean paper in both
    # axes, retaining its slight colour drift and grain.
    known=ground&~mask
    if known.sum()<.10*w*h:return
    small=(max(6,w//8),max(6,h//8))
    weight=cv.resize(known.astype('float32'),small,interpolation=cv.INTER_AREA)
    paper=cv.resize(rgb*known[:,:,None].astype('float32'),small,interpolation=cv.INTER_AREA)
    paper=np.uint8(np.clip(paper/weight.clip(.001)[:,:,None],0,255))
    paper=cv.inpaint(paper,np.uint8(weight<.1),3,cv.INPAINT_NS)
    paper=cv.resize(paper,(w,h),interpolation=cv.INTER_LINEAR)
    out=rgb.copy()
    out[mask]=paper[mask]
    style['inner_ramp']=np.uint8(ramp)
    return Image.fromarray(out)

def gradient_title(tile,style):
    """Infer ink along a vertical ramp on unprinted white paper."""
    w,h=tile.size
    if (style.get('role') not in ('title','logo') or style.get('angle') or style.get('outline')
            or not style.get('auto_margin') or min(w,h)<48 or w*h>1200000):return
    rgb=np.asarray(tile)
    paper=rgb.min(2)>234
    solid=rgb.min(2)<176
    if not (.24<paper.mean()<.81 and solid.mean()>.18):return
    bands=(solid.sum(1)>.12*w).nonzero()[0]
    if len(bands)<.68*h:return
    sample=np.array([np.median(rgb[y,solid[y]],axis=0) for y in bands])
    if np.ptp(sample,0).max()<75:return
    # Ignore a border ornament above/below the first substantial ink rows.
    dense=(solid.sum(1)>.30*w).nonzero()[0]
    if len(dense)<.42*h:return
    valid=(bands>=dense[0])&(bands<=dense[-1])
    ramp=np.stack([np.interp(np.arange(h),bands[valid],s) for s in sample[valid].T],axis=1)
    ramp=cv.GaussianBlur(ramp[:,None,:],(1,7),1.4)
    if np.abs(np.diff(ramp,axis=0)).max()>11:return
    # A dark photo touching solid-colour type can mimic a colour change
    # over just the first few rows. Demand variation within the letters.
    if np.ptp(ramp[h//5:h-h//5],axis=0).max()<58:return
    base=np.median(rgb[paper],axis=0)
    v=base-ramp
    delta=base-rgb
    alpha=(delta*v).sum(2)/(v*v).sum(2).clip(1)
    distance=np.max(abs(delta-alpha[:,:,None]*v),2)
    core=(alpha>.52)&(distance<32)&(alpha<1.24)
    if (core&solid).sum()<.90*solid.sum():return
    # Retain adjacent logos and rules that run out of the measured field.
    _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(core))
    x,y,b,d,count=stats.T
    keep=(count>w*h*.004)&(b>.06*w)&(d>.08*h)
    keep[0]=False
    mask=keep[ids]
    if mask.sum()<.92*core.sum():return
    edge=(alpha>.055)&(distance<47)
    mask=cv.dilate(np.uint8(mask),np.ones((5,5),np.uint8)).astype(bool)&edge
    out=rgb.copy()
    out[mask]=base
    style['tone_ramp']=np.uint8(ramp)
    return Image.fromarray(out)

def paired_title(pic,a,others,ts):
    """A two-character heading can straddle a second-language subtitle."""
    x,y,r,b=a['box']
    w,h=r-x,b-y
    word=''.join(a['ko'].split())
    if (len(a['source'].strip())!=2 or len(word)!=2 or a['angle'] or a['vertical']
            or not 62<=h<=650 or not .72*h<w<1.38*h or pic.width>4000):return
    band=np.asarray(pic.crop((0,y,pic.width,b)))
    _,_,stats,_=cv.connectedComponentsWithStats(np.uint8(band.min(2)<164))
    candidates=[]
    for l,t,u,v,count in stats[1:].tolist():
        if not .52*h<v<=h or not .7*v<u<1.28*v or count<.32*u*v:continue
        rect=max(0,l-4),max(0,y+t-4),min(pic.width,l+u+4),min(pic.height,y+t+v+4)
        if any(ts.overlap(rect,other) for other in others):continue
        style=dict(a,role='title',outline='',vertical=False,bold=True,align='center')
        panel=gradient_title(pic.crop(rect),style)
        if panel is not None:candidates.append((rect,panel,style))
    if len(candidates)!=2:return
    candidates.sort(key=lambda c:c[0][0])
    left,right=[c[0] for c in candidates]
    if (left[2]>=right[0] or right[0]-left[2]>h or abs(left[1]-right[1])>.09*h
            or abs(left[3]-right[3])>.09*h or not any(ts.overlap(q,a['box']) for q in (left,right))):return
    ramps=[cv.resize(z['tone_ramp'],(1,24)).astype('float32') for _,_,z in candidates]
    if abs(ramps[0]-ramps[1]).mean()>16:return
    l,t,u,v=min(x,left[0]),min(y,left[1],right[1]),max(r,right[2]),max(b,left[3],right[3])
    out=pic.crop((l,t,u,v))
    mask=Image.new('L',out.size)
    mask.paste(255,(0,0,u-l,v-t))
    for c,(rect,panel,style) in zip(word,candidates):
        layer=ts.fit_layer(dict(style,ko=c),*panel.size)
        ts.paste_letters(panel,style,layer)
        out.paste(panel,(rect[0]-l,rect[1]-t))
        mask.paste(255,(rect[0]-l,rect[1]-t,rect[2]-l,rect[3]-t))
    for x,y,r,b in others:
        if x<u and y<v and r>l and b>t:
            mask.paste(0,(max(0,x-l),max(0,y-t),min(u,r)-l,min(v,b)-t))
    return (l,t,u,v),out,mask

def edge_paper(pic,box,a,ink):
    """Keep the white margin connected to the sheet outside reverse type."""
    x,y,r,b=box
    w,h=r-x,b-y
    if (not a.get('vertical') or a.get('angle') or a.get('outline') or
            not ink or min(ink)<220 or w<26 or h<1.8*w or w*h>450000):return
    pad=max(6,w//4)
    l,t=max(0,x-pad),max(0,y-pad)
    src=np.asarray(pic.crop((l,t,min(pic.width,r+pad),min(pic.height,b+pad))))
    zone=np.s_[y-t:b-t,x-l:r-l]
    if (np.ptp(src[zone],2)>65).mean()<.36:return
    _,cc,stats,_=cv.connectedComponentsWithStats(np.uint8(src.min(2)>211))
    xx,yy,ww,hh,size=stats.T
    outside=((xx<x-l-2)|(xx+ww>r-l+2)|(yy<y-t-2)|(yy+hh>b-t+2))
    keep=outside&(size>.38*w*w)&((hh>w*.48)|(ww>w*.48))
    keep[0]=False
    if not keep[cc[zone]].any():return
    # Include the antialiasing fringe. Keep internal lettering separate.
    mask=cv.dilate(np.uint8(keep[cc]),np.ones((3,3),np.uint8))
    return Image.fromarray(mask[zone]*255)

def print_around(pic,regions,heading,pair,ts):
    labels=[]
    bands=[]
    for a in regions:
        if a is heading:continue
        x,y,r,b=a['box']
        w,h=r-x,b-y
        vertical=h>w*1.8
        im=np.asarray(pic.crop((x,y,r,b)))
        dark=im.max(2)<115
        light=im.min(2)>189
        if vertical and .04<light.mean()<.36 and (np.ptp(im,2)>38).mean()>.18:
            ink='#ffffff'
            _,_,stats,_=cv.connectedComponentsWithStats(np.uint8(light))
            pieces=[(l,t,l+u,t+v) for l,t,u,v,n in stats.tolist()[1:]
                    if l>0 and t>0 and l+u<w and t+v<h and n>.001*w*w]
            if pieces:
                l,t,u,v=(f(c) for f,c in zip((min,min,max,max),zip(*pieces)))
                if u-l>.53*w and v-t>.76*h and w>=35:
                    a=dict(a,box=(x+l-2,y+t-2,min(r,x+u+2),min(b,y+v+2)),auto_margin=False)
        elif w>1.6*h and dark.mean()>.024 and light.mean()>.46:ink='#181818'
        else:ink=ts.sample_ink(pic,a['box'])
        label=dict(a,role='caption',vertical=vertical,ink=ink,bold=min(w,h)<25,
                   single_line=not vertical)
        if not vertical:
            ribbon=ribbon_label(pic,label,[z['box'] for z in regions if z is not a],1,ts.fit_layer)
            if ribbon:
                bands.append(ribbon)
                continue
        labels.append(label)
    rect,panel,mask=pair
    # Do not let the earlier OCR rectangle clip neighbouring text.
    out,issues=ts.compose(pic,labels,[box for box,_ in bands])
    if issues:return
    out.paste(panel,rect,mask)
    for box,strip in bands:out.paste(strip,box)
    return out

def rule_bounds(pic,rect,a):
    """Reserve slightly skewed hairlines separating printed table cells."""
    x,y,r,b=rect
    w,h=r-x,b-y
    if (not a.get('auto_margin') or a.get('vertical') or a.get('angle')
            or a.get('role') not in ('caption','text') or w<9*h or not 12<=h<=70):return rect
    pad=min(4,y,pic.height-b)
    gray=np.asarray(pic.crop((x,y-pad,r,b+pad)).convert('L'),np.float32)
    paper=float(np.median(gray))
    if (abs(gray-paper)<17).mean()<.45:return rect
    margin=pad+max(4,round(.27*h))
    for flip in (False,True):
        strip=gray[::-1] if flip else gray
        depth=abs(strip[:margin]-paper)
        # Take the first outside edge. Wider text just inside the rule can
        # have greater contrast than the rule itself.
        yy=(depth>72).argmax(0)
        xx=np.arange(w)
        hit=depth[yy,xx]>72
        if hit.mean()<.76:continue
        slope,k=np.polyfit(xx[hit],yy[hit],1)
        if abs(slope)>.035:continue
        along=hit&(abs(yy-(slope*xx+k))<1.35)
        if along.mean()<.72:continue
        height=int(np.percentile(yy[along],98))+2
        while height<margin and (depth[height]<25).mean()<.92:height+=1
        if height>=margin:continue
        if flip:b-=max(0,height-pad)
        else:y+=max(0,height-pad)
    return (x,y,r,b) if b-y>=.7*h else rect

def column_separator(tile,a,ink):
    """A vertical equal sign is part of the translated text, not a table rule."""
    w,h=tile.size
    if (not a.get('auto_margin') or a.get('angle') or a.get('outline') or not ink
            or max(ink)>115 or not 9<=w<=42 or not 4*w<h<900
            or not set(a.get('source','')).intersection('＝=')):return
    rgb=np.asarray(tile)
    paper=np.percentile(rgb,82,axis=(0,1))
    if min(paper)<92 or np.max(paper-ink)<107:return
    direction=paper-ink
    alpha=(paper-rgb)@direction/(direction@direction)
    if (abs((paper-rgb)-alpha[:,:,None]*direction).max(2)>48).mean()>.02:return
    if not .09<(alpha>.34).mean()<.59:return
    mask=alpha>.12
    _,_,stats,_=cv.connectedComponentsWithStats(np.uint8(alpha>.39))
    x,y,dx,dy,n=stats[1:].T
    bars=np.flatnonzero((dy>=.55*w)&(dy<.46*h)&(dy>4*dx)&(x>0)&(x+dx<w))
    if not any(1<abs(x[i]-x[j])<.55*w and abs(y[i]-y[j])<=2 and abs(dy[i]-dy[j])<=3
               for i in bars for j in bars if i<j):return
    if (dy>.5*h).any() or mask.mean()>.74:return
    clear=(abs(alpha)<.065).astype(np.float32)
    if clear.mean()<.22:return
    sigma=max(2.,w*.24)
    mass=cv.GaussianBlur(clear,(0,0),sigma)
    shade=cv.GaussianBlur(rgb*clear[:,:,None],(0,0),sigma)/np.maximum(.001,mass[:,:,None])
    shade[mass<.05]=paper
    result=rgb.copy()
    blend=cv.dilate(np.uint8(mask),np.ones((3,3),np.uint8))>0
    result[blend]=np.uint8(np.clip(shade[blend],0,255))
    return Image.fromarray(result)

def specks(pic,out,box,protected):
    """Remove sub-stroke dots left on white after erasure of large coloured type."""
    x,y,r,b=box
    w,h=r-x,b-y
    if not (42<=h<=215 and 3*h<w<1500 and 4<x<r<pic.width-4 and 4<y<b<pic.height-4):return
    rect=x-4,y-4,r+4,b+4
    for l,t,u,v in protected:
        if l<r+2 and u>x-2 and t<b+2 and v>y-2:return
    src=np.asarray(pic.crop(rect))
    rgb=np.asarray(out.crop(rect))
    ink=(np.ptp(src,2)>108)&(src.max(2)>132)
    white=src.min(2)>224
    if not (.19<ink.mean()<.65 and white.mean()>.29 and (ink|white).mean()>.84):return
    tone=np.median(src[ink],0)
    if (np.max(abs(src-tone),2)<42).mean()<ink.mean()*.64:return
    _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(rgb.min(2)<219))
    tiny=(stats[:,4]<=max(5,h*h*.0007))
    tiny[0]=False
    stroke=cv.dilate(np.uint8(ink),np.ones((5,5),np.uint8))>0
    erase=tiny[ids]&stroke&(np.ptp(rgb,2)>45)&np.all(rgb==src,2)
    erase&=np.max(abs(src-tone),2)<125
    erase[:2]=erase[-2:]=False
    erase[:,:2]=erase[:,-2:]=False
    if not erase.any():return
    mask=cv.dilate(np.uint8(erase),np.ones((3,3),np.uint8))
    mask[(ids!=0)&~tiny[ids]]=0
    color=tuple(map(int,np.median(src[white],0)))
    out.paste(color,rect,Image.fromarray(mask*255))

def single_pigment(tile,a,ink):
    """Recover faint colour at the edge of dense, compressed credits."""
    w,h=tile.size
    if (not ink or np.ptp(ink)<85 or not a.get('auto_margin') or a.get('angle') or a.get('vertical')
            or a.get('outline') or w<5*h or not 8<=h<=145 or w*h>370000
            or a['role'] not in ('caption','text','title')):return
    rgb=np.asarray(tile)
    src=rgb.astype(np.float32)
    white=rgb.min(2)>231
    if white.mean()<.39:return
    bg=np.median(src[white],0)
    v=bg-ink
    delta=bg-src
    alpha=(delta@v)/(v@v)
    residual=np.max(abs(delta-alpha[:,:,None]*v),2)
    if (residual>65).mean()>.018 or (alpha>.53).mean()<.062:return
    if (rgb.max(2)<112).sum()>w*h*.001:return
    mask=(alpha>.049)&(residual<72)
    mask|=(alpha>.22)&(residual<135)&(cv.dilate(np.uint8(mask),np.ones((3,3),np.uint8))>0)
    if np.any((mask&(alpha>.3)).mean(1)>.87) or mask.mean()>.81:return
    fixed=rgb.copy()
    fixed[mask]=bg
    return Image.fromarray(fixed)

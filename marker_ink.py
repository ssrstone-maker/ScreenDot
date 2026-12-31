"""Flat coloured medallions and translucent ink on illustrated stock."""
import numpy as np
import cv2 as cv
from PIL import Image

def tokens(tile,a):
    if not a.get('auto_margin') or a.get('outline') or a.get('role') not in ('title','text','caption'):return
    if tile.width<1.9*tile.height or tile.height<30 or tile.width*tile.height>600000:return
    raw=np.asarray(tile)
    paper=raw.min(2)
    high=raw.max(2)
    tint=(np.ptp(raw,2)>102)&(high>195)
    if not .23<tint.mean()<.74:return
    c=np.median(raw[tint],0)
    same=(np.max(abs(raw-c),2)<65).astype('uint8')
    h,w=same.shape
    backing=raw[(high>=175)&(np.max(abs(raw-c),2)>82)]
    if len(backing)<.065*w*h or c.mean()<163:return
    background=np.median(backing,0)
    channel=int(np.argmax(background-c))
    if background[channel]-c[channel]<87:return
    cover=(raw[:,:,channel]<(background[channel]*.72+c[channel]*.28)).astype('uint8')
    close=max(3,round(h*.07)|1)

    y=np.sum(cover,axis=0).astype(float)
    peaks=cv.GaussianBlur(y.reshape(1,-1),(0,0),max(1,h*.046))[0]
    maxima=cv.dilate(peaks.reshape(1,-1),np.ones((1,int(h*.63)),np.uint8))[0]
    centers=np.flatnonzero((peaks==maxima)&(peaks>.52*h))
    centers=np.array([k for i,k in enumerate(centers) if not i or k>centers[i-1]+1])
    if len(centers)<2 or len(centers)>18 or np.median(np.diff(centers))<.29*h:return
    low=high<142
    if not .033<low.mean()<.42:return
    if (cv.dilate(same,np.ones((close*3,close*3),np.uint8))[low]>0).mean()<.89:return
    # Fill each dark interior from its own neighbouring pigment. A low
    # value of the dye's weak channel distinguishes ink from paper.
    change=(cover>0)&((high<186)|(np.max(abs(raw-c),2)>65))
    if (change&low).sum()<.90*low.sum():return
    fill=raw.copy()
    edges=np.r_[0,[(i+j)//2 for i,j in zip(centers,centers[1:])],w]
    for l,r in zip(edges,edges[1:]):
        samples=raw[:,l:r][same[:,l:r]>0]
        if not len(samples):return
        tint=np.median(samples,0)
        strip=raw[:,l:r]
        inside=(cover[:,l:r]>0)&(strip.max(2)<247)&(np.max(abs(strip-tint),2)>21)
        fill[:,l:r][inside]=np.uint8(tint)
    return Image.fromarray(fill)

def card_edges(raw,mask,neutral,field):
    """Extrapolate straight paper edges through text crossing onto coloured backing."""
    y,x=field
    w,h=x.stop-x.start,y.stop-y.start
    if h<125 or not 1.35*h<w<5*h:return
    saturated=(np.ptp(raw,axis=2)>56)&(raw.max(2)>102)&(raw.min(2)>21)&(mask==0)
    if saturated.sum()<.065*w*h:return
    tone=np.float32(np.median(raw[saturated],0))
    stock=(np.max(abs(raw-tone),axis=2)<40)&saturated
    if stock.sum()<.66*saturated.sum() or tone[0]>=max(tone[1:]):return
    # Sample transitions from the border inwards. A smooth projected
    # boundary is accepted only if there are distant observations on it.
    def boundary(a,b,lo,hi):
        z=a[lo:hi].copy()
        if len(z)<6:return
        yy,xx=np.nonzero(z[:-4]&b[lo+4:hi])
        if len(xx)<.044*a.shape[1]:return
        yy=yy+lo+2
        limit=max(3,h*.009)
        found=None
        for m in np.arange(-.085,.086,.005):
            v=np.rint((yy-m*xx)/limit).astype(int)
            c=np.bincount(v-v.min()).argmax()+v.min()
            hit=abs(v-c)<=1
            if not found or found[0]<hit.sum():found=hit.sum(),hit
        hit=found[1]
        if hit.sum()<.065*a.shape[1] or np.ptp(xx[hit])<.27*a.shape[1]:return
        m,k=np.polyfit(xx[hit],yy[hit],1)
        good=abs(yy-m*xx-k)<limit
        if good.sum()<.052*a.shape[1] or np.ptp(xx[good])<.28*a.shape[1]:return
        return np.polyfit(xx[good],yy[good],1)
    top=boundary(stock,neutral,y.start,y.start+round(h*.43))
    left=boundary(stock.T,neutral.T,max(0,x.start-int(.1*w)),x.start+round(.28*w))
    if top is None or left is None:return
    bottom=boundary(neutral,stock,y.start+int(.81*h),min(y.stop+h//8,len(mask)))
    yy,xx=np.indices(mask.shape)
    outside=(yy<top[0]*xx+top[1])|(xx<left[0]*yy+left[1])
    if bottom is not None:outside|=yy>bottom[0]*xx+bottom[1]
    if (stock&~outside)[field].mean()>.027:return
    # Remove the pale cut-paper fringe as well as the darker interior.
    near=cv.dilate(mask,np.ones((max(5,h//9),)*2,np.uint8))>0
    change=near&outside&((mask>0)|neutral|(raw.min(2)>132))
    if np.count_nonzero(stock&cv.dilate(np.uint8(change),np.ones((13,13),np.uint8)))<.004*w*h:return
    mask[change]=1
    return change,tone

def border_line(raw,first,limit):
    """Measure the hand-drawn separator under a horizontal coloured rim."""
    lo=max(first+1,limit-9)
    hi=min(len(raw),limit+12)
    idx=np.arange(lo,hi)
    if len(idx)<4:return
    matches=(raw[lo:hi].max(2)<151)
    ok=matches.any(0)
    xx=np.flatnonzero(ok)
    if len(xx)<.13*raw.shape[1] or np.ptp(xx)<.58*raw.shape[1]:return
    yy=idx[matches[:,ok].argmax(0)]
    valid=abs(yy-np.median(yy))<=7
    if valid.sum()<.12*raw.shape[1]:return
    path=np.interp(np.arange(raw.shape[1]),xx[valid],yy[valid])
    path=cv.GaussianBlur(path.reshape(1,-1),(9,1),1.5).ravel()
    return np.rint(path).astype(int),np.median(raw[yy[valid],xx[valid]],0)

def wash(pic,group,others,ts):
    boxes=[a['box'] for _,a in group]
    x=min(q[0] for q in boxes);y=min(q[1] for q in boxes)
    r=max(q[2] for q in boxes);b=max(q[3] for q in boxes)
    w,h=r-x,b-y
    if w<1.2*h or w*h>1800000 or h<90:return
    p=min(98,max(10,int(h*.18)))
    rect=l,t,u,v=max(0,x-p),max(0,y-p),min(pic.width,r+p),min(pic.height,b+p)
    raw=np.asarray(pic.crop(rect))
    color=ts.color(group[0][1]['ink'])
    if any(ts.overlap(a['box'],q) for _,a in group for q in others) and color[1]<140 and w<2.6*h:return
    red=raw[:,:,0].astype('int16')
    strength=red-raw[:,:,1:].min(2)
    core=(strength>92)&(red>129)&(red-raw[:,:,2]>78)
    field=np.s_[y-t:b-t,x-l:r-l]
    ink=core[field]
    if not .07<ink.mean()<.65:return
    neutral=(np.ptp(raw,2)<65)&(raw.min(2)>145)
    if neutral[field].mean()<.25 or w<2.35*h and len(group)==1 and color[1]<140:return
    if color[1]>140:
        core=cv.erode((core&(red-raw[:,:,1]>36)).astype('uint8'),np.ones((5,5),np.uint8))>0
        ink=core[field]
    elif (np.std(red[field][ink])<10 or not (.19<ink.mean()<.42)):return
    n,ids,stats,_=cv.connectedComponentsWithStats(core.astype('uint8'))
    overlap=np.bincount(ids[field].ravel(),minlength=n)
    take=(overlap>.62*stats[:,4])&(stats[:,4]>.0002*w*h)
    take[0]=False
    if color[1]>140:
        # Decorations printed only in the shadow colour lack the fill.
        tone=(strength>99)&(red-raw[:,:,1]<100)
        near=cv.dilate(tone.astype('uint8'),np.ones((9,9),np.uint8))
        count=np.bincount(ids[near>0],minlength=n)
        bright=np.bincount(ids[tone],minlength=n)
        take&=(count>.24*stats[:,4])&(bright>.065*stats[:,4])
    # Do not pull the entire frame into a warm headline.
    take&=(stats[:,2]<.93*w)&(stats[:,3]<.98*h)
    mask=take[ids].astype('uint8')
    component=mask.copy()
    if (mask[field]>0).mean()<(.49 if color[1]>140 else .80)*ink.mean():return
    radius=min(15,max(3,round(h*.025)))
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
    if color[1]>140:mask=cv.dilate(mask,np.ones((5,5),np.uint8))
    fringe=(strength>38)&(red>93)&(red-raw[:,:,2]>30)
    if color[1]>140:
        yellow=(red-raw[:,:,1]<95)&(strength>74)
        attached=cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(29,29)))>0
        mask|=yellow&attached
    mask|=fringe&(cv.dilate(mask,kernel)>0)
    mask=cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(radius|1,)*2))
    if color[1]>140:
        # Preserve an outer frame even where a stroke touches it.
        boundary=(strength>65)&(red>95)&(red-raw[:,:,2]>50)
        dark=(raw.max(2)<168)
        # A long rule at the top is followed by a band of a different
        # pigment. Preserve its width even where the old title crosses it.
        cap=max(1,y-t+int(.12*h))
        levels=np.flatnonzero(dark[:cap,x-l:r-l].mean(1)>.54)
        limit=0
        if len(levels):
            first=levels[-1]+1
            idx=np.flatnonzero(boundary[first:cap,x-l:r-l].mean(1)<.68)
            if len(idx) and idx[0]>3:
                limit=first+idx[0]
                line=raw[first:limit,x-l:r-l]
                tone=np.median(line.reshape(-1,3),0)
                if np.ptp(tone)<60:limit=0
        # Separate excluded components (illustrations) at actual colour boundaries.
        protected=(ids>0)&(component==0)&(stats[:,4][ids]>.005*w*h)
        mask[cv.dilate(protected.astype('uint8'),np.ones((13,13),np.uint8))>0]=0
        if limit:
            grow=cv.dilate(component,np.ones((9,9),np.uint8))
            mask[:limit+1]=0
            mask[limit+1:limit+5]=cv.dilate(mask,np.ones((11,9),np.uint8))[limit+1:limit+5]
        mask[:max(0,y-t-1)]=0
        mask[:,:max(0,x-l-2)]=0
        mask[:,r-l+2:]=0
        mask[b-t+2:]=0
    edge=card_edges(raw,mask,neutral,field) if color[1]<140 and len(group)>1 else None
    for L,T,R,B in others:
        if L>=u or T>=v or B<=t or R<=l:continue
        mask[max(0,T-t):B-t,max(0,L-l):R-l]=0
    if np.count_nonzero(mask)>.72*mask.size:return
    # Estimate the neutral paper surface from the actual adjacent pixels.
    samples=(neutral&(mask==0)).astype('float32')
    sigma=max(4,h*.052)
    total=cv.GaussianBlur(samples,(0,0),sigma)
    local=cv.GaussianBlur(raw*samples[:,:,None],(0,0),sigma)
    median=np.median(raw[neutral],0)
    fill=np.where((total>.005)[:,:,None],local/np.maximum(total[:,:,None],.005),median)
    out=raw.copy()
    out[mask>0]=np.uint8(np.clip(fill[mask>0],0,255))
    if edge is not None:
        change,tone=edge
        out[change]=tone
    if color[1]>140 and limit:
        path=border_line(raw[:,x-l:r-l],first,limit)
        if path is not None:
            yy,rule=path
            xx=np.arange(x-l,r-l)
            band=np.s_[first:max(limit+2,int(yy.max())+1),x-l:r-l]
            above=np.arange(first,band[0].stop)[:,None]<yy
            # Keep the original texture where the rim is unobstructed.
            similar=np.max(abs(raw[band]-tone),2)<55
            out[band][above&similar]=raw[band][above&similar]
            out[band][above&~similar]=tone
            mask[band][above]=1
            out[yy,xx]=rule
            mask[yy,xx]=1
            below=~above&((grow[band]>0)|(mask[band]>0)|~neutral[band])
            below[yy-first,np.arange(w)]=False
            out[band][below]=np.uint8(fill[band][below])
            mask[band][below]=1
            # A curved corner can meet the boundary a little below the
            # central rule. Restore the incoming edge from the outer strip.
            side=raw[:int(yy[0])+1,:x-l]
            if side.size and side.shape[1]>5:
                rows=np.flatnonzero((side[first:,-5:].max(2)<161).any(1))
                if len(rows):
                    top=first+int(rows[-1])
                    out[top:yy[0]+1,x-l]=rule
                    mask[top:yy[0]+1,x-l]=1
    for L,T,R,B in others:
        if L>=u or T>=v or B<=t or R<=l:continue
        mask[max(0,T-t):B-t,max(0,L-l):R-l]=0
    paint=[]
    for i,a in group:
        style=a
        if color[1]>140:
            shadow=raw[(red-raw[:,:,1]>132)&(mask>0)]
            if len(shadow)>.043*w*h:
                import press_ink
                style=dict(a,outline=press_ink.css(np.median(shadow,0)))
        paint.append((i,style))
    return paint,(rect,Image.fromarray(out),Image.fromarray(mask*255))

def highlights(pic,regions,guard,skip):
    import api_typeset as ts
    items=[]
    for i,a in enumerate(regions):
        c=ts.color(a['ink'])
        x,y,r,b=a['box']
        if a['outline'] and max(ts.color(a['outline']) or (0,))<142:continue
        if (i in skip or not c or not a.get('auto_margin') or a['vertical'] or a.get('role')!='title' or
            not (0<=x<r<=pic.width and 0<=y<b<=pic.height) or b-y<65 or
            c[0]<172 or c[0]-c[2]<97 or ts.preserve(a)):continue
        items.append((i,a))
    while items:
        i,a=items.pop(0)
        group=[(i,a)]
        for j,z in items[:]:
            if ts.overlap(a['box'],z['box']) and max(abs(u-v) for u,v in zip(ts.color(a['ink']),ts.color(z['ink'])))<35:
                group.append((j,z));items.remove((j,z))
        ids={i for i,_ in group}
        other=list(guard)+[z['box'] for j,z in enumerate(regions) if j not in ids]
        part=wash(pic,group,other,ts)
        if part:yield part

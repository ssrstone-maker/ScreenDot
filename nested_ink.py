"""Measure nested outlines and erase recurrent print runs as one mask."""
import numpy as np
import cv2 as cv
from PIL import Image
import re
import press_ink

def grow(m,r):
    return cv.dilate(m,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2))

def clipped_wordmark(pic,a,others):
    """Find repeated colour islands beyond a detector box clipped into the type."""
    x,y,r,b=a['box']
    w,h=r-x,b-y
    if w<2.4*h or w>7*h or h<40 or h*w>260000:return
    rgb=np.asarray(pic.crop((x,y,r,b)))
    high=(np.ptp(rgb,2)>86)&(rgb.max(2)>162)
    if not .22<high.mean()<.72 or (rgb.max(2)<95).mean()<.16:return
    dye=np.median(rgb[high],axis=0)
    if np.ptp(dye)<85:return
    l,t,u,v=max(0,x-w//2),max(0,y-h//2),min(pic.width,r+w//2),min(pic.height,b+h//2)
    src=np.asarray(pic.crop((l,t,u,v)))
    mask=press_ink.near(src,dye,54)
    _,cc,st,_=cv.connectedComponentsWithStats(mask)
    good=[(l+i,t+j,l+i+k,t+j+m) for i,j,k,m,size in st[1:].tolist()
          if size>.043*h*h and .28*h<m<1.6*h and .13*h<k<1.8*h and abs(j+t+m/2-y-h/2)<.51*h]
    if not 3<=len(good)<=19:return
    good.sort()
    if any(x1-x2>.29*h for (_,_,x2,_),(x1,_,_,_) in zip(good,good[1:])):return
    left,top,right,bottom=zip(*good)
    a0,b0,a1,b1=min(left),min(top),max(right),max(bottom)
    if a0>=x-.14*h or a1<=r+.14*h:return
    p=max(6,round(.12*h))
    rect=max(0,a0-p),max(0,b0-p),min(pic.width,a1+p),min(pic.height,b1+p)
    import api_typeset as ts
    if any(ts.overlap(rect,z) for z in others):return
    return dict(a,box=rect,role='logo')


def detect(pic,regions,skip,*,local):
    import api_typeset as ts
    out=[]
    for i,a in enumerate(regions):
        x,y,r,b=a['box']
        w,h=r-x,b-y
        if (i in skip or not a.get('auto_margin') or ts.preserve(a) or a['vertical'] or
                a['angle'] or not 0<=x<r<=pic.width or not 0<=y<b<=pic.height or
                w<1.4*h or h<36 or w<100 or w*h>700000 or a.get('role') in ('dialogue','effect')):continue
        if local:
            ext=clipped_wordmark(pic,a,[z['box'] for z in regions if z is not a])
            if ext:
                a=ext
                x,y,r,b=a['box']
                w,h=r-x,b-y
        tile=pic.crop(a['box'])
        c=ts.color(a['ink']);rim=ts.color(a['outline'])
        if local:
            guess=press_ink.sample(tile)
            if not guess or guess[1] is None:
                pair=next(((k,f) for k,_,f,s,d,t in press_ink.colours(np.asarray(tile))
                            if np.ptp(k)>73 and max(k)>173 and max(f)<46 and s>.17 and d>.065),None)
                if not pair:continue
                c,rim=pair
            else:c,rim,_=guess
            c=tuple(map(int,c));rim=tuple(map(int,rim))
        if not c or not rim or max(rim)>75 or max(c)<145:continue
        src=np.asarray(tile)
        ink=press_ink.near(src,c,75)
        border=press_ink.near(src,rim,42)
        if not .055<(ink>0).mean()<.62 or not .075<(border>0).mean()<.55:continue
        if (grow(border,6)[ink>0]>0).mean()<.42:continue
        white=src.min(2)>222
        halo=white&(grow(border,6)>0)&(ink==0)
        if halo.mean()<.046 or np.ptp(np.where(halo)[1])<.60*w:continue
        out.append((i,dict(a,ink=press_ink.css(c),outline=press_ink.css(rim),dense=True,double_edge=True)))
    return out

def clusters(items):
    groups=[]
    for i,z in items:
        x,y,r,b=z['box']
        for g in groups:
            if any(abs(y-v)<=max(10,(b-y)*.20) and min(r,u)-max(x,l)>.63*min(r-x,u-l)
                   and t<y and max(abs(u-v) for u,v in zip(bytes.fromhex(z['outline'][1:]),bytes.fromhex(a['outline'][1:])))<24 for _,a in g for l,t,u,v in [a['box']]):
                g.append((i,z))
                break
        else:groups.append([(i,z)])
    return groups

def attached_details(mark,selected,ink,dark,w,h):
    # Large outlined lettering can share a single contour with a small
    # mascot or swirl. Only keep details beyond the interior ink, where
    # the frame extends more than the normal keyline width.
    _,idc,st,_=cv.connectedComponentsWithStats(ink)
    large=(st[:,4]>.013*h*h)
    large[0]=False
    core=large[idc]
    if core.sum()<.18*w*h or w<3*h:return
    ys,xs=np.where(core)
    left,right=int(xs.min()),int(xs.max())
    if right-left<.8*w:return
    yy,xx=np.indices(core.shape)
    n,ids,stats,_=cv.connectedComponentsWithStats(selected)
    biggest=1+stats[1:,4].argmax() if n>1 else 0
    if not biggest or stats[biggest,2]<.84*w:return
    main=ids==biggest
    radius=max(4,round(h*.055))
    ornaments=np.zeros_like(main)
    for rev in (False,True):
        outer=(xx>right) if rev else (xx<left)
        piece=main&outer
        if piece.sum()>.042*h*h and np.ptp(xx[piece])>.16*h:
            ornaments|=piece
    # A separate line made from numerous smaller components directly
    # beneath the title may be unchanged and therefore absent from OCR.
    top=round(np.max(ys)+.055*h)
    _,_,st,_=cv.connectedComponentsWithStats(dark)
    small=[(x,y,b,d) for x,y,b,d,size in st[1:].tolist()
           if top<=y<top+.2*h and .10*h<d<.37*h and .05*h<b<.38*h and size>.003*h*h]
    if len(small)>=6:
        x0=min(x for x,y,b,d in small)
        x1=max(x+b for x,y,b,d in small)
        y0=min(y for x,y,b,d in small)
        if x1-x0>.37*w:
            sub=dark.copy()
            sub[:y0]=0
            sub[:,:x0]=0
            sub[:,x1:]=0
            mark[grow(sub,radius+1)>0]=0
    # Keep a downward flourish where it extends below and beyond the
    # last full-size glyph. Its white border is part of the artwork.
    low=main&(yy>ys.max()+radius)&(xx>right-.18*w)
    if low.sum()<.009*h*h:return ornaments
    anchor=right-int(.25*w)
    rows=core[:,anchor:]
    deep=np.where(rows[round(np.median(ys)) + radius:].sum(0)>.15*h)[0]
    if not len(deep):return ornaments
    end=anchor+deep.max()+radius
    if right-end<.04*w:return ornaments
    lower=yy>np.median(ys)+2*radius
    tail=main&(((xx>end)&lower)|(yy>ys.max()+radius))
    return ornaments|(tail&(xx>anchor)&(grow(ink,3)==0))


def strip(pic,group,other,texture):
    import api_typeset as ts
    boxes=[a['box'] for i,a in group]
    x=min(q[0] for q in boxes);y=min(q[1] for q in boxes)
    r=max(q[2] for q in boxes);b=max(q[3] for q in boxes)
    w,h=r-x,b-y
    pad=min(50,max(24,round(.31*h)))
    rect=l,t,u,v=max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)
    if (u-l)*(v-t)>1000000:return
    src=np.asarray(pic.crop(rect))
    rim=ts.color(group[0][1]['outline'])
    dark=press_ink.near(src,rim,43)
    foreground=np.zeros_like(dark)
    for i,a in group:
        foreground|=press_ink.near(src,ts.color(a['ink']),77)
    white=(src.min(2)>220).astype('uint8')*255
    # Ignore borders, rules and separators spanning the page.
    lines=cv.morphologyEx(dark,cv.MORPH_OPEN,np.ones((1,max(60,round(w*.70))),np.uint8))
    dark[lines>0]=0
    inside=np.zeros_like(dark)
    inside[y-t:b-t,x-l:r-l]=255
    ink=(foreground&grow(dark,8)&inside)
    dark[white>0]=0
    n,ids,stats,_=cv.connectedComponentsWithStats(dark)
    hits=np.bincount(ids[grow(ink,4)>0],minlength=n)
    keep=(hits>=5)&(stats[:,4]>=10)
    central=np.zeros_like(dark)
    central[y-t+3:b-t-3,x-l+7:r-l-7]=255
    primary=np.bincount(ids[central>0],minlength=n)
    keep|=(primary>.95*stats[:,4])&(stats[:,4]>.0005*w*h)
    keep&=(primary>.44*stats[:,4])
    keep[np.unique(np.r_[ids[0],ids[-1],ids[:,0],ids[:,-1]])]=False
    keep[0]=False
    selected=keep[ids].astype('uint8')*255
    halo=grow(selected,8)&white
    mark=selected|halo|(foreground&grow(selected,9)&inside)
    mark[(dark>0)&(selected==0)]=0
    mark=cv.morphologyEx(mark,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    mark=cv.drawContours(mark,cv.findContours(mark,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,255,-1)
    mark=grow(mark,2)
    # Never borrow hair, frame lines or neighbouring label outlines.
    unowned=(dark>0)&(selected==0)
    # Keep adjacent solid line art and detached flourishes intact.
    n,labels,st,_=cv.connectedComponentsWithStats(unowned.astype('uint8'))
    fixed=(st[:,4]>max(70,.002*w*h))
    fixed[0]=False
    mark[grow(fixed[labels].astype('uint8'),2)>0]=0
    # A pale object adjacent to a black contour can be caught inside
    # the white keyline. Stop at the colour boundary of that object.
    adjacent=grow(fixed[labels].astype('uint8'),7)>0
    distinct=(foreground==0)&(white==0)&(dark==0)&(src.min(2)<185)
    mark[adjacent&distinct&(grow(selected,3)==0)&(grow(halo,2)==0)]=0
    # Stay out of neighbouring linework, but cover JPEG fringes where
    # the dark background was falsely classified as an outline itself.
    mark[(grow(halo,3)>0)&(grow(selected,11)>0)&(dark==0)&(src.min(2)>50)]=255
    # A neighbouring illustration is not an extension of the title,
    # even when its hair colour happens to match the letter outline.
    deep=grow(fixed[labels].astype('uint8'),2)>0
    mark[deep&(grow(halo,2)==0)]=0
    mark[fixed[labels]]=0
    mark[grow(lines,1)>0]=0
    for L,T,R,B in other:
        if L>=u or R<=l or T>=v or B<=t:continue
        if min(r,R)-max(x,L)>3 and min(b,B)-max(y,T)>.19*h:return
        if T>b-h*.22 and T<b and R-L>w*.5 and (white[max(0,T-t-1):T-t+4,max(0,L-l):R-l]>0).mean()>.18:
            # Locate the physical white separation above a second line.
            rows=np.flatnonzero((dark[T-t:min(v-t,T-t+12),max(0,L-l):R-l]>0).mean(1)<.006)
            if len(rows):
                split=T-t+int(rows[-1])
                # Remove the upper text right down to the gap. Keep
                # the antialiasing and highlight attached to the next row.
                start=max(0,L-l-14);end=R-l+14
                lower=dark.copy()
                lower[:split]=0
                core=grow(lower,5)
                startrow=max(0,split-9)
                area=np.s_[startrow:split+6,start:end]
                fringe=grow(mark,6)[area]
                mark[area]=np.where(core[area]>0,0,fringe)
                T=t+split+6
        mark[max(0,T-t):B-t,max(0,L-l):R-l]=0
        if T>=b-h*.23 and R-L>w*.5:
            mark[max(0,T-t):B-t,max(0,L-l-12):R-l+12]=0
    ornaments=None
    if len(group)==1 and np.ptp(ts.color(group[0][1]['ink']))>75:
        focus=press_ink.near(src,ts.color(group[0][1]['ink']),48)&inside
        ornaments=attached_details(mark,selected,focus,dark,w,h)
    if not .19<(mark>0).mean()<.81:return
    context=src[(mark==0)&(lines==0)]
    bg=np.median(context,0)
    if (np.max(abs(context-bg),1)<14).mean()>.54:
        # Preserve adjacent pen flourishes with their own paper border and
        # isolated coloured ornaments outside the filled glyphs.
        keep=unowned&fixed[labels]
        protected=grow(keep.astype('uint8'),5)>0
        mark[protected]=0
        # Preserve only detached small ornaments, not the broad blue
        # interiors of a coloured stroke.
        accents=(np.max(abs(src.astype(float)-bg),2)>39)&(grow(selected,3)==0)
        n,ids2,st2,_=cv.connectedComponentsWithStats(accents.astype('uint8'))
        small=(st2[:,4]>15)&(st2[:,4]<.003*w*h)&(st2[:,2]<.13*w)&(st2[:,3]<.15*h)
        small[0]=False
        small[np.unique(ids2[grow(selected,5)>0])]=False
        small&=np.bincount(ids2[(src.max(2)-src.min(2))>92],minlength=n)>5
        mark[grow(small[ids2].astype('uint8'),1)>0]=0
        # An accent can have exactly the same pigment as the text.
        # Preserve open exterior components, even when they touch the halo.
        barrier=grow(dark,1)
        _,zones=cv.connectedComponents(np.uint8(barrier==0))
        exterior=np.isin(zones,np.unique(zones[0]))&(zones>0)
        pigment=(foreground>0)&exterior&(np.max(abs(src.astype(float)-bg),2)>53)
        _,colors,boxes,_=cv.connectedComponentsWithStats(np.uint8(pigment))
        valid=(boxes[:,4]>=6)&(boxes[:,2]<.12*w)&(boxes[:,3]<.15*h)
        valid[0]=False
        edge=grow(valid[colors].astype('uint8'),3)>0
        mark[edge&exterior]=0
        base=src.copy()
        base[mark>0]=np.uint8(bg)
    elif (np.max(abs(context-bg),1)<55).mean()>.55 and np.ptp(bg)<75:
        # Restore soft, low-contrast imagery without generating more ink.
        context_mask=grow(mark,3)
        context_mask[(white>0)|(dark>0)]=255
        low=cv.GaussianBlur(cv.inpaint(src,context_mask,5,cv.INPAINT_NS),(0,0),4)
        base=src.copy()
        base[mark>0]=low[mark>0]
    else:
        base=cv.inpaint(src,mark,4,cv.INPAINT_NS)
        if texture:
            candidate=texture.apply(rect,mark,base)
            # Do not synthesize new dark edges next to nearby line art.
            guarded=grow(fixed[labels].astype('uint8'),max(12,round(.24*h)))>0
            if guarded.any():
                # Infer the background on the inner side of the keyline.
                # Sampling across an adjacent figure would extend its outline.
                # Use only background-coloured samples from the same
                # horizontal band to avoid spreading skin or jewellery.
                valid=(mark==0)&(white==0)&(dark==0)&(~guarded)
                valid&=(np.max(abs(src.astype(float)-bg),2)<70)
                if np.ptp(bg)>25:
                    valid&=(src.astype(float)@(bg-bg.mean()))>.40*((bg-bg.mean())**2).sum()
                valid&=(src.max(2)>bg.max()-20)
                where=np.flatnonzero(valid.sum(1)>6)
                if len(where)<.12*h:where=np.array([],int)
                if len(where):
                    colors=np.array([np.median(src[j,valid[j]],0) for j in where])
                    band=np.stack([np.interp(np.arange(len(src)),where,z) for z in colors.T],axis=1)
                    clean=cv.GaussianBlur(band[:,None,:],(1,23),5)
                else:clean=bg
                amount=cv.GaussianBlur(np.float32(guarded),(0,0),4)[:,:,None]
                # Retain the original interpolation on the top edge near
                # a caption. Only guard the sides that border other objects.
                yy,xx=np.indices(mark.shape)
                sides=(xx<x-l+.09*w)|(xx>r-l-.09*w)
                amount*=cv.GaussianBlur(np.float32(sides&(yy>y-t+6)),(0,0),4)[:,:,None]
                base=np.uint8(clean*amount+candidate*(1-amount))
            else:base=candidate
    if ornaments is not None and ornaments.any():
        # Round the newly exposed ends of attached ornament contours and
        # continue their original white keyline up to the new edge.
        radius=max(3,round(h*.044))
        icon=cv.morphologyEx(np.uint8(ornaments),cv.MORPH_OPEN,
                             cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
        if icon.any():
            rim=grow(icon,radius)
            inner=icon.copy()
            cv.drawContours(inner,cv.findContours(icon,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,1,-1)
            alpha=cv.GaussianBlur(np.float32(rim),(5,5),.9)[:,:,None]
            beta=cv.GaussianBlur(np.float32(inner),(3,3),.6)[:,:,None]
            overlay=np.where((white>0)[:,:,None],src,255)
            layer=overlay*(1-beta)+src*beta
            base=np.uint8(base*(1-alpha)+layer*alpha)
            bridged=cv.morphologyEx(np.uint8(ornaments),cv.MORPH_CLOSE,
                                   cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))
            inside_art=((bridged>0)|(inner>0))&(grow(focus,2)==0)
            base[inside_art]=src[inside_art]
            mark[alpha[:,:,0]>.04]=255
            yy,xx=np.nonzero(focus)
            if len(xx):
                left,right=int(np.percentile(xx,.5)),int(np.percentile(xx,99.5))
                if right-left>.72*w:
                    group[0][1]['ornament_span']=(max(l,l+left-3*radius),min(u,l+right-2*radius))
    panel=Image.fromarray(base)
    return rect,panel,Image.fromarray(mark)

def repeating_paper(pic,q):
    """Recover wrapping paper only when two measured pigments repeat on both axes."""
    x,y,r,b=q
    w,h=r-x,b-y
    if w<5*h or w<240 or h<26 or not 0<=x<r<=pic.width or b>pic.height:return
    if w*h>440000:return
    left,top,right,bottom=rect=x,max(0,y-2*h),r,min(pic.height,b+2*h)
    rgb=np.asarray(pic.crop(rect))
    yy,xx=np.indices(rgb.shape[:2])
    outside=(yy<y-top)|(yy>=b-top)
    if outside.sum()<.8*w*h:return
    data=rgb[outside]
    sat=data[(data.max(1)>110)&(np.ptp(data,1)>79)]
    if len(sat)<.29*len(data):return
    bins=np.int32(sat)//24
    keys=bins@np.array([121,11,1])
    sample=np.argsort(-np.bincount(keys))[:6]
    if len(sample)<2:return
    dyes=[]
    for k in sample:
        z=sat[keys==k]
        if len(z)<.061*len(data):break
        dye=np.median(z,0)
        if dyes and abs(dye-dyes[0]).max()<60:continue
        dyes.append(dye)
        if len(dyes)==2:break
    if len(dyes)<2:return
    a,d=dyes
    delta=d-a
    frac=(rgb-a)@delta/(delta@delta)
    good=(np.max(abs(rgb-a-frac[:,:,None]*delta),axis=2)<16)&(frac>-.09)&(frac<1.09)
    good&=outside
    if good.sum()<.23*len(data):return
    def pitch(sample,valid):
        choices=[]
        for shift in range(12,min(111,len(valid)//2)):
            shared=valid[:-shift]&valid[shift:]
            if shared.sum()<.18*good.sum():continue
            gap=abs(sample[:-shift]-sample[shift:])[shared]
            if gap.mean()<.067 and (gap>.4).mean()<.055:
                choices.append((gap.mean()+shift*.00015,shift))
        return min(choices)[1] if choices else None
    dx,dy=pitch(frac.T,good.T),pitch(frac,good)
    if not dx or not dy:return
    # Only borrow a pixel from the same phase of the measured pattern.
    phase=yy%dy*dx+xx%dx
    weight=np.bincount(phase[good],minlength=dx*dy)
    mean=np.bincount(phase[good],frac[good],minlength=dx*dy)/np.maximum(weight,1)
    if (weight<2).mean()>.04 or (abs(mean[phase[good]]-frac[good])>.27).mean()>.08:return
    if np.std(mean)<.33:return
    paper=mean[phase]
    # An adjacent, solid-colour badge can be surrounded by the same
    # pattern. Require both inks to continue through the title itself.
    interior=(~outside)&(np.abs(frac-paper)<.17)&(np.max(abs(rgb-a-paper[:,:,None]*delta),2)<26)
    if interior.sum()<.09*w*h or min((interior&(paper<.3)).sum(),
                                     (interior&(paper>.7)).sum())<.022*w*h:return
    missing=weight[phase]==0
    if missing.any():paper=cv.inpaint(np.float32(paper),np.uint8(missing),2,cv.INPAINT_NS)
    return rect,np.uint8(np.clip(a+paper[:,:,None]*delta,0,255))

def colour_runs(rgb,dark,box,style):
    """Group neighbouring enclosed glyph interiors by pigment, including white."""
    x,y,r,b=box
    h,w=dark.shape
    words=style['ko'].split()
    if not 2<=len(words)<=6:return
    closed=cv.morphologyEx(dark,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,ids,stats,_=cv.connectedComponentsWithStats(1-closed)
    runs=[]
    for k in np.argsort(stats[:,0]):
        i,j,u,v,n=stats[k]
        if not k or j<1 or j+v>=h or n<.004*h*h or v<.18*h or u>.19*w:continue
        dye=np.median(rgb[ids==k],axis=0)
        if max(dye)<115:continue
        neutral=np.ptp(dye)<38
        if runs:
            a,c,e,f,color=runs[-1]
            if i<e or (i-e<.38*h and ((neutral and np.ptp(color)<38) or abs(dye-color).max()<74)):
                runs[-1]=(a,min(j,c),max(i+u,e),max(f,j+v),color)
                continue
        runs.append((i,j,i+u,j+v,dye))
    # A short particle can have its own colour in Japanese and remain
    # attached to the preceding noun in Korean.
    if len(runs)==len(words)+1:
        narrow=[j for j,(a,c,e,f,k) in enumerate(runs) if j and e-a<.50*h and np.ptp(k)<38]
        if len(narrow)==1:
            j=narrow[0]
            a,c,e,f,k=runs[j-1]
            runs[j-1]=(a,c,runs.pop(j)[2],f,k)
    if len(runs)!=len(words) or runs[0][0]>.08*w or runs[-1][2]<.92*w:return
    labels=[]
    for j,(word,(a,c,e,f,dye)) in enumerate(zip(words,runs)):
        if not .27<(e-a)/(max(1,len(word))*(f-c))<2.65:return
        l=0 if j==0 else (a+runs[j-1][2])//2
        u=w if j+1==len(words) else (e+runs[j+1][0])//2
        if u-l<20:return
        rect=(x+int(l),y+max(0,int(c)-7),x+int(u),y+min(h,int(f)+8))
        labels.append(dict(style,ko=word,box=rect,ink=press_ink.css(tuple(map(int,dye)))))
    return labels

def wrapped_band(pic,regions,protect,skip,local):
    """Set each part of a shared, dark-outlined headline on its own baseline."""
    import api_typeset as ts
    hits=[]
    for i,a in enumerate(regions):
        x,y,r,b=a['box']
        if (i in skip or ts.preserve(a) or a['angle'] or a['vertical'] or b-y<25 or r-x<.73*(b-y)
                or not a.get('auto_margin') or min(x,y)<0 or r>pic.width or b>pic.height):continue
        if not local and (not ts.color(a['outline']) or max(ts.color(a['outline']))>65):continue
        hits.append((i,a))
    if not hits or len(hits)>16:return
    hits.sort(key=lambda pair:pair[1]['box'][0])
    seen=set()
    for i,a in hits:
        if i in seen:continue
        x,y,r,b=a['box']
        group=[(j,z) for j,z in hits for l,t,u,v in [z['box']] if
               min(v,b)-max(y,t)>.58*min(b-y,v-t) and abs(v-b)<.33*max(b-y,v-t)]
        if not local and len(group)<2:continue
        if any(j in seen for j,_ in group):continue
        rect=tuple(zip(*(z['box'] for j,z in group)))
        x,y,r,b=q=min(rect[0]),min(rect[1]),max(rect[2]),max(rect[3])
        w,h=r-x,b-y
        if w<.62*pic.width or w<5*h or w*h>440000:continue
        if any(abs(z['box'][2]-other['box'][0])>.32*h for (_,z),(_,other) in zip(group,group[1:])):continue
        if any(ts.overlap(q,p) for p in protect+[z['box'] for j,z in enumerate(regions) if not any(k==j for k,_ in group)]):continue
        rgb=np.asarray(pic.crop(q))
        dark=np.uint8(rgb.max(2)<55)
        white=np.uint8(rgb.min(2)>204)
        if not .13<dark.mean()<.56 or white.mean()<.09 or (grow(dark,5)&white).mean()<.07:continue
        q=(x,max(0,y-h//9),r,min(pic.height,b+h//8))
        if any(ts.overlap(q,p) for p in protect+[z['box'] for j,z in enumerate(regions) if not any(k==j for k,_ in group)]):continue
        item=repeating_paper(pic,q)
        if not item:continue
        x,y,r,b=q
        rgb=np.asarray(pic.crop(q))
        dark=np.uint8(rgb.max(2)<55)
        (_,top,_,_),stock=item
        lines=cv.morphologyEx(dark,cv.MORPH_OPEN,np.ones((1,max(20,w//2)),np.uint8))
        side=cv.morphologyEx(dark,cv.MORPH_OPEN,np.ones((max(15,round(.78*(b-y))),1),np.uint8))
        side[:,w//16:-w//16]=0
        dark[(lines|side)>0]=0
        # Trace the contour and its white ink on the outer edge.
        dark=cv.morphologyEx(dark,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
        n,ids,st,_=cv.connectedComponentsWithStats(dark)
        large=(st[:,4]>.016*h*h)&(st[:,3]>.24*h)
        large[0]=False
        contour=np.uint8(large[ids])
        if (contour.sum(0)>0).mean()<.76:continue
        mark=cv.drawContours(np.zeros_like(contour),cv.findContours(contour,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,1,-1)
        mask=grow(mark,max(4,round(.11*h)))
        mask[(lines|side)>0]=0
        if mask.mean()<.36:continue
        layers=[]
        for k,(j,z) in enumerate(group):
            l,t,u,v=z['box']
            if k:l=(l+group[k-1][1]['box'][2])//2
            if k+1<len(group):u=(u+group[k+1][1]['box'][0])//2
            if local:t+=max(1,(v-t)//10)
            ink=z.get('ink') if not local else '#FFFFFF'
            style=dict(z,box=(l,t,u,v),ink=ink,outline='#090509',single_line=True,double_edge=True,
                       align='center',bold=True,dense=True,role='title')
            split=colour_runs(rgb,dark,q,style) if local and len(group)==1 else None
            for part in split or [style]:
                pigment_ramp(pic,part)
                layers.append((j,part))
            seen.add(j)
        band=rgb.copy()
        band[mask>0]=stock[y-top:b-top][mask>0]
        if local:mask[:]=1
        yield layers,(q,Image.fromarray(band),Image.fromarray(mask*255))

def angled_note(pic,z,others):
    """Find the baseline of a small light caption written over an illustration."""
    import api_typeset as ts
    if not z.get('auto_margin') or z.get('vertical') or len(z['ko'])>17:return
    x,y,r,b=z['box']
    w,h=r-x,b-y
    if not (15<=h<=66 and 2.1*h<=w<=7*h and w<=320 and x>=0 and y>=0 and r<=pic.width and b<=pic.height):return
    p=10
    l,t,u,v=rect=max(0,x-p),max(0,y-p),min(pic.width,r+p),min(pic.height,b+p)
    if any(ts.overlap(rect,a) for a in others):return
    rgb=np.asarray(pic.crop(rect))
    white=np.uint8(rgb.min(2)>180)
    black=np.uint8(rgb.max(2)<70)
    n,ids,st,_=cv.connectedComponentsWithStats(white)
    a,c,d,f,area=st.T
    chosen=(a+l>=x-3)&(a+l+d<=r+2)&(c+t>=y-3)&(c+t+f<=b+2)&(area>2)&(area<.31*h*h)
    chosen[0]=False
    mark=chosen[ids]
    if chosen.sum()<6 or not .038*w*h<mark.sum()<.28*w*h:return
    yy,xx=np.where(mark)
    if np.ptp(xx)<.76*w:return
    outer=grow(np.uint8(mark),2)>0
    if black[outer&~mark].mean()<.29:return
    slope,intercept=np.polyfit(xx,yy,1)
    angle=np.degrees(np.arctan(slope))
    if not 5<=abs(angle)<25:return
    if z.get('angle') and abs(angle-z['angle'])>5:return
    dy=yy-(slope*xx+intercept)
    if np.ptp(dy)>.75*h or np.std(dy)<1.75:return
    # A frame is not a stroke even when its border touches the last glyph.
    lines=cv.morphologyEx(black,cv.MORPH_OPEN,np.ones((round(.87*(v-t)),1),np.uint8))
    lo,hi=x-l,r-l
    ends=np.where(lines.sum(0)>.6*(v-t))[0]
    if len(ends):
        if np.any((ends>lo+w*.12)&(ends<hi-w*.12)):return
        for i in ends:
            if i<=lo+w*.12:lo=max(lo,int(i)+1)
            else:hi=min(hi,int(i))
    if hi-lo<.76*w:return
    # Limit the fill to the physical text band and its keyline.
    ay,ax=np.indices(mark.shape)
    zone=(ax>=lo-3)&(ax<hi+3)&(abs(ay-(slope*ax+intercept))<=max(abs(dy))+4)
    mask=np.uint8(zone&(grow(np.uint8(mark),5)>0)&(lines==0))
    if len(ends):
        mask[:,:lo]=0
        mask[:,hi:]=0
    panel=cv.inpaint(rgb,mask,3,cv.INPAINT_NS)
    ink=tuple(map(int,np.percentile(rgb[mark],84,axis=0)))
    rim=tuple(map(int,np.median(rgb[(black>0)&outer],axis=0)))
    style=dict(z,box=(l+lo,y,l+hi,b),angle=round(angle),ink=press_ink.css(ink),outline=press_ink.css(rim),
               bold=True,align='center',role='caption',single_line=True)
    if z.get('local') is not None:mask[:]=1
    return style,(rect,Image.fromarray(panel),Image.fromarray(mask*255))

def plan(pic,regions,protect,skip,texture,local=False):
    import api_typeset as ts
    skip=set(skip)
    import illustrated_rows
    for i,z in enumerate(regions):
        if i in skip or ts.preserve(z):continue
        other=list(protect)+[a['box'] for a in regions if a is not z]
        label=illustrated_rows.crayon(pic,z,other,ts)
        if label is None:label=illustrated_rows.opposing_ink(pic,z,other,ts)
        if label is None:label=illustrated_rows.contrast_column(pic,z,other,ts)
        if label is None:label=illustrated_rows.metallic(pic,z,other,ts)
        if label:
            style,panel=label
            yield [(i,style)],panel
            skip.add(i)
    for i,z in enumerate(regions):
        if i in skip or ts.preserve(z) or not (local or z['angle']):continue
        label=angled_note(pic,z,list(protect)+[a['box'] for a in regions if a is not z])
        if label:
            style,panel=label
            yield [(i,style)],panel
            skip.add(i)
    for group,band in wrapped_band(pic,regions,protect,skip,local):
        yield group,band
        skip.update(i for i,_ in group)
    items=sorted(detect(pic,regions,skip,local=local),key=lambda p:p[1]['box'][1])
    for g in clusters(items):
        if len(g)>4:continue
        others=list(protect)+[a['box'] for j,a in enumerate(regions) if all(i!=j for i,_ in g)]
        result=strip(pic,g,others,texture)
        if result:
            layers=[]
            for j,(i,a) in enumerate(g):
                x,y,r,b=a['box']
                if j:y=max(y,(g[j-1][1]['box'][3]+y)//2)
                if j+1<len(g):b=min(b,(g[j+1][1]['box'][1]+b)//2)
                style=dict(a,box=(x,y,r,b))
                if a.get('ornament_span'):
                    left,right=a['ornament_span']
                    bottom=min([b]+[T for L,T,R,B in others if y+.8*(b-y)<T<b and L<right and left<R])
                    style['box']=left,y,right,bottom
                pigment_ramp(pic,style)
                if '\n' in style.get('ko','') and r-x>2*(b-y) and 'inner_ramp' in style:
                    inset=round(.12*(b-y))
                    style['box']=x+inset,y,r-inset,b-inset//2
                layers.append((i,style))
            yield layers,result

def outline(layer,w,h):
    # A narrow outer highlight with antialiasing, never an opaque plate.
    radius=max(1,min(8,round(layer.height*.05),(w-layer.width)//2,(h-layer.height)//2))
    if layer.width+2*radius>w or layer.height+2*radius>h:return layer
    alpha=cv.copyMakeBorder(np.asarray(layer.getchannel('A')),radius,radius,radius,radius,cv.BORDER_CONSTANT)
    outer=Image.new('RGBA',(alpha.shape[1],alpha.shape[0]),'white')
    outer.putalpha(Image.fromarray(grow(alpha,radius)))
    outer.alpha_composite(layer,(radius,radius))
    return outer

def pigment_ramp(pic,style):
    """Measure repeated interior colours independently of the border."""
    import api_typeset as ts
    q=style['box']
    rgb=np.asarray(pic.crop(q))
    h,w=rgb.shape[:2]
    if h<36 or w<1.6*h:return
    ink=ts.color(style['ink'])
    if not ink or np.ptp(ink)<49:return
    fg=press_ink.near(rgb,ink,91)>0
    fg&=(np.ptp(rgb,axis=2)>53)&(rgb.max(2)>156)
    # Keep only samples close to the original hue. Reject the white halo,
    # complementary picture hues and mixed art in the line.
    tone=cv.cvtColor(rgb,cv.COLOR_RGB2HSV)[:,:,0].astype(int)
    hue=int(cv.cvtColor(np.uint8([[ink]]),cv.COLOR_RGB2HSV)[0,0,0])
    fg&=abs((tone-hue+90)%180-90)<21
    rows=np.flatnonzero(fg.sum(1)>.092*w)
    if len(rows)<.39*h:return
    colors=np.array([np.median(rgb[y,fg[y]],0) for y in rows])
    if np.ptp(np.percentile(colors,[10,90],axis=0),0).max()<44:return
    if np.median(abs(np.diff(colors,axis=0)).max(1))>10:return
    ramp=np.stack([np.interp(np.arange(h),rows,z) for z in colors.T],axis=1)
    style['inner_ramp']=np.uint8(cv.GaussianBlur(ramp[:,None,:],(1,3),.6))

def tint(layer,style):
    if 'inner_ramp' not in style:return layer
    import api_typeset as ts
    ink=np.float32(ts.color(style['ink']))
    outline=np.float32(ts.color(style['outline']))
    rgba=np.asarray(layer).copy()
    delta=rgba[:,:,:3].astype('float32')-outline
    v=ink-outline
    alpha=np.clip((delta@v)/max(1,v@v),0,1)
    valid=np.max(abs(delta-alpha[:,:,None]*v),axis=2)<26
    ramp=np.asarray(Image.fromarray(style['inner_ramp']).resize((1,layer.height)),np.float32)
    rgb=rgba[:,:,:3]
    rgb[valid]=np.clip(rgb+alpha[:,:,None]*(ramp-ink),0,255)[valid]
    return Image.fromarray(rgba)

"""Recover only supported residual strokes. Protect neighbours and score local fills."""
import cv2 as cv
import numpy as np

def grow(m,n):
    return cv.dilate(np.uint8(m),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,2*n+1)))!=0

def choose(raw,holes,candidates):
    """Compare boundary discontinuity and loss of texture. Retain all unmasked pixels."""
    rim=grow(holes,4)&~holes
    if not rim.any():return raw
    def detail(im):
        return np.abs(cv.Laplacian(cv.cvtColor(im,cv.COLOR_RGB2GRAY),cv.CV_32F))
    edge=grow(~holes,1)&holes
    target=np.percentile(detail(raw)[rim],78)
    def loss(im):
        gradient=detail(im)
        return float(np.mean(gradient[edge]))*.45+abs(np.percentile(gradient[holes],78)-target)*.55
    return min(candidates,key=loss)

def fills(raw,mask):
    marked=np.uint8(mask)*255
    for method in [cv.INPAINT_NS,cv.INPAINT_TELEA]:
        fill=cv.inpaint(raw,marked,3,method)
        yield fill
    # Copy repeating motifs only when context agrees on both sides of the hole.
    h,w=mask.shape
    if h*w>250000:return
    around=grow(mask,5)&~mask
    y,x=np.nonzero(around)
    if len(y)<16:return
    stride=max(1,len(y)//900)
    y,x=y[::stride],x[::stride]
    ref=raw[y,x].astype(np.int16)
    if ref.std(0).max()<8:return
    best=11
    selected=None
    for axis,n in enumerate([h,w]):
        for d in range(3,min(n//2,72)):
            dy,dx=(d,0) if axis==0 else (0,d)
            valid=(y+dy<h)&(x+dx<w)
            if valid.mean()<.4:continue
            iy,ix=y[valid]+dy,x[valid]+dx
            use=~mask[iy,ix]
            if use.sum()<.34*len(y):continue
            score=np.abs(ref[valid][use]-raw[iy[use],ix[use]]).mean()
            if score<best:best,selected=score,(dy,dx)
    if selected:
        dy,dx=selected
        out=fill.copy()
        y,x=np.nonzero(mask)
        for sign in [-1,1]:
            a,b=y+dy*sign,x+dx*sign
            k=(a>=0)&(b>=0)&(a<h)&(b<w)
            k[k]=~mask[a[k],b[k]]
            out[y[k],x[k]]=raw[a[k],b[k]]
        yield out

def retry(original,clean,core,rules,style,others):
    h,w=core.shape
    if not core.any() or h*w>500000:return
    blocked=rules.copy()
    x,y,r,b=style['box']
    for l,t,u,v in others:
        if l<r and u>x and t<b and v>y:
            blocked[max(0,t-y):v-y,max(0,l-x):u-x]=True
    raw=original.astype(np.int16)
    changed=np.abs(raw-clean).max(2)>25
    remain=core&~changed&~blocked
    if remain.sum()<3 or (core&changed).sum()<.12*core.sum():return
    # Detect residual fragments by contrast against a local low-frequency field.
    gray=cv.cvtColor(clean,cv.COLOR_RGB2GRAY)
    mid=np.median(gray)
    dark=mid>155 and np.median(gray[remain])<mid-56
    light=mid<125 and np.median(gray[remain])>mid+56
    if not (dark or light):return
    flat=(np.abs(gray-mid)<14).mean()>.70
    if not flat and style.get('face') not in ('pen','brush'):return
    tone=gray<mid-35 if dark else gray>mid+35
    connected=tone&~blocked
    n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(connected))
    l,t,u,v,p=stats.T
    # Lines leaving the text region and broad solid illustrations are not ink.
    ok=(p>=2)&(p<.085*h*w)&(u<.82*w)&(v<.82*h)
    ok&=(u<11*v)&(v<11*u)
    ok&=(np.bincount(ids[remain],minlength=n)>=np.maximum(2,.28*p))
    ok&=(l>0)&(t>0)&(l+u<w)&(t+v<h)
    ok[0]=False
    mask=grow(ok[ids],1)&~blocked
    if mask.sum()<3 or mask.mean()>.22:return
    trial=choose(clean,mask,fills(clean,mask))
    before=np.abs(gray[mask]-mid)
    after=np.abs(cv.cvtColor(trial,cv.COLOR_RGB2GRAY)[mask]-mid)
    if after.mean()+4>=before.mean():return
    clean[mask]=trial[mask]
    style['second_mask']=style.get('second_mask',0)+int(mask.sum())
    style['retry_gain']=int((remain&mask).sum())

def colored_pen(pic,style,box,ink,edge):
    """Only remove the colored fill and its supported rim on textured paper."""
    from PIL import Image
    hand=style.get('face') in ('pen','brush')
    lettered=style.get('role') in ('title','logo') and style.get('pressure',0)>20 and '\n' in style.get('source','')
    if not (style.get('auto_margin') and (hand or lettered)
            and style.get('surface')=='art' and edge and ink and max(edge)<100
            and np.ptp(ink)>65 and not style.get('emphasis') and not style.get('fx')):return
    l,t,r,b=box
    if min(r-l,b-t)<18 or (r-l)*(b-t)>280000:return
    tile=pic.crop(box)
    raw=np.asarray(tile,dtype=np.int16)
    x,y,u,v=style['box']
    inside=np.zeros(raw.shape[:2],bool)
    inside[max(y-t,0):v-t,max(0,x-l):u-l]=True
    # Saturation alone also detects illustrations. Use hue, edge adjacency and size.
    delta=raw-raw.mean(2,keepdims=True)
    axis=ink-np.mean(ink)
    ratio=(delta@axis)/(axis@axis)
    color=(np.abs(delta-ratio[:,:,None]*axis).max(2)<23)&(ratio>.39)&(ratio<1.6)
    near=(np.abs(raw-ink).max(2)<54)&color&inside
    dark=np.abs(raw-edge).max(2)<50
    if near.mean()<.012 or near.mean()>.32:return
    radius=max(2,min(5,round(style.get('em',0)*.105)))
    n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(color))
    hit=np.bincount(ids[near],minlength=n)
    p=stats[:,4]
    keep=(hit>=np.maximum(2,.17*p))&(p<.16*inside.sum())
    keep[0]=False
    body=keep[ids]&grow(inside,1)
    if body.sum()<.65*near.sum():return
    rim=dark&grow(body,radius)
    if rim.sum()<.23*body.sum():return
    # Thin glyphs may consist almost entirely of the outline. Include weak
    # pigment and the pieces of that keyline within one character pitch.
    weak=(np.abs(delta-ratio[:,:,None]*axis).max(2)<31)&(ratio>.14)&(ratio<1.6)
    shade=raw.mean(2)
    strokes=weak|(shade<np.median(shade)-37)
    strokes&=inside
    gap=max(5,min(18,round(style.get('em',0)*.57)))
    nearby=grow(body,gap)
    n,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(strokes))
    ok=np.bincount(labels[nearby],minlength=n)>.15*stats[:,4]
    ok[0]=False
    # Detached dots and voicing marks need not contain a high-saturation core.
    dots=(stats[:,4]<=max(15,gap*gap//4))&(stats[:,4]>1)
    dots&=np.bincount(labels[weak&inside],minlength=n)>0
    dots[0]=False
    mask=grow((nearby&ok[labels])|body|rim|(dots[labels]&grow(body,gap+5)),2)&grow(inside,1)
    if mask.mean()>.68:return
    rgb=np.asarray(tile)
    out=cv.inpaint(rgb,np.uint8(mask)*255,3,cv.INPAINT_NS)
    return box,Image.fromarray(out),Image.fromarray(np.uint8(mask)*255)


def faint_fringe(original,clean,core,rules,style,others):
    """Remove only low-contrast fringes on verified flat paper around erased glyphs."""
    if style.get('surface')!='plain' or style.get('outline') or style.get('fx'):return
    if not style.get('auto_margin') or core.size>260000 or min(core.shape)<9:return
    tint=np.median(clean,axis=(0,1))
    dist=np.abs(clean-tint).max(2)
    if (dist<11).mean()<.82:return
    raw=np.abs(original-tint).max(2)
    # On flat colored labels the inpainted field itself can be slightly
    # darker than the untouched stock. Calibrate against surviving paper.
    label=style.get('role') in ('caption','dialogue') and np.ptp(tint)>25
    if label:
        sample=(raw<16)&~grow(core,1)
        if sample.mean()>.15:
            ref=np.median(original[sample],axis=0)
            if np.percentile(np.abs(original[sample]-ref).max(1),80)<9:
                tint=ref
                dist=np.abs(clean-tint).max(2)
                raw=np.abs(original-tint).max(2)
    support=(raw<10)&~grow(core,1)
    if support.mean()<.13 or np.max(np.abs(np.median(original[support],axis=0)-tint))>5:return
    seed=core&(raw>62)&(dist<32)
    if seed.sum()<.51*core.sum():return
    mask=grow(seed,3 if label else 2)&(dist>=4)&(dist<31)&~rules
    if label:
        # Confine smoothed halos to the foreground and its immediate vicinity.
        mask|=grow(seed,3)&(raw>25)&(dist>1)&(dist<22)&~rules
    x,y,r,b=style['box']
    for l,t,u,v in others:
        if l<r and u>x and t<b and v>y:
            mask[max(0,t-y):v-y,max(0,l-x):u-x]=False
    mask&=~grow(dist>=31,1)
    if mask.any():
        clean[mask]=np.uint8(tint)
        style['fringe_pixels']=int(mask.sum())

def check_output(a,im):
    # Second independent OCR on the rendered crop. Require matching Japanese
    # kana to reject shapes shared by hanja, digits and Korean glyphs.
    from page_inventory import norm
    from difflib import SequenceMatcher
    import re,vision
    source=norm(a['source'])
    if len(source)<3 or not re.search('[ぁ-ヺ]',source):return
    if not (vision.OCR/'japan_PP-OCRv4_rec_infer.onnx').is_file():return
    rgb=np.asarray(im)
    if im.height>1.4*im.width:
        from page_inventory import handwriting
        s=handwriting(rgb,vision)
    else:
        s,score=vision.read(rgb,'japan')
        if score<.82:return
    hit=SequenceMatcher(None,source,norm(s),autojunk=False).find_longest_match()
    if hit.size>=3 and re.search('[ぁ-ヺ]',source[hit.a:hit.a+hit.size]):
        from layout_proof import warn
        warn(a,'합성 후 원문 재검출')

def paper(original,clean,core,rules,style,others,pic):
    """Retain the paper stock, and remove watercolour trapped in brush strokes."""
    if style.get('outline') or style.get('fx'):return
    pen=style.get('face') in ('pen','brush')
    caption=style.get('role')=='caption'
    if not pen and not caption:return
    h,w=core.shape
    if h*w>180000:return
    raw=original.astype(np.int16)
    bg=np.median(raw,axis=(0,1))
    delta=np.abs(raw-bg).max(2)
    plain=delta<13
    if caption and w>4*h and style.get('surface')=='plain':
        # Use the outer bands to estimate paper tint. A dense caption can occupy most of the centre.
        samples=np.vstack((raw[:2],raw[-2:])).reshape(-1,3)
        tint=np.median(samples,axis=0)
        if min(tint)>175 and (np.abs(samples-tint).max(1)<14).mean()>.69:
            bg=tint
            delta=np.abs(raw-bg).max(2)
            plain=delta<24
    if plain.mean()<(.25 if caption else .32) or min(bg)<170 or np.median(raw[core])>160:return
    avoid=rules.copy()
    x,y,r,b=style['box']
    for l,t,u,v in others:
        if l<r and u>x and t<b and v>y:
            avoid[max(0,t-y):v-y,max(0,l-x):u-x]=True
    repaired=np.abs(raw-clean).max(2)>28
    # Restore untouched substrate near thin glyphs, not a rectangle.
    if caption and plain.mean()>.25 and w>4*h and style.get('surface')=='plain':
        # Dense type biases the centre. Verify both paper margins independently.
        pad=max(3,min(h//3,10))
        if x>=pad and r+pad<=pic.width:
            sides=np.asarray(pic.crop((x-pad,y,r+pad,b)),dtype=np.int16)
            left,right=sides[:,:pad],sides[:,-pad:]
            c1,c2=[np.median(z,axis=(0,1)) for z in (left,right)]
            if (np.max(np.abs(c1-c2))<9 and np.max(abs(c1-bg))<32
                and all((np.abs(z-c).max(2)<9).mean()>.68 for z,c in ((left,c1),(right,c2)))):
                tone=np.linspace(c1,c2,w)[None,:,:]
                near=np.abs(clean.astype(np.int16)-tone).max(2)<35
                matte=(grow(core,3)|repaired)&near&~avoid
                clean[matte]=np.uint8(np.broadcast_to(tone,clean.shape)[matte])
                style['tint_repair']=int(matte.sum())
                return
        rim=plain&~avoid
        clean[rim]=original[rim]
        seed=(delta>24)&~avoid
        n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(seed))
        l,t,u,v,p=stats.T
        keep=(u<2*h)&(v<.98*h)&(p<.12*w*h)
        keep&=np.bincount(ids[core&repaired],minlength=n)>0
        keep[0]=False
        mask=grow(keep[ids],1)&~avoid
        repair=(repaired|mask|((delta>15)&grow(core,2)))&~avoid
        if repair.any() and repair.mean()<.95:
            # Limit repainting to changed pixels, preserve any existing edge outside.
            clean[repair]=np.median(original[plain],axis=0)
            style['tint_repair']=int(repair.sum())
        return
    if not pen or style.get('emphasis') or style.get('surface')!='art':return
    if (core&repaired).sum()<.32*core.sum() or min(h,w)<22:return
    # Restrict secondary colors to small connected islands enclosed by
    # actual removed ink. Never flood the surrounding illustration.
    tinted=(np.ptp(raw,axis=2)>30)&(delta>32)&~avoid
    n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(tinted))
    for i in range(1,n):
        l,t,u,v,p=stats[i]
        if p<6 or p>.23*h*w or max(u,v)>.78*max(w,h):continue
        island=ids==i
        edge=grow(island,4)&~island
        if (core&repaired&edge).sum()<.08*max(1,edge.sum()) and (core&edge).sum()<.18*max(1,edge.sum()):continue
        if (grow(core,8)&island).sum()<.28*p:continue
        mask=(grow(island,4)|grow(core&grow(island,6),2))&~avoid
        ring=grow(mask,4)&~mask&plain
        if not ring.any():continue
        clean[mask]=np.median(original[ring],axis=0)
        style['pigment_mask']=style.get('pigment_mask',0)+int(mask.sum())

def paper_spill(pic,page,a,rows,guards):
    """Undo color bleeding between adjacent oblique labels on verified white stock."""
    from PIL import Image
    from api_typeset import color
    if (a.get('role') not in ('text','title') or a.get('surface')!='plain' or
        not a.get('auto_margin') or not 3<=abs(a.get('angle',0))<=32 or
        (a.get('outline') and min(color(a['outline']) or (0,))<235) or a.get('fx') or a.get('emphasis')):return
    l,t,r,b=a['box']
    h,w=b-t,r-l
    ink=color(a['ink'])
    if not ink or max(ink)>95 or w<2*h or w*h>380000 or h<20:return
    neighbors=[z for z in rows if z is not a and z.get('role') in ('text','title')
               and abs(z.get('angle',0)-a['angle'])<=4 and z.get('surface')=='plain'
               and min(r,z['box'][2])-max(l,z['box'][0])>w*.3
               and min(abs(t-z['box'][3]),abs(b-z['box'][1]))<h*.28]
    if not neighbors:return
    pad=max(4,min(20,round(h*.12)))
    q=max(0,l-pad),max(0,t-pad),min(pic.width,r+pad),min(pic.height,b+pad)
    raw=np.asarray(pic.crop(q))
    clean=np.array(page.crop(q))
    white=raw.min(2)>241
    if white.mean()<.54 or (clean.min(2)>232).mean()<.82:return
    field=np.median(raw[white],axis=0)
    if np.percentile(np.abs(raw[white]-field),90)>5:return
    changed=np.abs(raw.astype(np.int16)-clean).max(2)>22
    if (changed&(raw.max(2)<80)).mean()<.045:return
    avoid=np.zeros_like(white)
    for x,y,u,v in guards:
        if x<q[2] and y<q[3] and u>q[0] and v>q[1]:
            avoid[max(0,y-q[1]):v-q[1],max(0,x-q[0]):u-q[0]]=True
    # White pixels must remain white. Leave the neighboring glyphs to
    # their own pass and restore color detail that a broad fill overwrote.
    spill=changed&white&~avoid
    clean[spill]=raw[spill]
    chrome=(np.ptp(raw,axis=2)>32)&(raw.min(2)>48)
    unrelated=changed&chrome&~avoid
    for z in neighbors:
        x,y,u,v=z['box']
        if x<q[2] and y<q[3] and u>q[0] and v>q[1]:
            unrelated[max(0,y-q[1]):v-q[1],max(0,x-q[0]):u-q[0]]=False
    clean[unrelated]=raw[unrelated]
    # Original black ink surrounded by paper may have been filled with
    # a sample of red ink or a nearby illustration. Verify its own rim.
    dark=(raw.max(2)<215)&(np.ptp(raw,axis=2)<17)
    count,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(dark))
    x,y,u,v,p=stats.T
    ok=(x>0)&(y>0)&(x+u<white.shape[1])&(y+v<white.shape[0])&(p>3)&(p<.13*w*h)
    ok&=np.bincount(ids[changed],minlength=count)>.6*p
    ok[0]=False
    for i in np.flatnonzero(ok)[:256]:
        mask=ids==i
        ring=grow(mask,2)&~mask
        if (ring&white).sum()<.56*ring.sum():continue
        clean[grow(mask,1)&~avoid&~chrome]=field
    trace=(np.ptp(raw,axis=2)<14)&(np.ptp(clean,axis=2)>4)&(clean.max(2)>238)
    fringe=grow(spill,2)&trace&~avoid
    clean[fringe]=field
    page.paste(Image.fromarray(clean),q)

def clipped_edges(pic,page,a,blocked):
    """Recover straddling glyphs and paired punctuation on a confirmed white field."""
    from api_typeset import color
    from PIL import Image
    import re
    if (a.get('surface')!='plain' or not a.get('auto_margin') or a.get('vertical')
            or a.get('outline') or a.get('fx') or a.get('role') not in ('title','caption','text')):return
    l,t,r,b=a['box']
    w,h=r-l,b-t
    if w<h*1.55 or h<14 or h>160 or h*w>250000:return
    pen=color(a['ink'])
    if not pen or min(pen)>120:return
    pad=max(6,min(25,round(h*.35)))
    q=max(l-pad,0),max(t-pad,0),min(r+pad,pic.width),min(b+pad,pic.height)
    raw=np.asarray(pic.crop(q))
    clean=np.array(page.crop(q))
    l,t,r,b=l-q[0],t-q[1],r-q[0],b-q[1]
    if (clean[t:b,l:r].min(2)>234).mean()<.84:return
    H,W=clean.shape[:2]
    inside=np.zeros((H,W),bool)
    inside[t:b,l:r]=True
    guard=np.zeros_like(inside)
    for i,j,k,m in blocked:
        if i<q[2] and j<q[3] and k>q[0] and m>q[1]:
            guard[max(0,j-q[1]):m-q[1],max(0,i-q[0]):k-q[0]]=True
    fg=raw.min(2)<176
    erased=fg&(clean.min(2)>232)
    if (erased&inside).sum()<.045*h*w:return
    n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(fg))
    x,y,u,v,p=stats.T
    survived=fg&~erased
    same=np.abs(raw.astype(np.int16)-pen).max(2)<50
    valid=(p>=4)&(x>0)&(y>0)&(x+u<W)&(y+v<H)&(u<=h)&(v<=h)
    removed=np.bincount(ids[erased&inside],minlength=n)
    valid&=np.bincount(ids[guard],minlength=n)==0
    valid[0]=False
    ok=valid&(removed>=.44*p)&(np.bincount(ids[same],minlength=n)>.44*p)
    # Only extend sideways across a cut made by the previous erasure.
    ok&=((x<l)&(x+u>l))|((x<r)&(x+u>r))
    if re.search(r'[!！]{2,}$',a.get('source','').strip()):
        # Match the second stem to an erased stem by dimensions and alignment.
        dark=raw.max(2)<90
        stems=valid&(v>=1.5*u)&(v<.55*h)&(v>=6)&(y>=t)&(y+v<=b)
        stems&=np.bincount(ids[dark],minlength=n)>.55*p
        erased_count=np.bincount(ids[erased],minlength=n)
        for i in np.flatnonzero(stems&(erased_count>.48*p)&(removed>0)&(abs(x-r)<=pad)):
            twins=stems&(x>x[i]+u[i])&(x-x[i]<=3*u[i])&(abs(y-y[i])<=2)
            twins&=(abs(u-u[i])<=1)&(abs(v-v[i])<=2)&(abs(p-p[i])<.25*p[i])
            for j in np.flatnonzero(twins):
                dots=valid&(abs(x+u/2-x[j]-u[j]/2)<u[j])&(abs(y-y[j]-v[j])<=3)
                dots&=(u<=u[j]+1)&(v<=u[j]+1)&(abs(u-v)<=2)
                if dots.any():
                    ok[j]=True
                    ok|=dots
                    ok|=valid&(abs(x+u/2-x[i]-u[i]/2)<u[i])&(abs(y-y[i]-v[i])<=3)&(u<=u[i]+1)&(v<=u[i]+1)
    wipe=grow(ok[ids]&survived,1)&~guard
    if not wipe.any() or wipe.sum()>.05*w*h:return
    ring=grow(wipe,2)&~wipe
    if not ring.any() or (clean[ring].min(1)>226).mean()<.84:return
    clean[wipe]=np.median(clean[ring],axis=0)
    page.paste(Image.fromarray(clean),q)
    a['edge_pixels']=int(wipe.sum())

def keyline_fragments(pic,page,a,blocked):
    """Clean a severed inner white rim only if enclosed by matching backing."""
    from PIL import Image
    if not a.get('auto_margin') or a.get('role') not in ('title','logo'):return
    fx=a.get('fx') or {}
    if 'gradient' not in fx or 'rim' not in fx or not a.get('outline'):return
    from api_typeset import color
    edge=color(a['outline'])
    base=color(fx['rim'][0])
    if not edge or not base or min(edge)<205 or max(base)>200 or np.ptp(base)<40:return
    l,t,r,b=a['box']
    if r-l<2*(b-t) or b-t<24 or (r-l)*(b-t)>450000:return
    pad=min(14,max(6,(b-t)//8))
    q=max(0,l-pad),max(0,t-pad),min(page.width,r+pad),min(page.height,b+pad)
    rgb=np.array(page.crop(q))
    raw=np.asarray(pic.crop(q))
    h,w=rgb.shape[:2]
    inside=np.zeros((h,w),bool)
    inside[t-q[1]:b-q[1],l-q[0]:r-q[0]]=True
    support=np.abs(rgb.astype(np.int16)-base).max(2)<36
    if support[inside].mean()<.66:return
    cleaned=support&inside&(np.abs(raw.astype(np.int16)-rgb).max(2)>55)
    if cleaned.sum()<.15*inside.sum():return
    bright=(rgb.min(2)>148)&(np.ptp(rgb,axis=2)<83)
    n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(bright))
    x,y,u,v,p=stats.T
    ok=(x>0)&(y>0)&(x+u<w)&(y+v<h)&(p>4)&(np.minimum(u,v)<=pad*.6)
    ok&=(np.maximum(u,v)>=np.minimum(u,v)*3)
    ok&=np.bincount(ids[grow(cleaned,2)],minlength=n)>.18*p
    ok[0]=False
    avoid=np.zeros((h,w),bool)
    for x,y,u,v in blocked:
        if x<q[2] and y<q[3] and u>q[0] and v>q[1]:
            avoid[max(0,y-q[1]):v-q[1],max(0,x-q[0]):u-q[0]]=True
    for i in np.flatnonzero(ok):
        mask=grow(ids==i,1)
        ring=grow(mask,2)&~mask
        if (mask&avoid).any() or not ring.any() or support[ring].mean()<.80:continue
        rgb[mask]=np.median(rgb[ring&support],axis=0)
        a['keyline_pixels']=a.get('keyline_pixels',0)+int(mask.sum())
    if a.get('keyline_pixels'):page.paste(Image.fromarray(rgb),q)

def crossing(pic,page,a,rows):
    """Follow a thin original curve through the crop, including oblique balloon walls."""
    from PIL import Image
    x,y,r,b=a['box']
    if a.get('role') not in ('effect','dialogue','text','caption'):return
    if min(b-y,r-x)<12 or (b-y)*(r-x)>400000:return
    margin=max(5,min(22,round(min(b-y,r-x)*.12)))
    q=max(0,x-margin),max(0,y-margin),min(pic.width,r+margin),min(pic.height,b+margin)
    raw=np.asarray(pic.crop(q))
    gray=cv.cvtColor(raw,cv.COLOR_RGB2GRAY)
    if (gray>205).mean()<.5:return
    clean=np.array(page.crop(q))
    erased=(gray<115)&(cv.cvtColor(clean,cv.COLOR_RGB2GRAY)>180)
    if erased.sum()<6:return
    h,w=gray.shape
    n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(gray<115))
    valid=np.zeros(n,bool)
    for i in np.unique(ids[erased]):
        if not i:continue
        l,t,u,v,p=stats[i]
        if max(u,v)<.45*min(w,h) or p>max(u,v)*min(12,.10*min(w,h)):continue
        sides=int(l==0)+int(t==0)+int(l+u==w)+int(t+v==h)
        if sides<2:continue
        yy,xx=np.nonzero(ids==i)
        # A frame may meet adjacent sides. Exclude tangles and letter shapes.
        major,minor=(yy,xx) if v>=u else (xx,yy)
        if np.bincount(major).max()>max(10,3*p/max(u,v)):continue
        poly=np.polyfit(major,minor,2)
        if np.std(minor-np.polyval(poly,major))>max(2.4,.48*p/max(u,v)):continue
        if (erased&(ids==i)).sum()>.83*p:continue
        valid[i]=True
    if not valid.any():return
    keep=grow(valid[ids],1)&(gray<227)
    for row in rows:
        if row is a:continue
        l,t,u,v=row['box']
        if l<q[2] and u>q[0] and t<q[3] and v>q[1]:
            keep[max(0,t-q[1]):v-q[1],max(0,l-q[0]):u-q[0]]=False
    keep&=grow(erased,2)
    if keep.any():
        a['curve_protected']=int(keep.sum())
        page.paste(pic.crop(q),q,Image.fromarray(np.uint8(keep)*255))
        return q,Image.fromarray(np.uint8(keep)*255)

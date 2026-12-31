"""Estimate a run from its foreground components, independent of OCR padding."""
import cv2 as cv
import numpy as np
import lettering
from text_regions import distance,expand


def _axis(box,neighbours):
    """Separate only stacked lines, not a vertical caption split by OCR."""
    x,y,r,b=box
    middle=(y+b)*.5
    low=y
    high=b
    for l,t,u,d in neighbours:
        overlap=min(r,u)-max(x,l)
        if overlap<.5*min(r-x,u-l) or t>=b or d<=y:continue
        m=(t+d)*.5
        if abs(m-middle)<.4*min(d-t,b-y):continue
        if m<middle:low=max(low,(d+y)//2)
        else:high=min(high,(b+t)//2)
    return low,high


def components(src,box,neighbours):
    """Re-check boundary-touching ink with extra context on a print surface.

    The outer paper can be the same colour as the letters. Estimate substrate
    in the interior and separate the continuous exterior by connectivity.
    """
    x,y,r,b=box
    h,w=b-y,r-x
    if h<10 or w<h or w*h>850000:return
    low,high=_axis(box,neighbours)
    if high-low<.55*h:return
    inner=src[low+(high-low)//8:high-(high-low)//8,x+w//7:r-w//7]
    sample=inner.reshape(-1,3)
    if not len(sample):return
    sample=sample[::max(1,len(sample)//8000)]
    bins=(sample.astype('int32')//24)@np.array([121,11,1])
    hist=np.bincount(bins)
    if hist.max()<.15*len(sample):return
    bg=np.median(sample[bins==hist.argmax()],0).astype('uint8')
    # A tight detector rectangle can cross the apex of an ideograph. Classify
    # a touching component by its real extent outside the detected line.
    l,t,u,d=expand(box,max(3,round(.15*h)),src.shape)
    tile=src[t:d,l:u]
    diff=distance(tile,bg)
    field=diff[low-t:high-t,x-l:r-l]
    near=(field<25).mean()
    if near<.35:return
    peak=np.percentile(field,97)
    if peak<40:return
    raw=(diff>max(22,.29*peak)).astype('uint8')
    # Thin rules (underlined hyperlinks, table borders) can connect every
    # glyph into one page-wide component. Split before measuring, then keep
    # the rule out of the actual cleanup mask as well.
    rule=np.zeros(len(raw),bool)
    if w>3.5*h:
        rule=((diff[:,x-l:r-l]>max(19,.17*peak)).mean(1)>.78)&(np.arange(len(raw))+t>=high-.27*(high-low))
        if rule.sum()>max(3,.17*h):rule[:]=False
        raw[rule]=0
    n,lab,stats,_=cv.connectedComponentsWithStats(raw)
    a,c,ww,hh,area=stats.T
    center=(low+high)/2
    v=high-low
    limited=((a>0)&(c>0)&(a+ww<u-l)&(c+hh<d-t)&
             (a+ww/2+l>=x)&(a+ww/2+l<r)&
             (np.abs(c+hh/2+t-center)<.47*v)&
             (ww<min(w*.74,2.2*v))&(hh<1.12*v)&
             (a+l>=x-.11*v)&(a+l+ww<=r+.11*v)&
             (c+t>=low-.14*v)&(c+t+hh<=high+.14*v))
    limited[0]=False
    ink=limited[lab].astype('uint8')
    ax,ay,iw,ih=cv.boundingRect(ink)
    span=.36 if v<.9*h else .49
    if iw<span*w or ih<max(6,.36*v) or not .052<ink.sum()/(iw*ih)<.60:return
    # Reject a picture or a false background model. On clean paper, ink
    # anti-aliasing runs between two colours, including very thin strokes.
    solid=(ink>0)&(diff>=.77*peak)
    if solid.sum()<.08*ink.sum():return
    fg=np.median(tile[solid],0)
    vec=fg-bg
    if np.max(abs(vec))<38:return
    delta=tile.astype('float32')-bg
    error=np.max(abs(delta-((delta*vec).sum(2)/(vec@vec))[...,None]*vec),2)
    if (error[ink>0]>31).mean()>.05:return
    step=max(1,min(5,round(.12*ih)))
    clear=cv.dilate(ink,np.ones((step*2+1,)*2,'uint8'))>0
    # Protect borders and adjacent lines inside over-wide recognition boxes.
    protected=(raw>ink)
    if np.count_nonzero(protected&clear)>.08*ink.sum():return
    clear&=~protected
    clear[rule]=False
    ring=diff[clear&(ink==0)]
    if not ring.size or np.median(ring)>max(25,.13*peak):return
    if (diff[ay:ay+ih,ax:ax+iw]<25).mean()<.35:return
    # Restrict the working box to the measured ink and its antialiased edge.
    i,j,k,m=cv.boundingRect(clear.astype('uint8'))
    roi=np.s_[j:j+m,i:i+k]
    rest=diff[roi][~clear[roi]&~rule[j:j+m,None]]
    if rest.size<.09*k*m or np.percentile(rest,90)>26:return
    bounds=l+i,t+j,l+i+k,t+j+m
    core=((ink>0)&(diff>=.48*peak)).astype('uint8')
    return bounds,bg,clear[roi].astype('uint8'),tuple(map(int,fg)),core[roi]


def decorated(src,box,source):
    """Find the dominant type on flat colour even when ornaments touch the line."""
    import re
    s=''.join(source.split())
    x,y,r,b=box
    w,h=r-x,b-y
    if (h<24 or w<2.45*h or w*h>850000 or not 4<=len(s)<=36
            or not re.fullmatch('[ぁ-ヺ一-鿿ー々0-9０-９]+',s)
            or not re.search('[ぁ-ヺ一-鿿]',s)):return
    pitch=w/len(s)
    if not .30*h<pitch<1.65*h:return
    patch=src[y:b,x:r]
    bg=np.median(patch.reshape(-1,3)[::3],axis=0)
    if np.ptp(bg)<45 or np.mean(distance(patch,bg)<19)<.53:return
    # Prefer aligned, neutral marks to saturated decorative artwork.
    white=np.min(patch,2)>226
    black=np.max(patch,2)<35
    fgset=white if white.sum()>black.sum() else black
    colour=fgset.mean()<.052
    if colour:
        # Look for the second dominant colour inside the middle of the line.
        # Avoid sampling the corners of a rounded label as foreground.
        mid=patch[h//4:h-h//4,w//10:w-w//10]
        vivid=mid[distance(mid,bg)>85]
        if len(vivid)<.13*mid.shape[0]*mid.shape[1]:return
        fg=np.median(vivid,axis=0)
        if (abs(vivid-fg).max(1)<54).mean()<.82:return
    else:
        fg=np.median(patch[fgset],axis=0)
    if max(abs(fg-bg))<82:return
    top=max(0,y-round(.32*h))
    base=min(len(src),b+round(.34*h))
    tile=src[top:base,x:r]
    vec=(fg-bg).astype('float32')
    delta=tile.astype('float32')-bg.astype('float32')
    alpha=(delta*vec).sum(2)/(vec@vec)
    err=abs(delta-alpha[...,None]*vec).max(2)
    strong=((alpha>.53)&(alpha<1.5)&(err<88) if colour else distance(tile,fg)<32).astype('uint8')
    _,ids,stats,_=cv.connectedComponentsWithStats(strong)
    l,t,u,v,area=stats.T
    cy=t+v/2+top
    major=((u>.12*pitch)&(u<1.55*pitch)&(v>.32*pitch)&(v<1.12*h)&
           (area>.026*pitch**2)&(abs(cy-(y+b)/2)<.39*h)&(l>0)&(l+u<w))
    if major.sum()<3:return
    centre=np.median(cy[major])
    size=np.median(v[major])
    major&=(abs(cy-centre)<(.76 if colour else .43)*size)&(v>.49*size)
    if major.sum()<3:return
    left=min(l[major])
    right=max((l+u)[major])
    if right-left<.65*w or abs((left+right)/2-w/2)>.11*w:return
    # Detached strokes and punctuation within the line, away from ornaments.
    small=((l>=left)&(l+u<=right)&(abs(cy-centre)<.54*size)&
           (area>.004*pitch**2)&(v<.72*size))
    if colour:
        # Also keep short, detached strokes of kana beside large ideographs.
        small=(abs(cy-centre)<1.04*size)&(l>0)&(l+u<w)&(area>.007*pitch**2)&(v<.72*size)
        # Include dots immediately above or below the body, even when the
        # font uses taller capitals. Leave separated border motifs alone.
        upper=min(t[major])
        lower=max((t+v)[major])
        small|=((l>=left)&(l+u<=right)&(t+v>=upper-.10*size)&(t<=lower+.10*size)&
                (u<.42*pitch)&(v<.42*pitch)&(area>.005*pitch**2))
    core=(major|small)[ids]
    a,c,iw,ih=cv.boundingRect(core.astype('uint8'))
    if not (.51*pitch<ih<(2.1 if colour else 1.44)*pitch and .095<core.sum()/(iw*ih)<.57):return
    if colour:
        if np.mean(distance(tile[c:c+ih,a:a+iw],bg)<22)<.42:return
        if np.count_nonzero((strong.astype(bool)&~core)[c:c+ih])>.015*core.sum():return
    if np.mean(err[c:c+ih,a:a+iw]>40)>.085:return
    # Don't erase unrelated colour or strokes belonging to adjacent lines.
    clear=cv.dilate(core.astype('uint8'),np.ones((7,7),'uint8')).astype(bool)
    clear&=(err<(60 if colour else 32))&((strong==0)|core)
    clear|=core
    i,j,k,m=cv.boundingRect(clear.astype('uint8'))
    roi=np.s_[j:j+m,i:i+k]
    bounds=x+i,top+j,x+i+k,top+j+m
    return bounds,bg.astype('uint8'),clear[roi].astype('uint8'),tuple(map(int,fg)),core[roi].astype('uint8')


def confirmed_lines(src,rows,translations,duplicates):
    """Promote a second read only if it accounts for the same localized fragment."""
    import print_overlap as po
    result={}
    for i,((box,source,lang),text) in enumerate(zip(rows,translations)):
        if not getattr(box,'evidence_note',False) or not text or source==text or i in duplicates:continue
        s=po._plain(source)
        l,t,r,b=box
        for j,((q,partial,language),tr) in enumerate(zip(rows,translations)):
            if j in duplicates or type(q)!=tuple or lang!=language or not tr or po._plain(tr)!=po._plain(text):continue
            part=po._plain(partial)
            if not 2<=len(part)<len(s) or s.count(part)!=1:continue
            x,y,z,d=q
            pitch=(r-l)/len(s)
            expected=l+pitch*(s.index(part)+len(part)/2)
            if (abs((x+z)/2-expected)>.55*pitch or abs(z-x-pitch*len(part))>.85*pitch
                    or min(d,b)-max(y,t)<.71*(b-t) or abs(y+d-b-t)>.75*(b-t)):continue
            measured=decorated(src,box,source)
            if measured is not None:
                result[i]=measured
                duplicates[j]=i
    return result


def common_faces(rects,signals,family,sources=None):
    """Infer one typeface/weight for repeated aligned labels and body copy."""
    groups=[]
    for idx,(fg,bg,core) in signals.items():
        x,y,w,h=rects[idx]
        if w<2.2*h or h<9:continue
        active=[idx]
        for g in groups[:]:
            for j in g:
                l,t,u,v=rects[j]
                other,ground,_=signals[j]
                if min(h,v)<.76*max(h,v) or max(y-t-v,t-y-h)>1.6*max(h,v):continue
                if min(abs(x-l),abs(x+w-l-u),abs(x+w/2-l-u/2))>.37*min(h,v):continue
                if np.max(abs(np.asarray(fg,float)-other))>18 or np.max(abs(np.asarray(bg,float)-ground))>18:continue
                active.extend(g)
                groups.remove(g)
                break
        groups.append(active)
    result={}
    for group in groups:
        if len(group)<2:continue
        values=[signals[i][2] for i in group]
        thick,straight,contrast,var=np.median([lettering.features(a) for a in values],0)
        density=np.median([a.sum()/np.prod(rects[i][2:]) for a,i in zip(values,group)])
        if len(group)==2:
            # A wrapped line can end in a much shorter fragment. Require
            # close leading and regular stroke widths before sharing type.
            i,j=group
            x,y,w,h=rects[i]
            l,t,u,v=rects[j]
            if (max(t-y-h,y-t-v)>.74*min(h,v) or min(w,u)>.56*max(w,u)
                    or var>.34 or straight<.58):
                # Repeated printed headings can have similar widths. Require
                # matching foreground, height and stroke density on both lines.
                shapes=[lettering.features(a) for a in values]
                if (not sources or min(h,v)<.88*max(h,v) or min(h,v)<12
                        or max(t-y-h,y-t-v)>.83*min(h,v)
                        or abs(shapes[0][0]-shapes[1][0])>.04
                        or min(a[1] for a in shapes)<.56):continue
        weight=round(np.interp(density,[.09,.18,.26,.37,.47],[300,425,550,700,900])/50)*50
        family_name=family or ('Noto Serif KR' if contrast>1.52 and var>.25 else lettering.SANS)
        if sources and not family:
            import optical_type
            votes=[optical_type.probe(signals[i][2],sources[i]) for i in group[:5]]
            reliable=[v for v in votes if v and v[3]>.025 and v[2]>.66]
            if reliable and len(reliable)*2>=min(5,len(group)):
                family_name=max((lettering.SANS,'Noto Serif KR'),key=lambda k:sum(v[3] for v in reliable if v[0]==k))
                weight=int(np.median([v[1] for v in reliable if v[0]==family_name]))
        edge=min(('center','left','right'),key=lambda edge:np.ptp(
            [rects[i][0]+{'left':0.,'center':.5,'right':1.}[edge]*rects[i][2] for i in group]))
        height=round(np.median([rects[i][3] for i in group]))
        longest=max(rects[i][2] for i in group)
        for i in group:
            result[i]=(family_name,weight,edge,height,longest)
    return result


def available(src,rect,boxes,guides,bg):
    """Only borrow empty space inside the column defined by peer lines."""
    x,y,w,h=rect
    _,_,edge,height,longest=guides
    if edge=='center' or w==longest:return w
    extra=min(3*h,longest-w)
    low=max(0,y-max(1,(height-h)//2))
    high=min(len(src),y+h+max(1,(height-h)//2))
    if edge=='left':
        strip=src[low:high,x+w:min(src.shape[1],x+w+extra)]
    else:
        strip=src[low:high,max(0,x-extra):x][:,::-1].copy()
    if not strip.size:return w
    # The first few columns may include the antialias fringe of this row.
    # Avoid another paragraph, rule, or any non-uniform part of the image.
    line=distance(strip,bg).max(0)
    line[:1]=0
    stops=np.flatnonzero(line>19)
    count=int(stops[0]) if len(stops) else len(line)
    for l,t,r,b in boxes:
        if t>=high or b<=low:continue
        if edge=='left' and l>=x+w:count=min(count,l-x-w)
        if edge=='right' and r<=x:count=min(count,x-r)
    return w+max(0,count-max(2,height//6))


def faint_ink(tile,mask,bg,fg,speech=False):
    """Recover diffuse ink when a blur blends glyphs into a light substrate.

    Validate a single ink-to-substrate colour line. Reject arbitrary textures,
    keep boundary-connected decoration, and never fill strong overlaid marks.
    """
    h,w=mask.shape
    unit=min(h,w)
    if unit<14 or h*w>600000:return
    vec=np.float32(fg)-bg
    contrast=np.max(abs(vec))
    if not 37<=contrast<=132:return
    delta=np.float32(tile)-bg
    alpha=(delta@vec)/(vec@vec)
    if h>1.65*w and not speech:
        # A superimposed strip can be much darker than the faded print and
        # skew the fit enough to make the entire soft mask fail. Fit only
        # the print side of the transition. Leave the whole strip intact.
        heavy=(alpha>1.36).mean(axis=1)>.22
        ends=[]
        for a,strong in ((alpha,heavy),(alpha[::-1],heavy[::-1])):
            span=0
            if strong[0]:
                crossing=np.flatnonzero(np.median(a,axis=1)<.45)
                if len(crossing) and 0<crossing[0]<.24*h:
                    span=int(crossing[0])
            ends.append(span)
        start,end=ends[0],h-ends[1]
        if any(ends) and end-start>.70*h:
            bounded=faint_ink(tile[start:end],mask[start:end],bg,fg)
            if bounded is not None:
                return np.pad(bounded,((start,h-end),(0,0)))
    err=np.max(abs(delta-alpha[...,None]*vec),axis=2)
    field=err[alpha<1.52]
    if field.size<.76*h*w or np.percentile(field,93)>20 or np.median(field)>10:return
    raw=((alpha>.36)&(alpha<1.52)&(err<22)).astype('uint8')
    n,ids,stats,_=cv.connectedComponentsWithStats(raw)
    mass=np.bincount(ids[mask>0],minlength=n)
    x,y,u,v,m=stats.T
    if speech:
        keep=mass>.35*m
    else:
        # Diffuse outlines may contain the end of a neighbouring icon, or
        # the edge of another line. These usually enter from the crop edge.
        keep=(mass>.2*m)&(x>0)&(y>0)&(x+u<w)&(y+v<h)
        if h>1.65*w:
            # A thin disconnected cap or accent can sit above the first
            # vertical character and never intersect the original mask.
            keep|=((u>.1*w)&(u<.86*w)&(v>.04*w)&(v<1.35*w)&
                   (x>.06*w)&(x+u<.94*w)&(y>0)&(y+v<h))
            # Recover the part above a dark watermark without painting it.
            keep|=((mass>.2*m)&(x>.08*w)&(x+u<.92*w)&(v<h*.65)&(m>.006*w*w))
    keep[0]=False
    core=keep[ids]
    if core.sum()<.5*raw.sum() or core.mean()<.045:return
    # A detached stroke can have weaker contrast than all major stems.
    # Recover only small pieces inside the measured advance of the run.
    if w>1.45*h and not speech:
        l,t,width,height=cv.boundingRect(core.astype('uint8'))
        inside=((x>l)&(x+u<l+width)&(y+v/2>=t)&(y+v/2<t+height)&
                (u<.47*height)&(v<.47*height)&(y+v<h))
        core|=inside[ids]
    # Require a feathered transition, not opaque flat art or an outlined UI.
    if np.count_nonzero((alpha>.13)&(alpha<.36))<.055*core.sum():return
    margin=max(2,min(7,round(unit*.07)))
    near=cv.dilate(core.astype('uint8'),np.ones((margin*2+1,)*2,'uint8'))>0
    other=(raw>0)&~core
    side=max(1,margin//2)*2+1
    guard=cv.dilate(other.astype('uint8'),np.ones((side,side),'uint8'))>0
    clear=core|(near&~guard&(err<25)&(alpha<1.52))
    if speech:
        clear|=(mask>0)&(alpha<2)&(err<50)
    # Limit incidental edits in nearly blank margins to the text side of
    # protruding icons, including compression noise on a sharp diagonal.
    if w>h and not speech:
        left=np.max(u[(x==0)&~keep&(u<w/3)],initial=0)
        right=np.min(x[(x+u==w)&~keep&(u<w/3)],initial=w)
        l,_,width,_=cv.boundingRect(core.astype('uint8'))
        if left:clear[:,:min(l,left+2)]=False
        if right<w:clear[:,max(l+width,right-2):]=False
    if h>1.65*w:
        # Preserve high-opacity material crossing either end of a column.
        strong=(alpha>1.5).mean(axis=1)>.055
        for rows in (clear,clear[::-1]):
            scan=strong if rows is clear else strong[::-1]
            if scan[0]:
                edge=np.flatnonzero(~scan)
                if not len(edge):return
                rows[:edge[0]]=False
    surrounding=near&~clear&~guard&(alpha>.2)
    if (np.count_nonzero(surrounding)>.08*core.sum() or
        np.count_nonzero((alpha<.16)&(err<15))<.20*h*w):return
    return clear.astype('uint8')

"""Recover printed display lettering over illustrations from the bright (or dark)
interior of the strokes. Recognition padding can include another entire baseline."""
import re
import unicodedata
from difflib import SequenceMatcher
import cv2 as cv
import numpy as np
from PIL import Image, ImageFilter
import lettering as lt
import print_layout


class Display(tuple):
    poster=True
    display=True


class Mark(tuple):
    caption=True
    display=True
    kind='wordmark'
    logo=None


def ellipse(radius):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)


def measure(roi):
    h,w=roi.shape[:2]
    if h<32 or w<3.2*h or w*h>4000000:return
    g=cv.cvtColor(roi,cv.COLOR_RGB2GRAY)
    if np.percentile(np.ptp(roi,axis=2),75)<35:return
    low,mid,high=np.percentile(g,[7,48,94])
    if high-low<86 or g.std()<31:return
    # The glyph and rim together may occupy most of a bold line.
    # Determine polarity from the surrounding margin in that case.
    margin=max(1,h//12)
    surround=np.median(np.concatenate((g[:margin],g[-margin:])))
    invert=surround>145 if abs(surround-mid)>28 else mid>145
    if invert:g=255-g
    lo,mid,hi=np.percentile(g,[10,48,96])
    if hi-mid<58:return
    cutoff=max(mid+.46*(hi-mid),hi-72)
    mask=((g>=cutoff)&(np.ptp(roi,2)<115)).astype('uint8')
    n,labels,stats,_=cv.connectedComponentsWithStats(mask)
    take=np.zeros(n,np.uint8)
    for i,(x,y,u,v,count) in enumerate(stats[1:].tolist(),1):
        if (y==0 or y+v>=h or ((x==0 or x+u==w) and v<h*.23) or u>w*.58 or v<max(3,h*.055) or
            count<h*h*.002 or abs(y+v/2-h/2)>.38*h):continue
        take[i]=1
    core=take[labels]
    # Locate the central baseline. Trim stray stars, rules and adjacent lines.
    activity=core.mean(1)
    active=np.flatnonzero(activity>max(.042,.12*activity.max()))
    if len(active)<.23*h:return
    runs=np.split(active,np.where(np.diff(active)>max(2,h*.038))[0]+1)
    group=max(runs,key=lambda a:len(a)-abs(a.mean()-h*.5))
    t,d=int(group[0]),int(group[-1]+1)
    ch=d-t
    if ch<.28*h or not t<h*.55 or not d>h*.45:return
    core[:t]=0;core[d:]=0
    cols=np.flatnonzero(core.sum(0)>.055*ch)
    if len(cols)<.38*w:return
    x,r=int(cols[0]),int(cols[-1]+1)
    if r-x<.62*w or ch<15:return
    density=core.sum()/(ch*(r-x))
    if not .105<density<.72:return
    # Require a recurring contrasting edge around the cores, not just
    # arbitrary high-frequency illustration content.
    k=max(2,round(ch*.055))
    border=(cv.dilate(core,ellipse(k))>0)&(core==0)
    ring=border&(g<cutoff-24)
    if ring.sum()<border.sum()*.28:return
    pixels=roi[ring]
    bins=(pixels.astype(np.int32)//32)@np.array([64,8,1])
    hist=np.bincount(bins,minlength=512)
    cluster=hist.argsort()[-5:]
    if hist[cluster].sum()<.35*len(bins):return
    edge=np.median(pixels[bins==cluster[-1]],0)
    def fill(f):
        y=t+round(ch*f)
        sl=slice(max(t,y-k),min(d,y+k+1))
        ink=roi[sl][core[sl]>0]
        if not len(ink):ink=roi[core>0]
        return np.percentile(ink,35 if invert else 65,axis=0)
    colors=(fill(.14),fill(.84))
    return (x,t,r,d),core,edge,colors,float(density),ring


def review(pic,rows,mode,progress):
    """Reread isolated display lines locally. Reject unconstrained model guesses."""
    from panel_text import visual_read
    import print_surface
    rgb=np.asarray(pic)
    found=[]
    for row in rows:
        box,s,_=row
        if type(box)!=tuple:continue
        x,y,r,b=box
        if print_surface.measure(rgb[y:b,x:r]) is not None:
            row[0]=print_surface.Label(box)
            continue
        data=measure(rgb[y:b,x:r])
        if not data:continue
        (l,t,z,d),core,edge,colors,density,ring=data
        # Keep flat poster and ordinary printed lines on their own path.
        if not decorated(rgb[y:b,x:r],core):continue
        row[0]=Display(box)
        found.append(row)
        if (mode not in ('일본어','자동') or not getattr(progress,'precise',True) or
                not re.search('[ぁ-ヿ一-鿿]',s) or len(found)>8):continue
        pad=max(4,round((d-t)*.14))
        region=(x,y+max(0,t-pad),r,y+min(b-y,d+pad))
        read=visual_read(pic,region,progress)
        if not read or len(read)>3:continue
        clean=lambda a:re.sub(r'\s+','',unicodedata.normalize('NFKC',a))
        prior,other=clean(s),clean(''.join(read))
        if (other and re.search('[ぁ-ヿ一-鿿]',other) and
            abs(len(prior)-len(other))<=max(2,len(prior)*.24) and
            re.findall(r'\d+',prior)==re.findall(r'\d+',other) and
            SequenceMatcher(None,prior,other).ratio()>=.48):
            row[1]=other
    if not found:return rows
    # A stacked brand can look like a set of unrelated controls. Treat the
    # complete mark as one optional logo, including its small phonetic reading.
    words=sorted([row for row in rows if re.fullmatch(r'[A-Za-z]{2,14}[ .-]*',row[1])],
                 key=lambda row:row[0][1])
    for first in words:
        x,y,r,b=first[0];height=b-y
        group=[first]
        for row in words:
            l,t,z,d=row[0]
            if (0.6*height<d-t<1.5*height and abs(l+z-x-r)<.86*height and
                    -.42*height<t-group[-1][0][3]<.45*height):
                group.append(row)
        if len(group)<3:continue
        bottom=group[-1][0][3]
        reading=next((row for row in rows if re.fullmatch('[ァ-ヿー・]{4,}',row[1])
            and abs(row[0][0]+row[0][2]-x-r)<height
            and -.5*height<row[0][1]-bottom<.65*height and row[0][3]-row[0][1]<height),None)
        if not reading:
            if not (all(getattr(a[0],'panel',False) for a in group) and
                    len(found)>=2 and r-x<pic.width*.25 and
                    any(a[1].strip(' .-').isupper() for a in group)):continue
        title=' '.join(item[1].strip(' .-').upper() for item in group)
        if reading:group.append(reading)
        left=min(a[0][0] for a in group);right=max(a[0][2] for a in group)
        stop=group[-1][0][3]
        if not reading:
            # A phonetic subline can be too small for the text detector.
            strip=rgb[stop:stop+round(.55*height),left:right]
            if strip.size:
                detail=strip.astype('float32').mean(2).std(1)
                ends=np.flatnonzero(detail<14)
                if detail[0]>18 and len(ends):stop+=int(ends[0])+1
        rect=Mark((left,y,right,stop))
        rows=[a for a in rows if a not in group]+[[rect,title,'영어']]
        break
    return rows


def decorated(roi,core):
    # Flat poster bodies shouldn't acquire a decorative outline.
    h,w=core.shape
    outside=cv.dilate(core,ellipse(max(2,round(h*.06))))==0
    if outside.sum()<.08*w*h:return False
    surround=roi[outside].astype('float32')
    return np.max(surround.std(0))>14


def backdrop(src,erased,box,mask):
    """Continue horizontal colour bands and fine rules through dense connected type."""
    x,y,r,b=box
    l,t,w,h=cv.boundingRect(mask)
    if w<3*h or mask.sum()<.83*w*h:return False
    inset=max(4,round(.31*h))
    left=x+l;right=left+w
    upper=y+t;lower=upper+h
    if left<inset or right+inset>src.shape[1]:return False
    # Sample a strip at each end, so one bright star cannot become a streak.
    a=src[upper:lower,left-inset:left].astype('float32')
    z=src[upper:lower,right:right+inset].astype('float32')
    def profile(tile):
        raw=np.median(tile,axis=1,keepdims=True)
        soft=cv.GaussianBlur(raw,(1,0),max(1,h*.07))
        return raw,soft
    al,sl=profile(a)
    ar,sr=profile(z)
    # Keep abrupt shared horizontal boundaries. Smooth asymmetrical glints.
    diff1=al-sl;diff2=ar-sr
    shared=np.minimum(np.abs(diff1),np.abs(diff2))*np.sign(diff1)*(diff1*diff2>0)
    u=np.linspace(0,1,w,dtype='float32')[None,:,None]
    fill=sl*(1-u)+sr*u+shared
    # Blend vertically from the outside colour at the top and bottom.
    for start,step in ((0,1),(-1,-1)):
        j=upper-1 if start==0 else lower
        if j<0 or j>=src.shape[0]:continue
        context=src[j:j+1,left:right].astype('float32')
        anchor=cv.GaussianBlur(context,(0,1),max(3,h*.11))[0]
        if context.std(axis=1).max()>32:continue
        offset=np.clip(anchor-fill[start],-38,38)
        for i in range(max(1,int(.4*h))):
            fill[start+i*step]+=offset*(1-i/(.4*h))**2
    take=mask[t:t+h,l:l+w]>0
    erased[upper:lower,left:right][take]=fill.clip(0,255).astype('uint8')[take]
    return True


def soften(erased,src,box,mask,combined):
    # Blend seams after the entire stack has been cleaned. Only change
    # pixels that already belong to the source text's restoration mask.
    x,y,r,b=box
    h,w=mask.shape
    k=max(2,round(.063*h))
    tile=erased[y:b,x:r]
    blurred=cv.GaussianBlur(tile,(0,0),k)
    inside=cv.distanceTransform(np.pad(mask,1),cv.DIST_L2,3)[1:-1,1:-1]
    mix=(np.clip(1-inside/(2.3*k),0,1)*(mask>0))[:,:,None]
    blended=tile*(1-mix)+blurred*mix
    # Fade only the outside perimeter, never through another cleaned row.
    if not getattr(box,'caption',False) and mask.sum()>.96*np.prod(cv.boundingRect(mask)[2:]):
        q=max(2,round(h*.055))
        pad=combined[max(0,y-q):b+q,max(0,x-q):r+q]
        d=cv.distanceTransform(np.pad(pad,1),cv.DIST_L2,3)
        i,j=min(q,y)+1,min(q,x)+1
        keep=np.clip(1-(d[i:i+h,j:j+w]-.5)/q,0,1)[:,:,None]*(mask>0)[:,:,None]
        blended=blended*(1-keep)+src[y:b,x:r]*keep
    tile[:]=np.rint(blended).astype('uint8')



def highlight(roi,ring,edge,rect,text,face):
    x,y,r,b=rect
    # Distinct rim hues identify emphasized words. Find their corresponding
    # spans at Korean word boundaries, not at fixed source character indexes.
    delta=roi.astype('float32')-edge
    chroma=delta-delta.mean(2,keepdims=True)
    rich=ring&(np.ptp(chroma,2)>94)
    if rich.sum()<.09*ring.sum():return []
    second=np.median(roi[rich],0)
    if np.ptp(second-edge)<95:return []
    k=max(3,round((b-y)*.24))
    per=lambda m:cv.blur(m.sum(0)[None,:].astype('float32'),(k,1))[0]
    span=(per(rich)>.53*np.maximum(1,per(ring)))[x:r]
    ranges=np.where(np.diff(np.pad(span.astype(int),1))!=0)[0].reshape(-1,2)
    words=list(re.finditer(r'\S+',text))
    if len(words)<2:return []
    width=face.getlength(text)
    hits=[]
    for m in words:
        l,u=face.getlength(text[:m.start()])/width,face.getlength(text[:m.end()])/width
        if any((min(u,j/len(span))-max(l,i/len(span)))>.35*(u-l)
               and j-i>.5*(b-y) for i,j in ranges):
            hits.append((l,u,second))
    return hits if len(hits)<len(words) else []


def prepare(roi,info,text,family,scale):
    (x,y,r,b),core,edge,(top,low),density,ring=info
    h,w=b-y,r-x
    if not text or len(text)>200:return
    weight=900 if density>.37 else 700 if density>.245 else 600
    spec=lt.choose(family or lt.SANS,weight,text)
    f=lt.face(max(48,min(240,round(1.7*h))),spec)
    a=print_layout.glyph(text,f)
    if a is None:return
    aspect=a.width/a.height
    height=min(h if density>.36 else h*.86,w/(aspect*.68))
    if height<max(9,h*.55):return
    width=min(w,height*aspect*1.42)
    # Estimate slant from vertical alignment of the original stroke edges.
    sample=cv.resize(core[y:b,x:r],(max(8,round(w*64/h)),64),interpolation=cv.INTER_NEAREST)
    def straight(k):
        offsets=(np.arange(64)*k).round().astype(int)
        projection=sample[np.arange(64)[:,None],(np.arange(sample.shape[1])-offsets[:,None])%sample.shape[1]]
        return projection.mean(0).var()
    slope=max((0,.07,.13,.18,-.08),key=straight)
    if straight(slope)<straight(0)*1.08:slope=0
    tw,th=round(width*scale),round(height*scale)
    lean=round(th*slope)
    alpha=a.resize((tw-abs(lean),th),Image.Resampling.LANCZOS)
    if lean:
        alpha=alpha.transform((tw,th),Image.Transform.AFFINE,
            (1,lean/th,-max(0,lean),0,1,0),resample=Image.Resampling.BICUBIC)
    pad=max(3,round(th*.19))
    alpha=np.pad(np.asarray(alpha),pad)
    radius=max(1,round(th*(.058 if density>.37 else .084)))
    outline=cv.dilate(alpha,ellipse(radius))
    shape=alpha.shape+(3,)
    blend=np.linspace(0,1,th,dtype='float32')[:,None,None]
    fill=np.broadcast_to(np.pad(top*(1-blend)+low*blend,((pad,pad),(0,0),(0,0)),mode='edge'),shape).copy()
    rim=np.broadcast_to(edge,shape).copy()
    for l,z,color in highlight(roi,ring,edge,(x,y,r,b),text,f):
        sl=slice(round(pad+tw*l-radius),round(pad+tw*z+radius))
        rim[:,sl]=color
        fill[:,sl]=np.maximum(fill[:,sl],np.array([255,223,165]))
    # Mask the original outline and the offset shadow as well as the stroke.
    radius_src=max(3,round(h*(.21 if density>.36 else .164)))
    mask=cv.morphologyEx(core,cv.MORPH_CLOSE,ellipse(max(2,round(h*.16))))
    mask=cv.dilate(mask,ellipse(radius_src))
    mask[:max(0,y-radius_src)]=0
    mask[b+radius_src:]=0
    if density<=.36:
        # Do not let closing bridge into an illustration above a short word.
        safe=cv.dilate(core,ellipse(max(2,round(h*.145))))
        mask[:y+h//3]&=safe[:y+h//3]
    if density>.36:
        # Adjacent bold letters share shadows and counters. Their exterior
        # silhouette, not the interior holes, bounds the region to reconstruct.
        left=max(0,x-radius_src);right=min(mask.shape[1],r+radius_src)
        mask[:]=0
        mask[max(0,y-round(.155*h)):b+round(.265*h),left:right]=1
    return mask,(round((x+r)*scale/2-tw/2)-pad,round((y+b)*scale/2-th/2)-pad,
                 alpha,outline,fill,rim,th)


def mark(roi,text,family,scale):
    h,w=roi.shape[:2]
    parts=text.split()
    if len(parts)<2 or len(parts)>5:parts=[text]
    face=lt.face(72,lt.choose(family or lt.SANS,700,text))
    tile=Image.new('L',(w*scale,h*scale))
    step=h*scale/len(parts)
    for i,s in enumerate(parts):
        a=print_layout.glyph(s,face)
        if not a:return
        fact=min(.73*step/a.height,w*scale*.90/a.width)
        if a.height*fact<7*scale:return
        a=a.resize((round(a.width*fact),round(a.height*fact)),Image.Resampling.LANCZOS)
        tile.paste(a,((tile.width-a.width)//2,round((i+.5)*step-a.height/2)))
    alpha=np.asarray(tile)
    rim=cv.dilate(alpha,ellipse(max(1,round(step*.06))))
    shape=alpha.shape+(3,)
    fg=np.full(shape,247,np.uint8)
    edge=np.broadcast_to(np.percentile(roi,15,axis=(0,1)),shape)
    return np.ones((h,w),np.uint8),(0,0,alpha,rim,fg,edge,step*.7)


def paint(canvas,box,run,scale):
    dx,dy,a,outline,fill,edge,height=run
    x=box[0]*scale+dx;y=box[1]*scale+dy
    shadow=Image.fromarray(outline).filter(ImageFilter.GaussianBlur(max(.7,height*.039)))
    offset=round(height*.06)
    canvas.paste((24,14,46),(x,y+offset,x+shadow.width,y+offset+shadow.height),
                 shadow.point(lambda p:round(p*.7)))
    canvas.paste(Image.fromarray(edge.clip(0,255).astype('uint8')),(x,y),Image.fromarray(outline))
    if height>=35:
        inner=cv.dilate(a,ellipse(max(1,round(height*.015))))
        canvas.paste((242,235,255),(x,y,x+a.shape[1],y+a.shape[0]),Image.fromarray(inner))
    canvas.paste(Image.fromarray(fill.clip(0,255).astype('uint8')),(x,y),Image.fromarray(a))


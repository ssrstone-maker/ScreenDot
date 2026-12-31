"""High-contrast horizontal print on illustrated backgrounds."""
import re
import unicodedata
import cv2 as cv
import numpy as np
from PIL import Image
import lettering as lt
import print_layout
from text_regions import covered

class Print(tuple):
    poster=True
    event_line=True

class Brand(Print):
    caption=True
    display=True
    kind='brand'
    logo=None

def use_print(rgb,raw,read):
    """A handwriting preference must not convert artwork to full-width pen lines."""
    preview=cv.resize(rgb,(96,72),interpolation=cv.INTER_AREA)
    colors=np.bincount((preview.reshape(-1,3).astype(int)//32)@np.array([64,8,1]))
    complex_bg=(np.sort(colors)[-2:].sum()<.83*preview.shape[0]*preview.shape[1]
                and (np.ptp(preview,2)>32).mean()>.10)
    h,w=rgb.shape[:2]
    count=printed=0
    for x,y,r,b in sorted(raw,key=lambda rect:rect[0]-rect[2])[:24]:
        a=b-y
        if r-x<2.4*a:continue
        pad=1.20*min(a,r-x)
        tile=rgb[max(0,int(y-pad)):min(h,int(np.ceil(b+pad))),max(0,int(x-pad)):min(w,int(np.ceil(r+pad)))]
        word,confidence=read(tile,'japan')
        if confidence>.87 and len(word)>1:
            count+=1
            if count>=2 and complex_bg:return True
            if re.search('[ぁ-ヺ一-鿿]',word) and measure(tile) is not None:
                printed+=1
                if printed>=2:return True
    return False

def measure(tile):
    h,w=tile.shape[:2]
    if h<11 or w<1.6*h or h*w>2500000:return
    gray=cv.cvtColor(tile,cv.COLOR_RGB2GRAY)
    mid,high=np.percentile(gray,[50,94])
    if mid>102 or high-mid<84 or high<142:return
    core=(gray>mid+.54*(high-mid)).astype('uint8')
    n,ids,stats,_=cv.connectedComponentsWithStats(core)
    valid=np.zeros(n,np.uint8)
    for i,(x,y,u,v,m) in enumerate(stats[1:].tolist(),1):
        if (m>=max(2,.0008*h*h) and v>=h*.047 and u<w*.75 and
                y>0 and y+v<h and abs(y+.5*v-.5*h)<.42*h):
            valid[i]=1
    ink=valid[ids]
    l,t,u,v=cv.boundingRect(ink)
    if u<w*.54 or v<.34*h or v>.98*h or not .085<ink.mean()<.54:return
    if (core>ink).mean()>.026:return
    # Reject strongly graded lettering, outlines and pictorial textures.
    solid=(gray>mid+.80*(high-mid))&(ink>0)
    if solid.sum()<.43*ink.sum():return
    if np.max(np.std(tile[solid],axis=0))>46:return
    return ink,(l,t,u,v),solid

def schedule(pic,boxes,mode,read,progress):
    """Require several independent printed lines. No lookup by image or location."""
    if mode not in ('자동','일본어') or len(boxes)<2:return boxes,[]
    rgb=np.asarray(pic)
    candidates=[]
    for box in boxes:
        x,y,r,b=box
        tile=rgb[y:b,x:r]
        data=measure(tile)
        if not data:continue
        s,conf=read(tile,'japan')
        s=unicodedata.normalize('NFKC',s).strip()
        if conf<.84 or len(s)<2 or not re.search('[ぁ-ヺ一-鿿]',s):continue
        if re.search(r'©|https?://',s):continue
        candidates.append((box,s,data))
    if len(candidates)<2 or not any((r-x)>6*(b-y) for (x,y,r,b),s,_ in candidates):
        return boxes,[]
    if not any(re.search('[ぁ-ヺ]',s) for _,s,_ in candidates) and mode=='자동':return boxes,[]
    used=set()
    rows=[]
    for box,s,(ink,(l,t,u,v),_) in candidates:
        x,y,r,b=box
        # Recover a short matching punctuation mark outside the OCR padding
        # only when an isolated component has the expected dimensions.
        if re.search(r'[ァ-ヺ一-鿿][ー\-−][一-鿿]+$',s) and r+3<rgb.shape[1]:
            part=rgb[y+t:y+t+v,r:r+round(.70*v)]
            mono=cv.cvtColor(part,cv.COLOR_RGB2GRAY)
            a,c,ww,hh=cv.boundingRect((mono>165).astype('uint8'))
            if .12*v<ww<.5*v and .03*v<hh<.18*v and .35*v<c+hh/2<.68*v:
                r+=a+ww+max(2,round(.09*v))
                r=min(r,pic.width)
                s=re.sub(r'([ー\-−])(?=[一-鿿]+$)',' -',s)+'-'
        used.add(box)
        rows.append([Print((x,y,r,b)),s,'일본어'])
    # A compact two-tier mark often yields overlapping, contradictory rows.
    # Require a second script underneath before using the visual reader.
    for box in boxes:
        if box in used:continue
        x,y,r,b=box
        if not (1.25<(r-x)/(b-y)<5 and r-x<.4*pic.width):continue
        nested=[p for p in boxes if p!=box and p not in used and covered(p,box)>.76
                and p[1]>y+.45*(b-y) and p[3]-p[1]<.55*(b-y) and p[2]-p[0]>.32*(r-x)]
        if not nested:continue
        subtitle=next((s for l,t,z,d in nested for s,c in [read(rgb[t:d,l:z],'en')]
                       if len(re.findall('[a-zA-Z]',s))>=4),None)
        if not subtitle:continue
        word,conf=read(rgb[y:b,x:r],'japan')
        if conf>.86 or not re.search('[ぁ-ヺ]',word):continue
        used.update(nested);used.add(box)
        if not getattr(progress,'precise',True):continue
        from panel_text import visual_read
        lines=visual_read(pic,box,progress) or []
        title=next((s for s in lines if re.search('[ぁ-ヺ]',s) and len(s)<20),None)
        if title and any(re.search('[a-zA-Z]{3,}',s) for s in lines):
            rows.append([Brand(box),title,'일본어'])
    return [b for b in boxes if b not in used],rows

def brand_measure(tile):
    h,w=tile.shape[:2]
    gray=cv.cvtColor(tile,cv.COLOR_RGB2GRAY)
    peak=np.percentile(gray,93)
    vivid=(np.ptp(tile,2)>54)&(gray>peak*.72)
    n,labels,stats,_=cv.connectedComponentsWithStats(vivid.astype('uint8'))
    keep=np.zeros(n,np.uint8)
    for i,(x,y,u,v,m) in enumerate(stats[1:].tolist(),1):
        if (v>=h*.11 and .18*h<y+.5*v<.69*h and u<w*.4 and m>.0009*h*w):keep[i]=1
    ink=keep[labels]
    active=ink.sum(1)>.11*w
    if active.sum()<.14*h:return
    l,t,u,v=cv.boundingRect(ink)
    if u<.5*w or v<.18*h:return
    # Avoid painting over the phonetic guide or a Latin subtitle.
    top,bottom=np.flatnonzero(active)[[0,-1]]
    solid=(ink>0)&(gray>peak*.90)
    if solid.sum()<20:return
    return ink,(l,int(top),u,int(bottom-top+1)),solid

def palette(tile,solid,rect):
    l,t,u,v=rect
    pixels=tile[solid].astype(float)
    base=np.percentile(pixels,62,axis=0)
    # Measure chromaticity, ignoring brightness variation from antialiasing.
    if u<5*v or len(pixels)<60:return base,None
    chroma=pixels/np.maximum(1,pixels.max(1)[:,None])
    axis=np.argmax(np.ptp(np.percentile(chroma,[15,85],axis=0),0))
    score=chroma[:,axis]
    low,high=np.percentile(score,[15,85])
    if high-low<.12:return base,None
    group=score>(low+high)/2
    tones=np.array([np.percentile(pixels[group==i],62,axis=0) for i in range(2)])
    xs=np.where(solid)[1]-l
    valid=(xs>=0)&(xs<u)
    xs=xs[valid];group=group[valid]
    sums=np.bincount(xs,weights=group,minlength=u)
    counts=np.bincount(xs,minlength=u)
    blur=lambda a:cv.GaussianBlur(a.astype(float)[None,:],(0,1),max(2,v*.38))[0]
    running=blur(sums)/np.maximum(.001,blur(counts))
    if min((running<.2).mean(),(running>.8).mean())<.12:return base,None
    return base,(tones,running)

def plan(tile,box,source,text,family,scale):
    brand=getattr(box,'caption',False)
    info=brand_measure(tile) if brand else measure(tile)
    if info is None or re.search('[ぁ-ヺ一-鿿]',text):return
    ink,rect,solid=info
    l,t,u,v=rect
    density=ink.sum()/max(1,u*v)
    thick,straight,contrast,variation=lt.features(ink)
    serif=brand or (v>=20 and contrast>1.5 and variation>.6 and straight<.83)
    weight=750 if serif else 850 if density>.38 else 700
    if getattr(box,'subtitle',False):
        serif=False
        weight=box.weight
    spec=lt.choose(family or ('Noto Serif KR' if serif else lt.SANS),weight,text)
    if not brand and not family and not getattr(box,'subtitle',False):
        import optical_type
        spec=optical_type.print_spec(ink,source,text,spec,family)
    face=lt.face(128,spec)
    glyph=print_layout.glyph(text,face)
    if not glyph:return
    ratio=glyph.width/glyph.height
    h=min(v,u/(ratio*.73))
    if h<max(6,v*.57):return
    w=min(u,h*ratio*1.10)
    width,height=round(w*scale),round(h*scale)
    alpha=glyph.resize((width,height),Image.Resampling.LANCZOS)
    pos=(round((box[0]+l+u/2)*scale-width/2),round((box[1]+t+v/2)*scale-height/2))
    if getattr(box,'alignment','')=='left':pos=(round((box[0]+l)*scale),pos[1])
    if getattr(box,'alignment','')=='right':pos=(round((box[0]+l+u)*scale-width),pos[1])
    base,values=palette(tile,solid,rect)
    color=tuple(map(int,base))
    if values and not brand:
        tones,run=values
        # Snap transitions to the gap between full Korean syllables.
        row=np.zeros((width,3),np.uint8)
        total=face.getlength(text)
        if total<=0:return
        x=0
        units=list(re.finditer(r'\S+\s*',text))
        stops=[m.end() for m in units] if len(units)>=3 else range(1,len(text)+1)
        for i in stops:
            r=width if i==len(text) else round(width*face.getlength(text[:i])/total)
            part=run[round(x*u/width):round(r*u/width)]
            row[x:r]=tones[int(len(part)>0 and part.mean()>.5)]
            x=r
        color=Image.fromarray(np.broadcast_to(row,(height,width,3)).copy())
    radius=max(1,round(v*(.055 if brand else .20 if serif else .105)))
    mask=cv.dilate(ink,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2))
    if brand:
        # Complete sparse descenders in the title's own hue. Protect
        # low-saturation secondary print beyond its main baseline.
        main=tile.astype(float)
        vivid=(np.ptp(tile,axis=2)>.57*np.ptp(base))&(np.max(abs(main-base),2)<84)
        lo,hi=max(0,t-radius),min(len(mask),t+v+radius)
        mask[:lo]=0
        mask[hi:]=0
        vivid[:lo]=False
        vivid[min(len(mask),hi+round(v*.46)):]=False
        mask|=cv.dilate(vivid.astype('uint8'),np.ones((3,3),np.uint8))
    return mask,((alpha,pos),color,None)


def rebuild(tile,mask):
    """Estimate a lit background from both margins without pulling the
    diffuse halo of a glyph into the centre of its old footprint."""
    h,w=mask.shape
    if w<4*h or h<22:return
    edge=max(2,round(h*.08))
    border=np.concatenate((tile[:edge],tile[-edge:])).astype('float32')
    if np.percentile(border.max(2),95)>158:return
    if np.percentile(np.ptp(border,0).max(1),90)>125:return
    # Discard stars and noise when estimating the low-frequency lighting.
    halves=np.array_split(border,2)
    a,b=[cv.GaussianBlur(np.median(v,0)[None],(0,1),max(2,h*.11)) for v in halves]
    fraction=np.linspace(0,1,h,dtype='float32')[:,None,None]
    field=a*(1-fraction)+b*fraction
    noise=border-cv.GaussianBlur(border,(5,3),1.1)
    noise=np.clip(noise,-24,24)
    # Reuse measured grain in small offset rows rather than plastering
    # individual flat spots onto a patterned background.
    rows,cols=np.indices((h,w))
    grain=noise[(rows+cols//7)%len(noise),(cols+rows%11)%w]
    return np.clip(field+grain,0,255).astype('uint8')


"""Optical type and layout from the source ink, independent of the translator."""
from functools import lru_cache
import re
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw
import lettering as lt


def tight(a):
    x,y,w,h=cv.boundingRect(a)
    return a[y:y+h,x:x+w]


def glyph(text,face):
    x,y,r,b=face.getbbox(text)
    if r<=x or b<=y or r-x>12000:return
    tile=Image.new('L',(r-x+6,b-y+6))
    ImageDraw.Draw(tile).text((3-x,3-y),text,font=face,fill=255)
    box=tile.getbbox()
    if box:return tile.crop(box)


def norm(a):
    return cv.resize(np.float32(a),(64,36),interpolation=cv.INTER_AREA)


@lru_cache(1024)
def template(s,spec):
    sample=glyph(s,lt.face(64,spec))
    if sample:return norm(np.asarray(sample)/255)


def printed_face(samples,target,default,family):
    """Compare like-for-like source glyphs before substituting Korean glyphs."""
    if not samples:return default
    best=[]
    for name in (lt.SANS,'Noto Serif KR'):
        rec=lt.catalog().get(name,[])
        if not rec or not all(lt.supports(rec[0],s) for _,s in samples):
            return default
        for weight in (300,450,600,750,900):
            spec=lt.choose(name,weight,'')
            scores=[]
            for a,s in samples:
                ref=template(s,spec)
                if ref is None:return default
                score=2*(a*ref).sum()/max(1.,(a*a).sum()+(ref*ref).sum())
                # Broad strokes get a spuriously high overlap with thin,
                # low-resolution type. Compare ink coverage as well.
                scores.append(score-.65*abs(float(a.mean()-ref.mean())))
            best.append((float(np.mean(scores)),name,weight))
    score,name,weight=max(best)
    if score<.68:return default
    return lt.choose(family or name,weight,target)


def horizontal(ink,source,text,default,family):
    crop=tight(ink)
    h,w=crop.shape
    if h<12 or w<1.45*h or len(source)>36 or not source.strip():return default
    # Thin printed kana can resemble a pen if judged by curvature alone.
    if not family and h>=18 and re.search('[ぁ-ヺ一-鿿]',source) and w>4*h:
        thick,straight,contrast,variation=lt.features(ink)
        if thick<.08 and contrast>1.11 and (variation>.3 or straight<.55):
            default=lt.choose('Noto Serif KR',400,text)
    default=printed_face([(norm(crop),source)],text,default,family)
    import optical_type
    return optical_type.print_spec(ink,source,text,default,family)


def anchors(rects):
    """Infer a shared text edge from nearby lines, otherwise retain their centres."""
    out={}
    for key,(x,y,w,h) in rects.items():
        best=(float('inf'),'center')
        for other,(l,t,u,v) in rects.items():
            if other==key or h>3*v or v>3*h or abs(w-u)<min(h,v)*.65:continue
            gap=max(y-t-v,t-y-h)
            if not -min(h,v)*.25<=gap<=2.5*max(h,v):continue
            for distance,edge in ((abs(x-l),'left'),(abs(x+w-l-u),'right'),
                                  (abs(x+w/2-l-u/2),'center')):
                if distance<=max(2,min(h,v)*.32):
                    best=min(best,((distance+.04*gap)/min(h,v),edge))
        out[key]=best[1]
    return out


def units(text):
    # Upright punctuation pairs and short numbers share a cell (tate-chu-yoko).
    return re.findall(r'[!?！？]{2}|[0-9]{2}|[A-Za-z]{2}|[^\s]',text)


def columns(ink,source,pitch):
    """Validate vertical CJK type against column gaps and the OCR character count."""
    x,y,w,h=cv.boundingRect(ink)
    if w<8 or h<1.18*w or len(source)>180 or not re.search('[ぁ-ヿ一-鿿가-힣]',source):return
    tokens=units(source)
    if len(tokens)<2:return
    core=ink[y:y+h,x:x+w]
    # Only use actual whitespace between columns. Never divide an ideograph
    # solely on the strength of a narrow OCR rectangle.
    approx=np.sqrt(w*h/len(tokens))
    if pitch:approx=np.clip(approx,.7*pitch,1.45*pitch)
    if approx<8:return
    gaps=np.flatnonzero(core.sum(0)==0)
    breaks=[0]
    for group in np.split(gaps,np.where(np.diff(gaps)>1)[0]+1):
        if not len(group):continue
        pos=int(round((group[0]+group[-1]+1)/2))
        if pos-breaks[-1]>=approx*.69 and w-pos>=approx*.69:
            breaks.append(pos)
    bands=[]
    for l,r in reversed(list(zip(breaks,breaks[1:]+[w]))):
        u,v,a,b=cv.boundingRect(core[:,l:r])
        if not a or not b:return
        bands.append((x+l+u,y+v,a,b))
    cell=float(np.median([a for _,_,a,_ in bands]))
    if not .56*approx<=cell<=1.47*approx or h<1.7*cell:return
    step=sum(b for _,_,_,b in bands)/len(tokens)
    if not .70*cell<=step<=1.74*cell:return
    return bands,step,tokens


def column_face(ink,info,text,family):
    bands,step,tokens=info
    samples=[];features=[];cursor=0
    for i,(x,y,w,h) in enumerate(bands):
        count=max(1,round(h/step)) if i<len(bands)-1 else len(tokens)-cursor
        if count<1:break
        for j,s in enumerate(tokens[cursor:cursor+count]):
            if not re.fullmatch('[ぁ-ヿ一-鿿가-힣]',s):continue
            part=tight(ink[y+round(j*h/count):y+round((j+1)*h/count),x:x+w])
            if min(part.shape)<max(5,w*.42):continue
            features.append(lt.features(part))
            if min(part.shape)>=11:samples.append((norm(part),s))
            if len(features)>=6:break
        cursor+=count
        if len(features)>=6:break
    thick,straight,contrast,var=np.median(features,axis=0) if features else (.08,1,1,0)
    style='Noto Serif KR' if contrast>1.55 and var>.24 else lt.SANS
    weight=int(np.interp(thick,[.04,.08,.14,.19],[350,500,750,900]))
    default=lt.choose(family or style,weight,text)
    return printed_face(samples,text,default,family)


def upright(ink,box,info,text,spec,scale):
    """Last resort for one tall, narrow display strip."""
    _,pitch,_=info
    parts=[];breaks=set()
    for word in text.split():
        parts.extend(units(word))
        breaks.add(len(parts))
    if not parts or len(parts)>200:return
    x,y,w,h=cv.boundingRect(ink)
    count=len(parts)
    size=min(w,.94*h/count,1.1*pitch)
    if size<max(8.5,.53*w):return
    face=lt.face(max(40,min(320,round(size*scale*2.2))),spec)
    base=glyph('한',face)
    if base is None:return
    factor=size*scale/max(base.size)
    tile=Image.new('L',(w*scale,h*scale))
    spaces=len(breaks)-1
    gap=min(size*.22,max(0,h-count*size/.94)/max(1,spaces))
    step=min(1.2*pitch,(h-spaces*gap)/count)
    top=(h-count*step-spaces*gap)/2
    for j,s in enumerate(parts):
        if j in breaks:top+=gap
        a=glyph(s,face)
        if a is None:return
        k=min(factor,size*scale/a.width,step*.945*scale/a.height)
        aw,ah=max(1,round(a.width*k)),max(1,round(a.height*k))
        px=(tile.width-aw)//2
        py=round((top+(j+.5)*step)*scale-ah/2)
        tile.paste(a.resize((aw,ah),Image.Resampling.LANCZOS),
                   (px,min(tile.height-ah,max(0,py))))
    return tile,((box[0]+x)*scale,(box[1]+y)*scale)

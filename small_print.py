"""Refine tiny horizontal print in Japanese pages before reading a whole padded line."""
import re
import unicodedata

import cv2 as cv
import numpy as np


_JP = re.compile('[ぁ-ヿ一-鿿]')


def _runs(active):
    edges = np.flatnonzero(np.diff(np.r_[False,active,False]))
    return list(zip(edges[::2].tolist(),edges[1::2].tolist()))


def _reference(ink,pixels):
    """A leading reference mark ※ has crossed diagonals and four symmetric dots."""
    a,b = _runs(ink.any(0))[0]
    h = ink.shape[0]
    if not .7*h <= b-a <= 1.1*h or b>ink.shape[1]-h*3:
        return 0
    dy,dx=np.abs(np.mgrid[:17,:17]-8)/8.
    cross=np.exp(-((dx-dy)/.26)**2)*((dx+dy)<1.85)
    dots=np.exp(-np.minimum(dx*dx+(dy-.83)**2,dy*dy+(dx-.83)**2)/.28**2)
    pattern=np.maximum(cross,dots).astype(np.float32)
    glyph=cv.resize((255-pixels[:,a:b].min(2)).astype(np.float32),(17,17))
    if cv.matchTemplate(glyph,pattern,cv.TM_CCOEFF_NORMED)[0,0]>.62:
        return b
    return 0


def _parts(ink,colored):
    """Two captions can be touching in the detector despite different colours.

    Keep an inline highlight (e.g. a percentage within a sentence) intact.
    """
    h,w=ink.shape
    for l,r in _runs(~ink.any(0)):
        if min(l,w-r)<2*h or r-l<.3*h:
            continue
        left=colored[:,:l].sum()/max(1,ink[:,:l].sum())
        right=colored[:,r:].sum()/max(1,ink[:,r:].sum())
        if min(left,right)<.05 and max(left,right)>.73:
            mid=(l+r)//2
            return [(0,mid),(mid,w)]
    return [(0,w)]


def _enhance(crop):
    gray=cv.cvtColor(crop,cv.COLOR_RGB2GRAY)
    big=cv.resize(gray,None,fx=3,fy=3,interpolation=cv.INTER_CUBIC)
    sharp=cv.addWeighted(big,1.7,cv.GaussianBlur(big,(0,0),1.8),-.7,0)
    return [cv.cvtColor(m,cv.COLOR_GRAY2RGB) for m in (big,sharp)]


def _recognize(crop,read):
    raw,conf=read(crop,'japan')
    if crop.shape[0]>=18 and conf>.98 and not raw.startswith('['):
        return raw,conf
    candidates=[(raw,conf)]+[read(im,'japan') for im in _enhance(crop)]
    # Retain the space between adjacent numeric fields if both versions
    # agree on the numbers and they were read with similar confidence.
    text,score=max(candidates,key=lambda pair:pair[1])
    for alt,other in candidates:
        if (other>score-.04 and re.search(r'\d \d',alt) and
                alt.replace(' ','')==text.replace(' ','')):
            text=alt
    text=unicodedata.normalize('NFKC',text)
    # A run of digits followed by a calendar day sometimes absorbs the
    # whitespace between an event code and a month/day annotation.
    text=re.sub(r'\b([A-Za-z]\d{2,})(0[1-9]|1[012])/(?=\d{1,2}\(\d+日目\))',r'\1 \2/',text)
    if text.startswith('[') and text.endswith('」'):
        text='「'+text[1:]
    if re.search(r'[a-zA-Z]',text) and _JP.search(text):
        # Cross-check a mixed-script product or booth code with Latin OCR.
        code,prob=read(crop,'en')
        if prob>.82 and re.search(r'\d',code) and re.search('[a-zA-Z]',code):
            tail=re.search(r'[\dA-Za-z][\dA-Za-z .-]*$',text)
            if tail and re.sub(r'\s','',tail[0]).lower().replace('o','0')==re.sub(
                    r'\s','',code).lower().replace('o','0'):
                text=text[:tail.start()].rstrip()+' '+code
    return text,score


def refine(rgb,box,lang,read,vertical):
    """Return list of refined rows, or None to defer to standard recognition."""
    x,y,r,b=box
    w,h=r-x,b-y
    if lang not in ('자동','일본어') or not 9<=h<=48 or w<2*h:
        return
    crop=rgb[y:b,x:r]
    # Restrict this pass to light, flat margins. Preserve the usual recognizer
    # for small UI controls, textured backgrounds and dark inverse print.
    if (crop.min(axis=2)>235).mean()<.27:
        return
    ink=crop.min(axis=2)<180
    density=ink.mean(1)
    bands=_runs((density>.04)&(density<.9))
    if not bands:
        return
    top,bottom=max(bands,key=lambda z:(z[1]-z[0])-.25*abs(z[0]+z[1]-h))
    size=bottom-top
    if size<6 or size<.35*h or top>h*.5 or bottom<h*.5:
        return
    mask=ink[top:bottom]
    mark=_reference(mask,crop[top:bottom])
    saturated=(np.ptp(crop[top:bottom],axis=2)>65)&mask
    spans=_parts(mask,saturated)
    if size>=15 and not mark and len(spans)==1 and len(bands)==1 and density.max()<=.9:
        # Consult the manga reader only to disambiguate a small kana pair.
        raw,conf=read(crop,'japan')
        if conf>.82 and re.search('[やゆよつ]',raw):
            alt=vertical(crop)
            if alt!=raw and alt.translate(str.maketrans('ゃゅょっ','やゆよつ'))==raw:
                return [[box,alt,lang]]
        if not re.search(r'\d/\d',raw):
            return
    rows=[]
    for left,right in spans:
        left=max(left,mark)
        ys,xs=np.where(mask[:,left:right])
        if not len(xs):
            return
        l,t=int(xs.min())+left,int(ys.min())+top
        u,d=int(xs.max())+left+1,int(ys.max())+top+1
        # A nearby panel rule must not be part of the erasure or the OCR.
        pad=1 if (density>.90).any() else 2
        start=max(0,t-pad)
        stop=min(h,d+pad)
        rect=(max(left,l-pad),start,min(right,u+pad),stop)
        i,j,k,z=rect
        segment=crop[j:z,i:k]
        # A trailing Latin volume label often becomes extra Japanese kana
        # when a detector returns one mixed line. Read it independently.
        suffix=''
        for gap,end in reversed(_runs(~ink[t:d,l:u].any(0))):
            if end-gap<.65*size or gap<4*size or u-l-end<2*size:
                continue
            token,confidence=read(crop[j:z,l+end-pad:k],'en')
            if confidence>.8 and re.fullmatch(r'(?i)vol[. ]*\d+',token):
                suffix=' '+token
                segment=crop[j:z,i:l+gap+pad]
                break
        text,score=_recognize(segment,read)
        if score<.67 or not _JP.search(text):
            return
        # Preserve whitespace for large enough Korean font sizes. Restrict
        # extension at the first occupied row in either adjoining line.
        while j>0 and not ink[j-1,i:k].any():
            j-=1
        while z<h and not ink[z,i:k].any():
            z+=1
        # Leave the antialiased edge of a leading marker in the original art.
        paint_left=l if mark and left==mark else left
        rows.append([(x+paint_left,y+j,x+right,y+z),text+suffix,lang])
    return rows

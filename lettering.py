"""Local OFL font catalog and image-based matching. No system font installation."""
import base64
import json
import os
import zlib
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import ImageFont

ROOT=Path(__file__).resolve().parent/'fonts'
GROUPS={'sans':'고딕','serif':'명조','hand':'손글씨','display':'장식','mono':'고정폭'}
SANS='Noto Sans KR'

@lru_cache(1)
def catalog():
    table={}
    try:
        coverage=json.loads((ROOT.parent/'font_chars.json').read_text('utf8'))
    except (OSError,ValueError):
        coverage={}
    for part in ('manifest.json','hand.json'):
        try:
            items=json.loads((ROOT/part).read_text('utf8'))['fonts']
        except (ValueError,OSError,KeyError):
            continue
        for f in items:
            if not (ROOT/f['file']).is_file():continue
            if f['file'] in coverage:
                f['glyphs']=zlib.decompress(base64.b64decode(coverage[f['file']]))
            for k in ('hangul_bits','jamo_bits'):
                f[k]=base64.b64decode(f.get(k,''))
            table.setdefault(f['family'],[]).append(f)
    return table


def supports(f,text):
    for char in text:
        if char.isspace():continue
        cp=ord(char)
        if 'glyphs' in f:
            i,b=cp,f['glyphs']
        elif 0xac00<=cp<=0xd7a3:
            i,b=cp-0xac00,f['hangul_bits']
        elif 0x3130<=cp<=0x318f:
            i,b=cp-0x3130,f['jamo_bits']
        else:continue
        if i//8>=len(b) or not b[i//8]&(1<<(i%8)):return False
    return True


@lru_cache(512)
def choose(family,weight,text):
    for name in dict.fromkeys((family,SANS,'Gothic A1')):
        choices=[]
        for f in catalog().get(name,[]):
            if supports(f,text):
                w=min(f['weights'],key=lambda n:abs(weight-n))
                choices.append((abs(weight-w),f['file'],w))
        if choices:
            _,filename,w=min(choices)
            return name,filename,w
    return '',None,weight


@lru_cache(8)
def _bytes(path):
    return (ROOT/path).read_bytes()


@lru_cache(36)
def face(size,spec):
    family,path,w=spec
    if path:
        try:
            # Reuse font bytes across sizes and avoid Windows non-ASCII path issues.
            f=ImageFont.truetype(BytesIO(_bytes(path)),size)
            meta=next(a for a in catalog()[family] if a['file']==path)
            if meta['variable']:
                f.set_variation_by_axes([w if a['tag']=='wght' else a['default'] for a in meta['axes']])
            return f
        except (OSError,ValueError):
            pass
    filename='malgunbd.ttf' if w>=600 else 'malgun.ttf'
    return ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts'/filename),size)


def features(binary):
    x,y,w,h=cv.boundingRect(binary)
    if h<4 or w<4:return .08,1.,1.,0.
    ink=binary[y:y+h,x:x+w]
    if h>110:
        ink=(cv.resize(ink*255,(max(1,round(w*100/h)),100),interpolation=cv.INTER_AREA)>110).astype('uint8')
        h=100
    dt=cv.distanceTransform(cv.copyMakeBorder(ink,1,1,1,1,cv.BORDER_CONSTANT),cv.DIST_L2,5)
    peaks=dt[(dt>0)&(dt>=cv.dilate(dt,np.ones((3,3),np.uint8)))]
    p25,p50,p80=np.percentile(peaks,[25,50,80])
    # Stroke thickness and directional features, normalized by actual ink height.
    thickness=max(.035,(2*p50-.65)/h)
    k=max(3,round(h*.24)|1)
    hor=cv.morphologyEx(ink,cv.MORPH_OPEN,np.ones((1,k),np.uint8))
    ver=cv.morphologyEx(ink,cv.MORPH_OPEN,np.ones((k,1),np.uint8))
    straight=(hor|ver).sum()/max(1,ink.sum())
    def width(a,axis):
        return a.sum()/max(1,np.count_nonzero(np.diff(a,axis=axis))*.5)
    contrast=width(ver,1)/max(1,width(hor,0))
    variation=(p80-p25)/max(1,p50)
    return tuple(float(v) for v in (thickness,straight,contrast,variation))


@lru_cache(1)
def profiles():
    try:
        return json.loads((ROOT.parent/'type_metrics.json').read_text('utf8'))
    except (OSError,ValueError):
        return {}


def closest(signal,category,text,fallback):
    # Measure similarity to actual bundled Hangul, not the English family name.
    # Keep novelty/display faces opt-in; fine print needs open counters.
    choices=[]
    for name,weights in profiles().items():
        files=catalog().get(name,[])
        if not files or files[0]['category']!=category:continue
        if not any(supports(f,text) for f in files):continue
        for w,ref in weights.items():
            if int(w)<300:continue
            dist=sum(min(5,abs(u-v)/scale)**2 for u,v,scale in
                     zip(signal,ref,(.024,.15,.56,.48)))
            choices.append((dist,name,int(w)))
    if choices:return min(choices)[1:]
    return fallback,400


def pen_family(src,rows,translations):
    samples=[]
    strings=[]
    for (box,_,_),text in zip(rows,translations):
        if not getattr(box,'handwritten',False):continue
        x,y,r,b=box
        diff=cv.absdiff(src[y:b,x:r],tuple(map(float,box.bg))).max(axis=2)
        if not box.mask.any():continue
        ink=((box.mask>0)&(diff>=np.percentile(diff[box.mask>0],88)*.5)).astype('uint8')
        if hasattr(box,'pitch'):
            # Thickness is relative to a character, not an entire column.
            n=max(1,round((b-y)/box.pitch))
            samples.extend(features(part) for part in np.array_split(ink,n) if part.mean()>.04)
        else:
            samples.append(features(ink))
        strings.append(''.join(c for c in text if '가'<=c<='힣'))
    if samples:
        return closest(np.median(samples,axis=0),'hand',''.join(strings),'Nanum Pen Script')[0]


def match(binary,text,speech,bold,hand=False,family=None):
    weight=700 if bold else 400
    h=cv.boundingRect(binary)[3]
    if hand:
        style='Nanum Pen Script'
    elif speech or h<10:
        style=SANS
    else:
        thick,straight,contrast,variation=features(binary)
        if h>=22:
            weight=int(np.interp(thick,[.035,.056,.08,.112,.135,.161],[300,400,500,700,800,900]))
        else:
            weight=600 if bold else 450
        if h>=28 and straight<.6 and thick<.115:
            style,weight=closest((thick,straight,contrast,variation),'hand',text,'Nanum Pen Script')
        elif h>=32 and contrast>1.26 and thick<.115 and straight<.83:
            style,weight=closest((thick,straight,contrast,variation),'serif',text,'Noto Serif KR')
        elif thick>=.178 and h>=28:
            style='Black Han Sans'
        elif h>=25 and thick>.13 and straight<.57:
            style='Jua'
        elif h>=26 and thick<.105:
            style,weight=closest((thick,straight,contrast,variation),'sans',text,SANS)
        else:
            style=SANS
    test=''.join(c for c in text if '가'<=c<='힣') if hand else text
    return choose(family or style,weight,test)


def mixed_face(spec,text):
    return next((rec for rec in catalog().get(spec[0],[]) if rec['file']==spec[1]
                 and not supports(rec,text)),None)


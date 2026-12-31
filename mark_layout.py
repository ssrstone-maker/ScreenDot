"""Find compact multicolour wordmarks from aligned OCR fragments and actual ink."""
import re
from difflib import SequenceMatcher
import cv2 as cv
import numpy as np
from PIL import Image
import lettering as lt
import print_layout
from text_regions import distance


class Wordmark(tuple):
    caption=True
    poster=True
    kind='wordmark'
    logo=None
    multicolor=True


def separate(tile):
    h,w=tile.shape[:2]
    if not 28<=h<=600 or not 25<=w<=900:return
    # Ignore the extension at the top when voting for the local substrate.
    sample=tile[h//3:].reshape(-1,3)
    key=(sample.astype('int32')//24)@np.array([121,11,1])
    bg=np.median(sample[key==np.bincount(key).argmax()],axis=0)
    dist=distance(tile,bg)
    n,labels,stats,_=cv.connectedComponentsWithStats((dist>61).astype('uint8'))
    keep=np.zeros(n,np.uint8)
    for i,(x,y,u,v,m) in enumerate(stats[1:].tolist(),1):
        if x==0 or y==0 or x+u==w or y+v==h:continue
        if h*.033<v<h*.53 and u<.68*w and m>max(2,.0007*w*h):keep[i]=1
    mask=keep[labels]
    marked=tile[mask>0]
    if len(marked)<.065*w*h or (np.ptp(marked,axis=1)>70).mean()<.10:return
    active=np.flatnonzero(mask.sum(1)>.04*w)
    runs=np.split(active,np.where(np.diff(active)>max(1,round(.025*h)))[0]+1)
    lines=[]
    for run in runs:
        if len(run)<.08*h:continue
        t,b=int(run[0]),int(run[-1]+1)
        x,_,u,_=cv.boundingRect(mask[t:b])
        if u<w*.23 or abs(x+u/2-w/2)>.22*w:return
        lines.append((x,t,x+u,b))
    if not 2<=len(lines)<=5:return
    if max(b-t for _,t,_,b in lines)>2.45*min(b-t for _,t,_,b in lines):return
    return lines,mask,bg,dist


def group(pic,rows,progress,read):
    from panel_text import visual_read
    src=np.asarray(pic)
    # Group short, overlapping recognition boxes before any erasure.
    items=sorted([row for row in rows if type(row[0])==tuple and
                  re.fullmatch('[A-Za-z]{2,15}[ .-]*',row[1])],key=lambda a:a[0][1])
    consumed=set();merged=[]
    for start in items:
        if id(start) in consumed:continue
        x,y,r,b=start[0]
        chain=[start]
        for other in items:
            if id(other) in consumed:continue
            l,t,z,d=other[0]
            if (t>chain[-1][0][1] and -.5*(b-y)<t-chain[-1][0][3]<.16*(b-y)
                and abs(l+z-r-x)<.36*(r-x) and .52<(d-t)/(b-y)<1.75):
                chain.append(other)
        if not 2<=len(chain)<=5:continue
        rect=Wordmark((min(v[0][0] for v in chain),max(0,2*y-b),
                       max(v[0][2] for v in chain),chain[-1][0][3]))
        l,t,z,d=rect
        tile=src[t:d,l:z]
        data=separate(tile)
        if not data:continue
        lines,mask,bg,dist=data
        if len(lines)<len(chain):continue
        if any(row[0] not in [u[0] for u in chain] and l<(row[0][0]+row[0][2])/2<z
               and t<(row[0][1]+row[0][3])/2<d for row in rows):continue
        guesses=[]
        for x1,y1,x2,y2 in lines:
            pad=max(2,round(.15*(y2-y1)))
            sub=tile[max(0,y1-pad):y2+pad,max(0,x1-pad):x2+pad]
            value,conf=read(sub,'en')
            guesses.append(value.strip(' .-') if conf>.55 else '')
        checked=visual_read(pic,rect,progress) if getattr(progress,'precise',True) else None
        key=lambda s:re.sub('[^A-Za-z]','',s).lower()
        if checked:
            if len(checked)==1:checked=checked[0].split()
            if len(checked)==len(lines) and all(re.fullmatch('[A-Za-z]{1,18}',s) for s in checked):
                if SequenceMatcher(None,key(''.join(guesses)),key(''.join(checked))).ratio()>.62:
                    guesses=checked
        if not all(re.fullmatch('[A-Za-z]{1,18}',s) for s in guesses):continue
        if SequenceMatcher(None,key(''.join(s for _,s,_ in chain)),key(''.join(guesses[-len(chain):]))).ratio()<.64:continue
        merged.append([rect,' '.join(guesses),'영어'])
        consumed.update(id(row) for row in chain)
    return [row for row in rows if id(row) not in consumed]+merged


class ColorName(Wordmark):
    phonetic=True


def horizontal(tile):
    # Two contiguous saturated runs on a uniform ground. A gradient
    # or multicolour photograph must not qualify as a lettered emblem.
    from outline_print import _palette
    h,w=tile.shape[:2]
    if h<20 or w<1.8*h or w>14*h:return
    bg=next(_palette(tile,1),None)
    if bg is None:return
    dist=distance(tile,bg)
    mask=(dist>60).astype('uint8')
    if not .12<mask.mean()<.55:return
    hues=[c for c in _palette(tile) if np.ptp(c)>68 and max(abs(c-bg))>82]
    if len(hues)<2 or max(abs(hues[0]-hues[1]))<78:return
    runs=[]
    for c in hues[:2]:
        yy,xx=np.where(distance(tile,c)<35)
        if len(xx)<.06*w*h:return
        runs.append(np.percentile(xx,[4,96]))
    (a,b),(c,d)=sorted(runs,key=lambda p:p[0])
    if c<b or (b-a)<.15*w or (d-c)<.15*w:return
    l,t,u,v=cv.boundingRect(mask)
    if u<.79*w or v<.47*h:return
    return [(l,t,l+u,t+v)],mask,bg,dist


def plan(tile,box,text,scale,family):
    data=horizontal(tile) if isinstance(box,ColorName) else separate(tile)
    if not data:return
    lines,mask,bg,dist=data
    parts=text.split()
    if len(parts)!=len(lines) or not all(re.fullmatch('[가-힣]{1,14}',s) for s in parts):return
    runs=[]
    for (x,y,r,b),part in zip(lines,parts):
        f=lt.face(96,lt.choose(family or lt.SANS,900,part))
        glyph=print_layout.glyph(part,f)
        if glyph is None:return
        aspect=glyph.width/glyph.height
        h=min(b-y,(r-x)/(.72*aspect))
        w=min(r-x,h*aspect*1.36)
        if h<max(7,(b-y)*.57):return
        tw,th=round(w*scale),round(h*scale)
        alpha=glyph.resize((tw,th),Image.Resampling.LANCZOS)
        colors=[]
        for i in range(len(part)):
            left=x+int((r-x)*i/len(part))
            right=x+int((r-x)*(i+1)/len(part))
            sl=np.s_[y:b,left:right]
            samples=tile[sl][mask[sl]>0]
            if not len(samples):samples=tile[y:b,x:r][mask[y:b,x:r]>0]
            bins=samples.astype('int32')//48@np.array([36,6,1])
            colors.append(np.median(samples[bins==np.bincount(bins).argmax()],0))
        colors=np.uint8(colors)[(np.arange(tw)*len(part)//tw)]
        fill=Image.fromarray(np.broadcast_to(colors,(th,tw,3)).copy())
        pos=(round((box[0]+(x+r)/2)*scale-tw/2),round((box[1]+(y+b)/2)*scale-th/2))
        runs.append((alpha,fill,pos))
    grow=cv.dilate(mask,np.ones((3,3),np.uint8))
    grow[(mask==0)&(dist>61)]=0
    return grow>0,bg,runs

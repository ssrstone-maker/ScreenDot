"""Align small page transcripts to independently detected lines.

A page reading is a clue, never a paint mask. Only vote with crops from
the same image, and keep non-Japanese identifiers out of this route.
"""
import re
import numpy as np
import cv2 as cv
import text_regions as tx
from page_evidence import key,similarity,expand,Note,JP

def plain(s):
    return re.fullmatch('[ぁ-ヺ一-鿿ー・!?！？ 　]{2,24}',s.strip()) and len(JP.findall(s))>=2

def window(core,size,others,margin=.78):
    W,H=size
    x,y,r,b=map(round,core)
    h,w=b-y,r-x
    p=round(min(w,h)*margin)
    l,t,u,d=max(0,x-p),max(0,y-p),min(W,r+p),min(H,b+p)
    for q in others:
        if q==core:continue
        a,c,e,f=map(round,q)
        if min(u,e)<=max(l,a) or min(d,f)<=max(t,c):continue
        if min(r,e)-max(x,a)>.25*w and w>h:
            if c>=b:d=min(d,(c+b)//2)
            if f<=y:t=max(t,(f+y)//2)
        if min(b,f)-max(y,c)>.25*h and h>w:
            if a>=r:u=min(u,(a+r)//2)
            if e<=x:l=max(l,(e+x)//2)
    return l,t,u,d

def snug(rows,cores,size):
    """Separate stacked text around independent detector centre lines."""
    import print_surface
    if len(rows)>16:return rows
    runs={}
    for i,(q,s,l) in enumerate(rows):
        if type(q) not in (tuple,print_surface.Label) or not plain(s) or l!='일본어':continue
        x,y,r,b=q
        if r-x<1.55*(b-y) or b-y<20:continue
        options=[]
        for a,c,u,d in cores:
            if u-a<.52*(r-x) or d-c<.16*(b-y) or u-a<2*(d-c):continue
            if tx.covered((a,c,u,d),q)<.90:continue
            options.append((abs(c+d-y-b)/(b-y),a,c,u,d))
        if options:
            v,a,c,u,d=min(options)
            if v<=.49:runs[i]=(a,c,u,d)
    out=list(rows)
    for i,core in runs.items():
        x,y,r,b=rows[i][0]
        a,c,u,d=core
        top,bottom=y,b
        for j,(aa,cc,uu,dd) in runs.items():
            if i==j:continue
            l,t,z,h=rows[j][0]
            if min(r,z)-max(x,l)<.42*min(r-x,z-l) or min(b,h)<=max(y,t):continue
            if y<t and d<cc and cc-d<max(d-c,dd-cc)*2.4:
                bottom=min(bottom,round((d+cc)*.5))
            elif t<y and dd<c and c-dd<max(d-c,dd-cc)*2.4:
                top=max(top,round((dd+c)*.5))
        if (top,bottom)==(y,b) or bottom-top<.49*(b-y):continue
        if min(c-top,bottom-d)<1:continue
        # Avoid overpainting a neighbouring wordmark on the same baseline.
        for l,t,z,h in cores:
            if min(d,h)-max(c,t)<.38*(d-c):continue
            if u<l<r:r=min(r,round((u+l)/2))
            if x<z<a:x=max(x,round((a+z)/2))
        out[i]=[type(rows[i][0])((x,top,r,bottom)),rows[i][1],rows[i][2]]
    return out

def recover(pic,cores,rows,progress,hints):
    import ink_lines,local_engine,vision
    if (not hints or not getattr(progress,'precise',False) or len(rows)>9 or
            not local_engine.pen_available() or max(pic.size)>2600):return rows
    out=list(rows)
    candidates=[(b,s) for b,s in hints if plain(s)]
    if not candidates:return rows
    rgb=np.asarray(pic)
    budget=6
    def read(rect):
        nonlocal budget
        if budget<=0:return []
        budget-=1
        progress('원본 글자 위치와 전체 판독 결과를 대조하는 중…')
        try:return [s for s in ink_lines._visual(pic.crop(rect),progress) if plain(s)]
        except RuntimeError:return []
    valid=[]
    for p in cores:
        x,y,r,b=map(round,p)
        w,h=r-x,b-y
        if min(w,h)<6 or max(w,h)<max(24,.08*min(pic.size)):continue
        if w*h<.001*pic.width*pic.height:continue
        valid.append(p)
    for rect,word in candidates:
        if not budget:break
        if any(key(word)==key(s) and (rect is None or tx.covered(rect,q)>.25) for q,s,_ in out):continue
        pool=valid if rect is None else [p for p in valid if tx.covered(p,expand(rect,pic.size,.68))>.12]
        if not pool:continue
        def merit(p):
            if rect is None:return tx.area(p)
            a,b,c,d=rect
            x,y,r,v=p
            return tx.covered(p,rect)+tx.covered(rect,p)-abs(x+r-a-c)/pic.width-abs(v+y-b-d)/pic.height
        for core in sorted(pool,key=merit,reverse=True)[:2]:
            cut=window(core,pic.size,valid)
            x,y,r,b=cut
            if min(b-y,r-x)<12 or np.std(rgb[y:b,x:r].mean(2))<16:continue
            if max(b-y,r-x)/min(b-y,r-x)>2.2*len(key(word)):continue
            hits=[i for i,(q,_,_) in enumerate(out) if tx.covered(core,q)>.33 or tx.covered(q,core)>.45]
            if len(hits)>1:continue
            if hits:
                i=hits[0]
                q,s,lang=out[i]
                if lang!='일본어' or not plain(s) or getattr(q,'caption',False):continue
                if key(s)==key(word) or len(key(s))>len(key(word)) or similarity(s,word)<.55:continue
            elif any(tx.covered(cut,q)>.23 or tx.covered(q,cut)>.36 for q,_,_ in out):continue
            proof=read(cut)
            if not proof:continue
            top=max(proof,key=lambda s:similarity(word,s))
            if key(top)!=key(word):
                if len(key(word))<4 or similarity(top,word)<.78:continue
                if hits and len(key(top))<=len(key(s)):continue
                wider=window(core,pic.size,valid,1.14)
                if wider==cut or top not in read(wider):continue
            elif not hits and (len(key(word))<=2 or rect is None):
                alt=window(core,pic.size,valid,.51)
                if cut==alt or top not in read(alt):continue
            if hits:
                if key(s)==key(top):break
                # Extend the source only if the replacement covers the same ink.
                if tx.covered(core,q)<.68:continue
                out[i]=[q,top,lang]
            else:
                out.append([cut,top,'일본어'])
            break
    return vision._reading_order(out) if out!=rows else rows

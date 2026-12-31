"""Give a compact column stack a single translation and a single paint mask."""
from difflib import SequenceMatcher
import re
import numpy as np
import cv2 as cv
from PIL import Image,ImageDraw
import coverage_log as log
from text_regions import Speech,covered
from page_evidence import key

def stacks(gray):
    n,labels,stats,_=cv.connectedComponentsWithStats((gray>=222).astype('uint8'))
    for i,(x,y,w,h,count) in enumerate(stats[1:].tolist(),1):
        if min(w,h)<32 or count<.38*w*h or w*h>min(1500000,.45*gray.size):continue
        field=(labels[y:y+h,x:x+w]==i).astype('uint8')
        outline=cv.findContours(field,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        paper=cv.drawContours(np.zeros_like(field),outline,-1,1,-1)
        if paper.mean()<.59:continue
        ink=paper*(gray[y:y+h,x:x+w]<170)
        u,v,a,b=cv.boundingRect(ink)
        if min(a,b)<20 or not .065<ink.sum()/(a*b)<.47:continue
        xs=np.flatnonzero(ink.any(0))
        cols=np.split(xs,np.flatnonzero(np.diff(xs)>max(2,min(w,h)*.014))+1)
        if not 2<=len(cols)<=14:continue
        pitch=float(np.median([z[-1]-z[0]+1 for z in cols]))
        if pitch<7 or b<2.25*pitch:continue
        if any(not .55*pitch<=z[-1]-z[0]+1<=1.42*pitch for z in cols):continue
        # Large gutters separate neighbouring speakers even in a joined outline.
        if any(z[0]-prev[-1]>pitch*.87 for z,prev in zip(cols[1:],cols)):continue
        if any(ink[:,z].any(1).sum()<1.05*pitch for z in cols):continue
        q=(x+u,y+v,x+u+a,y+v+b)
        yield q,(x,y,x+w,y+h),paper,ink,pitch

def reclaim(pic,rows,progress):
    import vision
    if pic.width*pic.height>18000000 or not any(isinstance(q,Speech) or
            (q[3]-q[1]>1.3*(q[2]-q[0]) and l=='일본어') for q,s,l in rows):return rows
    gray=cv.cvtColor(np.asarray(pic),cv.COLOR_RGB2GRAY)
    out=list(rows)
    for q,field,paper,ink,pitch in stacks(gray):
        hits=[i for i,(p,s,l) in enumerate(out) if covered(p,q)>.40 or covered(q,p)>.60]
        if not hits or len(hits)==1 and covered(q,out[hits[0]][0])>.76:continue
        # Independent, already complete speech blocks can share paper with
        # an aside. Join them only when ink is missing or their readings conflict.
        if len(hits)==2 and all(isinstance(out[i][0],Speech) for i in hits):
            p,t=[out[i][0] for i in hits]
            if not covered(p,t):
                a,c,_,_=field
                missing=ink.copy()
                for x,y,r,b in (p,t):
                    missing[max(0,y-c):b-c,max(0,x-a):r-a]=0
                if missing.sum()<.035*ink.sum():continue
        if any(out[i][2]!='일본어' or covered(out[i][0],field)<.91 or getattr(out[i][0],'caption',False) for i in hits):continue
        if not any(isinstance(out[i][0],Speech) or out[i][0][3]-out[i][0][1]>out[i][0][2]-out[i][0][0] for i in hits):continue
        x,y,r,b=q
        raw=gray[y:b,x:r]
        words=[vision.vertical(cv.cvtColor(cv.copyMakeBorder(raw,k,k,k,k,cv.BORDER_CONSTANT,value=255),cv.COLOR_GRAY2RGB))
               for k in (0,max(2,round(.17*pitch)))]
        s=words[0]
        k=key(s)
        if not k or k!=key(words[1]) or len(k)<4 or not re.search('[ぁ-ヺ一-鿿]',s):continue
        parts=[key(out[i][1]) for i in hits]
        def agrees(part):
            return part in k or SequenceMatcher(None,part,k).find_longest_match().size>=.72*len(part)
        if not any(len(part)>1 and agrees(part) for part in parts):continue
        if any(not agrees(key(out[i][1])) and (isinstance(out[i][0],Speech) or
                out[i][0][3]-out[i][0][1]>out[i][0][2]-out[i][0][0]) for i in hits):continue
        if len(k)<max(map(len,parts)) or len(k)<sum(len(p) for p in set(parts) if p in k and not any(p!=v and p in v for v in parts)):continue
        a,c,z,d=field
        dist=cv.distanceTransform(np.pad(paper,1),cv.DIST_L2,3)[1:-1,1:-1]
        if dist[ink>0].min()<2:continue
        pad=round(pitch*.68)
        x,y,r,b=max(a,x-pad),max(c,y-pad),min(z,r+pad),min(d,b+pad)
        rect=(x,y,r,b)
        if any(covered(p,rect)>.04 for j,(p,_,_) in enumerate(out) if j not in hits):continue
        local=ink[y-c:b-c,x-a:r-a].copy()
        mask=cv.dilate(local,np.ones((5,5),np.uint8))
        box=Speech(rect,mask,np.full(3,255,np.uint8),pitch)
        box.balloon=dist[y-c:b-c,x-a:r-a].copy()
        box.comic_ink=local
        log.event('balloon_read',box=rect,source=s,parts=[out[i][1] for i in hits])
        out[hits[0]]=[box,s,'일본어']
        out=[row for j,row in enumerate(out) if j not in hits[1:]]
    return out

def paint(pic,rows,visible,family):
    import composite,lettering
    patches={}
    for i,((q,s,_),t) in enumerate(zip(rows,visible)):
        if not hasattr(q,'balloon') or not t or s==t:continue
        spec=lettering.choose(family or lettering.SANS,680,t)
        raw=np.asarray(pic.crop(q))
        h,w=q.balloon.shape
        safe=q.balloon>=max(2,q.pitch*.19)
        best=None
        # Search the actual inner widths rather than fitting to a rectangular crop.
        for inset in range(0,h//3,max(1,h//18)):
            end=h-inset
            top=max(1,int(.25*q.pitch))
            cols=np.flatnonzero(safe[top:end].all(0))
            if len(cols)<w*.52 or len(cols)!=cols[-1]-cols[0]+1:continue
            f,lines=composite.layout(t,len(cols)-2,end-top,True,q.pitch*1.17,True,spec)
            if f and (best is None or f.size>best[0]):
                best=f.size,lines,int(cols[0]+cols[-1]+1),top+end
        if not best:continue
        size,lines,cx,cy=best
        face=lettering.face(size*3,spec)
        alpha=Image.new('L',(w*3,h*3))
        for n,line in enumerate(lines):
            l,u,r,b=face.getbbox(line)
            ImageDraw.Draw(alpha).text(((cx*3-l-r)//2,round((cy*3-u-b)/2+(n-(len(lines)-1)/2)*size*3*1.24)),line,font=face,fill=255)
        alpha=alpha.resize((w,h),Image.Resampling.LANCZOS)
        glyph=np.asarray(alpha)
        if not glyph.any() or np.any((glyph>20)&~safe):continue
        mask=(q.mask>0)&(q.balloon>1)
        base=raw.copy()
        base[mask]=np.median(raw[safe&~mask],axis=0)
        tile=Image.fromarray(base)
        tile.paste((10,10,10),(0,0,w,h),alpha)
        patches[i]=(tuple(q),tile,Image.fromarray(np.uint8(mask|((glyph>0)&safe))*255),None,None)
        log.event('balloon_fit',index=i,size=size,lines=lines)
    return patches

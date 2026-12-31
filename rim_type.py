"""Find coherent, saturated lettering in a band around an OCR core."""
import numpy as np
import cv2 as cv
from pigment import Ink
import text_regions as tx
import re

def proposals(rgb,cores):
    H,W=rgb.shape[:2]
    hsv=cv.cvtColor(rgb,cv.COLOR_RGB2HSV)
    for core in cores:
        x,y,r,b=map(round,core)
        h,w=b-y,r-x
        if max(w,h)<min(W,H)*.14 or min(w,h)<10:continue
        if max(w,h)<1.75*min(w,h):continue
        v=h>w
        # Allow tracking along a vertical title even when only its middle was detected.
        a=min(w,h)
        px,py=(.42*a,1.75*a) if v else (.51*a,.93*a)
        l,t=max(0,x-round(px)),max(0,y-round(py))
        crop=hsv[t:b+round(py),l:r+round(px)]
        roi=hsv[y:b,x:r]
        vivid=(roi[:,:,1]>95)&(roi[:,:,2]>80)
        if vivid.mean()<.105:continue
        hue=roi[:,:,0][vivid].astype('int32')
        peak=np.bincount((hue+8)%180//18).argmax()*18
        delta=np.abs(crop[:,:,0].astype('int32')-peak)
        mask=((np.minimum(delta,180-delta)<13)&(crop[:,:,1]>90)&(crop[:,:,2]>79)).astype('uint8')
        window=np.s_[y-t:b-t,x-l:r-l]
        if not .087<mask[window].mean()<.73:continue
        n,labels,stats,_=cv.connectedComponentsWithStats(mask)
        inside=np.bincount(labels[window].ravel(),minlength=n)
        keep=(inside>=2)&(stats[:,4]>max(4,a*a*.004))
        keep[0]=False
        if not keep.any():continue
        k=max(3,round(a*.40))
        for _ in range(4):
            near=cv.dilate(keep[labels].astype('uint8'),np.ones((k,k),'uint8'))
            ids=np.unique(labels[near>0])
            keep[ids[(ids!=0)&(stats[ids,4]>max(3,a*a*.004))]]=True
        m=keep[labels].astype('uint8')*255
        i,j,u,d=cv.boundingRect(m)
        if min(u,d)<.8*a or min(u,d)>3.1*a:continue
        if max(u,d)<.87*max(w,h) or max(u,d)<1.9*min(u,d):continue
        if not .092<m.sum()/255/(u*d)<.58:continue
        pad=max(3,round(min(u,d)*.13))
        L,T=max(0,i-pad),max(0,j-pad)
        m0=m[T:j+d+pad,L:i+u+pad].copy()
        box=Ink((l+L,t+T,l+L+m0.shape[1],t+T+m0.shape[0]))
        box.mask=m0
        box.color=tuple(map(int,np.median(rgb[t:t+crop.shape[0],l:l+crop.shape[1]][m>0],axis=0)))
        yield box

def corroborated(word,check,rows):
    # A substring elsewhere on this page can break a tie between the two readings.
    from page_evidence import key
    a,b=key(word),key(check)
    if len(a)<5 or len(a)!=len(b) or a==b:return word
    choices=set()
    for _,s,lang in rows:
        if lang!='일본어':continue
        other=key(s)
        for i in range(len(other)-len(a)+1):
            part=other[i:i+len(a)]
            if (all(c in (x,y) for c,x,y in zip(part,a,b)) and
                    sum(c!=x for c,x in zip(part,a))<=1 and sum(c!=y for c,y in zip(part,b))<=1):
                choices.add(part)
    return choices.pop() if len(choices)==1 and word==a else word

def read_pair(pic,box,progress,rows):
    import ink_lines
    from page_evidence import key,similarity
    from PIL import Image
    def joined(im):
        lines=ink_lines._visual(im,progress)
        return ''.join(s for s in lines if re.fullmatch('[ぁ-ヺ一-鿿ー・!?！？ 　]{2,}',s))
    try:
        word=joined(pic.crop(box))
        if not 3<=len(key(word))<=28:return
        mono=Image.fromarray(255-np.pad(box.mask,4)).convert('RGB')
        check=joined(mono)
    except RuntimeError:return
    if similarity(word,check)<.70:return
    if len(key(word))<5 and key(word)!=key(check):return
    if max(box.mask.shape)/min(box.mask.shape)>len(key(word))*1.85:return
    return corroborated(word,check,rows)

def recover(pic,cores,rows,progress):
    import local_engine,vision
    from page_evidence import key,similarity
    if not getattr(progress,'precise',False) or not local_engine.pen_available():return rows
    if not cores or max(pic.size)>3100:return rows
    rgb=np.asarray(pic)
    out=list(rows)
    tries=0
    for box in sorted(proposals(rgb,cores),key=tx.area,reverse=True):
        x,y,r,b=box
        m=box.mask
        i,j,w,h=cv.boundingRect(m)
        if w*h<.006*pic.width*pic.height:continue
        if min(w,h)<16 or (m>0).mean()>.39:continue
        edge=rgb[y:b,x:r][(cv.dilate(m,np.ones((5,5),'uint8'))>0)&(m==0)]
        if not len(edge) or np.median(edge.min(1))<145:continue
        def fraction(q):
            l,t,u,d=q
            if max(l,x)>=min(r,u) or max(t,y)>=min(b,d):return 0
            return cv.countNonZero(m[max(0,t-y):d-y,max(0,l-x):u-x])/cv.countNonZero(m)
        hits=[i for i,(q,_,_) in enumerate(out) if fraction(q)>.16 or tx.covered(q,box)>.72]
        if len(hits)>1:continue
        old=None
        if hits:
            q,old,lang=out[hits[0]]
            if lang!='일본어' or re.search('[a-zA-Z0-9]',old):continue
            if fraction(q)<.60 or tx.covered(q,box)<.4:continue
            if not getattr(q,'evidence_note',False) and type(q)!=tuple:continue
        if tries>=4:break
        tries+=1
        progress('강조색으로 인쇄된 문구를 대조하는 중…')
        word=read_pair(pic,box,progress,out)
        if not word:continue
        if old:
            if getattr(q,'evidence_note',False):
                if similarity(old,word)<.60:continue
                if key(old)==key(word):word=old
            elif key(word)==key(old) or len(key(old))>len(key(word))+1:continue
            elif similarity(old,word)<.25:continue
            out[hits[0]]=[box,word,'일본어']
        else:
            out.append([box,word,'일본어'])
    return vision._reading_order(out) if out!=rows else rows

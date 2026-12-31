"""Last-pass search for slanted Japanese on otherwise unreadable pages."""
import re
import cv2 as cv
import numpy as np
from ink_lines import InkLine

def _make(a,mat,rect,angle):
    l,t,r,b=rect
    # Work in original coordinates. Only mark contrasting pixels within
    # the line, leaving the corners of the enclosing rectangle untouched.
    corners=cv.invertAffineTransform(mat)@np.array([[l,l,r,r],[t,b,t,b],[1]*4])
    x,y=np.maximum(0,np.floor(corners.min(1)).astype(int)-3)
    u,v=np.minimum(a.shape[1::-1],np.ceil(corners.max(1)).astype(int)+3)
    if u<=x or v<=y:return
    box=InkLine(tuple(map(int,(x,y,u,v))))
    m=mat.copy()
    m[:,2]+=mat[:,:2]@[x,y]-np.array([l,t])
    tile=a[y:v,x:u]
    yy,xx=np.indices(tile.shape[:2])
    cx=m[0,0]*xx+m[0,1]*yy+m[0,2]
    cy=m[1,0]*xx+m[1,1]*yy+m[1,2]
    valid=(cx>=0)&(cx<r-l)&(cy>=0)&(cy<b-t)
    if valid.sum()<.96*(b-t)*(r-l):return
    bg=np.median(tile[valid],axis=0)
    delta=np.abs(tile-bg).max(2)
    if (delta[valid]<27).mean()<.53:return
    ink=valid&(delta>53)
    if not .065<ink.sum()/valid.sum()<.47:return
    rows=np.bincount(cy[ink].astype(int),minlength=b-t)
    mid=np.argmax(rows* np.hanning(len(rows)))
    if rows[mid]<.15*(r-l):return
    hi=lo=mid
    while lo>0 and rows[lo-1]>.023*(r-l):lo-=1
    while hi+1<len(rows) and rows[hi+1]>.023*(r-l):hi+=1
    active=ink&(cy>=lo)&(cy<hi+1)
    if active.sum()<ink.sum()*.64 or hi-lo<7:return
    left=int(cx[active].min())
    right=int(cx[active].max())+1
    if right-left<1.7*(hi-lo):return
    m[:,2]-=[left,lo]
    box.mask=active.astype('uint8')
    box.paper=delta<53
    box.dark=bg.mean()<125
    box.size=(right-left,hi-lo+1)
    box.matrix=m
    box.angle=angle
    box.group=tuple(box)
    return box

def _common(p,q):
    x,y=max(p[0],q[0]),max(p[1],q[1])
    r,b=min(p[2],q[2]),min(p[3],q[3])
    if r<=x or b<=y:return False
    def sub(u):return u.mask[y-u[1]:b-u[1],x-u[0]:r-u[0]]
    return (sub(p)&sub(q)).sum()>.14*min(p.mask.sum(),q.mask.sum())

def recover(pic,progress):
    import vision
    a=np.asarray(pic)
    w,h=pic.size
    if min(w,h)<52 or w*h>4500000:return []
    # Different angles on the same page are independent. Rank competing
    # reads by confidence, then deduplicate by shared source pixels.
    found=[]
    for angle in (-24,24,-12,12,-38,38):
        progress('기울어진 글자 다시 읽는 중…')
        m=cv.getRotationMatrix2D((w/2,h/2),angle,1)
        size=np.ceil(np.abs(m[:,:2])@[w,h]).astype(int)
        m[:,2]+=(size-[w,h])/2
        rot=cv.warpAffine(a,m,tuple(size),flags=cv.INTER_CUBIC,borderValue=(255,255,255))
        candidates=[p for p in vision.boxes(rot) if 10<=p[3]-p[1]<=.78*h and p[2]-p[0]>=1.65*(p[3]-p[1])]
        for l,t,r,b in sorted(candidates,key=lambda z:z[0]-z[2])[:16]:
            tile=rot[t:b,l:r]
            s,q=vision.read(tile,'japan')
            if q<.86 or not re.fullmatch('[ぁ-ヺー一-鿿。、！？・]{3,}',s):continue
            if not re.search('[ぁ-ヺ]',s):continue
            box=_make(a,m,(l,t,r,b),angle)
            if box is None:continue
            ww,hh=box.size
            crop=cv.warpAffine(a[box[1]:box[3],box[0]:box[2]],box.matrix,box.size)
            pad=max(2,round(.14*hh))
            clean=cv.copyMakeBorder(crop,pad,pad,pad,pad,cv.BORDER_REPLICATE)
            word,p=vision.read(clean,'japan')
            if word!=s and q<.975:continue
            found.append((q+.12*(word==s)*p,box,s))
    rows=[]
    for _,box,s in sorted(found,key=lambda item:-item[0]):
        if any(_common(box,q) for q,_,_ in rows):continue
        rows.append([box,s,'일본어'])
    return vision._reading_order(rows)

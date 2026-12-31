"""Reconcile the original detector geometry with what survived recognition."""
import re
from difflib import SequenceMatcher
import numpy as np
import cv2 as cv
from PIL import Image
import text_regions as tx
from print_regions import _runs

class PrintRun(tuple):
    isolated_type=True
    def __new__(cls,rect,mask,color,vertical=False,caption=False):
        box=super().__new__(cls,rect)
        box.mask=mask
        box.color=color
        box.column=vertical
        box.caption=caption
        box.kind='column' if vertical else 'title' if caption else 'print'
        return box

def _ink(a,seeds):
    """Find concentrated stroke colours that occur more inside proposals than outside."""
    sample=np.zeros(a.shape[:2],bool)
    for x,y,r,b in seeds:sample[y:b,x:r]=True
    if not sample.any() or sample.all():return
    bins=(a.astype('int32')//16)@np.array([256,16,1],np.int32)
    inner=np.bincount(bins[sample],minlength=4096)/sample.sum()
    outer=np.bincount(bins[~sample],minlength=4096)/(~sample).sum()
    for n in np.argsort(inner-outer)[::-1][:3]:
        if inner[n]<.028 or inner[n]<1.4*outer[n]:continue
        color=np.median(a[sample&(bins==n)],0)
        binary=tx.distance(a,color)<=13
        if not .01<binary.mean()<.43:continue
        return binary,tuple(map(int,color))

def _local(a,rect,items):
    x,y,r,b=rect
    data=_ink(a[y:b,x:r],[(max(0,l-x),max(0,t-y),z-x,d-y) for l,t,z,d in items])
    if data is None:return
    mask,color=data
    return mask,color

def _column(a,items):
    h,w=a.shape[:2]
    items=sorted(items,key=lambda q:q[1])
    centers=[(l+r)/2 for l,t,r,b in items]
    sizes=[max(1.82*(r-l),.68*(b-t)) for l,t,r,b in items]
    span=round(np.median(sizes)*1.15)
    if span<20:return
    middle=round(np.median(centers))
    x=max(0,middle-span//2)
    r=min(w,middle+span//2)
    y=max(0,items[0][1]-span)
    # Extrapolate the observed pitch once to check for a missed end glyph.
    pitch=round(np.median(np.diff([(t+b)/2 for _,t,_,b in items])))
    d=min(h,items[-1][3]+round(1.18*span)+pitch)
    data=_local(a,(x,y,r,d),items)
    if not data:return
    m,color=data
    # An illustration matching the ink colour may extend into this strip.
    # Don't inpaint a clipped highlight that no detector anchor supports.
    _,labels,stats,_=cv.connectedComponentsWithStats(m.astype('uint8'))
    for i,(left,top,width,height,area) in enumerate(stats[1:],1):
        clipped=(left==0 and x>0) or (left+width==r-x and r<w)
        if not clipped and area>=max(3,.00045*span*span):continue
        if any(min(x+left+width,z)>max(x+left,l) and min(y+top+height,b)>max(y+top,t)
               for l,t,z,b in items):continue
        part=np.s_[top:top+height,left:left+width]
        m[part][labels[part]==i]=False
    selected=np.zeros_like(m)
    proj=m.sum(1)>max(1,.012*span)
    runs=_runs(cv.morphologyEx(proj.astype('uint8'),cv.MORPH_CLOSE,np.ones((max(3,span//8),1),'uint8'))[:,0]>0)
    anchors=[]
    for _,top,_,bot in items:
        matches=[(j,k) for j,k in runs if min(k+y,bot)>max(j+y,top)]
        if not matches:return
        u,v=matches[0][0],matches[-1][1]
        if v-u<.33*span or v-u>2.55*span:return
        selected[u:v]=m[u:v]
        anchors.append((u,v))
    end=anchors[-1][1]
    centre=sum(anchors[-1])/2+pitch
    if len(items)>=2 and .8<((items[-1][3]-items[-1][1])/(items[0][3]-items[0][1]))<1.3:
        for j,k in runs:
            if j>end and abs((j+k)/2-centre)<.38*span and .68*span<k-j<1.9*span and .04<m[j:k].mean()<.42:
                selected[j:k]=m[j:k]
                anchors.append((j,k))
                end=k
                break
    for j,k in runs:
        if end<=j<end+.28*span and .06*span<k-j<.39*span:
            selected[j:k]=m[j:k]
    if len(set(anchors))!=len(anchors):return
    if any(np.mean(selected[j:k])<.035 for j,k in anchors):return
    # Reject stray highlights in the large blank gaps, outside a glyph.
    for lo,hi in _runs(selected.any(1)):
        if hi-lo>.25*span and not any(min(hi,b)-max(lo,t)>.35*(hi-lo) for t,b in anchors):
            selected[lo:hi]=False
    return _make(selected,x,y,color,True)

def _make(mask,x,y,color,column=False,caption=False):
    l,t,w,h=cv.boundingRect(mask.astype('uint8'))
    if min(w,h)<5:return
    pad=4
    a,b=max(0,l-pad),max(0,t-pad)
    piece=mask[b:t+h+pad,a:l+w+pad].astype('uint8')
    box=PrintRun((x+a,y+b,x+a+piece.shape[1],y+b+piece.shape[0]),piece,color,column,caption)
    return box

def _columns(raw,unit):
    pool=[b for b in raw if b[3]-b[1]>=unit*.035 and b[2]-b[0]>=unit*.012
          and .18<(b[2]-b[0])/(b[3]-b[1])<1.36]
    used=set()
    for b in sorted(pool,key=lambda s:s[1]):
        if b in used:continue
        chain=[b]
        for other in sorted(pool,key=lambda s:s[1]):
            if other in used:continue
            l,t,r,d=chain[-1]
            x,y,z,u=other
            size=max(d-t,u-y,r-l,z-x)
            if (.15*size<y-d<4.4*size and abs(x+z-l-r)<.93*max(r-l,z-x)
                and min(r-l,z-x)>.29*max(r-l,z-x) and min(d-t,u-y)>.28*size):
                chain.append(other)
        if len(chain)>=2 and np.median([r-l for l,t,r,d in chain])>.031*unit:
            used.update(chain)
            yield chain

def _bands(a,rect,items):
    data=_local(a,rect,items)
    if data is None:return []
    m,color=data
    x,y,r,b=rect
    # The axes of a line can be estimated even when fonts have wildly
    # different widths. Split on blank scanlines before looking at columns.
    h,w=m.shape
    active=m.sum(1)>max(1,.003*w)
    span=max(_runs(active),key=lambda q:q[1]-q[0],default=None)
    if not span:return []
    t,d=span
    if d-t<h*.26:return []
    ink=m[t:d]
    l,_,u,v=cv.boundingRect(ink.astype('uint8'))
    if u<.5*w or u<2.3*v or not .035<ink.mean()<.52:return []
    # A secondary line stacked over part of a title has a separate
    # baseline. Find a whitespace valley and validate both halves.
    parts=[]
    split=None
    for j,k in _runs(~ink.any(0)):
        if k-j<.08*v or not .18*u<=j-l<=.82*u:continue
        for side in [slice(0,j),slice(k,w)]:
            spans=[(p,q) for p,q in _runs(ink[:,side].any(1)) if q-p>=.12*v]
            if len(spans)==2 and spans[1][0]-spans[0][1]>.065*v:
                if spans[0][1]-spans[0][0]<.77*(spans[1][1]-spans[1][0]):
                    if split is None or split[0]<k-j:split=(k-j,side,spans[1][0])
    if split:
        _,side,ycut=split
        head=np.zeros_like(ink)
        head[:ycut,side]=ink[:ycut,side]
        parts=[head,ink&~head]
    else:parts=[ink]
    return [_make(np.pad(piece,((t,h-d),(0,0))),x,y,color,caption=bool(split)) for piece in parts]

def _read(pic,box,progress,known=()):
    import ink_lines
    w,h=pic.size
    margin=round(.09*min(box[2]-box[0],box[3]-box[1]))
    roi=pic.crop(tx.expand(box,margin,(h,w)))
    if box.column:
        w,h=box.mask.shape[::-1]
        spans=_runs(box.mask.any(1))
        runs=[]
        for t,b in spans:
            if runs and t-runs[-1][1]<w*.44:runs[-1]=(runs[-1][0],b)
            else:runs.append((t,b))
        if len(runs)<2:return
        # Keep original spacing for the visual model. Tight packing can merge
        # detached radicals and punctuation into the wrong Japanese character.
    try:lines=ink_lines._visual(roi,progress)
    except RuntimeError:return
    if known:lines=[s for s in lines if s not in known]
    s=''.join(lines) if box.column or len(lines)==1 else ''
    if len(lines)>1 and not box.column:
        try:
            isolated=Image.fromarray(255-np.pad(box.mask,8)*255).convert('RGB')
            check=ink_lines._visual(isolated,progress)
        except RuntimeError:return
        if len(check)==1:
            score,s=max((SequenceMatcher(None,re.sub(r'\W','',z),re.sub(r'\W','',check[0])).ratio(),z) for z in lines)
            if score<.8:return
    s=re.sub(r'(?<=[ぁ-ヺ一-鿿])\s+(?=[ぁ-ヺ一-鿿])','',s)
    if not re.search('[ぁ-ヺ一-鿿]',s) or not 2<=len(s)<=80:return
    if box.column:
        import vision
        letters=re.findall('[ぁ-ヺ一-鿿]',s)
        if len(letters)!=len(runs):return
        # Resolve script ambiguity with the Japanese character recognizer.
        x,y,r,b=box
        for i,(u,v) in enumerate(runs):
            crop=np.asarray(pic.crop((x,y+max(0,u-5),r,min(b,y+v+5))))
            word,prob=vision.read(crop,'japan')
            if prob>.996 and re.fullmatch('[一-鿿]',word) and re.fullmatch('[一-鿿]',letters[i]):
                letters[i]=word
        s=''.join(letters)
        # Detached commas and hollow sentence stops are below the final
        # letter, sometimes off the baseline. Require an actual contour.
        n,labels,stats,_=cv.connectedComponentsWithStats(box.mask)
        for i,(l,t,z,d,mass) in enumerate(stats[1:],1):
            if t<h-.39*w and t<runs[-1][0]+.57*w:continue
            if not (.08*w<d<.38*w and .08*w<z<.4*w and mass>.002*w*w):continue
            if t<runs[-1][0]+.7*w or t+d<h-.1*w:continue
            glyph=(labels[t:t+d,l:l+z]==i).astype('uint8')
            contours,_=cv.findContours(glyph,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)
            ring=sum(cv.contourArea(c)>.15*d*z for c in contours)>1 or (mass<.4*z*d and glyph[d//2,z//2]==0 and min(z,d)>.75*max(z,d))
            s+='。' if ring else '、'
            break
    return s

def recover(pic,raw,rows,mode,progress):
    import local_engine,vision
    if mode not in ('자동','일본어') or not raw or not getattr(progress,'precise',False) or not local_engine.pen_available():return rows
    a=np.asarray(pic)
    h,w=a.shape[:2]
    rects=[tuple(round(j) for j in b) for b in raw]
    candidates=[]
    def overlap(b,box):
        return max(tx.covered(b,box),tx.covered(box,b))>.42
    def ordinary(b):
        return type(b)==tuple or getattr(b,'solid_label',False)
    for group in _columns(rects,min(h,w)):
        if any(not ordinary(b) and any(overlap(s,b) for s in group) for b,_,_ in rows):continue
        if any(any(overlap(s,b) for s in group) and len(t)>2 for b,t,_ in rows):continue
        box=_column(a,group)
        if box is not None:candidates.append([box])
    for rect in vision._lines(raw,w,h):
        x,y,r,b=rect
        if r-x<2.55*(b-y) or r-x<.23*min(h,w) or b-y<max(26,.04*min(h,w)):continue
        hits=[row for row in rows if overlap(row[0],rect)]
        if any(not ordinary(row[0]) for row in hits):continue
        if any(tx.covered(rect,row[0])>.68 and len(row[1])>=3 for row in hits):continue
        if any(overlap(rect,box) for group in candidates for box in group):continue
        items=[s for s in rects if tx.covered(s,rect)>.8 and s[3]-s[1]>.1*(b-y)]
        if not items:continue
        bands=_bands(a,rect,items)
        if bands and all(b is not None for b in bands):candidates.append(bands)
    if not candidates:return rows
    progress('빠진 큰 글자와 분리된 문구를 다시 읽는 중…')
    out=list(rows)
    for boxes in candidates[:10]:
        found=[]
        for box in boxes:
            s=_read(pic,box,progress,[row[1] for row in found])
            if not s:break
            found.append([box,s,'일본어'])
        if len(found)!=len(boxes):continue
        def replaced(row):
            b,s,_=row
            return ordinary(b) and any(overlap(b,box) or
                (box.column and len(s)<=2 and box[0]<=(b[0]+b[2])/2<=box[2] and
                 box[1]<=(b[1]+b[3])/2<=box[3]) for box in boxes)
        out=[row for row in out if not replaced(row)]
        out.extend(found)
    if any(getattr(b,'isolated_type',False) for b,_,_ in out):
        # Dense microprint may contain individual detections a few pixels high.
        # Don't replace a random fragment of the row with a guessed sentence.
        limit=max(6,min(11,.008*min(h,w)))
        tiny=[s for s in raw if s[3]-s[1]<limit]
        def fragment(row):
            (x,y,r,b),s,_=row
            if type(row[0])!=tuple or b-y>3*limit:return False
            peers=[a for a in tiny if abs((a[1]+a[3]-y-b)/2)<4*limit]
            return len(peers)>=5 and any(x<=(a[0]+a[2])/2<=r and y<=(a[1]+a[3])/2<=b for a in peers)
        kept=[row for row in out if not fragment(row)]
        if len(kept)<len(out):
            next(b for b,_,_ in kept if getattr(b,'isolated_type',False)).microprint=True
        out=kept
    return out

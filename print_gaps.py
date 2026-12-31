"""Complement a single-page reading with independent high-resolution text strips."""
import unicodedata
import re
import cv2 as cv
import numpy as np
from PIL import Image
import poster_map as pm
import vision

DETECT=vision.BASE/'models/ocr/ppv5-det.onnx'
READER=vision.BASE/'models/ocr/ppv5-server.onnx'

def slices(pic,cancel):
    w,h=pic.size
    for left in (0,round(w*.4)):
        for top in (0,round(h*.4)):
            if cancel():return
            right,bottom=(w if left else w-round(w*.4)),(h if top else h-round(h*.4))
            for x,y,r,b in pm.detect(pic.crop((left,top,right,bottom)),vertical_boxes=True):
                if (left and x<3) or (top and y<3):continue
                if (right<w and r>=right-left-3) or (bottom<h and b>=bottom-top-3):continue
                yield left+x,top+y,left+r,top+b

def independent(q,known):
    # Interior ownership matters even if the line model padded the box.
    x,y,r,b=q
    inset=min(r-x,b-y)//5
    inside=x+inset,y+inset,r-inset,b-inset
    return all(pm.overlap(q,p)<=.18*min(pm.area(q),pm.area(p)) and
               not pm.overlap(inside,p) for p in known)

def column_banks(boxes):
    # Character rows across a block of vertical names are not words.
    tall=[q for q in set(boxes) if 6<=q[2]-q[0]<=36 and
          2.65*(q[2]-q[0])<=q[3]-q[1]<=16*(q[2]-q[0])]
    if len(tall)>400:return []
    banks=[]
    for x,y,r,b in tall:
        w=r-x
        near=[q for q in tall if abs(q[3]-b)<.58*w and abs(q[1]-y)<1.35*w
              and .55*w<=q[2]-q[0]<=1.8*w and abs(q[0]-x)<9*w]
        centers=[]
        for q in sorted(near):
            c=(q[0]+q[2])/2
            if not centers or c-centers[-1]>.68*w:centers.append(c)
        if len(centers)>=3:
            banks.append((min(q[0] for q in near),y,max(q[2] for q in near),b))
    return banks

def strips(pic,known,boxes):
    boxes=list(boxes)
    banks=column_banks(boxes)
    seen=set()
    for q in sorted(boxes,key=pm.area):
        x,y,r,b=q
        w,h=r-x,b-y
        unit=min(w,h)
        if not 6<=unit<=max(32,min(pic.size)*.05) or max(w,h)<unit*1.8:continue
        if max(w,h)>unit*66 or not independent(q,known):continue
        if q in seen:continue
        if any(pm.overlap(q,z)>.55*w*h and (w>h or (y-z[1]>.32*(z[3]-z[1])
               or z[3]-b>.32*(z[3]-z[1]))) for z in banks):continue
        tile=np.asarray(pic.crop(q))
        gray=cv.cvtColor(tile,cv.COLOR_RGB2GRAY)
        if np.ptp(gray)<50:continue
        edges=cv.Canny(gray,52,121)>0
        if not .04<edges.mean()<.50:continue
        # Ignore a single border and short decorations in a padded detector box.
        profiles=edges if h>w else edges.T
        if (profiles.sum(1)>=2).mean()<.32:continue
        seen.add(q)
        yield q

def read_pair(pic,q,pad=0):
    x,y,r,b=q
    tile=np.asarray(pic.crop((max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad))))
    if b-y>r-x:tile=np.rot90(tile)
    return [vision.read(tile,engine) for engine in ('japan',READER)]

def plausible(s,q):
    w,h=pm.dims(q)
    ratio=max(w,h)/min(w,h)
    return (len(pm.JP.findall(s))>=2 and .45*ratio<=len(s)<=2.1*ratio and
            not re.search(r'[가-힣]|(.)\1{3}|https?://',s) and len(s)<=100)

def available(pic):
    return (min(pic.size)>=240 and pic.width*pic.height<=12000000
            and DETECT.is_file() and READER.is_file()
            and (vision.OCR/'japan_PP-OCRv4_rec_infer.onnx').is_file())

def large_strips(pic,known,boxes):
    # Preserve character-sized effects, no expansion into neighbouring panels.
    seen=[]
    for q in sorted(set(boxes),key=pm.area,reverse=True):
        x,y,r,b=q
        w,h=pm.dims(q)
        if min(w,h)<23 or max(w,h)<47 or max(w,h)>12*min(w,h):continue
        if pm.area(q)>.17*pic.width*pic.height:continue
        if not independent(q,known) or not independent(q,seen):continue
        rgb=np.asarray(pic.crop(q))
        v=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
        if v.std()<38:continue
        edge=cv.Canny(v,59,124)>0
        if not .037<edge.mean()<.41:continue
        extent=edge if h>w else edge.T
        if (extent.sum(1)>=2).mean()<.45:continue
        seen.append(q)
        yield q

def large_vote(pic,q,progress,cancel):
    """Admit an uncovered heading only on agreement from different readers."""
    x,y,r,b=q
    w,h=pm.dims(q)
    if cancel():return
    seen=[]
    for s,p in read_pair(pic,q):
        s=unicodedata.normalize('NFKC',s).strip()
        if p>=.36 and len(pm.JP.findall(s))>=1 and len(pm.key(s))>=2:seen.append((s,p))
    if not seen:return
    if len(seen)==2 and min(p for _,p in seen)>=.85 and pm.key(seen[0][0])==pm.key(seen[1][0]):
        s=max(seen,key=lambda z:len(z[0]))[0]
        if plausible(s,q) or re.fullmatch(r'[一-鿿]?\d+[一-鿿]',s):return s
    # A single kana over a face is not enough evidence for erasure.
    if cancel() or not progress or not getattr(progress,'precise',False):return
    if max(p for _,p in seen)<.43:return
    if min(w,h)>185 or max(w,h)>850:return
    progress('큰 글자와 짧은 세로 문구를 확대해 대조 중…')
    raw=pm.crop_read(pic,q,progress)
    text=pm.key(raw)
    if not text or not pm.JP.search(text) or not .38*max(w,h)/min(w,h)<=len(text)<=3.5*max(w,h)/min(w,h):return
    if len(text)<2 or re.search(r'(.)\1{3}|[가-힣]',raw) or cancel():return
    if any(text==pm.key(s) and p>=.60 for s,p in seen):return raw
    if max(pm.similarity(s,raw) for s,_ in seen)<.46:return
    ocr=vision.BASE/'models/ocr'
    if not all((ocr/name).is_file() for name in
               ('encoder_model_quantized.onnx','decoder_model_quantized.onnx','vocab.txt')):return
    try:
        manga=vision.vertical(np.asarray(pic.crop(q)))
    except (RuntimeError,ValueError,OSError,cv.error):return
    if pm.key(manga)==text or (len(text)>=4 and pm.similarity(raw,manga)>=.74):return raw
    if len(text)>=4 and max(pm.similarity(raw,s) for s,_ in seen)>.70:
        d=max(2,min(w,h)//9)
        if not cancel() and text==pm.key(pm.crop_read(pic,(max(0,x-d),max(0,y-d),min(pic.width,r+d),min(pic.height,b+d)),progress)):
            return raw

def inspect(pic,known,cancel,progress=None,observed=None,primary=None):
    # Different margins on one recognizer are corroboration only. Require
    # another model to agree before changing pixels, even for high scores.
    if not available(pic) or cancel():return
    boxes=list(slices(pic,cancel))
    if cancel():return
    page=pm.detect(pic,vertical_boxes=True)
    if primary is not None:primary.extend(page)
    boxes.extend(page)
    if observed is not None:observed.extend(boxes)
    accepted=list(known)
    checks=0
    for q in strips(pic,known,boxes):
        if cancel():return
        if not independent(q,accepted):continue
        x,y,r,b=q
        pad=min(5,max(2,min(pm.dims(q))//8))
        votes={}
        for margin in (0,pad):
            if cancel():return
            for idx,(s,v) in enumerate(read_pair(pic,q,margin)):
                s=unicodedata.normalize('NFKC',s).strip()
                if v<.55 or not plausible(s,q):continue
                conf=votes.setdefault(s,[0.,0.])
                conf[idx]=max(conf[idx],v)
        word=next((s for s,(u,v) in votes.items() if min(u,v)>=.70 and max(u,v)>=.90),None)
        if not word and progress and checks<18 and any(max(t)>=.55 for t in votes.values()):
            checks+=1
            progress('누락 후보를 확대해 원문 대조 중…')
            im=pic.crop((max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)))
            zoom=im.resize((im.width*4,im.height*4),Image.Resampling.LANCZOS)
            text=pm.crop_read(zoom,(0,0,*zoom.size),progress)
            if text in votes:word=text
            elif plausible(text,q) and len(text)>=3 and not cancel():
                # Fine print is sometimes missing half the kanji in both
                # compact recognizers. Check full-size and enlarged reads.
                score=max(pm.similarity(text,v) for v in votes)
                if score>=.34 or any(len(v)>=2 and text.startswith(v) for v in votes):
                    other=pm.crop_read(pic,q,progress)
                    if pm.similarity(text,other)>=.77:word=text
        if word:
            accepted.append(q)
            yield q,word
    if progress:
        for index,q in enumerate(large_strips(pic,accepted,boxes)):
            if cancel() or index>=18:return
            if not independent(q,accepted):continue
            word=large_vote(pic,q,progress,cancel)
            if word:
                accepted.append(q)
                yield q,word

def copies(pic,lines,cancel):
    """Locate repeated small labels in the same row or column of a layout."""
    if max(pic.size)>4800 or not lines:return
    gray=cv.cvtColor(np.asarray(pic),cv.COLOR_RGB2GRAY)
    known=[q for q,s in lines]
    for i,(q,s) in enumerate(lines):
        if cancel():return
        x,y,r,b=q
        w,h=r-x,b-y
        if (not 7<=h<=34 or not 3*h<=w<=min(16*h,310) or len(pm.JP.findall(s))<3
                or x<0 or r>pic.width or y<0 or b>pic.height):continue
        ref=gray[y:b,x:r]
        if ref.std()<32 or (np.ptp(ref,axis=0)>45).mean()<.44:continue
        # High correlation alone can be caused by an identical box rule.
        edge=cv.Canny(ref,55,124)>0
        if min(a.mean() for a in np.array_split(edge,4,axis=1))<.065:continue
        for l,t,u,v in [(0,max(0,y-3),pic.width,min(pic.height,b+3)),
                        (max(0,x-3),0,min(pic.width,r+3),pic.height)]:
            scores=cv.matchTemplate(gray[t:v,l:u],ref,cv.TM_CCOEFF_NORMED)
            for dy,dx in zip(*np.where(scores>.984)):
                left,top=l+int(dx),t+int(dy)
                candidate=left,top,left+w,top+h
                if not independent(candidate,known):continue
                delta=cv.absdiff(ref,gray[top:top+h,left:left+w])
                if delta.mean()>8 or np.percentile(delta[edge],96)>23:continue
                known.append(candidate)
                yield i,candidate

def read_ribbon(pic,rect,center,w,h,deg):
    arr=np.asarray(pic.crop(rect))
    move=cv.getRotationMatrix2D(center,deg,1.)
    move[:,2]+=np.float64((w*.5-center[0],h*.5-center[1]))
    flat=cv.warpAffine(arr,move,(round(w),round(h)),flags=cv.INTER_CUBIC)
    v=round(h*.11)
    s=round(h*.34)
    return flat[v:-v,s:-s]

def sloped_reads(pic,known,cancel):
    import fine_stock
    for rect,center,w,h,deg,bg in fine_stock.ribbons(pic):
        if cancel():return
        if not independent(rect,known):continue
        tile=read_ribbon(pic,rect,center,w,h,deg)
        if min(tile.shape[:2])<7:continue
        def vote(arr):
            q=(0,0,arr.shape[1],arr.shape[0])
            return [(s,c) for s,c in read_pair(Image.fromarray(arr),q) if c>.67 and plausible(s,q)]
        words=vote(tile)
        if len(words)<2 or pm.similarity(words[0][0],words[1][0])<.54:continue
        if cancel():return
        check=vote(cv.resize(tile,None,fx=3,fy=3,interpolation=cv.INTER_CUBIC))
        stable=[(c,s) for s,c in check if c>=.83 and any(pm.key(s)==pm.key(t) for t,_ in words)]
        if stable:
            box=pm.PrintBox(rect)
            box.ribbon=True
            yield box,max(stable)[1]

def short_mark(pic,q):
    """Two small glyphs on paper, with a detached pair of accent strokes."""
    x,y,r,b=q
    w,h=r-x,b-y
    if not 16<=w<=120 or not 22<=h<=150 or w>1.35*h:return
    raw=np.asarray(pic.crop(q))
    if (raw.min(2)>170).mean()<.80:return
    dark=np.uint8(raw.max(2)<161)
    _,_,st,_=cv.connectedComponentsWithStats(dark)
    pts=[]
    for i,j,u,v,n in st[1:].tolist():
        if n<3 or not (0<i<i+u<w and 0<j<j+v<h):continue
        if u>.68*w or v>.4*h:continue
        pts.append((i,j,u,v,n))
    if not 4<=len(pts)<=7:return
    first,second,*dots=sorted(pts,key=lambda z:-z[4])
    if first[1]>second[1]:first,second=second,first
    i,j,u,v,n=first
    l,t,p,d,k=second
    if not (6<=u<=30 and .52*u<p<1.55*u and .5*v<d<1.7*v and
            1.08*v<t-j<2.45*v and abs(l-i)<.92*u and .45*n<k<2.3*n):return
    dots=[z for z in dots if i+.55*u<=z[0]<=i+2*u and abs(z[1]-j)<.7*v and z[4]<.42*n]
    if len(dots)!=2:return
    marks=[first,second]+dots
    a,c=min(z[0] for z in marks),min(z[1] for z in marks)
    e,f=max(z[0]+z[2] for z in marks),max(z[1]+z[3] for z in marks)
    if dark[c:f,a:e].sum()!=sum(z[4] for z in marks):return
    return x+a,y+c,x+e,y+f

def confirm_kana(crop):
    folder=vision.BASE/'models/ocr'
    if not all((folder/name).is_file() for name in
               ('encoder_model_quantized.onnx','decoder_model_quantized.onnx','vocab.txt')):return ''
    try:return vision.vertical(crop)
    except (OSError,ValueError,RuntimeError,cv.error):return ''

def repeated_marks(pic,rows,cancel):
    """Require matching shape, spacing and independent readings on both crops."""
    import coverage_log
    if not 2<=len(rows)<=26:return rows
    candidates=[]
    for j,(box,word,lang) in enumerate(rows):
        if lang!='일본어' or len(word)>4 or not re.search('[ぁ-ヺ]',word):continue
        mark=short_mark(pic,box)
        if mark:candidates.append((j,mark))
    out=list(rows)
    used=set()
    def read(q):
        x,y,r,b=q
        p=max(4,round((r-x)*.27))
        if min(x,y,pic.width-r,pic.height-b)<p:return
        return confirm_kana(np.asarray(pic.crop((x-p,y-p,r+p,b+p))))
    for k,(i,q) in enumerate(candidates):
        x,y,r,b=q
        h=b-y
        for j,z in candidates[k+1:]:
            if cancel():return out
            l,t,u,v=z
            if i in used or j in used or not .71*h<=v-t<=1.4*h or not .67*(r-x)<u-l<1.5*(r-x):continue
            if not .67*h<abs(l-x)<2.7*h or abs(t-y)>1.43*h or pm.overlap(q,z):continue
            if any(pm.overlap(a,bx) for a in (q,z) for m,(bx,_,_) in enumerate(rows) if m not in (i,j)):continue
            s=read(q)
            if not s or not re.fullmatch('[ァ-ヺ]{2}',s) or read(z)!=s:continue
            for idx,(a,c,e,f) in ((i,q),(j,z)):
                box=pm.PrintBox((a-2,c-2,e+2,f+2))
                box.effect=True
                box.short_column=True
                coverage_log.event('paired_read',box=box,original=rows[idx][1],source=s)
                out[idx]=(box,s,'일본어')
                used.add(idx)
    return out

def reconnect(rows,boxes,pic,cancel):
    """Realign a line crossing two detected fields using both distant ends."""
    if not 3<=len(rows)<=120 or not boxes:return rows
    import coverage_log
    out=list(rows);used=set();reads={}
    def words(q):
        if q not in reads:
            reads[q]=[pm.key(s) for s,p in read_pair(pic,q) if p>=.71 and len(pm.key(s))>=2]
        return reads[q]
    for i,(q,s,lang) in enumerate(rows):
        x,y,r,b=q
        h=b-y;w=r-x
        if (lang!='일본어' or not isinstance(q,pm.PrintBox) or i in used
                or not 8<=h<=58 or w<5*h or not 6<=len(pm.key(s))<=65):continue
        # A badly registered block straddles two separate baselines.
        if not any(j!=i and pm.overlap(other,q)>.15*w*h and other[2]-other[0]>3*(other[3]-other[1])
                   for j,(other,_,_) in enumerate(rows)):continue
        nearby=sorted({tuple(p) for p in boxes if abs(p[1]-y)<1.35*h and .48*h<p[3]-p[1]<1.45*h
                       and x-w<p[0]<r+w and 1.5*h<p[2]-p[0]<.92*w},key=lambda p:p[0])
        if len(nearby)>36:continue
        target=pm.key(s)
        for a in nearby:
            if i in used or cancel() or len(reads)>30:break
            for d in nearby:
                if not 0<=d[0]-a[2]<3*h or abs(a[1]-d[1])+abs(a[3]-d[3])>.39*h:continue
                line=pm.union([a,d])
                if not .68*w<line[2]-line[0]<1.7*w or pm.overlap(q,line)>.68*w*h:continue
                owned=[j for j,(other,_,_) in enumerate(rows) if j!=i and pm.overlap(other,line)>.04*pm.area(other)]
                if not owned or len(owned)>2 or any(j in used or not isinstance(rows[j][0],pm.PrintBox) for j in owned):continue
                if any(pm.overlap(q,z)>.6*pm.area(q) and not pm.overlap(line,z) for z in boxes):continue
                if not any(target.startswith(z) for z in words(a)):continue
                if not any(p+t==target for p in words(a) for t in words(d)):continue
                if not all(any(pm.overlap(z,rows[j][0])>.78*max(pm.area(z),pm.area(rows[j][0])) for z in (a,d))
                           for j in owned):continue
                # A separate full-width reading must agree with the two parts.
                if target not in words(line):continue
                out[i]=(pm.PrintBox(line),s,lang)
                for j in owned:out[j]=None
                used.update([i]+owned)
                coverage_log.event('aligned_row',box=line,source=s,replaced=owned)
                break
    return [v for v in out if v]


def contrasting_rows(pic,q):
    """Find baselines on opposite sides of a horizontal change of paper."""
    x,y,r,b=q
    w,h=r-x,b-y
    if not 25<=h<=148 or not 7*h<=w<=1800:return
    gray=np.asarray(pic.crop(q).convert('L'))
    level=np.median(gray,1)
    jumps=np.flatnonzero(abs(np.diff(level))>65)
    if not len(jumps) or np.ptp(jumps)>1:return
    split=int(jumps[0]+1)
    if not .22*h<split<.78*h:return
    result=[]
    for t,v in ((0,split),(int(jumps[-1])+1,h)):
        background=np.median(level[t:v])
        if 94<background<157 or np.ptp(level[t:v])>93:return
        ink=gray[t:v]>background+67 if background<120 else gray[t:v]<background-67
        if t:ink[:1]=False
        else:ink[-1:]=False
        ys=np.flatnonzero(ink.mean(1)>.022)
        if len(ys)<6 or np.diff(ys).max()>3:return
        if not .055<ink.mean()<.56:return
        pad=max(1,round(.1*(v-t)))
        result.append((x,y+t+max(0,int(ys[0])-pad),r,y+min(v,t+int(ys[-1])+1+pad)))
    return result

def split_stock(pic,rows,cancel):
    import coverage_log
    out=[]
    for q,word,lang in rows:
        out.append((q,word,lang))
        if (cancel() or lang!='일본어' or type(q) is not pm.PrintBox or
                len(pm.key(word))<8 or any(pm.overlap(q,z) for z,_,_ in rows if z is not q)):continue
        parts=contrasting_rows(pic,q)
        if not parts:continue
        hits=[]
        for p in parts:
            for text,score in read_pair(pic,p,1):
                if score>.59 and pm.similarity(text,word)>.66:
                    hits.append(p)
                    break
        if len(hits)==1:
            out[-1]=(pm.PrintBox(hits[0]),word,lang)
            coverage_log.event('aligned_stock',box=hits[0],source=word)
    return out

def light_extent(pic,q):
    """Trace separate white strokes beyond a truncated vertical print box."""
    x,y,r,b=q
    w=r-x
    if not (13<=w<=168 and 2.1*w<b-y<15*w):return
    top=max(0,y-w)
    arr=np.asarray(pic.crop((x,top,r,min(pic.height,b+3*w))))
    white=np.uint8(arr.min(2)>(179 if w<25 else 205))
    core=white[y-top:b-top]
    if not .044<core.mean()<.36 or (np.ptp(arr[y-top:b-top],2)>38).mean()<.21:return
    _,cc,stats,_=cv.connectedComponentsWithStats(white)
    parts=[]
    for l,t,u,v,n in stats.tolist()[1:]:
        if (n<max(1,.0016*w*w) or v>1.28*w or u>.95*w or
                l+u<=w*.19 or l>=.87*w or (u>.72*w and n>.66*u*v)):continue
        parts.append((x+l,top+t,x+l+u,top+t+v))
    inside=[a for a in parts if y<a[3] and b>a[1]]
    if len(inside)<3:return
    l,t,u,v=pm.union(inside)
    for a in sorted(parts,key=lambda a:a[1]):
        if a[1]<v or a[1]>v+.34*w:continue
        v=a[3]
    if v-b<.25*w and y-t<.24*w:return
    span=[a for a in parts if a[1]>=t and a[3]<=v]
    l,t,u,v=pm.union(span)
    if not .47*w<=u-l<=w or abs(l+u-x-r)>.31*w:return
    pad=max(2,round(w*.046))
    return max(x,l-pad),max(0,t-pad),min(r,u+pad),min(pic.height,v+pad)

def tiny_tail(pic,box,prefix,progress,cancel):
    """Check faint line endings after suppressing the colour of the picture."""
    w,h=pm.dims(box)
    if not (9<=w<=35 and len(prefix)>=4 and 4*w<=h<=18*w):return
    a=np.asarray(pic.crop(box),dtype=np.float32)
    lo=a.min(2)
    span=a.max(2)-lo
    size=(w*4,h*4)
    votes=[]
    for weight in (1.,.5):
        if cancel():return
        value=lo-weight*span
        low,high=np.percentile(value,(45,96))
        if high-low<65:return
        pixels=np.uint8(np.clip((value-low)*(255/(high-low)),0,255))
        im=Image.fromarray(pixels).resize(size,Image.Resampling.BICUBIC).convert('RGB')
        line=(0,0,*size)
        if not votes and not any(p>.66 and prefix.startswith(pm.key(s)[:len(prefix)])
                                 and len(pm.key(s))>=.78*len(prefix) for s,p in read_pair(im,line)):return
        s=pm.crop_read(im,line,progress)
        k=pm.key(s)
        if not (plausible(s,box) and k.startswith(prefix) and 0<len(k)-len(prefix)<=4):return
        votes.append((k,s))
    if votes[0][0]==votes[1][0]:return votes[0]

def continuous_ink(pic,left,right):
    """Check ink density between anchors, rejecting blank gutters and rules."""
    x,y,r,b=pm.union([left,right])
    h=b-y
    if not (7<=h<=32 and 10*h<=r-x<=min(1200,64*h) and
            2*h<=right[0]-left[2]<=36*h and
            abs(left[1]-right[1])+abs(left[3]-right[3])<=.38*h):return False
    tile=np.asarray(pic.crop((x,y,r,b)).convert('L')).astype(float)
    base=np.median(tile)
    mask=(tile>base+68) if base<95 else (tile<base-68)
    if 95<=base<=155 or mask.mean(1).max()>.69:return False
    core=mask[:,left[2]-x:right[0]-x]
    xx=np.flatnonzero(core.any(0))
    if (not .05<core.mean()<.41 or len(xx)<.35*core.shape[1]
            or np.diff(np.r_[0,xx,core.shape[1]]).max()>1.35*h):return False
    for part in (mask[:,:left[2]-x],core,mask[:,right[0]-x:]):
        if not .038<part.mean()<.48:return False
        yy=np.flatnonzero(part.mean(1)>.055)
        if len(yy)<.4*h or abs(yy[0]+yy[-1]-h)>.37*h:return False
    return True

def recover_middle(pic,rows,cancel,progress):
    import coverage_log
    if not getattr(progress,'precise',False):return rows
    parts=sorted((tuple(q),i,pm.key(s)) for i,(q,s,lang) in enumerate(rows)
                 if lang=='일본어' and type(q) is pm.PrintBox and
                 2<=len(pm.key(s))<=34 and pm.JP.search(s) and
                 q[2]-q[0]>1.25*(q[3]-q[1]) and not getattr(q,'ribbon',False))
    out=list(rows)
    budget=4
    for a,i,left in parts:
        for d,j,right in parts:
            if cancel() or not budget:break
            if d[0]-a[2]>36*32:break
            if (not out[i] or not out[j] or a[2]>=d[0] or len(left)+len(right)<6
                    or not continuous_ink(pic,a,d)):continue
            line=pm.union([a,d])
            if any(k not in (i,j) and z and pm.overlap(z[0],line)>.07*pm.area(z[0])
                   for k,z in enumerate(out)):continue
            votes=[pm.key(s) for s,p in read_pair(pic,line,2) if p>.62]
            if not any(v.startswith(left[:3]) and len(v)>len(left)+len(right)+1 for v in votes):continue
            budget-=1
            s=pm.crop_read(pic,line,progress)
            k=pm.key(s)
            if (not k.startswith(left) or not k.endswith(right) or len(k)<=len(left)+len(right)+1
                    or not plausible(s,line) or max(pm.similarity(v,k) for v in votes)<.63):continue
            if cancel():break
            x,y,r,b=line
            # Repeat at different margins. The currency and date may be the
            # only useful part of a line, so do not vote away a changed number.
            numbers=lambda text:re.findall(r'\d+',text)
            for dx,dy in [(2,1),(4,2)]:
                if cancel():return [v for v in out if v]
                alt=(max(x-dx,0),max(y-dy,0),min(r+dx,pic.width),min(b+dy,pic.height))
                if alt==line:continue
                other=pm.key(pm.crop_read(pic,alt,progress))
                if (other.startswith(left) and other.endswith(right)
                        and numbers(k)==numbers(other) and pm.similarity(k,other)>.84):break
            else:continue
            out[i]=(pm.PrintBox(line),s,'일본어')
            out[j]=None
            coverage_log.event('recovered_middle',box=line,source=s)
            break
    return [v for v in out if v]

def extend_print(pic,rows,cancel,progress=None):
    import coverage_log
    out=list(rows)
    left=10
    for i,(q,s,lang) in enumerate(rows):
        if cancel() or left<=0:break
        key=pm.key(s)
        if (lang!='일본어' or type(q) is not pm.PrintBox or not 3<=len(key)<=26 or
                len(pm.JP.findall(s))<3 or getattr(q,'ribbon',False)):continue
        box=light_extent(pic,q)
        if not box:continue
        # Detector padding on adjacent vertical columns sometimes overlaps.
        # Extension may not claim any additional area of a neighbouring line.
        if any(pm.overlap(box,o)>max(pm.overlap(q,o),.035*min(pm.area(o),pm.area(box)))
               for j,(o,_,_) in enumerate(out) if i!=j):continue
        left-=1
        votes={}
        for pad in (0,2):
            for word,score in read_pair(pic,box,pad):
                candidate=pm.key(word)
                if (score<.84 or not candidate.startswith(key) or len(candidate)>len(key)+4
                        or not plausible(word,box)):continue
                votes.setdefault(candidate,[]).append((score,word))
        confirmed=[k for k,v in votes.items() if len(v)>=2 and max(v)[0]>=.92]
        if (not confirmed and progress and getattr(progress,'precise',False) and
                box[3]-q[3]>.65*(q[2]-q[0]) and not cancel()):
            # Low contrast on artwork can defeat both short-sequence readers.
            # Keep the established prefix and require two full matching reads.
            raw=pm.crop_read(pic,box,progress)
            k=pm.key(raw)
            if (k.startswith(key) and 0<len(k)-len(key)<=4 and plausible(raw,box)
                    and not cancel() and pm.key(pm.crop_read(pic,(
                    max(0,box[0]-2),max(0,box[1]-2),min(pic.width,box[2]+2),
                    min(pic.height,box[3]+2)),progress))==k):
                confirmed=[k]
                votes[k]=[(1,raw)]
            if not confirmed:
                tail=tiny_tail(pic,box,key,progress,cancel)
                if tail:
                    k,raw=tail
                    confirmed=[k]
                    votes[k]=[(1,raw)]
        if not confirmed:continue
        best=max(confirmed,key=lambda k:(len(k),max(votes[k])[0]))
        value=s if key==best else max(votes[best])[1]
        out[i]=(pm.PrintBox(box),value,lang)
        coverage_log.event('vertical_extent',box=box,source=value)
    return out

def recover(pic,rows,progress,cancel):
    out=list(rows)
    if not available(pic) or not any(pm.JP.search(t) for _,t,_ in rows):return out
    progress('가장자리와 작은 글씨를 나누어 대조 중…')
    try:
        out=split_stock(pic,out,cancel)
        observed=[];primary=[]
        for q,word in inspect(pic,[z for z,_,_ in out],cancel,progress,observed,primary):
            out.append((pm.PrintBox(q),word,'일본어'))
        out=reconnect(out,observed,pic,cancel)
        out=recover_middle(pic,out,cancel,progress)
        out=extend_print(pic,out,cancel,progress)
        if not cancel() and all(isinstance(z[0],pm.PrintBox) for z in out):
            for q,word in sloped_reads(pic,[z for z,_,_ in out],cancel):
                out.append((q,word,'일본어'))
        for i,q in copies(pic,[(q,s) for q,s,_ in out],cancel):
            out.append((pm.PrintBox(q),out[i][1],out[i][2]))
        import illustrated_rows
        out=illustrated_rows.split_read(pic,out)
        if not cancel():out=repeated_marks(pic,out,cancel)
        if not cancel():
            import missing_lines,coverage_log
            if (all(isinstance(q,pm.PrintBox) for q,_,_ in out)
                    and sum(q[3]-q[1]>2*(q[2]-q[0]) for q,_,_ in out)>=3):
                for q,word in missing_lines.read_columns(pic,[b for b,_,_ in out],primary,progress,cancel):
                    coverage_log.event('credit_pair',box=tuple(q),source=word)
                    out.append((q,word,'일본어'))
            for q,word in missing_lines.display_glyphs(pic,[b for b,_,_ in out],cancel):
                coverage_log.event('standalone_glyph',box=q,source=word)
                out.append((q,word,'일본어'))
            out=missing_lines.reconcile(pic,out,cancel,progress)
    except (OSError,RuntimeError,cv.error):
        progress('추가 문자 대조 중단 / 판독된 문구로 계속합니다.')
    return out

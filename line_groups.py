"""Check groups of repeated thin detector strokes before giving up on small print."""
import re
import numpy as np
from PIL import Image
import text_regions as tx
from page_evidence import key,similarity
import local_engine

def groups(raw,size):
    W,H=size
    for vertical in (False,True):
        def axes(q):
            x,y,r,b=q
            return (y,x,b,r) if vertical else tuple(q)
        lines=[]
        for item in raw:
            x,y,r,b=axes(tuple(map(round,item)))
            if 3<=b-y<=min(32,.115*min(size)) and r-x>=max(39,2.38*(b-y),min(W,H)*.095):
                lines.append((x,y,r,b))
        lines.sort(key=lambda v:v[1])
        while lines:
            cluster=[lines.pop(0)]
            for v in list(lines):
                a,c,u,d=cluster[-1]
                x,y,r,b=v
                pitch=max(d-c,b-y)
                if y-d>max(14,2.8*pitch):break
                if y<d or min(d-c,b-y)<.45*pitch or y-d>3.2*min(d-c,b-y):continue
                if min(u,r)-max(a,x)<.63*min(u-a,r-x):continue
                if min(u-a,r-x)<.37*max(u-a,r-x):continue
                if abs((u+a)-(r+x))>max(u-a,r-x)*.9:continue
                cluster.append(v)
                lines.remove(v)
                if len(cluster)==9:break
            if len(cluster)<2:continue
            rects=[]
            for j,(x,y,r,b) in enumerate(cluster):
                pad=round((b-y)*(.48 if b-y>16 and r-x<3.4*(b-y) else .97))
                start=max(y-pad,(cluster[j-1][3]+y)//2 if j else 0)
                stop=min(b+pad,(cluster[j+1][1]+b)//2 if j+1<len(cluster) else (W if vertical else H))
                left=max(0,x-round(pad*1.65))
                right=min(H if vertical else W,r+round(pad*1.65))
                rects.append(axes((left,start,right,stop)))
            if vertical:rects.reverse()
            yield rects

def recover(pic,rows,progress):
    import vision,ink_lines,layout_audit
    if not local_engine.pen_available() or len(rows)>26 or min(pic.size)<92 or max(pic.size)>1450:return rows
    if not any(l=='일본어' for _,_,l in rows):return rows
    if sum(isinstance(b,tx.Speech) for b,s,l in rows)>4:return rows
    out=list(rows)
    raw=vision._detections(np.asarray(pic))
    budget=6
    for boxes in groups(raw,pic.size):
        if budget<=0 or len(out)+len(boxes)>160:break
        def hit(q):
            return [(i,s) for i,(p,s,l) in enumerate(out) if tx.covered(q,p)>.31 or tx.covered(p,q)>.4]
        occupied=set(i for q in boxes for i,s in hit(q))
        # One compact text box straddles two short detector bands, or
        # stops early in the last column. Re-read the whole group before
        # replacing it, and retain every character previously confirmed.
        single=None
        if len(occupied)==1 and len(boxes)==2:
            i=next(iter(occupied))
            old,prev,lang=out[i]
            if (lang=='일본어' and (type(old)==tuple or isinstance(old,tx.Speech))
                    and not re.search('[0-9A-Za-z]',prev) and len(key(prev))>=2):
                single=i
        if single is None and all(hit(q) for q in boxes):continue
        region=boxes[0]
        for q in boxes[1:]:region=layout_audit.union(region,q)
        if tx.area(region)>.34*pic.width*pic.height:continue
        budget-=1
        progress('작은 글자를 줄 단위로 대조하는 중…')
        def read(pad):
            crop=pic.crop(tx.expand(region,pad,(pic.height,pic.width)))
            return ink_lines._visual(crop,progress)
        try:
            lines=read(2)
            if len(lines)!=len(boxes) and not (single is not None and len(lines)==1):continue
            second=read(max(5,round(min(region[2]-region[0],region[3]-region[1])*.08)))
        except RuntimeError:break
        if single is not None:
            i=single
            old,prev,lang=out[i]
            full=''.join(lines)
            more=key(full)
            before=key(prev)
            if (len(before)<len(more)<=len(before)+10 and (more.endswith(before) or more.startswith(before))
                    and key(''.join(second))==more and not re.search('[0-9A-Za-z가-힣]',full)
                    and tx.covered(old,region)>.65 and tx.area(region)<tx.area(old)*3.1
                    and all(not tx.covered(p,region) for j,(p,_,_) in enumerate(out) if j!=i)):
                out[i]=[layout_audit.union(old,region),full,lang]
                continue
        if len(lines)!=len(boxes):continue
        for index,(q,s) in enumerate(zip(boxes,lines)):
            # One confirmed row cannot vouch for two duplicate readings.
            if sum(key(v)==key(s) for v in lines)>1:
                if len(second)!=len(lines) or key(second[index])!=key(s):continue
            if hit(q):continue
            if not 2<=len(key(s))<=38 or re.search('[a-zA-Z가-힣]',s) or len(re.findall('[ぁ-ヺ一-鿿]',s))<2:continue
            if not any(key(s)==key(other) or (len(key(s))>=7 and similarity(s,other)>.85
                      and re.findall(r'\d+',s)==re.findall(r'\d+',other)) for other in second):continue
            x,y,r,b=q
            if not (8<=min(r-x,b-y) and max(r-x,b-y)/max(1,len(key(s)))>=4):continue
            if np.asarray(pic.crop(q).convert('L')).std()<7:continue
            out.append([q,s,'일본어'])
    # A single, well-separated kanji in a sparse layout is easy to
    # confuse with a decoration. Check its shape at two different scales.
    if budget>0 and len(out)<=5:
        for item in raw:
            x,y,r,b=map(round,item)
            if not (.09*min(pic.size)<=min(r-x,b-y)<=.28*min(pic.size)
                    and .78<(r-x)/(b-y)<1.32):continue
            box=tx.expand((x,y,r,b),min(r-x,b-y)*.44,(pic.height,pic.width))
            if any(tx.covered(box,p)>.02 for p,_,_ in out):continue
            a=np.asarray(pic.crop(box))
            if not (.05<(a.min(2)>207).mean()<.48 and (a.max(2)<108).mean()>.32):continue
            try:
                first=''.join(ink_lines._visual(pic.crop(box),progress))
                if re.fullmatch('[一-鿿]',first):
                    q=tx.expand(box,round((b-y)*.16),(pic.height,pic.width))
                    if ''.join(ink_lines._visual(pic.crop(q),progress))==first:
                        out.append([box,first,'일본어'])
            except RuntimeError:pass
            break
    if budget>0 and len(out)<15:
        out=negative_columns(pic,out,progress,min(3,budget))
    return vision._reading_order(out) if out!=rows else rows


def negative_columns(pic,rows,progress,budget):
    """Thin bright handwriting on a near-black field can evade a printed detector."""
    import cv2 as cv
    import ink_lines
    a=np.asarray(pic)
    w,h=pic.size
    unit=min(w,h)
    dark=a.max(2)<35
    if dark.mean()<.23 or unit<150:return rows
    fg=(a.min(2)>172).astype('uint8')
    _,labels,stat,_=cv.connectedComponentsWithStats(fg)
    small=np.flatnonzero((stat[:,2]<unit*.18)&(stat[:,3]<unit*.18)&(stat[:,4]>1))
    mask=np.isin(labels,small[small>0]).astype('uint8')
    kernel=np.ones((round(unit*.068),round(unit*.042)),'uint8')
    _,_,cc,_=cv.connectedComponentsWithStats(cv.dilate(mask,kernel))
    cols=[]
    for x,y,u,v,_ in cc[1:].tolist():
        if not (unit*.064<=u<unit*.25 and .21*unit<v<unit and 1.7*u<v<7*u):continue
        box=(x,y,x+u,y+v)
        if any(tx.covered(box,p)>.12 or tx.covered(p,box)>.25 for p,_,_ in rows):continue
        if dark[y:y+v,x:x+u].mean()<.77 or mask[y:y+v,x:x+u].mean()<.024:continue
        cols.append(box)
    # Process the largest multi-stroke candidates before isolated dots.
    # Keep right-to-left order for potential pairs of Japanese columns.
    cols.sort(key=lambda a:(tx.area(a),a[0]),reverse=True)
    out=list(rows)
    while cols and budget:
        x,y,r,b=cols.pop(0)
        near=next((q for q in cols if x-(r-x)*1.6<q[0]<x and q[2]-x<(r-x)*.38
                   and min(b,q[3])-max(y,q[1])>.65*min(b-y,q[3]-q[1])),None)
        lead=(x,y,r,b)
        if near:
            cols.remove(near)
            x,y,b=near[0],min(y,near[1]),max(b,near[3])
        box=(x,y,r,b)
        if any(tx.covered(box,p)>.05 or tx.covered(p,box)>.15 for p,_,_ in out):continue
        crop=pic.crop(box)
        budget-=1
        try:
            first_lines=ink_lines._visual(crop,progress)
            first=key(''.join(first_lines))
            if not re.fullmatch('[ぁ-ヺ一-鿿ー]{2,14}',first):continue
            inverted=Image.fromarray(255-np.asarray(crop))
            second_lines=ink_lines._visual(inverted,progress)
            second=key(''.join(second_lines))
        except RuntimeError:break
        if first==second:out.append([box,first,'일본어'])
        elif near and budget>0:
            budget-=1
            # Two whole-region reads can agree on the trailing column only.
            # Verify the uncertain leading column twice on its own pixels.
            if (len(first_lines)==len(second_lines)==2 and key(first_lines[1])==key(second_lines[1])
                    and re.fullmatch('[ぁ-ヺ一-鿿ー]{2,7}',key(first_lines[1]))
                    and max(lead[1],near[1])<min(lead[3],near[3])):
                try:
                    short=key(''.join(ink_lines._visual(pic.crop(lead),progress)))
                    check=key(''.join(ink_lines._visual(pic.crop(lead).convert('L').convert('RGB'),progress)))
                except RuntimeError:break
                if short==check and re.fullmatch('[ぁ-ヺ一-鿿ー]{2,7}',short):
                    out.append([box,short+key(first_lines[1]),'일본어'])
                    continue
            try:
                # Projection troughs separate neighbouring handwritten columns.
                mid=(r-x)//2
                projection=mask[y:b,x:r].sum(0)
                cut=x+mid//2+int(np.argmin(projection[mid//2:mid+mid//2]))
                separate=''.join(''.join(ink_lines._visual(pic.crop(rect),progress))
                                 for rect in [(cut,y,r,b),(x,y,cut,b)])
            except RuntimeError:break
            if key(separate) in (first,second) and re.fullmatch('[ぁ-ヺ一-鿿ー]{3,14}',key(separate)):
                out.append([box,key(separate),'일본어'])
    return out

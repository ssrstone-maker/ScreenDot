"""Reconcile detector padding with independent line readings before layout."""
import numpy as np
import re
import quality
import text_regions as tx


def _key(s):
    return re.sub(r'\s+', '', quality.norm(s))


def _split_suffix(rgb,box,s):
    """Protect the entire product code even when OCR sees only its first character."""
    import vision
    word=quality.norm(s)
    match=re.fullmatch(r'([ぁ-ヺ一-鿿]{3,})\s*([A-Za-z])',word)
    if not match:return
    x,y,r,b=box
    h=b-y
    if h<18 or r-x<3*h:return
    tile=rgb[y:b,x:r]
    spans=[]
    text,_=vision.read(tile,'japan',spans)
    if quality.norm(text)!=word or len(spans)<2:return
    mid=(spans[-1]+spans[-2])/2
    import numpy as np
    for mask in (tile.min(2)>180,tile.max(2)<70):
        if mask.mean()>.42:continue
        gaps=np.where(np.diff(np.r_[0,~mask.any(0),0]))[0].reshape(-1,2)
        for a,c in sorted(gaps,key=lambda q:abs(sum(q)/2-mid)):
            if c-a<max(2,.04*h) or abs((c+a)/2-mid)>.32*h:continue
            cut=int((a+c)//2)
            left,p=vision.read(tile[:,:cut],'japan')
            right,q=vision.read(rgb[y:b,x+cut:r+int(h*.8)],'en')
            if (p>.93 and left==match[1] and q>.74 and
                re.fullmatch(re.escape(match[2])+r'[-_.]?\d[\w.-]*',right)):
                return [(x,y,x+cut,b),left,'일본어']


def _rejoin(rgb,rows):
    """Join oversized overlapping fragments only on an isolated paper line."""
    import vision
    from difflib import SequenceMatcher
    result=list(rows)
    pool=sorted((box,s) for box,s,l in rows if type(box)==tuple and l=='일본어'
                and box[3]-box[1]>=22 and box[2]-box[0]>=.85*(box[3]-box[1])
                and not quality.literals(s))
    groups=[]
    for box,s in pool:
        x,y,r,b=box
        for chain in groups:
            a,c,u,d=chain[-1][0]
            if (a<x<u<r and u-x<.5*min(r-x,u-a)
                and abs(y+b-c-d)<.42*min(d-c,b-y)):
                chain.append((box,s))
                break
        else:groups.append([(box,s)])
    for chain in groups:
        if len(chain)<2:continue
        boxes=[q for q,_ in chain]
        l,t,r,b=tx.bounds(boxes)
        if r-l<4*(b-t) or max(q[3]-q[1] for q in boxes)<1.3*min(q[3]-q[1] for q in boxes):continue
        tile=rgb[t:b,l:r]
        bg=tx.backdrop(tile)
        gap=(tx.distance(tile,bg)<20).mean(1)>.995
        middle=int(np.median([(q[1]+q[3])/2 for q in boxes]))-t
        low=np.where(gap[:middle])[0]
        high=np.where(gap[middle:])[0]+middle
        if not len(low) or not len(high):continue
        i,j=int(low[-1]),int(high[0])
        if j-i<.37*(b-t) or j-i<15:continue
        pad=max(2,round((j-i)*.19))
        a,c=max(0,i-pad),min(len(tile),j+pad)
        word,p=vision.read(tile[a:c],'japan')
        second,q=vision.read(tile[max(0,i-round(pad*1.35)):min(len(tile),j+round(pad*.75))],'japan')
        if p<.93 or q<.90 or _key(word).rstrip('!！。')!=_key(second).rstrip('!！。') or quality.literals(word):continue
        previous=''.join(s for _,s in chain)
        if SequenceMatcher(None,_key(previous),_key(word)).ratio()<.67:continue
        if len(word)<max(len(s) for _,s in chain)+2:continue
        if quality.numbers(previous)!=quality.numbers(word):
            # Restore a verified numeral only with unique surrounding
            # characters. If it cannot be anchored, keep separate regions.
            for (x,y,u,d),s in chain:
                if not quality.numbers(s):continue
                tight,conf=vision.read(rgb[y+3:d-3,x:u],'japan')
                if conf<.9 or quality.numbers(s)!=quality.numbers(tight):continue
                for m in re.finditer(r'(.{2})(\d+)(.{2})',tight):
                    context=m[1]+m[3]
                    if word.count(context)==1:word=word.replace(context,m[0])
            if quality.numbers(previous)!=quality.numbers(word):continue
        first=max(a,i-3)
        last=min(c,j+3)
        merged=(l,t+first,r,t+last)
        if any(row[0] not in boxes and tx.covered(row[0],merged)>.18 for row in result):continue
        result=[row for row in result if row[0] not in boxes]
        result.append([merged,word,'일본어'])
    return result


def separate(rgb,rows):
    """Split padded, stacked horizontal runs at a verified quiet scanline."""
    import print_surface
    runs=[]
    for i,(box,s,l) in enumerate(rows):
        if type(box) not in (tuple,print_surface.Label) or l!='일본어':continue
        x,y,r,b=box
        if r-x>=1.9*(b-y) and b-y>=11:
            runs.append((i,x,y,r,b))
    result=list(rows)
    limits={i:[y,b] for i,x,y,r,b in runs}
    for i,x,y,r,b in runs:
        for j,a,t,z,d in runs:
            if not y<t<b<d:continue
            h=min(b-y,d-t)
            if not .14*h<=b-t<.68*h or max(b-y,d-t)>2.3*h:continue
            left,right=max(a,x),min(r,z)
            if right-left<.64*max(r-x,z-a):continue
            strip=rgb[y:d,left:right]
            gray=strip.astype('int16').mean(2)
            if np.median(gray)<165:continue
            ink=(gray<np.median(gray)-70).mean(1)
            mid=(t+b)*.5
            start=max(t,y+7)
            end=min(b,d-7)
            if end<start:continue
            cut=min(range(start,end+1),key=lambda k:ink[k-y]+abs(k-mid)*.002)
            if ink[cut-y]>.045 or min(ink[:cut-y].max(),ink[cut-y:].max())<.12:continue
            limits[i][1]=min(limits[i][1],cut)
            limits[j][0]=max(limits[j][0],cut)
    for i,x,y,r,b in runs:
        top,bottom=limits[i]
        if (y,b)==(top,bottom) or bottom-top<max(8,.4*(b-y)):continue
        box,s,l=rows[i]
        result[i]=[type(box)((x,top,r,bottom)),s,l]
    return result

def reconcile(pic, proposals, rows, mode, progress):
    if mode not in ('일본어','자동'):return rows
    if mode=='자동' and not any(l=='일본어' for _,_,l in rows):return rows
    import vision,region_recovery
    rgb=np.asarray(pic)
    rows=_rejoin(rgb,rows)
    out=list(rows)
    for i,(box,s,l) in enumerate(rows):
        if type(box)!=tuple or l!='일본어':continue
        x,y,r,b=box
        h=b-y
        if h<16 or r-x<1.5*h:continue
        suffix=_split_suffix(rgb,box,s)
        if suffix:
            out[i]=suffix
            continue
        top,bottom=y,b
        for other,t,_ in rows:
            a,c,u,d=other
            if other==box or u-a<1.35*(d-c) or min(u,r)-max(a,x)<.48*min(u-a,r-x):continue
            if not .07*h<=d-c<.72*h:continue
            if y+.59*h<=c<b:bottom=min(bottom,c)
            elif y<d<=y+.41*h:top=max(top,d)
        if (top,bottom)==(y,b) or bottom-top<.57*h:continue
        # Keep typography intact when there is no corroborating reading.
        alt,q=vision.read(rgb[top:bottom,x:r],'japan')
        if q>=.71 and _key(alt)==_key(s):
            out[i]=[(x,top,r,bottom),s,l]
    for core in proposals:
        if len(out)>=160:break
        x,y,r,b=core
        if b-y<4 or r-x<2.9*(b-y) or region_recovery._covered(core,out):continue
        for box in vision._lines([core],*pic.size):
            if any(max(tx.covered(box,q),tx.covered(q,box))>.18 for q,_,_ in out):continue
            a,t,u,d=box
            word,q=vision.read(rgb[t:d,a:u],'japan')
            if q<.91 or len(re.findall('[ぁ-ヺ一-鿿]',word))<3 or quality.literals(word):continue
            if vision._credit(rgb,[box,word,'일본어']):continue
            # Require agreement after changing the field of view. Do not
            # promote standalone digits, watermarks or low-confidence art.
            trim=max(1,round((d-t)*.08))
            other,p=vision.read(rgb[t+trim:d-trim,a:u],'japan')
            if p>=.82 and _key(other)==_key(word):out.append([box,word,'일본어'])
    import tile_words,mark_layout
    out=tile_words.recover(rgb,out,proposals)
    for i,(q,s,l) in enumerate(out):
        if type(q)!=tuple or l!='일본어' or not re.fullmatch('[ァ-ヺー]{3,14}',s):continue
        x,y,r,b=q
        if mark_layout.horizontal(rgb[y:b,x:r]) is not None:
            out[i]=[mark_layout.ColorName(q),s,l]
    return out

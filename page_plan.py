"""Resolve page coordinates once, before assigning IDs for translation.
A reading of the full row is never fitted into the box of a substring.
"""
from collections import defaultdict
import re
import numpy as np
import cv2 as cv
import coverage_log as log
from text_regions import area, covered
from page_evidence import key

JP = re.compile('[ぁ-ヺ一-鿿]')

class Line(tuple):
    planned_line=True

def height(q):
    return q[3]-q[1]

def width(q):
    return q[2]-q[0]

def band(a,b):
    return min(a[3],b[3])-max(a[1],b[1])

def ordinary(q):
    return type(q) is tuple or getattr(q,'evidence_note',False) or isinstance(q,Line)

def measure(pic,box):
    """Find the ink band close to a proposed baseline, allowing for OCR padding.
    Do not join different panels or erase neighbouring art crossing the crop.
    """
    x,y,r,b=map(int,box)
    w,h=r-x,b-y
    if h<10 or w<1.7*h or w*h>5000000:return
    dx,dy=round(.46*h),round(.37*h)
    l,t=max(0,x-dx),max(0,y-dy)
    a=np.asarray(pic.crop((l,t,min(pic.width,r+dx),min(pic.height,b+dy))))
    core=a[y-t:b-t,x-l:r-l]
    if not core.size or core.ndim!=3:return
    sample=core[::max(1,h//150),::max(1,w//540)]
    bg=np.rint(np.median(sample,axis=(0,1))).astype('uint8')
    delta=cv.absdiff(a,np.broadcast_to(bg,a.shape)).max(2)
    dist=delta[y-t:b-t,x-l:r-l]
    if (dist<20).mean()<.58:return
    peak=np.percentile(dist,97)
    if peak<55:return
    # A solid foreground is required. Large illustrations do not meet this test.
    fg=np.median(core[dist>=peak*.91],axis=0).astype('uint8')
    if np.abs(fg.astype(int)-bg).max()<peak*.8:return
    mask=(delta>peak*.68).astype('uint8')
    n,ids,stats,_=cv.connectedComponentsWithStats(mask)
    allow=(stats[:,4]>=max(2,h*h*.00015))&(stats[:,3]<1.55*h)&(stats[:,2]<max(1.55*h,w*.58))
    centers=stats[:,1]+stats[:,3]*.5+t
    allow &= (centers>=y-.025*h)&(centers<=b+.025*h)
    allow[0]=False
    # Long strokes entering from outside the search band are part of the artwork.
    if t:allow[ids[0]]=False
    if t+len(a)<pic.height:allow[ids[-1]]=False
    m=allow[ids].astype('uint8')
    density=m[:,x-l:r-l].sum(1)
    active=np.flatnonzero(density>=max(1,.009*w))
    if not len(active):return
    bands=np.split(active,np.where(np.diff(active)>max(2,.08*h))[0]+1)
    cy=(y+b)/2-t
    chosen=max(bands,key=lambda g:len(g)-abs((g[0]+g[-1])*.5-cy))
    low,high=int(chosen[0]),int(chosen[-1])+1
    if not .42*h<=high-low<=1.38*h or abs((low+high)/2-cy)>.42*h:return
    valid=allow.copy()
    valid[(stats[:,1]>=high)|(stats[:,1]+stats[:,3]<=low)]=False
    m=valid[ids].astype('uint8')
    if (l and m[:,0].any()) or (l+m.shape[1]<pic.width and m[:,-1].any()):return
    left,top,ww,hh=cv.boundingRect(m)
    if hh<8 or hh>1.48*h or ww<.68*w or ww<2*hh:return
    local=m[top:top+hh,left:left+ww]
    if not .028<local.mean()<.45:return
    # Multiple glyphs must occupy both ends of the line.
    if min(p.mean() for p in np.array_split(local,3,axis=1))<.012:return
    if abs(left+ww/2+l-(x+r)/2)>.22*w:return
    q=Line((l+left,t+top,l+left+ww,t+top+hh))
    return q,bg,fg,local

def compact(pic,info):
    """Read an independent copy with wide gutters contracted."""
    import vision
    q,bg,fg,ink=info
    h,w=ink.shape
    xs=np.flatnonzero(ink.any(0))
    parts=np.split(xs,np.where(np.diff(xs)>max(3,.17*h))[0]+1)
    gutter=np.full((h,max(1,round(h*.055))),255,'uint8')
    seq=[gutter]
    for part in parts:
        seq.extend([255-255*ink[:,part[0]:part[-1]+1],gutter])
    gray=np.pad(np.hstack(seq),max(1,round(h*.08)),constant_values=255)
    return vision.read(cv.cvtColor(gray,cv.COLOR_GRAY2RGB),'japan')

def proposals(pic,rows,trace):
    # Keep all occurrences of repeated text separate by position.
    evidence=defaultdict(list)
    for v in trace['candidates']:
        if not v['box'] or v['stages'][0].startswith('tile/'):continue
        text=v['source']
        if not JP.search(text):continue
        for stage in ('ground','layout','mosaic','recognition','reread'):
            if stage in v['stages']:
                evidence[key(text)].append((v['box'],stage,text))
    for q,s,l in rows:
        if l=='일본어' and ordinary(q):
            evidence[key(s)].append((q,'row',s))
    pool=[]
    for k,items in evidence.items():
        if len(k)<2:continue
        for q,stage,s in items:
            if not re.fullmatch(r'[ぁ-ヺー一-鿿 　々・　]+',s):continue
            if not (width(q)>1.75*height(q) and height(q)>=12):continue
            local=[(p,f) for p,f,_ in items if covered(p,q)>.32 or covered(q,p)>.32]
            votes={f for _,f in local}
            if stage not in ('row','ground','layout'):continue
            # Avoid promoting isolated detector hypotheses into new text.
            if 'row' not in votes and not {'ground','layout'}<=votes:continue
            pitch=width(q)/len(k)
            if not .53<pitch/height(q)<3:continue
            if height(q)<min(pic.size)*.025 and pitch<height(q)*1.13:continue
            if height(q)<22 and len(votes)<2:continue
            peers=[p for p,_ in local if .54*height(q)<height(p)<1.95*height(q)
                   and band(q,p)>.45*min(height(q),height(p)) and min(covered(p,q),covered(q,p))>.38]
            if peers:
                # One vote may have the right transcription but a clipped end.
                # Probe the full horizontal support of its aligned peers.
                q=(min(p[0] for p in peers),q[1],max(p[2] for p in peers),q[3])
            priority=(len(votes),stage=='ground',width(q),stage=='row')
            pool.append((priority,q,s,votes))
    used=[]
    for _,q,s,votes in sorted(pool,key=lambda item:item[0],reverse=True):
        if any(key(s)==k and covered(q,p)>.45 for p,k in used):continue
        info=measure(pic,q)
        if not info:continue
        p=info[0]
        pitch=width(p)/len(key(s))
        if not .68<=pitch/height(p)<=2.65:continue
        if height(p)<.038*min(pic.size) and pitch<1.19*height(p):continue
        if not {'ground','layout'}<=votes:
            word,prob=compact(pic,info)
            if key(word)!=key(s) or prob<.81:continue
        used.append((p,key(s)))
        yield p,s

def resolve(pic,rows,trace):
    if not rows or not any(lang=='일본어' for _,_,lang in rows):return rows
    picked=[]
    owners={}
    options=list(proposals(pic,rows,trace))
    # A multi-line transcript can carry the geometry of only its first row.
    # Partition it only if independent bands explain the whole string exactly.
    split={}
    multi=set()
    for i,(q,u,lang) in enumerate(rows):
        if lang!='일본어' or not (ordinary(q) or getattr(q,'typeset_block',False)):continue
        if not re.fullmatch('[ぁ-ヺー一-鿿 　々・]+',u):continue
        near=[(p,s) for p,s in options if covered(p,q)>.45]
        if len(near)>1 and any(band(p,a)<=0 for p,_ in near for a,_ in near):
            multi.add(i)
        for p,s in near:
            if not key(u).startswith(key(s)) or key(u)==key(s):continue
            pieces=[(p,s)]
            rest=key(u)[len(key(s)):]
            for a,t in sorted(options,key=lambda v:v[0][1]):
                last=pieces[-1][0]
                if not rest or not rest.startswith(key(t)) or band(last,a)>0:continue
                if a[1]-last[3]>.75*max(height(a),height(last)):continue
                if min(last[2],a[2])-max(last[0],a[0])<.57*min(width(a),width(last)):continue
                rest=rest[len(key(t)):]
                pieces.append((a,t))
            if not rest:
                split[i]=pieces
                break
    for p,s in options:
        if any(covered(p,a)>.16 or covered(a,p)>.16 for a,_ in picked):continue
        k=key(s)
        matches=[]
        blocked=False
        for i,(q,u,lang) in enumerate(rows):
            overlap=covered(q,p)
            if not overlap:continue
            if i in split:
                if (p,s) in split[i]:matches.append(i)
                continue
            if i in multi:continue
            part=key(u)
            # A normalised match must not silently consume visible symbols,
            # unit markers or punctuation from a different reading.
            marks=re.findall(r'[^ぁ-ヺー一-鿿々\s]',u)
            if any(s.count(c)<u.count(c) for c in marks):
                if max(overlap,covered(p,q))>.25:blocked=True
                continue
            if lang!='일본어' or not ordinary(q) or re.search('[a-zA-Z0-9]',u):
                if max(overlap,covered(p,q))>.25:blocked=True
                continue
            if height(q)>1.85*height(p) and width(q)<1.6*height(q) and len(part)<=2:continue
            if band(q,p)<.5*min(height(q),height(p)):continue
            if part and part in k and overlap>.23 and abs(q[1]+q[3]-p[1]-p[3])<height(p):
                matches.append(i)
            elif overlap>.62 and len(part)<=1 and width(q)<1.35*width(p)/len(k):
                matches.append(i)
            elif max(overlap,covered(p,q))>.42:blocked=True
        if blocked or not matches or any(i in owners and i not in split for i in matches):continue
        for i in matches:owners.setdefault(i,len(picked))
        picked.append((p,s))
    if not picked:return rows
    if any(any(p in picked for p in parts) and not all(p in picked for p in parts) for parts in split.values()):
        return rows
    # A tile spanning several independent baselines is not a word. Discard it
    # only when the accepted lines account for essentially all its ink.
    for i,(q,u,lang) in enumerate(rows):
        if i in owners or lang!='일본어' or not ordinary(q) or not JP.search(u):continue
        if area(q)>6000000 or (len(key(u))>3 and i not in multi):continue
        if not re.fullmatch(r'[ぁ-ヺー一-鿿々\s]+',u):continue
        hits=[(j,p) for j,(p,s) in enumerate(picked) if covered(q,p)>.04]
        if not hits:continue
        x,y,r,b=map(int,q)
        tile=np.asarray(pic.crop((x,y,r,b)).convert('L'))
        diff=cv.absdiff(tile,np.full_like(tile,int(np.median(tile))))
        mask=diff>max(40,.37*np.percentile(diff,98))
        total=int(mask.sum())
        if not total:continue
        for _,(l,t,w,h) in hits:
            mask[max(0,t-y):h-y,max(0,l-x):w-x]=False
        if mask.sum()<total*.055 and (len(hits)>1 or (covered(q,hits[0][1])>.5 and len(key(u))==1)):
            owners[i]=hits[0][0]
    # Each proposal is emitted once, at the earliest contributing row.
    # Multi-line inputs supply an ordered list instead of an extra translation.
    origins=defaultdict(list)
    for i,j in owners.items():
        parts=split.get(i,[picked[j]])
        for part in parts:
            origins[picked.index(part)].append(i)
    result=[]
    for i,row in enumerate(rows):
        if i not in owners:
            result.append(row)
            continue
        for j in sorted((j for j,ids in origins.items() if min(ids)==i),
                        key=lambda idx:(picked[idx][0][1],picked[idx][0][0])):
            p,s=picked[j]
            result.append([p,s,'일본어'])
            log.event('line_owner',box=tuple(p),source=s,inputs=[rows[a][1] for a in origins[j]])
    if all(isinstance(q,Line) for q,_,_ in result):
        result.sort(key=lambda row:(row[0][1],row[0][0]))
    return result

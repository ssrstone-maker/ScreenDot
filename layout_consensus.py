"""Compare coverage after box refinement, before translation and duplication checks."""
import re
import numpy as np
from page_evidence import key, proximity, JP
import text_regions as tx

def aligned(a,b):
    x,y,r,d=a
    u,v,z,k=b
    return (min(r,z)-max(x,u)>=.45*min(r-x,z-u)
            and -.18*min(d-y,k-v)<=v-d<.85*max(d-y,k-v))

def usable(s):
    return (1<=len(key(s))<=42 and JP.search(s) and not re.search('[A-Za-z가-힣]',s))

def with_counters(lines):
    # A prominent number may have a much smaller, vertically stacked unit.
    # A join is only a proposal. The other layout still has to confirm it.
    result=list(lines)
    for (x,y,r,b),s in lines:
        if not re.fullmatch(r'\d+(?:[.,]\d+)?',s):continue
        for (u,v,z,d),t in lines:
            if not re.fullmatch(r'[一-鿿ぁ-ヺー]{1,5}',t):continue
            if not (-.12*(r-x)<=u-r<=.65*(b-y) and min(b,d)-max(y,v)>.45*min(b-y,d-v)):continue
            result.append(((x,min(y,v),z,max(b,d)),s+t))
    return result

def verified(page,peer):
    """Use the finer segmentation only if the other view supports the entire text."""
    extended=with_counters(peer)
    for q,s in page:
        if not usable(s):continue
        near=[(p,t) for p,t in extended if usable(t) and tx.covered(p,q)>.56]
        pair=next(((p,t,b,u) for p,t in near for b,u in near
                   if aligned(p,b) and key(t)+key(u)==key(s)
                   and .51*tx.area(q)<tx.area(p)+tx.area(b)<1.6*tx.area(q)),None)
        if pair:
            p,t,b,u=pair
            yield q,s,[(p,t),(b,u)]
            continue
        if any(key(t)==key(s) and proximity(p,q)>.52 for p,t in near):
            yield q,s,[(q,s)]

def reconcile(pic,rows,page,peer,views=()):
    from layout_audit import ordinary
    import label_ink
    out=list(rows)
    agreed=list(verified(page,peer))
    # Layout readings have no fixed role. Either can split a stacked phrase.
    for q,s,parts in verified(peer,page):
        if len(parts)>1 and not any(key(s)==key(t) and proximity(q,p)>.4 for p,t,_ in agreed):
            agreed.append((q,s,parts))
    # A page reading may disagree with the original box, but be confirmed
    # by repeated isolated readings. Do not count text copied from other boxes.
    for q,s in page:
        if not usable(s) or any(key(s)==key(t) and proximity(q,p)>.4 for p,t,_ in agreed):continue
        if sum(key(s)==key(v) for v in views if '\n' not in v and '[' not in v)>=2 and sum(key(t)==key(s) for _,t in page)==1:
            agreed.append((q,s,[(q,s)]))
    if not agreed:return out
    # Resolve conflicting transcriptions only at one unambiguous position.
    for q,s,parts in agreed:
        if len(parts)!=1 or len(key(s))<3:continue
        positions=[i for i,(a,t,l) in enumerate(out) if l=='일본어' and usable(t)
                   and proximity(a,q)>.57 and (ordinary(a) or isinstance(a,tx.Speech))]
        if len(positions)!=1:continue
        i=positions[0]
        a,t,l=out[i]
        if key(s)==key(t) or re.findall(r'\d',s)!=re.findall(r'\d',t):continue
        if abs(len(key(s))-len(key(t)))>2:continue
        if (key(s)[:2]==key(t)[:2] or key(s)[-2:]==key(t)[-2:]
                or (sum(key(s)==key(v) for v in views if '[' not in v)>=2 and type(a) is tuple
                    and q[2]-q[0]>1.5*(q[3]-q[1]))):
            out[i]=[a,s,l]
    # Vertical marginal notes are often shifted by one glyph in normalized
    # page coordinates. Cross-check the string and column, retaining the tight box.
    for i,(a,t,l) in enumerate(out):
        x,y,r,b=a
        if l!='일본어' or b-y<3*(r-x) or not usable(t):continue
        for q,s in page:
            if not s.startswith(('※','＊','●','◆')) or not usable(s) or proximity(a,q)<.5:continue
            if len(key(s))<4 or key(s)[-2:]!=key(t)[-2:] or re.findall(r'\d',s)!=re.findall(r'\d',t):continue
            if any(key(u)==key(s) and abs(p[0]-x)<1.35*(r-x) and min(b,p[3])-max(y,p[1])>.5*(b-y) for p,u in peer):
                out[i]=[a,s,l]
                break
    # Adjacent vertical columns may be read as one speech region, plus
    # a duplicate of its left half. Split only if both columns have two
    # localizations and the existing narrow column corroborates the split.
    for i,(a,t,l) in enumerate(out):
        w,h=a[2]-a[0],a[3]-a[1]
        if l!='일본어' or not usable(t) or h<2.2*w or not (type(a) is tuple or isinstance(a,tx.Speech)):continue
        cols=[]
        for q,s,parts in agreed:
            if (len(parts)!=1 or q[3]-q[1]<3*(q[2]-q[0]) or q[2]-q[0]>.71*w
                    or tx.covered(q,a)<.75 or len(key(s))<3):continue
            matches=[p for p,u in peer if key(u)==key(s) and proximity(q,p)>.55]
            if matches:cols.append((min([q]+matches,key=tx.area),s))
        if len(cols)!=2:continue
        (c,s),(d,v)=cols
        if tx.covered(c,d)>.1 or key(v)==key(s):continue
        for j,(p,u,m) in enumerate(out):
            if i==j or m!=l or not ordinary(p):continue
            if key(u)==key(s):c,d,s,v=d,c,v,s
            if key(u)!=key(v) or tx.covered(p,a)<.65 or proximity(d,p)<.6:continue
            if re.findall(r'\d',t) and re.findall(r'\d',t)!=re.findall(r'\d',s):continue
            out[i]=[c,s,l]
            out[j]=[d,v,l]
            break
    # A broad OCR box can cover an unrelated line until it has been tightened.
    # Match before adding missing lines so reading order never decides coverage.
    for q,s,parts in agreed:
        for i,(p,t,l) in enumerate(out):
            if l!='일본어' or not ordinary(p):continue
            hit=next(((a,v) for a,v in [(q,s)]+parts if key(t)==key(v) and proximity(a,p)>.35),None)
            if not hit:continue
            a,v=hit
            if (tx.area(p)>1.45*tx.area(a) and tx.covered(a,p)>.72
                    and (len(parts)>1 or any(tx.covered(g,p)>.18 and tx.covered(g,a)<.08
                         for g,_,_ in agreed if g!=q))):
                p=a
            if (type(p) is tuple and tx.area(p)>1.27*tx.area(a) and proximity(p,a)>.59
                    and any(j!=i and tx.covered(g,p)>.14 and tx.covered(g,a)<.1 for j,(g,_,_) in enumerate(out))):
                p=a
            if re.search(r'\d\s+\d',v) and ''.join(t.split())==''.join(v.split()):
                t=v
            out[i]=[p,t,l]
    img=np.asarray(pic.convert('RGB'))
    # If both views joined the lines, an existing tail still cannot vouch
    # for the whole. Expand only a unique matching substring at its location.
    for q,s,parts in agreed:
        if len(parts)!=1 or len(key(s))<3:continue
        x,y,r,b=q
        if min(r-x,b-y)<12 or tx.area(q)>.4*pic.width*pic.height:continue
        hits=[i for i,(a,t,l) in enumerate(out) if tx.covered(a,q)>.35 or tx.covered(q,a)>.25]
        if len(hits)!=1:continue
        i=hits[0]
        a,t,l=out[i]
        if l!='일본어' or not ordinary(a) or not usable(t) or tx.covered(a,q)<.65:continue
        if not (1<len(key(t))<len(key(s)) and (key(s).endswith(key(t)) or key(s).startswith(key(t)))):continue
        if re.search(r'\d',t) and re.findall(r'\d+',t)!=re.findall(r'\d+',s):continue
        if .22<=tx.area(a)/tx.area(q)<.85 and img[y:b,x:r].std(axis=(0,1)).max()>15:
            out[i]=[q,s,l]
    for q,s,parts in agreed:
        if len(parts)>1 and any(l=='일본어' and key(t)==key(s) and proximity(p,q)>.4 for p,t,l in out):
            parts=[(q,s)]
        for a,v in parts:
            x,y,r,b=a
            if min(r-x,b-y)<10 or tx.area(a)>.46*pic.width*pic.height:continue
            matches=[(proximity(a,p),i) for i,(p,t,l) in enumerate(out)
                     if l=='일본어' and key(t)==key(v) and proximity(a,p)>.28]
            idx=max(matches)[1] if matches else None
            if idx is not None and not ordinary(out[idx][0]):continue
            if idx is not None and type(out[idx][0]) is not tuple and len(parts)==1:continue
            conflict=[(p,t) for j,(p,t,l) in enumerate(out) if j!=idx
                      and (tx.covered(a,p)>.28 or tx.covered(p,a)>.45)]
            if conflict:continue
            label=label_ink.identify(img,a,v)
            if label is not None and any(j!=idx and (tx.covered(label,p)>.18 or tx.covered(p,label)>.24)
                                         for j,(p,_,_) in enumerate(out)):
                label=None
            if idx is not None:
                if label is not None:out[idx]=[label,out[idx][1],out[idx][2]]
                continue
            if len(out)>=160:continue
            if label is None:
                if len(key(v))<2 or img[y:b,x:r].astype(float).std(axis=(0,1)).max()<15:continue
                if re.search(r'\d',v) and any(re.search(r'\d',t) and tx.covered(a,p)>.08 for p,t,_ in out):continue
            out.append([label if label is not None else a,v,'일본어'])
    return out

"""Reconcile full expressions against independent regions before translation."""
import re
import numpy as np
import text_regions as tx, coverage_log as log
from block_read import Block
from page_evidence import key,proximity,JP
from quality import norm

def editable(q,s,l):
    return (l=='일본어' and JP.search(s) and not isinstance(q,tx.Speech) and not re.search(r'[©@®가-힣]',s)
            and not any(getattr(q,k,False) for k in ('caption','logo','effect','keep_name','multicolor','local_ink','panel')))
def along(a,b):
    x,y,r,d=a
    l,t,u,g=b
    return (min(r,u)-max(x,l))/min(r-x,u-l),(min(d,g)-max(y,t))/min(d-y,g-t)
def foreign(items,box,indices):
    return any(idx not in indices and max(tx.covered(p,box),tx.covered(box,p))>.14 for idx,(p,_,_) in enumerate(items))
def refine(pic,rows,evidence,terms):
    import quality,vision
    items=[list(r) for r in rows]
    def free(i):
        q,s,l=items[i]
        return editable(q,s,l) and not quality.custom(s,terms or {})
    refs=[(v['box'],v['source'],set(v['stages'])&{'layout','ground','block','reread','check4','check5','recognition','manga'})
          for v in evidence if v['box'] and v['source'] and not v['stages'][0].startswith('tile/')]
    refs=[v for v in refs if v[2] and min(v[0][0:2])>=0 and v[0][2]<=pic.width and v[0][3]<=pic.height]
    def support(q,k):
        return set().union(*(st for p,t,st in refs if k==key(t) and proximity(q,p)>.43))
    # Only reclaim a stand-alone character agreed by multiple spatial reads.
    for q,s,st in refs:
        if not re.fullmatch('[一-鿿]',s) or tx.short_side(q)<14 or tx.area(q)>.14*pic.width*pic.height:continue
        voters=support(q,key(s))
        if not voters.intersection({'layout','ground','block','reread'}) or len(voters)<2 or foreign(items,q,set()):continue
        if any(s in key(t) and tx.covered(q,tx.expand(p,tx.short_side(q)*.45,(pic.height,pic.width)))>.35 for p,t,_ in items):continue
        x,y,r,d=q
        tile=np.asarray(pic.crop(q).convert('L'))
        if np.percentile(tile,96)-np.percentile(tile,4)<53:continue
        if not .4<(r-x)/(d-y)<2.1:continue
        items.append([Block(q),s,'일본어'])
        log.event('single_vote',box=q,source=s)
    for i,(q,s,l) in enumerate(items):
        if not free(i):continue
        # Resolve ambiguous digit glyphs only in a measured quantity. Never
        # substitute visually similar letters in a product code or Latin word.
        match=re.fullmatch(r'([0-9SOIl]{2,})([一-鿿]{1,3})',norm(s))
        if match and match[2][0] in '円名枚時日分回冊件人割点巻話個年本倍秒月頁章歳' and re.search('[0-9]',match[1]) and len(re.findall('[SOIl]',match[1]))==1:
            k=match[1].translate(str.maketrans('SOIl','5011'))+match[2]
            engines=set().union(*(st for p,t,st in refs if key(t).startswith(k) and proximity(q,p)>.27))
            if engines&{'check4','check5','recognition'} and engines&{'block','ground','layout','reread'}:
                items[i][1]=k
                log.event('number_vote',box=tuple(q),source=k,previous=s)
        digits=norm(s).translate(str.maketrans('ニOО','二〇〇'))
        if digits!=s and re.fullmatch('[〇零一二三四五六七八九]{4}年?',digits) and len(support(q,key(digits)))>=2:
            items[i][1]=digits
            log.event('numeral_vote',box=tuple(q),source=digits,previous=s)
            s=digits
        if re.fullmatch('[〇零一二三四五六七八九]{4}年',s) and re.search('[〇零]',s):
            items[i][1]=s.translate(str.maketrans('〇零一二三四五六七八九','00123456789'))
            log.event('digits',box=tuple(q),source=items[i][1],previous=s)
    # A large page group can be clipped to its first few letters during
    # alignment, leaving a second translation of the suffix in the adjacent box.
    # Verify against a third complete observed span before replacing either.
    removed=set()
    for i,(q,s,l) in enumerate(items):
        if i in removed or not free(i):continue
        k=key(s)
        for j,(p,t,m) in enumerate(items):
            if j in removed or j==i or (not free(j) and not (getattr(p,'local_ink',False) and m=='일본어' and not quality.custom(t,terms or {}))):continue
            h=key(t)
            if len(h)<2 or len(h)>=len(k) or not (k.startswith(h) or k.endswith(h)):continue
            a,b=along(q,p)
            if max(a,b)<.65 or min(a,b)<-.39:continue
            span=tx.bounds([q,p])
            if foreign(items,span,{i,j}):continue
            if not any(key(u)==k and tx.covered(q,z)>.6 and tx.covered(p,z)>.6 and proximity(span,z)>.64 for z,u,st in refs):continue
            items[i][0]=q=Block(span)
            removed.add(j)
            log.event('coalesce',box=span,source=s,part=t)
    # A unit adjoining the amount may also be the initial glyph of its
    # suffix. Join only if one independently grounded reading covers both.
    for i,(q,s,l) in enumerate(items):
        if i in removed or not free(i) or not re.fullmatch(r'\d+[一-鿿]',s):continue
        for j,(p,t,m) in enumerate(items):
            if i==j or j in removed or not free(j) or not t.startswith(s[-1]) or len(t)<2:continue
            if min(along(p,q))<.06 or p[0]<q[0]:continue
            joined=s+t[1:]
            union=tx.bounds([q,p])
            if foreign(items,union,{i,j}) or not support(union,key(joined)):continue
            items[i]=[Block(union),joined,l]
            removed.add(j)
            log.event('unit_join',box=union,source=joined)
            break
    for i,(q,s,l) in enumerate(items):
        if i in removed or not free(i) or len(key(s))<4:continue
        for j in range(i):
            if j in removed or not free(j):continue
            p,t,m=items[j]
            if key(s)!=key(t):continue
            a,b=along(q,p)
            if max(a,b)<.81 or min(a,b)<.1:continue
            if min(a,b)<.52 and min(tx.area(p),tx.area(q))>.7*max(tx.area(p),tx.area(q)):continue
            def score(z):
                return sum(max((proximity(z,r) for r,u,st in refs if key(u)==key(s) and mode in st),default=0.)
                    for mode in ['recognition','ground','check5','layout','check4'])
            winner,loser=(i,j) if score(q)>score(p) else (j,i)
            removed.add(loser)
            log.event('repeat_vote',box=tuple(items[loser][0]),source=s,representative=tuple(items[winner][0]))
            if i==loser:break
    if not removed and len(rows)==len(items) and all(x[1]==y[1] for x,y in zip(rows,items)):return rows
    return vision._reading_order([row for i,row in enumerate(items) if i not in removed])


"""Reconcile page OCR, local detectors and translated regions by geometry and text.
Evidence is limited to the current raster. This module contains no reference answers.
"""
import re
from pathlib import Path
import numpy as np
import cv2 as cv
from collections import Counter
import coverage_log as log, text_regions as tx
from page_evidence import key, proximity, similarity, JP, expand
from layout_audit import union
from block_read import Block
from quality import norm
from screen_paths import MODELS
ROOT=MODELS/'models'/'ocr'
DET=ROOT/'ppv5-det.onnx'
REC=ROOT/'ppv5-server.onnx'
GROUNDED={'ground','layout','block','reread'}
def eligible(s):
    t=norm(s).strip()
    return bool(JP.search(t) and not re.search(r'[©®가-힣]|https?://|(\S)\1{4}',t) and len(key(t))<=120)
def anchors(s):
    return re.findall(r'[A-Za-z]+[A-Za-z0-9-]*|\d+(?:[.:/]\d+)*',norm(s))
def compatible(a,b):
    return all(anchors(a).count(t)<=anchors(b).count(t) for t in anchors(a))
def adjacent(q,p):
    return tx.covered(q,p)>.43 or tx.covered(p,q)>.43
def same(q,s,p,t):
    a,b=key(s),key(t)
    return bool(a and b and (a in b or b in a or similarity(a,b)>.83) and proximity(q,p)>.34)
def short_edge(q):
    return min(q[2]-q[0],q[3]-q[1])
def protected(q):
    return isinstance(q,tx.Speech) or any(getattr(q,k,False) for k in
        ('caption','logo','subtitle','effect','keep_name','multicolor','panel','local_ink'))
def missing_units(s,t):
    return set(re.findall(r'\d+\s*([一-鿿]{1,2})',norm(s))) - set(re.findall(r'\d+\s*([一-鿿]{1,2})',norm(t)))
def inspect(rgb,q,reader,progress,manga=True):
    import vision
    x,y,r,b=q
    tile=rgb[y:b,x:r]
    if min(tile.shape[:2])<6:return []
    progress('보조 문자 판독 중…')
    tall=b-y>1.52*(r-x)
    records=[]
    def add(engine,s,p):
        if s:
            log.add(engine,q,s,p)
            if eligible(s):records.append((s,p,engine))
    if not tall:
        a,pa=vision.read(tile,'japan')
        add('check4',a,pa)
        if reader:
            s,score=vision.read(tile,reader)
            add('check5',s,score)
            if score>.85 and pa>.84 and key(a)==key(s):return records
    if manga and (tall or (b-y)*1.1>=r-x or (records and max(p for t,p,e in records)<.9)):
        if max(tile.shape[:2])<130 or tile.std()<42:
            gray=cv.cvtColor(tile,cv.COLOR_RGB2GRAY)
            lo,hi=np.percentile(gray,[3,97])
            gray=np.clip((gray.astype('float32')-lo)*255/max(12,hi-lo),0,255).astype('uint8')
            tile=cv.cvtColor(cv.resize(gray,None,fx=2,fy=2,interpolation=cv.INTER_CUBIC),cv.COLOR_GRAY2RGB)
        add('manga',vision.vertical(tile),.78)
    return records

def recovered(pic,rows,evidence,views,progress,detector=True,manga=True):
    """Propose only uncovered regions and conflicts. No reading is sufficient merely because it is long."""
    import vision
    rgb=np.asarray(pic)
    proposals=[]
    full=[(c['box'],c['source']) for c in evidence if c['box'] and GROUNDED.intersection(c['stages']) and eligible(c['source'])]
    unseen=[(q,s) for q,s in full if not any(adjacent(q,p) and key(s) in key(t) for p,t,l in rows)]
    loose=[key(t) for t in views if '[' not in t and JP.search(t)]
    reader=REC if REC.exists() and detector else None
    boxes=[]
    if detector and DET.exists():
        cores=vision._detections(rgb,DET)
        for q in cores:log.add('detector5',q)
        boxes=vision._lines(cores,*pic.size)
    for c in evidence:
        q=c['box']
        if q and {'crop','recognition','mosaic'}.intersection(c['stages']) and eligible(c['source']):
            if not any(proximity(q,p)>.83 for p in boxes):boxes.append(q)
    samples=[]
    for q in boxes:
        x,y,r,b=q
        if short_edge(q)<8:continue
        if max(r-x,b-y)<min(17,.027*min(pic.size)) and not any(adjacent(p,q) for p,t in unseen):continue
        hits=[(p,t) for p,t,l in rows if adjacent(p,q)]
        # Do not read inside already covered balloons. For fragmented detections
        # keep a chance to recover a longer word or an independent lost unit.
        if any(tx.covered(q,p)>.56 and (protected(p) or tx.area(p)>1.5*tx.area(q)) for p,t in hits):continue
        if hits and not any(proximity(q,p)>.38 for p,t in unseen) and not any(
                (len(key(t))<=1 or not JP.search(t) or tx.covered(q,p)<.55) for p,t in hits):continue
        candidates=inspect(rgb,q,reader,progress,manga)
        for s,prob,engine in candidates:
            k=key(s)
            if not k:continue
            samples.append((q,s,prob))
            if any(key(s) in key(t) for p,t in hits):continue
            count=len({e for v,a,e in candidates if key(v)==k and a>=.55})
            in_page=any(proximity(q,p)>.31 and k in key(t) for p,t in full)
            in_text=any(k in v for v in loose)
            length=len(JP.findall(s))
            if length==1 and not (count>=2 and prob>.88 or (in_page and prob>.78)):continue
            if not (count>=2 and prob>.75 or prob>.955 and length>=3 or
                    (in_page or (in_text and length>=2)) and prob>=.72):continue
            proposals.append((count+int(in_page)+prob,q,s,'detector'))
    speech=[key(s) for q,s,l in rows if isinstance(q,tx.Speech)]
    for q,s in unseen:
        k=key(s)
        if short_edge(q)<8 or not k:continue
        corroborated=sum(similarity(t,k)>=.84 and anchors(t)==anchors(s) and proximity(p,q)>.35 for p,t in full)>=2
        cross=any(k in t for t in loose)
        local=[(p,t) for p,t,a in samples if adjacent(p,q) and a>.58]
        local.extend((p,t) for p,t,l in rows if adjacent(p,q))
        support=max([similarity(s,t) for p,t in local]+[0.])
        parts=[key(t) for p,t in local if key(t) and key(t) in k]
        remaining=k
        for t in sorted(set(parts),key=len,reverse=True):remaining=remaining.replace(t,'',1)
        support=max(support,1-len(remaining)/len(k))
        if len(speech)>=2 and support<.62:
            # Page transcription can reflow a whole multi-panel comic into
            # horizontal lines. These coordinates cannot be used as masks.
            if any(k in t for t in speech):continue
            check=inspect(rgb,q,reader,progress,manga)
            if not any(similarity(t,s)>=.7 and a>.65 for t,a,e in check):continue
            support=max(support,max(similarity(t,s) for t,a,e in check))
        if (not support and re.fullmatch('[ぁ-んー]{1,8}',s) and not cross):continue
        if len(k)<=1 and not (support==1 and (cross or corroborated)):continue
        reconstructed=k
        for place,part in full:
            if not adjacent(expand(q,pic.size,.3),place):continue
            v=key(part)
            if len(v)>=2 and v!=k:reconstructed=reconstructed.replace(v,'',1)
        if not reconstructed and support>.25 and len(k)>=4:corroborated=True
        if not (corroborated or support>=.69 or (cross and (support>.24 or len(k)>=4))):
            if len(k)<2 or any(same(q,s,p,t) and len(k)<=len(key(t)) for p,t,l in rows):continue
            check=inspect(rgb,q,reader,progress,manga)
            support=max([support]+[similarity(t,s) for t,a,e in check])
            if support<.62 and not (cross and support>=.33):continue
        proposals.append((1.8+support+int(cross or corroborated),q,s,'page'))
    return proposals


def combine(pic,rows,proposals):
    import vision
    out=[]
    for q,s,l in rows:
        dup=next((j for j,(p,t,m) in enumerate(out) if key(t)==key(s) and l==m=='일본어'
                  and not protected(q) and not protected(p) and (proximity(q,p)>.55 or
                    len(key(s))>=5 and min(tx.area(q),tx.area(p))<.65*max(tx.area(q),tx.area(p)) and tx.covered(q,expand(p,pic.size,.34))>.26)),None)
        if dup is None:out.append([q,s,l])
        else:
            log.event('duplicate',source=s,box=tuple(q),representative=tuple(out[dup][0]))
    for weight,q,s,origin in sorted(proposals,key=lambda x:(-x[0],-len(key(x[2])))):
        k=key(s)
        if not k or not eligible(s):continue
        if any(adjacent(p,q) and k in key(t) for p,t,l in out):continue
        # A shifted page box is not a new mention. Check dilation by line
        # pitch as well as fractional page overlap before adding a second copy.
        close=expand(q,pic.size,1.5)
        if origin=='page' and any(k==key(t) and tx.covered(p,close)>.24 for p,t,l in rows):
            if not any(source=='detector' and key(candidate)==k and proximity(region,q)>.6
                       for confidence,region,candidate,source in proposals):continue
        # Require additional characters beyond all adjoining labels. A
        # sentence read over two columns must not replace just one column.
        nearby=[(p,key(t)) for p,t,l in out if key(t) and tx.covered(p,expand(q,pic.size,.65))>.20]
        extra=k
        for p,part in sorted(nearby,key=lambda v:-len(v[1])):
            if len(part)>1 or part.isdigit():extra=extra.replace(part,'',1)
        if len(nearby)>1 and not extra:continue
        if origin=='detector' and len(extra)==1 and any(part in k and len(part)>1 for _,part in nearby) and (
                not any(ch.isdigit() for ch in k) and weight<3):continue
        if len(nearby)>1 and len(extra)==1 and not anchors(extra) and len(k)>3 and any(adjacent(p,q) and part in k for p,part in nearby):
            if origin=='detector' or weight<3:continue
        hits=[i for i,(p,t,l) in enumerate(out) if adjacent(q,p)]
        if any(protected(out[i][0]) or out[i][2]!='일본어' for i in hits):continue
        if any(tx.covered(q,p)>.18 and j not in hits for j,(p,t,l) in enumerate(out)):continue
        changed=[]
        if hits:
            if origin=='detector' and len(hits)>1:continue
            if len(hits)>1 and weight<3.25 and any(key(out[i][1]) not in k for i in hits):continue
            if any(not compatible(out[i][1],s) for i in hits):continue
            for i in hits:
                p,t,l=out[i]
                a=key(t)
                if origin=='page' and weight>2.7 and re.search(r'(.)\1{4}',t) and not anchors(t):
                    changed.append(i)
                    continue
                if not a or tx.covered(p,q)<.49:break
                if a in k and len(a)<len(k):pass
                elif origin=='page' and weight>=3 and similarity(k,a)>.48 and len(a)<=len(k):pass
                elif len(a)<=1 and len(k)>2 and weight>2.5:pass
                else:break
                changed.append(i)
            if len(changed)!=len(hits):continue
            # Never exchange complete, disjoint rows for the same characters.
            left=k
            for i in changed:left=left.replace(key(out[i][1]),'',1)
            if not left:continue
            if sum(tx.area(out[i][0]) for i in hits)<.1*tx.area(q) and weight<2.8:continue
        elif any(tx.covered(p,q)>.17 for p,t,l in out):
            # Trim small edge intrusions from a padded OCR box, never through a neighbour.
            import legibility
            original=q
            for p,t,l in out:
                if tx.covered(p,q)>.17:
                    q=legibility.split_edges(q,p)
                    if not q:break
            if not q or tx.area(q)<.78*tx.area(original):continue
        if not hits and len(k)==1 and not re.search('[一-鿿]',k):continue
        if not hits and len(k)>=4 and any(k in key(t) and tx.covered(p,expand(q,pic.size,.42))>.12 for p,t,l in out):continue
        if changed:
            for i in sorted(changed,reverse=True):out.pop(i)
        log.event('coverage',source=s,box=tuple(q),method=origin,replaces=changed)
        out.append([Block(q),s,'일본어'])
    # A repeated suffix near a larger, corroborated expression is one mention.
    keep=[]
    for j,(q,s,l) in enumerate(out):
        if not protected(q) and l=='일본어' and len(key(s))>=2 and any(
            i!=j and lang==l and len(key(v))>len(key(s)) and key(s) in key(v)
            and tx.covered(q,p)>.49 and not protected(p) and tx.area(p)>tx.area(q)
            and not any(key(t)==key(s) and proximity(q,a)>.74 for w,a,t,u in proposals if u=='page')
            for i,(p,v,lang) in enumerate(out)):
            log.event('duplicate_fragment',box=tuple(q),source=s)
            continue
        keep.append([q,s,l])
    return vision._reading_order(keep)

def reconcile(pic,rows,positioned,views,progress,terms,trace,*,detector=True,manga=True):
    import local_engine,layout_audit
    progress('원문과 번역 대상 영역 대조 중…')
    if not positioned and local_engine.pen_available() and min(pic.size)>76 and (
            not rows or len(rows)<6 or not any(GROUNDED.intersection(c['stages']) for c in trace['candidates'])):
        try:
            positioned=layout_audit.read_page(pic,progress)
            log.rows('reread',[(q,s,'일본어') for q,s in positioned])
        except (RuntimeError,OSError):log.event('layout_unavailable')
    evidence=list(trace['candidates'])
    rows=consensus(pic,rows,evidence,views)
    try:proposals=recovered(pic,rows,evidence,views,progress,detector,manga)
    except (RuntimeError,OSError,cv.error) as e:
        log.event('recognizer_error',error=str(e)[:120])
        proposals=recovered(pic,rows,evidence,views,progress,False,False)
    import phrase_balance
    return phrase_balance.refine(pic,combine(pic,rows,proposals),trace['candidates'],terms)


def consensus(pic,rows,evidence,views):
    """Repair truncated Japanese reading from independently positioned overlaps.
    A sub-line matching a nearby speech mask is never painted twice.
    """
    import vision
    pages=[(c['box'],c['source'],set(c['stages']) & GROUNDED) for c in evidence
           if c['box'] and set(c['stages']) & GROUNDED and eligible(c['source'])]
    loose=[key(t) for t in views if '[' not in t and JP.search(t)]
    out=list(rows)
    for q,s,models in sorted(pages,key=lambda v:-len(key(v[1]))):
        k=key(s)
        if len(k)<3:continue
        others=[(p,t) for p,t,methods in pages if methods-models and proximity(p,q)>.37]
        certain=(len(models)>1 or any(similarity(s,t)>=.84 and anchors(s)==anchors(t) for p,t in others))
        # Nearby rows may be one phrase distributed across columns or lines.
        for i,(p,t,l) in enumerate(out):
            if l!='일본어' or not isinstance(p,tx.Speech) or not compatible(t,s):continue
            v=key(t)
            if len(v)>=len(k) or len(v)<2 or proximity(p,q)<.32:continue
            matched=[key(u) for a,u,m in pages if key(u) in k and adjacent(a,q) and key(u)!=k]
            if v in k and certain and len(v)>=.63*len(k) and tx.covered(q,p)>.65:
                out[i]=[p,s,l]
                log.event('complete_reading',source=s,box=tuple(p),previous=t)
                continue
            import difflib
            alignment=difflib.SequenceMatcher(None,k,v,autojunk=False)
            if sum(m.size for m in alignment.get_matching_blocks())<max(3,len(v)*.73):continue
            rest=k
            for word in sorted(set(matched+[v]),key=len,reverse=True):rest=rest.replace(word,'')
            if len(rest)>len(k)*.19 or len(matched)<2:continue
            region=union(p,q)
            if tx.area(region)>1.7*tx.area(p) or any(j!=i and adjacent(a,region) for j,(a,_,_) in enumerate(out)):continue
            out[i]=[Block(region),s,l]
            log.event('extend_group',source=s,box=tuple(region),previous=t)
    return out




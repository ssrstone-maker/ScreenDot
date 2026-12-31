"""Reconcile neighbouring OCR lines against the same pixels at reading scale."""
from difflib import SequenceMatcher
import re
import cv2 as cv
import numpy as np
import quality
import text_regions as tx

def _letters(s):
    return ''.join(re.findall('[ぁ-ヺ一-鿿A-Za-z0-9]',quality.norm(s)))

def _groups(rows):
    # Link baselines sharing a margin or a centre. Prohibit a link through
    # another column, an illustration, or an unrelated line on the same row.
    stacks=[]
    for i, (box,s,lang) in sorted(enumerate(rows),key=lambda a:a[1][0][1]):
        if not (type(box)==tuple or getattr(box,'solid_label',False)
                or getattr(box,'subtitle',False) or getattr(box,'notice',False)):continue
        x,y,r,b=box
        if r-x<b-y or b-y<9 or not quality.needs_korean(s) or lang not in ('일본어','중국어'):continue
        if not 2<=len(_letters(s))<=90 or quality.important(s):continue
        near=[]
        for g in stacks:
            (l,t,z,d),_,prev=rows[g[-1]]
            h=max(b-y,d-t)
            if prev!=lang or not -.52*h<=y-d<=1.2*h or min(b-y,d-t)<.42*h:continue
            if min(r,z)-max(l,x)<.50*min(r-x,z-l):continue
            offset=min(abs(x-l),abs(z-r),abs(l+z-x-r)/2)
            if offset>2.2*h or len(g)>=12:continue
            near.append((abs(y-d)+offset,g))
        if near:min(near,key=lambda pair:pair[0])[1].append(i)
        else:stacks.append([i])
    return stacks

def _compact(pic,items):
    """For packed rows on one flat colour, use the lettering's common mask.
    Discard all components connected to the border (frame/background)."""
    x,y,r,b=tx.bounds([row[0] for row in items])
    roi=np.asarray(pic.crop((x,y,r,b)))
    h,w=roi.shape[:2]
    if w>2.5*h or min(h,w)<16:return
    core=roi[h//4:3*h//4,w//4:3*w//4].reshape(-1,3)
    # Centre pixels can be mostly text after resampling. Estimate the
    # dominant paper from the mode, then refine it at full colour precision.
    bins=(core.astype('int32')//24)@np.array([121,11,1])
    common=np.bincount(bins).argmax()
    bg=np.median(core[bins==common],axis=0).astype('uint8')
    diff=tx.distance(roi,bg)
    if (diff<26).mean()<.38:return
    peak=np.percentile(diff,94)
    if peak<65:return
    n,cc,stats,_=cv.connectedComponentsWithStats((diff>peak*.32).astype('uint8'))
    keep=np.zeros(n,'uint8')
    for k,(l,t,u,v,area) in enumerate(stats[1:],1):
        if (min(l,t,w-l-u,h-t-v)>0 and v<.77*h and u<.92*w and area>=2):keep[k]=1
    ink=keep[cc]
    l,t,u,v=cv.boundingRect(ink)
    if u<.4*w or v<.48*h or ink.sum()<.045*w*h:return
    for (a,c,z,d),_,_ in items:
        if not ink[max(0,c-y):d-y,max(0,a-x):z-x].any():return
    mask=cv.dilate(ink,np.ones((3,3),'uint8'))
    rect=tx.expand((l,t,l+u,t+v),max(2,round(min(h,w)*.031)),roi.shape)
    a,c,z,d=rect
    exterior=diff[c:d,a:z][mask[c:d,a:z]==0]
    if not exterior.size or (exterior>40).mean()>.08:return
    return tx.Speech((a+x,c+y,z+x,d+y),mask[c:d,a:z],bg,max(10,v/len(items)))

def _compatible(s,t,corroborated=False):
    if not quality.needs_korean(t) or quality.literals(t)!=quality.literals(s):return False
    if quality.important(s)!=quality.important(t):return False
    # An enclosed digit missed by OCR can be recovered from a second view.
    if quality.numbers(t)!=quality.numbers(s):
        plain=re.sub('[①-⑳❶-❿⓪⓵-⓾]','',t)
        if plain==t or quality.numbers(plain)!=quality.numbers(s):
            # Only permit a stray digit in place of a damaged closing
            # bracket or a misread enclosed numeral, never in a code/date.
            if not corroborated or not re.fullmatch(r'[^0-9]*[0-9][^0-9]*',quality.norm(s)):return False
            if not (plain!=t or (s[-1:].isdigit() and t.endswith(('》','〉','】','」','』')))):return False
            if re.search(r'\d\s*(?:[年月日時個巻名件点分秒:/%％]|[A-Za-z])',quality.norm(s)):return False
    a,b=_letters(s),_letters(t)
    return .64*len(a)<=len(b)<=1.6*len(a)+1 and SequenceMatcher(None,a,b).ratio()>=.48

def review(pic,rows,progress,allow_merge=True):
    import local_engine,ink_lines,vision
    if not rows:return rows
    visual=getattr(progress,'precise',False) and local_engine.pen_available()
    out=list(rows)
    def read(box):
        if not visual:return []
        progress('인식 누락 확인 중 · 인접 문구 대조')
        try:return ink_lines._visual(pic.crop(box),progress)
        except (RuntimeError,OSError):return []
    for group in _groups(rows):
        items=[rows[i] for i in group]
        packed=(1<len(items)<=3 and any(tx.covered(first[0],second[0])>.13 or
                  tx.covered(second[0],first[0])>.13 for first,second in zip(items,items[1:])))
        block=tx.bounds([item[0] for item in items])
        merged=_compact(pic,items) if packed and allow_merge else None
        if not (merged or visual):continue
        if merged:
            sources=[_letters(s) for _,s,_ in items]
            lines=read(block)
            joined=''.join(lines)
            source=''.join(s for _,s,_ in items)
            if not lines:joined=source
            # Each original line must be accounted for and stay in order.
            pos=0
            for row_index,s in enumerate(sources):
                start=_letters(joined).find(s,pos)
                if start<0:
                    # Do not discard an otherwise matching two-line reading
                    # because one crowded character touched the line above.
                    if len(s)<3 or not visual:break
                    choices=[u for u in (s[1:],s[:-1]) if _letters(joined).find(u,pos)>=0]
                    if not choices:break
                    confirmation=''.join(read(items[row_index][0]))
                    if not confirmation or _letters(confirmation) not in _letters(joined):break
                    s=choices[0]
                    start=_letters(joined).find(s,pos)
                pos=start+len(s)
            else:
                if (len(_letters(joined))<=len(_letters(source))*1.6+1 and
                    quality.literals(joined)==quality.literals(source) and
                    quality.numbers(joined)==quality.numbers(source)):
                    merged.packed_type=True
                    out[group[0]]=[merged,joined,items[0][2]]
                    for i in group[1:]:out[i]=None
                    continue
        if not visual:continue
        check=[]
        for box,s,lang in items:
            word,conf=vision.read(np.asarray(pic.crop(box)),'japan' if lang=='일본어' else 'ch')
            check.append(conf<.91 or _letters(word)!=_letters(s))
        if not any(check):continue
        # Reading a complete block keeps small type and punctuation in context.
        lines=read(block)
        paired=len(lines)==len(items)
        for j,(i,(box,s,lang)) in enumerate(zip(group,items)):
            t=lines[j] if paired else ''
            if t==s:continue
            if not check[j]:
                if not (t and _letters(t)==_letters(s)):continue
            if not _compatible(s,t) or SequenceMatcher(None,_letters(s),_letters(t)).ratio()<.90:
                if not check[j]:continue
                # A large rewrite needs evidence both in context and in a
                # tight crop. Disagreement never replaces a recognised row.
                other=read(box) if len(items)>1 else read(tx.expand(box,2,(pic.height,pic.width)))
                if len(other)!=1:continue
                if paired:
                    observed=_letters(other[0])
                    # Allow a tiny piece of decoration at either edge of
                    # the tight crop only when the context reading matches.
                    base=_letters(t)
                    if not base or (observed!=base and not (
                        len(base)>=6 and len(observed)==len(base)+1 and
                        (observed.endswith(base) or observed.startswith(base)) and
                        quality.numbers(s)==quality.numbers(t))):continue
                    if _compatible(s,t,corroborated=len(items)>1):
                        out[i]=[box,t,lang]
                    continue
                t=other[0]
            if _compatible(s,t):out[i]=[box,t,lang]
    return [row for row in out if row is not None]

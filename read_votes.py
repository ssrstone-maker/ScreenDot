"""Use independent local OCR views from one request. Never learn from another page."""
from contextvars import ContextVar
from collections import Counter
import re
import quality
from page_evidence import key,similarity
import text_regions as tx

_active=ContextVar('ocr_votes',default=None)

def start():
    return _active.set({})

def end(token):
    data=_active.get()
    _active.reset(token)
    return list(data.values())

def record(user,answer):
    import coverage_log
    for line in answer.splitlines():
        if line.strip():coverage_log.add('vision',None,line.strip())
    data=_active.get()
    if data is None or not isinstance(user,list) or len(data)>=128:return
    import hashlib
    for item in user:
        if isinstance(item,dict) and item.get('type')=='image_url':
            url=item.get('image_url',{}).get('url','')
            if url:
                data[hashlib.sha256(url.encode()).digest()]=answer
                return

def valid(s):
    return bool(re.fullmatch('[ぁ-ヺ一-鿿ー・]{3,23}',s)) and not re.search(r'(.)\1{3}',s)

def votes(replies):
    counter=Counter()
    for text in replies:
        if text.startswith('{'):continue
        words=set()
        for line in text.splitlines()[:40]:
            s=line.split('\t')[0].strip()
            if valid(s):words.add(s)
        counter.update(words)
    return counter

def proposals(rows,replies):
    if len(rows)>15:return {}
    seen=votes(replies)
    changed={}
    for i,(box,s,lang) in enumerate(rows):
        if lang!='일본어' or not valid(s) or getattr(box,'caption',False):continue
        if getattr(box,'packed_type',False) or getattr(box,'panel',False):continue
        candidates=[]
        for alt,n in seen.items():
            if alt==s or n<2 or n<=seen[s]:continue
            if not len(s)<=len(alt)<=len(s)+2 or quality.numbers(alt)!=quality.numbers(s):continue
            if any(alt in line for _,line,_ in rows):continue
            sim=similarity(alt,s)
            if sim<.70 or (n==2 and sim<.86 and s.replace('ー','')!=alt.replace('ー','')):continue
            if len(s)==len(alt) and n<3:continue
            if n==2 and s.replace('ー','')!=alt.replace('ー','') and not alt.startswith(s):continue
            if any(j!=i and len(key(t))>=2 and key(t) in key(alt) and tx.covered(other,box)>.1
                   for j,(other,t,_) in enumerate(rows)):continue
            candidates.append((n,sim,alt))
        candidates.sort(reverse=True)
        if candidates and (len(candidates)==1 or candidates[0][0]>candidates[1][0]):
            changed[i]=candidates[0][2]
    return changed

def apply(rows,replies):
    changes=proposals(rows,replies)
    if not changes:return rows
    out=list(rows)
    for i,alt in changes.items():
        if list(changes.values()).count(alt)>1:continue
        b,_,l=rows[i]
        out[i]=[b,alt,l]
    return out

def located(text,size):
    from page_evidence import parse
    yield from parse(text,size)
    # Some local models put normalized coordinates on a line of their own.
    prev=''
    for line in text.splitlines():
        coords=line.strip().strip('[]').split(',')
        if prev and len(coords)==4 and all(re.fullmatch(r'(?:0|1)(?:\.\d{1,6})?',s.strip()) for s in coords):
            p=','.join(str(round(1000*float(s))) for s in coords)
            yield from parse(prev+' ['+p+']',size)
        prev=line.strip()

def eligible(word):
    return (3<=len(word)<=23 and re.fullmatch('[ぁ-ヺ一-鿿ー・0-9０-９]+',word)
            and len(re.findall('[ぁ-ヺ一-鿿]',word))>=2 and not re.search(r'(.)\1{3}',word))

def layouts(replies,size):
    all_lines=Counter()
    positions=[]
    for response in replies:
        if response.startswith('{'):continue
        positions.extend(located(response,size))
        all_lines.update({key(line.split('\t')[0].strip()) for line in response.splitlines()[:40]})
    for box,word in positions:
        if not eligible(word):continue
        x,y,r,b=box
        if min(r-x,b-y)<14 or max(r-x,b-y)<.13*min(size):continue
        if max(r-x,b-y)>min(r-x,b-y)*len(word)*2:continue
        if all_lines[key(word)]>=2 or any(
                len(word)>=5 and abs(len(other)-len(key(word)))<=1 and other!=key(word)
                and similarity(word,other)>=.82 for other in all_lines):
            yield box,word

def supplemental(pic,rows,replies):
    """Only use a layout line supported by another OCR view; resist panel overlap."""
    import numpy as np
    from page_evidence import Note
    if len(rows)>10:return rows
    out=list(rows)
    for box,word in layouts(replies,pic.size):
        if any(key(word) in key(s) for q,s,l in out):continue
        hits=[i for i,(q,s,l) in enumerate(out) if max(tx.covered(q,box),tx.covered(box,q))>.32]
        if any(getattr(out[j][0],'caption',False) or getattr(out[j][0],'pitch',None)
               or out[j][2]!='일본어' or quality.has_latin(out[j][1]) for j in hits):continue
        if len(hits)>2:continue
        if hits:
            # Replace clipped fragments only. No other words or numbers can disappear.
            if any(key(out[j][1]) not in key(word) or tx.covered(out[j][0],box)<.52 for j in hits):continue
            if sum(len(key(out[j][1])) for j in hits)>=len(key(word)):continue
        if np.asarray(pic.crop(box).convert('L')).std()<12:continue
        out=[row for i,row in enumerate(out) if i not in hits]
        out.append([Note(box),word,'일본어'])
        if len(out)>=len(rows)+4:break
    return out

def blank(pic,replies,progress):
    """If OCR returned nothing selectable, require a second localized visual reading."""
    import numpy as np,cv2 as cv,ink_lines
    from page_evidence import expand,Note
    if not replies or not any(re.search('[ぁ-ヺ一-鿿]{2}',r) for r in replies):return []
    possible=[(box,s) for response in replies for box,s in located(response,pic.size) if eligible(s)]
    # Find a compact saturated foreground on simple backgrounds, excluding black Latin sublines.
    if not possible:
        rgb=np.asarray(pic)
        hsv=cv.cvtColor(rgb,cv.COLOR_RGB2HSV)
        m=((hsv[:,:,1]>112)&(hsv[:,:,2]>75)).astype('uint8')
        x,y,w,h=cv.boundingRect(m)
        if not (.012<m.mean()<.40 and w>=1.6*h and h>=12 and m.sum()>.20*w*h):return []
        for response in replies:
            for line in response.splitlines()[:10]:
                text=line.split('\t')[0].strip()
                if eligible(text):possible.append(((x,y,x+w,y+h),text))
    out=[]
    for box,s in possible[:5]:
        near=expand(box,pic.size,.09)
        if any(tx.covered(near,q)>.30 for q,_,_ in out):continue
        try:check=ink_lines._visual(pic.crop(near),progress)
        except RuntimeError:break
        word=max(check,key=lambda a:similarity(s,a),default='')
        if key(s)!=key(word):
            if len(s)<5 or similarity(s,word)<.73 or not eligible(word):continue
            try:again=ink_lines._visual(pic.crop(expand(box,pic.size,.32)),progress)
            except RuntimeError:break
            if not any(key(word)==key(t) for t in again):continue
            s=word
        out.append([near,s,'일본어'])
    return out

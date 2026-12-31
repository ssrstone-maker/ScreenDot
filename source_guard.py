"""Keep non-source words literal through any translation provider."""
import re
import quality

JP=re.compile('[ぁ-ヺ一-鿿]')
TOKEN=re.compile(r'https?://[A-Za-z0-9._~:/?#@!$&()*+,;=%-]+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|'+quality.LATIN.pattern)

def join_labels(rows,values):
    # Two neighbouring label boxes can be the halves of a coordinated noun
    # phrase. Match the Korean particle to the final syllable of the left noun.
    for i in range(1,len(rows)):
        (l,t,r,b),first,lang=rows[i-1]
        (x,y,z,d),second,other=rows[i]
        if lang!='일본어' or other!=lang or not re.fullmatch('と[一-鿿ァ-ヺ]{1,9}',second):continue
        if not re.fullmatch('[ぁ-ヺ一-鿿]{1,14}',first):continue
        if min(b,d)-max(t,y)<.65*max(d-y,b-t) or not -.2*(b-t)<x-r<1.4*(b-t):continue
        a,c=values[i-1],values[i]
        if not a or not c or not re.fullmatch('[가-힣 ]+',a):continue
        if a.endswith(('와','과')):continue
        noun=re.sub('^(?:와|과) +|(?:와|과)$','',c).strip()
        if noun!=c and re.fullmatch('[가-힣 ]+',noun):
            values[i-1]=a+('과' if (ord(a[-1])-44032)%28 else '와')
            values[i]=noun

def selected(rows,mode):
    if mode!='일본어':return rows
    kept=[r for r in rows if JP.search(quality.norm(r[1])) or not quality.has_latin(r[1])]
    if rows and not kept:
        raise ValueError('일본어 문구가 없습니다. 영문은 원본을 유지합니다. 영어 번역은 자동 또는 영어를 선택하세요.')
    return kept

def anchors(tile):
    """Locate Latin runs independently of translation, on clear horizontal type."""
    import cv2 as cv, numpy as np, vision, text_regions as tx, print_regions
    h,w=tile.shape[:2]
    if h<10 or w<2*h:return []
    bg=tx.backdrop(tile)
    diff=tx.distance(tile,bg)
    if (diff<22).mean()<.32:return []
    pitch=np.percentile(diff,92)
    if pitch<45:return []
    spaces=print_regions._runs((diff>pitch*.48).sum(0)<max(1,h*.025))
    pos=[]
    raw,_=vision.read(tile,'japan',pos)
    if len(pos)!=len(raw):return []
    def cut(i):
        if i==0:return 0
        if i==len(pos):return w
        mid=(pos[i-1]+pos[i])/2
        choices=[(l+r)//2 for l,r in spaces if r-l>=2 and abs((l+r)/2-mid)<.35*h]
        return min(choices,key=lambda x:abs(x-mid),default=None)
    found=[]
    for m in TOKEN.finditer(raw):
        if len(m[0])<2 or not quality.has_latin(m[0]):continue
        l,r=cut(m.start()),cut(m.end())
        if l is None or r is None or r-l<h*.38:continue
        patch=tile[:,l:r]
        word,score=vision.read(patch,'en')
        if score<.85 or not word:continue
        if word!=m[0]:
            alt,s=vision.read(patch,'japan')
            if word!=alt or s<.85:continue
        found.append((l,r,word))
    return found

def split_plan(src,box,s,text,scale,family):
    """Only recompose the Japanese intervals between verified word images."""
    import numpy as np
    import print_surface
    x,y,r,b=box
    tile=src[y:b,x:r]
    locked=anchors(tile)
    if not locked or [a[2] for a in locked]!=quality.literals(s):return
    start=left=prev=0
    parts=[]
    for l,d,word in locked+[(r-x,r-x,'')]:
        u=s.find(word,start) if word else len(s)
        v=text.find(word,prev) if word else len(text)
        if min(u,v)<0:return
        source=s[start:u].strip()
        target=text[prev:v].strip()
        if source!=target:
            if not source or not target or l-left<6 or not quality.valid(source,target):return
            patch=tile[:,left:l]
            info=print_surface.measure(patch)
            if info is None:return
            rect=(x+left,y,x+l,b)
            band=print_surface.plan(info,source,target,rect,family,scale,'center')
            if not band:return
            parts.append((rect,info,band))
        start,prev,left=u+len(word),v+len(word),d
    return parts

def protect(rows):
    batch=[]
    locks={}
    for i,(b,s,lang) in enumerate(rows):
        if lang!='일본어' or not JP.search(quality.norm(s)):
            batch.append((b,s,lang))
            continue
        spans=[]
        def mark(m):
            if not quality.has_latin(m[0]):return m[0]
            n=len(spans)
            tag='ZX'+chr(65+(n//26)%26)+chr(65+n%26)+'QZ'
            while tag in s.upper():tag='Z'+tag
            spans.append((tag,m[0],m.span()))
            return ' '+tag+' '
        guarded=TOKEN.sub(mark,s)
        if spans:locks[i]=spans
        batch.append((b,guarded.strip(),lang))
    return batch,locks

def covers_gaps(s,t,spans):
    """A token can survive even when the words before/after it disappeared."""
    a=b=0
    for _,literal,(p,q) in spans+[('', '', (len(s),len(s)))]:
        cut=t.find(literal,b) if literal else len(t)
        if cut<0:return False
        original=quality.norm(s[a:p])
        if len(JP.findall(original))>=2 and not re.search('[가-힣ㄱ-ㅎㅏ-ㅣ]',t[b:cut]):
            return False
        a,b=q,cut+len(literal)
    return True

def restore(rows,words,locks,progress,light):
    result=list(words)
    for i,spans in locks.items():
        b,s,lang=rows[i]
        t=result[i] or ''
        valid=True
        for tag,value,_ in spans:
            t,count=re.subn(re.escape(tag),lambda _:value,t,flags=re.I)
            if count!=1:valid=False
        quality.remember(s,t)
        exact=lambda z:quality.literals(z)==quality.literals(s) and quality.valid(s,z)
        if valid and exact(t) and covers_gaps(s,t,spans):
            result[i]=t
            continue
        # Never trust a guessed brand, quantity or code. When a provider
        # drops a marker, translate only the Japanese spans locally.
        parts=[]
        pos=0
        for _,value,(a,d) in spans:
            parts.extend([s[pos:a],value])
            pos=d
        parts.append(s[pos:])
        ids=[j for j in range(0,len(parts),2) if JP.search(quality.norm(parts[j]))]
        if ids:
            sub=[(tuple(b),parts[j],lang) for j in ids]
            try:values=light(sub,progress,phrases=False)
            except (RuntimeError,OSError):values=[]
            if len(values)!=len(ids):values=[None]*len(ids)
            for j,value in zip(ids,values,strict=True):
                if quality.valid(parts[j],value):parts[j]=value
        joined=' '.join(p.strip() for p in parts if p.strip())
        # If the alternative cannot be verified, retain an otherwise
        # complete translation that used a different word order.
        result[i]=joined if exact(joined) else (t if valid and exact(t) else s)
    return result

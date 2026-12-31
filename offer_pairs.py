"""Bind units to separately positioned numbers, keeping the digit pixels intact."""
import re
import numpy as np
import quality
from block_read import Block,within

COUNTER=r'(?:チャプター|エピソード|ページ|話分|話|巻|冊|章|時間|日間|作品|部|回|点|名|円)'
VALUE=r'(?:最大|全|計|合計)?\d[\d,]*'+COUNTER
BENEFIT=r'(?:無料(?:中|公開)?|限定|割引|増量|プレゼント|読み放題|半額|還元|引き|以上|以下)'
TERM={'円':'엔','冊':'권','巻':'권','話':'화','章':'장','時間':'시간','日間':'일간','点':'점','部':'부','名':'명','回':'회'}
PERIOD={'月額':'월','年額':'연','日額':'하루','週額':'주','初月':'첫 달','初回':'첫 회',
        '毎月':'매월','毎週':'매주','毎年':'매년','毎日':'매일','当月':'이번 달','翌月':'다음 달'}
def norm(t):
    return re.sub(r'\s','',quality.norm(t)).rstrip('!。')
def fixed(s):
    k=norm(s)
    m=re.fullmatch('('+'|'.join(PERIOD)+r')(?:(\d[\d,]*)円)?(無料|半額|割引|限定|還元|無料公開|無料中)?',k)
    if m and (m[2] or m[3]):
        return ' '.join(filter(None,[PERIOD[m[1]],m[2]+'엔' if m[2] else '',
             {'無料':'무료','半額':'반값','割引':'할인','限定':'한정','還元':'적립','無料公開':'무료 공개','無料中':'무료 공개 중'}.get(m[3])]))+('!' if s.endswith(('!','！')) else '')
def stacked(a,b):
    x,y,r,d=a
    u,v,z,w=b
    return (v>y and w>d and -.55*min(d-y,w-v)<=v-d<.48*max(d-y,w-v)
            and min(r,z)-max(x,u)>.66*min(r-x,z-u) and max(r-x,z-u)<3.6*min(r-x,z-u))

def refine(pic,rows,layout,views,glossary):
    updated=list(rows)
    def ok(i):
        q,s,l=rows[i]
        return (l=='일본어' and not quality.has_latin(s) and not quality.custom(s,glossary or {})
                and not any(getattr(q,key,False) for key in ('effect','caption','local_ink','logo')))
    def safe(q,ignore):
        return (min(q[2]-q[0],q[3]-q[1])>=14 and
                not any(j not in ignore and within(q,p)>.15 for j,(p,_,_) in enumerate(updated)))
    def change(i,q,t):
        if np.asarray(pic.crop(q).convert('L')).std()>14:
            updated[i]=[Block(q),t,'일본어']
    for i,(p,t,_) in enumerate(rows):
        if not ok(i):continue
        k=norm(t)
        # A dedicated second line and a joint OCR reading often share a suffix.
        if re.fullmatch(BENEFIT,k):
            for j,(a,s,_) in enumerate(rows):
                if i==j or not ok(j) or not stacked(a,p):continue
                v=norm(s)
                repeated=v.endswith(k) and re.fullmatch(VALUE,v[:-len(k)])
                if not repeated and not re.fullmatch(COUNTER,v):continue
                bottom=min([p[3]]+[box[1] for z,(box,_,_) in enumerate(rows)
                    if z not in (i,j) and min(p[2],box[2])>max(p[0],box[0]) and
                       p[1]+.75*(p[3]-p[1])<box[1]<p[3]])
                clean=(*p[:3],bottom)
                if not (safe(clean,{i,j}) and safe(a,{i,j})):continue
                if repeated and quality.custom(v[:-len(k)],glossary or {}):continue
                if repeated:
                    cut=min(a[3],p[1])
                    if cut-a[1]<.45*(a[3]-a[1]):continue
                    # Narrow boxes sometimes cover the counter but leave
                    # the adjacent numerals outside. Require a second box.
                    left,right=a[0],a[2]
                    for q,label in layout:
                        if norm(label) in (v,v[:-len(k)]) and within(q,a)>.35 and q[2]-q[0]<1.2*(p[2]-p[0]):
                            left=min(left,q[0])
                            right=max(right,q[2])
                    top=(left,a[1],right,cut)
                    if not safe(top,{i,j}):continue
                    change(j,top,v[:-len(k)])
                else:change(j,a,s)
                change(i,clean,t)
                break
        # A stand-alone counter may have been rejected as a single character.
        if k in PERIOD:
            x,y,r,b=p
            for a,val in layout:
                if not re.fullmatch(r'\d[\d,]*',norm(val)) or not 0<=a[0]-r<b-y or min(b,a[3])<=max(y,a[1]):continue
                for q,unit in layout:
                    if unit not in TERM or not 0<=q[0]-a[2]<b-y or min(b,q[3])<=max(y,q[1]):continue
                    if not safe(q,set()) or not safe(p,{i}):continue
                    if not any(k+norm(val)+unit in norm(z) for z in views):continue
                    if quality.custom(unit,glossary or {}):continue
                    if np.asarray(pic.crop(q).convert('L')).std()<15:continue
                    updated.append([Block(q),unit,'일본어'])
                    change(i,p,t)
        # Require a positioned reading and independent agreement before repairing
        # a truncated Latin unit that was swallowed as more digits.
        if re.search(r'\d',k):
            for q,s in layout:
                v=norm(s)
                if not re.search(r'\d(?:pt|kg|ml|cm|mm|km|mg|gb|mb|kcal|px)',v,re.I):continue
                if within(p,q)<.72 or not safe(q,{i}) or quality.custom(s,glossary or {}):continue
                if sum(v in norm(z) for z in views)<2:continue
                if re.sub('[^ぁ-ヺ一-鿿]','',v)!=re.sub('[^ぁ-ヺ一-鿿]','',k):continue
                if len(re.findall(r'\d+',k))!=1 or len(re.findall(r'\d+',v))!=1:continue
                if not re.search(r'\d+',k)[0].startswith(re.search(r'\d+',v)[0]):continue
                updated[i]=[tuple(q),s,'일본어']
                break
    return updated


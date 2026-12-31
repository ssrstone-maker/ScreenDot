"""Compare local stroke shape despite tracking, using the recognized Japanese text."""
import re
import cv2 as cv
import numpy as np
from PIL import Image
import lettering as lt

def samples(ink,s):
    # Isolate character cells at the lowest-ink boundary near each advance.
    import print_layout as pl
    compact=''.join(s.split())
    if not 2<=len(compact)<=40 or not re.fullmatch('[ぁ-ヺー々一-鿿]+',compact):return []
    crop=pl.tight(ink)
    h,w=crop.shape
    pitch=w/len(compact)
    if h<15 or not .56*h<pitch<1.85*h:return []
    profile=(crop>0).sum(0)/h
    edges=[0]
    for i in range(1,len(compact)):
        near=np.arange(max(1,round(pitch*(i-.31))),min(w,round(pitch*(i+.31))))
        score=profile[near]+.21*abs(near/pitch-i)
        edges.append(int(near[np.argmin(score)]))
    edges.append(w)
    # Proportional kana and narrow punctuation often violate equal advances.
    cuts=np.diff(np.pad((profile>0).astype('int8'),1))
    spans=list(zip(np.flatnonzero(cuts>0),np.flatnonzero(cuts<0)))
    if len(spans)==len(compact) and min(r-l for l,r in spans)>.18*pitch:
        edges=[0]+[(r+l)//2 for (_,r),(l,_) in zip(spans,spans[1:])]+[w]
    cells=[]
    for c,a,b in zip(compact,edges,edges[1:]):
        if c in 'ー一ノソリくしつりへこい':continue
        part=pl.tight(crop[:,a:b])
        if min(part.shape)<h*.41 or part.shape[0]<.57*h:continue
        if not .05<np.mean(part>0)<.77:continue
        cells.append((pl.norm((part>0).astype('uint8')),c))
    if len(cells)>7:cells=[cells[i] for i in np.linspace(0,len(cells)-1,7,dtype=int)]
    return cells

def probe(ink,source):
    import print_layout as pl
    parts=samples(ink,source)
    if len(parts)<2:return
    votes=[]
    for name in (lt.SANS,'Noto Serif KR'):
        records=lt.catalog().get(name)
        if not records:return
        for weight in (300,450,600,750,900):
            spec=lt.choose(name,weight,'')
            scores=[]
            for part,c in parts:
                if not lt.supports(records[0],c):continue
                ref=pl.template(c,spec)
                if ref is None:continue
                diff=abs(float(ref.mean()-part.mean()))
                # Blur just enough to tolerate hinting and resampling.
                a=cv.GaussianBlur(part,(5,3),.9)
                b=cv.GaussianBlur(ref,(5,3),.9)
                scores.append(float(2*(a*b).sum()/max(1.,(a*a).sum()+(b*b).sum()))-.62*diff)
            if len(scores)>=2:votes.append((float(np.median(scores)),name,weight))
    if not votes:return
    best,name,weight=max(votes)
    opposite=max((score for score,n,w in votes if n!=name),default=best)
    if best<.59:return
    return name,weight,best,best-opposite

def print_spec(ink,source,text,default,family):
    if family:return default
    h,w=ink.shape
    if h<15 or w<1.45*h:return default
    vote=probe(ink,source)
    if vote and (vote[3]>.025 or vote[2]>.83):
        return lt.choose(vote[0],vote[1],text)
    if not re.search('[ぁ-ヺ一-鿿]',source):return default
    # On short runs with little evidence, don't turn curved kana into cursive.
    info=lt.catalog().get(default[0])
    if not info:return default
    if info[0]['category']=='hand' or default[0]=='Dongle':
        thick,straight,contrast,var=lt.features(ink)
        if straight>=.49 or len(source)<4:
            weight=int(np.interp(thick,[.04,.08,.125,.17],[350,500,700,900]))
            return lt.choose(lt.SANS,weight,text)
    return default

def dialogue_faces(plans,family):
    """Low-resolution speech: use repeated evidence instead of one noisy glyph."""
    if family:return {}
    from text_regions import Speech
    import print_layout as pl
    samples={}
    for i,(box,source,text,plan,ink) in plans.items():
        if (not isinstance(box,Speech) or getattr(box,'effect',False)
                or getattr(box,'handwritten',False) or not plan[-1]
                or not 8<=box.pitch<=23 or len(source.strip())<3):continue
        bg,fg=plan[1],plan[3]
        if np.ptp(bg)>26 or np.ptp(fg)>26:continue
        info=pl.columns(ink,source,box.pitch)
        if not info:continue
        spec=pl.column_face(ink,info,text,None)
        samples[i]=(box.pitch,float(np.mean(bg)),float(np.mean(fg)),spec,text)
    result={}
    for i,(p,bg,fg,spec,text) in samples.items():
        peers=[s for size,b,f,s,_ in samples.values()
               if min(size,p)>=.79*max(size,p) and abs(bg-b)<25 and abs(fg-f)<46]
        if len(peers)<3:continue
        name=max((lt.SANS,'Noto Serif KR'),key=lambda n:sum(s[0]==n for s in peers))
        if sum(s[0]==name for s in peers)<.7*len(peers):continue
        weight=int(np.median([s[2] for s in peers if s[0]==name]))
        if abs(spec[2]-weight)>220:continue
        result[i]=lt.choose(name,int(np.clip(weight,400,700)),text)
    return result


def split_dialogue(text,lines,face,width):
    """Reflow unavoidable splits without adding spaces or isolating punctuation."""
    if not 2<=len(lines)<=12 or len(text)>90:return lines
    if not re.fullmatch(r'[가-힣 !?…,~.]+',text):return lines
    if ''.join(text.split())!=''.join(''.join(lines).split()):return lines
    lengths=np.cumsum([0]+[face.getlength(ch) for ch in text])
    goal=lengths[-1]/len(lines)
    states={0:(0,[])}
    for _ in lines:
        step={}
        for start,(cost,parts) in states.items():
            for end in range(start+1,len(text)+1):
                if text[end-1]==' ':continue
                size=lengths[end]-lengths[start]
                if size>width+1:break
                last=end==len(text)
                word_end=last or text[end]==' '
                seg=text[start:end]
                if not last and text[end] in '?!…,~.':continue
                penalty=((size-goal)/width)**2 + (0 if word_end else .65)
                if len(seg.rstrip('!?…,~.'))<=1:penalty+=1.15
                if seg[0] in '!?…,~.':penalty+=2
                nxt=end+int(not last and word_end)
                if nxt not in step or step[nxt][0]>cost+penalty:
                    step[nxt]=(cost+penalty,parts+[seg])
        states=step
    proposal=states.get(len(text),(0,lines))[1]
    if any(face.getlength(line)>width for line in proposal):return lines
    return proposal


def balanced(lines,face,width):
    """Balance centred dialogue, preserving the chosen number of lines."""
    if len(lines)<2 or len(lines)>12:return lines
    words=' '.join(lines).split()
    if not len(lines)<len(words)<=36:return lines
    # Only change spaces, never rejoin a syllable split as a new word.
    total=sum(face.getlength(w) for w in words)
    goal=total/len(lines)
    states={0:(0,[])}
    for level in range(len(lines)):
        new={}
        for i,(cost,built) in states.items():
            for j in range(i+1,len(words)-(len(lines)-1-level)+1):
                phrase=' '.join(words[i:j])
                w=face.getlength(phrase)
                if w>width:break
                penalty=((w-goal)/width)**2
                if re.match('[,!?….)〉」]',phrase):penalty+=2
                if len(re.sub(r'\W','',phrase))<=1:penalty+=.5
                score=cost+penalty
                if j not in new or score<new[j][0]:new[j]=(score,built+[phrase])
        states=new
    return states.get(len(words),(0,lines))[1]

def fit(glyph,width,height,scale,stretch=1.10,minimum=.79):
    """Constrain distortion before shrinking text. Dimensions are in source pixels."""
    aspect=glyph.width/max(1,glyph.height)
    th=min(height,width/(aspect*minimum))
    tw=min(width,th*aspect*stretch)
    return glyph.resize((max(1,round(tw*scale)),max(1,round(th*scale))),Image.Resampling.LANCZOS)

"""Reconcile connected text strokes with balloon and page readings."""
import re
from difflib import SequenceMatcher
import cv2 as cv
import numpy as np
import text_regions as tx,coverage_log as log
from page_evidence import key

def regions(gray,seg):
    n,labels,stats,_=cv.connectedComponentsWithStats((gray<135).astype('uint8'))
    support=np.bincount(labels.ravel(),weights=seg.ravel(),minlength=n)/np.maximum(stats[:,4],1)
    ok=(support>.49)&(stats[:,4]>=5)
    ok[0]=False
    if ok.sum()<5:return
    sides=stats[ok,2:4].max(1)
    pitch=float(np.clip(np.percentile(sides,72),10,90))
    size=round(pitch*.37)
    ink=ok[labels].astype('uint8')
    grouped=cv.dilate(ink,np.ones((round(size*1.35),size),np.uint8))
    _,ids,areas,_=cv.connectedComponentsWithStats(grouped)
    for i,(x,y,w,h,count) in enumerate(areas[1:].tolist(),1):
        if min(w,h)<pitch*.65 or count<pitch*pitch*.7:continue
        mask=(ids[y:y+h,x:x+w]==i)&(ink[y:y+h,x:x+w]>0)
        # A thin side comment can touch the main block after dilation.
        # Split only where the columns have distinct tops or bottoms.
        spans=[(0,w)]
        if h>w and w>pitch*2.5:
            cols=np.flatnonzero(mask.any(0))
            for j in np.argsort(-np.diff(cols)):
                if cols[j+1]-cols[j]<pitch*.18:break
                k=(cols[j+1]+cols[j])//2
                if min(k,w-k)<pitch*1.25:continue
                a,b=[np.flatnonzero(m.any(1)) for m in (mask[:,:k],mask[:,k:])]
                if min(len(a),len(b))>pitch*2 and max(abs(a[0]-b[0]),abs(a[-1]-b[-1]))>pitch*1.35:
                    spans=[(0,k),(k,w)]
                    break
        for start,stop in spans:
            part=mask[:,start:stop].astype('uint8')
            l,t,u,v=cv.boundingRect(part)
            pad=max(2,round(pitch*.1))
            a,c=max(0,l-pad),max(0,t-pad)
            r,d=min(stop-start,l+u+pad),min(h,t+v+pad)
            if min(u,v)<.42*pitch or part.sum()<.05*u*v:continue
            yield (x+start+a,y+c,x+start+r,y+d),part[c:d,a:r],pitch

def reconcile(pic,rows,views,progress):
    import vision,comic_regions
    if not any(isinstance(q,tx.Speech) for q,s,l in rows) or max(pic.size)>4100:return rows
    rgb=np.asarray(pic)
    _,seg=comic_regions.proposals(rgb,vision.session)
    if seg is None:return rows
    page=[line.strip() for v in views if isinstance(v,str) for line in v.splitlines() if line.strip()]
    hints=[s for s in page if re.fullmatch('[ァ-ヺー]{1,10}[.…！？!?、]*',s)]
    corpus=''.join(map(key,page))
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    result=list(rows)
    reads=0
    repeats={}
    for q,mask,pitch in sorted(regions(gray,seg),key=lambda v:-tx.area(v[0])):
        q=tuple(map(int,q))
        x,y,r,b=q
        hits=[row for row in result if max(tx.covered(q,row[0]),tx.covered(row[0],q))>.28]
        if any(l!='일본어' or (tx.covered(p,q)<.6 and not (len(key(s))<=2 and tx.area(p)<.18*tx.area(q))) or re.search('[a-zA-Z0-9]',s) or
               (len(key(s))>=4 and tx.area(p)>.64*tx.area(q)) for p,s,l in hits):continue
        if reads>=18:break
        reads+=1
        raw=rgb[y:b,x:r]
        clean=np.where(mask[...,None]>0,raw,255).astype('uint8')
        tall=b-y>1.12*(r-x)
        def read(tile,pad):
            return vision.vertical(cv.copyMakeBorder(tile,pad,pad,pad,pad,cv.BORDER_CONSTANT,value=(255,)*3))
        words=[read(clean,0),read(clean,round(.15*pitch))]
        if not tall or key(words[0])!=key(words[1]):
            words+=[read(raw,0),read(raw,round(.22*pitch))]
        options=[]
        for word in words:
            k=key(word)
            if not k or not re.fullmatch('[ぁ-ヿ一-鿿々!?！？ー.…、。]+',word):continue
            if len(k)>=2 and (k in corpus or (tall and len(k)>=3 and sum(key(w)==k for w in words)>=2)):
                options.append((len(k)+int(k in corpus),word))
            for hint in hints:
                hk=key(hint)
                if len(hk)>=3 and SequenceMatcher(None,hk,k).ratio()>=.72:
                    options.append((len(hk)+2,hint))
        if not tall and not options:
            # Compare base kana separately from small voicing marks.
            import unicodedata
            def kana(w):
                return ''.join(c for c in unicodedata.normalize('NFD',key(w)) if 'ァ'<=c<='ヺ')
            words.extend(read(raw,pad) for pad in {max(1,round(pitch*.06)),max(2,round(pitch*.13))})
            repeated=[key(w) for w in words if re.fullmatch(r'([ァ-ヺー]{1,4})\1',key(w))]
            for base,name in repeats.items():
                if sum(kana(w)==base for w in words)>=2:
                    options.append((len(name)+2,name+('…' if any(re.search('[.…、]',w) for w in words) else '')))
            for k in repeated:
                base=kana(k)
                votes=[w for w in words if kana(w)==base]
                if len(votes)<2:continue
                name=repeats.setdefault(base,k)
                options.append((len(k)+1,name+('…' if any(re.search('[.…、]',w) for w in votes) else '')))
            for hint in hints:
                base=kana(hint)
                if len(base)>=3 and sum(SequenceMatcher(None,kana(w),base).ratio()>=.74 for w in words)>=2:
                    options.append((len(base),hint))
            if not options and r-x<1.8*(b-y):
                from coverage_rescue import REC
                line,confidence=vision.read(raw,REC)
                for hint in hints:
                    if len(kana(hint))==1 and kana(line)==kana(hint) and confidence>.4 and (hints.count(hint)>1 or ('…' in hint and mask.mean()>.06)):
                        options.append((1,hint))
        if not options:continue
        s=max(options,key=lambda a:a[0])[1]
        if hits and len(key(s))<=max(len(key(row[1])) for row in hits):continue
        if len(key(s))>1.95*tx.area(q)/(pitch*pitch)+2:continue
        if any(tx.covered(p,q)>.05 and row not in hits for row in result for p in [row[0]]):continue
        bg=np.median(raw[mask==0],axis=0).astype('uint8') if (mask==0).any() else np.full(3,255,np.uint8)
        if bg.mean()<162:continue
        grown=cv.dilate(mask,np.ones((5,5),np.uint8))
        box=tx.Speech(q,grown,bg,pitch)
        box.comic_ink=mask
        if not tall or re.fullmatch('[ぁ-ヺー]+[.…、]*',s):box.effect=True
        result=[row for row in result if row not in hits]
        result.append([box,s,'일본어'])
        log.event('comic_recovery',box=q,source=s,replaced=[row[1] for row in hits])
    return result

def paint(pic,rows,visible,family):
    from PIL import Image,ImageDraw
    import composite,lettering
    patches={}
    for i,((q,s,l),text) in enumerate(zip(rows,visible)):
        if not text or not isinstance(q,tx.Speech) or not re.search('[가-힣]',text):continue
        x,y,r,b=q
        h,w=b-y,r-x
        ink=getattr(q,'comic_ink',None)
        raw=np.asarray(pic.crop(q))
        gray=cv.cvtColor(raw,cv.COLOR_RGB2GRAY)
        if ink is None:
            if min(w,h)<30 or h<1.6*w or gray.mean()<155 or np.mean(np.ptp(raw,2)>30)<.04:continue
            ink=((q.mask>0)&(gray<145)).astype('uint8')
        if ink.shape!=gray.shape or ink.mean()<.04 or ink.mean()>.56:continue
        if np.median(gray[ink>0])>95:continue
        edge=max(2,round(q.pitch*.19))
        pad=edge+3
        a,c=max(0,x-pad),max(0,y-pad)
        z,d=min(pic.width,r+pad),min(pic.height,b+pad)
        field=np.asarray(pic.crop((a,c,z,d)))
        shade=cv.cvtColor(field,cv.COLOR_RGB2GRAY)
        strokes=np.zeros(shade.shape,np.uint8)
        strokes[y-c:b-c,x-a:r-a]=ink
        # Extend through light outlines but never erase unrelated black rules.
        def spread(radius):
            return cv.dilate(strokes,cv.getStructuringElement(cv.MORPH_ELLIPSE,(radius*2+1,)*2))>0
        clean=spread(2)|((shade>152)&spread(edge))
        clean[(shade<125)&(strokes==0)]=False
        for j,(other,_,_) in enumerate(rows):
            if i==j or not tx.covered(other,(a,c,z,d)):continue
            l0,t0,r0,b0=other
            clean[max(0,t0-c):b0-c,max(0,l0-a):r0-a]=False
        halo=strokes
        if np.mean(np.ptp(field,2)>30)>.12:
            # Remove pale haloes from outlined print, including enclosed counters.
            area=cv.morphologyEx(strokes,cv.MORPH_CLOSE,np.ones((edge,edge),np.uint8))
            halo=cv.dilate(area,np.ones((2*edge+1,)*2,np.uint8))
            clean|=(halo>0)&(shade>200)
            # White comics often use a contour around an entire sound word.
            # Keep long panel rules completely outside the repair domain.
            clean&=~(cv.morphologyEx((shade<95).astype('uint8'),cv.MORPH_OPEN,
                           np.ones((1,max(12,round(field.shape[1]*.7))),np.uint8)).astype(bool))
        if clean.sum()<strokes.sum()*.95:continue
        nearby=field[spread(pad)&~clean&(shade>160)]
        if len(nearby)<10:continue
        effect=getattr(q,'effect',False)
        if effect and np.mean(np.ptp(nearby,1)>35)>.45 and np.std(nearby[np.ptp(nearby,1)>35],0).max()<18:
            repaired=field.copy()
            paper=nearby[np.ptp(nearby,1)>35]
            repaired[clean]=np.median(paper,axis=0)
            if np.max(paper.std(0))<6:
                edge_zone=(halo>0)&(shade>100)
                paper_color=np.median(paper,axis=0)
                clean|=edge_zone
                repaired[edge_zone]=paper_color
        elif np.mean(nearby.min(1)>243)>.98:
            repaired=field.copy()
            repaired[clean]=np.median(nearby,axis=0)
        else:
            repaired=cv.inpaint(field,clean.astype('uint8'),3,cv.INPAINT_NS)
            # Dark panel boundaries bias interpolation through erased speech.
            # Estimate the paper colour from blank neighbours on both sides.
            good=((~clean)&(shade>165)).astype('float32')
            radius=max(3,q.pitch*.22)
            mass=cv.GaussianBlur(good,(0,0),radius)
            tone=cv.GaussianBlur(field*good[:,:,None],(0,0),radius)
            area=clean&(mass>.04)
            repaired[area]=np.rint(tone[area]/mass[area,None]).clip(0,255).astype('uint8')
        spec=lettering.choose(family or lettering.SANS,750 if effect else 690,text)
        f,lines=composite.layout(text,w-4,h-5,True,min(q.pitch*1.1,h*.9),True,spec)
        if not f or f.size<10:continue
        alpha=Image.new('L',(w*3,h*3))
        face=lettering.face(f.size*3,spec)
        for n,line in enumerate(lines):
            left,top,right,bottom=face.getbbox(line)
            px=(w*3-right-left)//2
            py=round((h*3-bottom-top)/2+(n-(len(lines)-1)/2)*f.size*3*1.24)
            if px+left<0 or py+top<0 or px+right>w*3 or py+bottom>h*3:break
            ImageDraw.Draw(alpha).text((px,py),line,font=face,fill=255)
        else:
            glyph=np.zeros(shade.shape,np.uint8)
            glyph[y-c:b-c,x-a:r-a]=np.asarray(alpha.resize((w,h),Image.Resampling.LANCZOS))
            rim=max(1,round(f.size*.085))
            outline=cv.dilate(glyph,np.ones((2*rim+1,2*rim+1),np.uint8))
            tile=Image.fromarray(repaired)
            rect=(0,0,z-a,d-c)
            tile.paste((255,255,255),rect,Image.fromarray(outline))
            tile.paste(tuple(map(int,np.median(raw[ink>0],axis=0))),rect,Image.fromarray(glyph))
            mask=Image.fromarray(np.where(clean|(outline>0),255,0).astype('uint8'))
            patches[i]=((a,c,z,d),tile,mask,None,None)
    return patches

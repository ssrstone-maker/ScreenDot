"""Identify enclosed, matte dialogue interiors independently of OCR boxes."""
import cv2 as cv
import numpy as np
import re

def surfaces(pic):
    if min(pic.size)<140 or pic.width*pic.height>6800000:return
    rgb=np.asarray(pic)
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    # Ignore illuminated skin and fabric separated by weak gradients.
    candidates=((gray>201)&(rgb.min(2)>145)).astype('uint8')
    candidates=cv.morphologyEx(candidates,cv.MORPH_OPEN,np.ones((3,3),np.uint8))
    _,ids,stats,_=cv.connectedComponentsWithStats(candidates,connectivity=4)
    for j,(x,y,w,h,count) in enumerate(stats[1:].tolist(),1):
        if not (22<=w and 32<=h and .26<w/h<1.72 and count>.46*w*h
                and 1000<w*h<min(.32*ids.size,500000)):continue
        bg=ids[y:y+h,x:x+w]==j
        mask=cv.drawContours(np.zeros_like(bg,dtype='uint8'),cv.findContours(
            bg.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,1,-1)
        if not .49<mask.mean()<.927:continue
        area=rgb[y:y+h,x:x+w]
        color=np.median(area[bg],0)
        if (np.max(abs(area[bg]-color),1)<14).mean()<.86:continue
        ink=mask*(area.max(2)<162)
        # Antialiasing a dark stroke over tinted paper changes luminance.
        hue=area.astype(float)-color
        if ((np.ptp(hue,axis=2)>65)&(mask>0)).sum()>.008*count:continue
        a,b,u,v=cv.boundingRect(ink)
        if u<7 or v<19 or v<.35*h or u<.14*w or v<.55*u:continue
        n,z,boxes,_=cv.connectedComponentsWithStats(ink)
        real=boxes[1:][boxes[1:,4]>2]
        if len(real)<(3 if v>2*u or np.ptp(color)>23 else 5) or not .046<ink.sum()/(u*v)<.44 or max(real[:,4])>.68*ink.sum():continue
        if max(real[:,2])>.80*w or max(real[:,3])>.55*h:continue
        margin=cv.distanceTransform(cv.copyMakeBorder(mask,1,1,1,1,cv.BORDER_CONSTANT),cv.DIST_L2,3)[1:-1,1:-1]
        if (margin[ink>0]<min(4,.04*w)).mean()>.10:continue
        bounds=(x,y,x+w,y+h)
        box=x+a,y+b,x+a+u,y+b+v
        yield bounds,box,mask,ink,color

def gaps(pic,rows):
    # A missed reading may be next to valid text in the same white shape.
    for p,box,paper,ink,bg in surfaces(pic):
        x,y,r,b=p
        seen=np.zeros_like(ink)
        hits=[]
        for i,(q,src,lang) in enumerate(rows):
            l,t,u,d=q
            if l>=r or t>=b or u<=x or d<=y:continue
            cut=np.s_[max(0,t-y):d-y,max(0,l-x):u-x]
            if ink[cut].sum()>.035*ink.sum():
                if paper[cut].sum()<.37*(u-l)*(d-t) or lang!='일본어':break
                seen[cut]=1
                hits.append(i)
        else:
            fraction=(seen*ink).sum()/ink.sum()
            if fraction>.79:continue
            stats=cv.connectedComponentsWithStats(ink)[2][1:]
            real=stats[stats[:,4]>2]
            if max(real[:,4])>.41*real[:,4].sum():continue
            l,t,u,d=box
            if not hits and len(real)<10 and d-t<1.72*(u-l):continue
            if not hits and np.ptp(bg)>68:continue
            if 0<len(hits)<3 and any(len(rows[i][1])>=6 and (rows[i][0][3]-rows[i][0][1])>=.90*(d-t) for i in hits):continue
            yield p,box,paper,ink,bg,hits

def competing(pic,rows,progress,cancel):
    """Resolve competing full-box readings with an independent crop.

    Never fold two occurrences merely because they have identical text.
    Both readings must describe substantially the same pixels.
    """
    import poster_map as pm,coverage_log
    if not 2<=len(rows)<=128:return rows
    skip=set()
    probes=0
    for i,(q,s,lang) in enumerate(rows):
        x,y,r,b=q
        if (lang!='일본어' or i in skip or not 0<=x<r<=pic.width or not 0<=y<b<=pic.height
                or not 2<=len(pm.key(s))<=60):continue
        for j,(p,t,other) in enumerate(rows[:i]):
            if (j in skip or lang!=other or not 2<=len(pm.key(t))<=60
                    or pm.overlap(q,p)<.78*max(pm.area(q),pm.area(p))):continue
            a,c=pm.key(s),pm.key(t)
            if a==c:
                keep=j if pm.area(p)>=pm.area(q) else i
            else:
                if probes>=4 or cancel():return [row for k,row in enumerate(rows) if k not in skip]
                probes+=1
                rect=pm.union([p,q])
                reading=pm.key(pm.crop_read(pic,rect,progress))
                # If a large, loose crop includes artwork or the next caption,
                # also try the shared interior without suggesting either answer.
                if reading not in (a,c) and min(pm.dims(rect))>80 and probes<4 and not cancel():
                    inner=(max(p[0],q[0]),max(p[1],q[1]),min(p[2],q[2]),min(p[3],q[3]))
                    if pm.area(inner)<.96*pm.area(rect):
                        probes+=1
                        reading=pm.key(pm.crop_read(pic,inner,progress))
                if reading not in (a,c):
                    coverage_log.event('conflicting_readings',box=rect,readings=[t,s])
                    # Note is already supported by multiple page views. A
                    # competing single-line crop can split a decorated title
                    # into different characters. Keep both if there is any
                    # evidence of additional text, numbers or separate lines.
                    from page_evidence import Note
                    from ink_lines import InkLine
                    if (not (isinstance(p,Note) and isinstance(q,InkLine) or
                             isinstance(q,Note) and isinstance(p,InkLine))
                            or len(a)!=len(c) or len(a)<4
                            or not re.fullmatch('[ぁ-ヿ一-鿿々]+',a+c)
                            or (a[-2:]!=c[-2:] and a[:2]!=c[:2])
                            or abs(getattr(q if isinstance(q,InkLine) else p,'angle',0))>7):
                        continue
                    reading=a if isinstance(q,Note) else c
                keep=i if reading==a else j
            skip.add(i if keep==j else j)
            coverage_log.event('overlapping_readings',box=rows[keep][0],source=rows[keep][1],
                               alternate=rows[i if keep==j else j][1])
            if i in skip:break
    return [row for k,row in enumerate(rows) if k not in skip]

def independent_read(pic,box,bounds,paper,bg,items,proposed,cancel):
    """Cross-check a sparse balloon with the standalone manga reader."""
    import vision,poster_map as pm
    ocr=vision.BASE/'models/ocr'
    if not all((ocr/name).is_file() for name in
               ('encoder_model_quantized.onnx','decoder_model_quantized.onnx','vocab.txt')):return
    x,y,r,b=bounds
    l,t,u,d=box
    if len(items) in (1,2) or d-t<30 or u-l<23 or cancel():return
    variants=[]
    for amount in (.16,.045):
        if cancel():return
        pad=max(2,min(10,int(amount*min(u-l,d-t))))
        left,top,right,bottom=max(x,l-pad),max(y,t-pad),min(r,u+pad),min(b,d+pad)
        tile=np.asarray(pic.crop((left,top,right,bottom))).copy()
        tile[paper[top-y:bottom-y,left-x:right-x]==0]=np.uint8(bg)
        try:s=vision.vertical(tile)
        except (ValueError,OSError,RuntimeError,cv.error):return
        key=pm.key(s)
        if not 4<=len(key)<=70 or re.search(r'(.{1,3})\1{4}|[가-힣a-zA-Z]',s):return
        if not re.search('[ぁ-ヺ]',s):return
        variants.append(s)
    a,b=variants
    if pm.similarity(a,b)<.67:
        long,short=sorted([pm.key(a),pm.key(b)],key=len,reverse=True)
        if items or len(long)!=len(short)+1 or not any(
                long[:j]+long[j+1:]==short for j in range(len(long))):return
    if not items:
        # Completely new readings need support from the independent
        # page reader or a repeated, evenly spaced run of kana.
        if pm.similarity(a,proposed)>=.62:return a
        text=pm.key(a)
        half=len(text)//2
        if 3<=half<=8 and text[:half]==text[half:] and len(text)<=14:return a
        return
    def score(s):
        key=pm.key(s)
        return sum(len(z) for z in items if len(z)>1 and z in key)
    best=max(variants+[proposed],key=score)
    if best==proposed and max(pm.similarity(best,z) for z in variants)<.65:return
    if score(best)<max(4,.42*sum(map(len,items))):return
    if len(pm.key(best))<=max(map(len,items)):return
    # Resolve a single misread glyph only when an earlier column and an
    # independent crop both give the exact same contiguous word.
    for word in items:
        if len(word)<4 or word in best or not any(word in z for z in variants):continue
        matches=[i for i in range(len(best)-len(word)+1)
                 if sum(x!=y for x,y in zip(word,best[i:]))==1]
        if len(matches)==1:
            i=matches[0]
            best=best[:i]+word+best[i+len(word):]
    return best

def border_echo(pic,q,s,hits,rows):
    if len(s)<3:return False
    import poster_map as pm
    if not any(s==rows[j][1] and pm.overlap(q,rows[j][0])>0 for j in hits):return False
    area=np.asarray(pic.crop(q))
    marks=cv.connectedComponentsWithStats(np.uint8(area.max(2)<158))[2][1:]
    return len(marks)>0 and max(marks[:,2])<.21*area.shape[1] and max(marks[:,3])>=.93*area.shape[0]

def face_mark(pic,q):
    """Identify a lone forked stroke beneath two symmetrically outlined eyes."""
    x,y,r,b=q
    if not 11<=r-x<=45 or not .7<(b-y)/(r-x)<1.5:return False
    pad=round(1.7*(r-x))
    l=max(0,x-pad);t=max(0,y-pad)
    dark=np.uint8(np.asarray(pic.crop((l,t,min(pic.width,r+pad),b))).max(2)<158)
    _,_,st,_=cv.connectedComponentsWithStats(dark)
    parts=[(l+i,t+j,w,h) for i,j,w,h,n in st[1:].tolist() if n>8]
    mid=[z for z in parts if x<=z[0] and y<=z[1] and z[0]+z[2]<=r and z[1]+z[3]<=b]
    if len(mid)!=1:return False
    i,j,w,h=mid[0]
    if min(w,h)<7:return False
    for a,c,u,v in parts:
        if not i-2.4*w<a<i-w or not j-2*h<c<j-.75*h or not w<=u<2.6*w:continue
        for e,f,g,k in parts:
            if not i+w<=e<i+2*w or abs(c-f)>.25*h or abs(u-g)+abs(v-k)>.46*h:continue
            if abs(a+u+e-2*i-w)>.42*w:continue
            for xx,yy,ww,hh in [(a,c,u,v),(e,f,g,k)]:
                if not .12<dark[yy-t:yy-t+hh,xx-l:xx-l+ww].mean()<.45:break
            else:return True
    return False


def adjoining(pic,rows,cancel):
    """Confirm a trailing column with three reads before merging its text."""
    import poster_map as pm,coverage_log
    from print_gaps import confirm_kana
    from text_regions import Speech
    if not 2<=len(rows)<=35:return rows
    used=set();out=list(rows);probes=0
    for i,(q,s,lang) in enumerate(rows):
        x,y,r,b=q
        word=pm.key(s)
        if i in used or lang!='일본어' or not 5<=len(word)<=48 or b-y<1.2*(r-x):continue
        for j,(p,z,other) in enumerate(rows):
            if cancel() or probes>=5:break
            l,t,u,v=p
            part=pm.key(z)
            if (j in used or other!=lang or not 1<len(part)<len(word) or part not in word[-len(part)-2:]
                    or not 0<=x-u<.6*(u-l) or abs(t-y)>=.3*(v-t) or v-t<=1.6*(u-l)):continue
            rect=pm.union([q,p])
            if any(pm.overlap(rect,box) for k,(box,_,_) in enumerate(rows) if k not in (i,j)):continue
            raw=np.asarray(pic.crop(rect))
            if raw.shape[0]*raw.shape[1]>420000 or (raw.min(2)>220).mean()<.67:continue
            probes+=1
            head=pm.key(confirm_kana(np.asarray(pic.crop(q))))
            if not head or head==word or not word.startswith(head):continue
            tail=pm.key(confirm_kana(np.asarray(pic.crop(p))))
            if not tail.startswith(part) or head+tail!=word or cancel():continue
            if pm.key(confirm_kana(raw))!=word:continue
            ink=np.uint8(raw.max(2)<170)
            n,ids,st,_=cv.connectedComponentsWithStats(ink)
            remove=np.ones(n,np.uint8)
            remove[np.unique(np.r_[ids[0],ids[-1],ids[:,0],ids[:,-1]])]=0
            mask=remove[ids]
            if not .035<mask.mean()<.34 or mask.sum()<.91*ink.sum():continue
            box=Speech(rect,cv.dilate(mask,np.ones((3,3),np.uint8)),np.uint8(np.median(raw[ink==0],0)),u-l)
            out[i]=(box,s,lang)
            out[j]=None
            used.update([i,j])
            coverage_log.event('trailing_read',box=rect,source=s,original=z)
            break
    return [item for item in out if item]


def overshoot(pic,rows,cancel):
    """Check oversized vertical text boxes against the actual ink extent."""
    from text_regions import Speech
    from print_gaps import confirm_kana
    import poster_map as pm,coverage_log
    if not 2<=len(rows)<=28 or max(pic.size)>1800:return rows
    out=list(rows);used=set()
    for p,box,paper,ink,bg in surfaces(pic):
        if cancel():break
        x,y,r,b=p
        l,t,u,v=box
        if not 11<u-l<v-t or v-t<50:continue
        hits=[i for i,(q,s,lang) in enumerate(rows) if pm.overlap(box,q)>.22*pm.area(q)]
        if len(hits) not in (1,2) or used.intersection(hits):continue
        if any(rows[i][2]!='일본어' or not 2<=len(rows[i][1])<=8 for i in hits):continue
        full=pm.union([rows[i][0] for i in hits])
        if pm.area(full)<1.7*pm.area(box) or full[3]-full[1]<=full[2]-full[0]:continue
        if pm.overlap(full,box)<.96*pm.area(box):continue
        if any(i not in hits and pm.overlap(q,full) for i,(q,s,lang) in enumerate(rows)):continue
        if len(hits)==2 and not pm.overlap(rows[hits[0]][0],rows[hits[1]][0]):continue
        words=[pm.key(rows[i][1]) for i in hits]
        trial=confirm_kana(np.asarray(pic.crop(full)))
        if len(hits)==1 and pm.key(trial)==words[0]:continue
        def trimmed(d):
            return confirm_kana(np.asarray(pic.crop((l-d,t-d,u+d,v+d))))
        s=trimmed(1)
        if len(hits)==1:
            if (not 4<=len(pm.key(s))<=9 or s!=trimmed(3) or s!=trimmed(5)
                    or pm.similarity(s,trial)<.7 or not re.fullmatch('[ぁ-ヺー！!？?]+',s)):continue
        else:
            if not 5<=len(pm.key(trial))<=16 or not all(pm.JP.search(z) for z in words):continue
            if not any(len(word)>=3 and word in pm.key(trial) for word in words):continue
            if pm.similarity(trial,s)<.6 or len(pm.key(trial))<sum(map(len,words)):continue
            s=trial
        q=l-1,t-1,u+1,v+1
        if not (x<=l-1 and y<=t-1 and r>=u+1 and b>=v+1):continue
        local=cv.dilate(ink,np.ones((3,3),np.uint8))&paper
        new=Speech(q,local[t-y-1:v-y+1,l-x-1:u-x+1].copy(),np.uint8(bg),min(u-l,round((v-t)/len(s))))
        new.interior=p
        out[hits[0]]=(new,s,'일본어')
        for i in hits[1:]:out[i]=None
        used.update(hits)
        coverage_log.event('ink_extent',box=q,source=s,original=words)
    return [z for z in out if z]


def reconcile(pic,rows,progress,cancel):
    import local_engine,poster_map,coverage_log
    from text_regions import Speech
    if not rows or not local_engine.pen_available():return rows
    rows=competing(pic,rows,progress,cancel)
    rows=adjoining(pic,rows,cancel)
    # The press renderer owns all the layout constraints on a print page.
    if all(isinstance(q,poster_map.PrintBox) for q,_,_ in rows) and len(rows)>6:return rows
    if len(rows)>65 or max(pic.size)>4100:return rows
    rows=overshoot(pic,rows,cancel)
    import itertools
    add=[];skip=set()
    for p,box,paper,ink,bg,hits in itertools.islice(gaps(pic,rows),8):
        if cancel():return rows
        if skip.intersection(hits):continue
        # Crop to interior content. Never send page data over the network.
        x,y,r,b=p
        l,t,u,d=box
        pad=max(2,min(10,round(min(u-l,d-t)*.09)))
        q=max(x,l-pad),max(y,t-pad),min(r,u+pad),min(b,d+pad)
        crop=np.asarray(pic.crop(q)).copy()
        patch=np.s_[q[1]-y:q[3]-y,q[0]-x:q[2]-x]
        crop[paper[patch]==0]=np.uint8(bg)
        from PIL import Image
        progress('말풍선 안의 원문을 다시 확인하는 중…')
        s=poster_map.crop_read(Image.fromarray(crop),(0,0,crop.shape[1],crop.shape[0]),progress)
        words=[poster_map.key(rows[i][1]) for i in hits]
        alternative=independent_read(pic,box,p,paper,bg,words,s,cancel) if not hits or len(hits)>=3 else None
        if alternative:s=alternative
        src=poster_map.key(s)
        if (not re.search('[ぁ-ヺ一-鿿]',s) or not 2<=len(src)<=70
                or re.search('[가-힣]|[a-zA-Z]{5}|[{}]|(.{1,4})\\1{4}',s)):continue
        if (not hits and len(src)<3 and d-t<1.6*(u-l)) or len(src)>1.5*cv.connectedComponents(ink)[0]:continue
        if hits:
            words=[poster_map.key(rows[i][1]) for i in hits]
            if max(map(len,words))>=len(src):continue
            if not any(len(z)>1 and z in src for z in words):continue
            if not alternative and any(len(z)>=3 and z not in src for z in words):continue
        echoes=[i for i,(a,z,_) in enumerate(rows) if i not in hits and border_echo(pic,a,z,hits,rows)]
        if any(i not in hits and i not in echoes and poster_map.overlap(q,a)>.22*min(poster_map.area(a),poster_map.area(q))
               for i,(a,_,_) in enumerate(rows)):continue
        pitch=max(7,min(u-l,d-t,round(np.sqrt((u-l)*(d-t)/len(src)))))
        mask=cv.dilate(ink,np.ones((3,3),np.uint8))&paper
        a=Speech(q,mask[patch].copy(),np.uint8(bg),pitch)
        a.interior=p
        add.append((a,s,'일본어'))
        skip.update(hits)
        for i in echoes:
            coverage_log.event('border_echo',box=rows[i][0],source=rows[i][1])
            skip.add(i)
        coverage_log.event('interior_read',box=q,replaced=hits,source=s)
    if not add:return rows
    for i,(q,s,lang) in enumerate(rows):
        if i in skip or lang!='일본어':continue
        if len(s)==1 and face_mark(pic,q):
            coverage_log.event('face_detail',box=q,source=s)
            skip.add(i)
    return [z for i,z in enumerate(rows) if i not in skip]+add

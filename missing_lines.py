"""Recheck text strokes beyond the page detector. No crop templates or dictionaries."""
import cv2 as cv
import numpy as np
import re
from PIL import Image
import poster_map as pm

def display_glyphs(pic,known,cancel):
    """Rescue isolated display type even when no line detector proposed a box."""
    import vision,print_gaps
    w,h=pic.size
    if min(w,h)<220 or w*h>12000000:return
    rgb=np.asarray(pic)
    floor=max(36,int(.073*min(w,h)))
    radius=max(2,round(floor*.06))
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(radius,radius))
    taken=list(known)
    for bright in (True,False):
        if cancel():return
        plane=rgb.min(2) if bright else 255-rgb.max(2)
        mask=cv.morphologyEx(np.uint8(plane>167),cv.MORPH_OPEN,kernel)
        _,_,stats,_=cv.connectedComponentsWithStats(mask)
        for x,y,u,v,count in stats[1:].tolist():
            if cancel():return
            if (min(u,v)<floor or not .69<u/v<1.38 or not .23<count/(u*v)<.8
                    or u*v>.25*w*h):continue
            q=(x,y,x+u,y+v)
            # A superimposed horizontal credit may cover the top edge of a
            # glyph. Keep that credit intact and crop only after recognition.
            if any(pm.overlap(q,z)>.105*min(pm.area(q),pm.area(z)) and
                   not (z[2]-z[0]>3*(z[3]-z[1]) and
                        (z[3]<=y+.12*v or z[1]>=y+.88*v)) for z in taken):continue
            tile=plane[y:y+v,x:x+u]
            fg=tile[tile>167]
            if (np.percentile(fg,90)-np.percentile(fg,10)>37 or (tile<90).mean()<.19
                    or np.count_nonzero(np.diff((tile>167).astype(int),axis=1))/v<3.4):continue
            p=max(2,round(min(u,v)*.026))
            box=(max(0,x-p),max(0,y-p),min(w,x+u+p),min(h,y+v+p))
            raw=np.asarray(pic.crop(box))
            binary=cv.cvtColor(np.uint8(tile<=167)*255,cv.COLOR_GRAY2RGB)
            margin=max(3,round(.09*min(u,v)))
            text=''
            for crop in (binary,raw):
                pad=cv.copyMakeBorder(crop,margin,margin,margin,margin,cv.BORDER_REPLICATE)
                pair=[vision.read(pad,engine) for engine in ('japan',print_gaps.READER)]
                s=pair[0][0].strip()
                if (not re.fullmatch('[一-鿿]',s) or (text and s!=text)
                        or any(other.strip()!=s or conf<.91 for other,conf in pair)):break
                text=s
            else:
                l,t,r,b=box
                for z in taken:
                    if not pm.overlap(box,z):continue
                    if z[2]<=x+.055*u:l=max(l,z[2])
                    elif z[0]>=x+.945*u:r=min(r,z[0])
                    elif z[3]<=y+.12*v:t=max(t,z[3])
                    elif z[1]>=y+.88*v:b=min(b,z[1])
                box=l,t,r,b
                if any(pm.overlap(box,z)>.14*min(pm.area(box),pm.area(z)) for z in taken):continue
                taken.append(box)
                confirmed=pm.PrintBox(box)
                confirmed.bright_glyph=bright
                yield confirmed,text

def components(pic,known,cancel):
    """Group repeated ink on plain paper at several pitches, independent of OCR boxes."""
    w,h=pic.size
    if w*h>12000000 or min(w,h)<100:return
    rgb=np.asarray(pic)
    dark=rgb.max(2)<108
    chroma=np.ptp(rgb,2)
    color=(chroma>108)&(rgb.min(2)<124)
    # Keep the margins of existing boxes, where another line can start.
    for x,y,r,b in known:
        p=max(1,min(r-x,b-y)//5)
        dark[max(y+p,0):b-p,max(x+p,0):r-p]=False
        color[max(y+p,0):b-p,max(x+p,0):r-p]=False
    seen=[]
    for mask in (dark,color):
        if not 60<=np.count_nonzero(mask)<=.52*w*h:continue
        for pitch in (10,18,31,53,87):
            if cancel():return
            if pitch>min(w,h)*.22:break
            kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(round(.42*pitch)|1,round(.24*pitch)|1))
            blobs=cv.dilate(mask.astype('uint8'),kernel)
            for loop in cv.findContours(blobs,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
                x,y,u,v=cv.boundingRect(loop)
                if not (1.82*pitch<u<23*pitch and .69*pitch<v<4*pitch):continue
                if any(pm.overlap((x,y,x+u,y+v),q)>.40*u*v for q in known):continue
                group=cv.drawContours(np.zeros((v,u),np.uint8),[loop],-1,1,-1,offset=(-x,-y))
                ys,xs=np.where(mask[y:y+v,x:x+u]&group)
                if len(xs)<.055*u*v:continue
                pts=np.float32(np.stack([xs+x,ys+y],1))
                center,(a,b),angle=cv.minAreaRect(pts)
                if b>a:angle-=90;a,b=b,a
                if not (abs(angle)<28 and .53*pitch<b<1.64*pitch and 2.25*b<a<22*b):continue
                if not .11<len(xs)/(a*b)<.67:continue
                # The margin must be mostly blank, with no neighbouring photograph.
                bg=rgb[y:y+v,x:x+u]
                if (bg.min(2)>205).mean()<.48:continue
                rect=(int(xs.min())+x,int(ys.min())+y,int(xs.max())+x+1,int(ys.max())+y+1)
                if any(pm.overlap(p,rect)>.87*max(pm.area(p),pm.area(rect)) for p in seen):continue
                seen.append(rect)
                yield rect,center,a+1,b+1,angle,mask is color

def strip(rgb,rect,matrix,size,pad,angle,colored):
    from ink_lines import InkLine
    x,y,r,b=rect
    x,y,r,b=max(0,x-3),max(0,y-3),min(rgb.shape[1],r+3),min(rgb.shape[0],b+3)
    q=InkLine((x,y,r,b))
    region=rgb[y:b,x:r]
    high=region.max(2)
    low=region.min(2)
    q.paper=low>=198
    q.matrix=matrix.copy()
    q.matrix[:,2]+=matrix[:,:2]@[x,y]-np.array([pad,pad])
    q.size=size[0]-2*pad,size[1]-2*pad
    yy,xx=np.indices(high.shape)
    u,v=q.matrix@np.vstack((xx.ravel(),yy.ravel(),np.ones(high.size)))
    inner=((u>=-1)&(v>=-1)&(u<=q.size[0])&(v<=q.size[1])).reshape(high.shape)
    core=(high-low>76)&(low<160) if colored else high<156
    if not .09<(core&inner).sum()/max(1,inner.sum())<.65:return
    if q.paper[inner].mean()<.33:return
    q.mask=np.uint8(core&inner)
    q.dark=False
    q.angle=angle
    q.group=tuple(q)
    return q

def lines(pic,known,cancel,progress=None,siblings=None):
    import print_gaps,coverage_log,vision
    rgb=np.asarray(pic)
    taken=list(known)
    proposals=components(pic,known if siblings is None else [],cancel)
    if siblings is not None:
        slopes,rows=siblings
        # Tighten loose boxes first. Otherwise their empty corners block the
        # shorter, often differently coloured text immediately beside them.
        proposals=sorted(proposals,key=lambda v:not any(pm.overlap(v[0],q)>.58*pm.area(v[0])
                          for q in known if not getattr(q,'parallel_read',False)))
    for rect,center,w,h,angle,colored in proposals:
        if cancel():return
        owned=[q for q in taken if pm.overlap(rect,q)>.58*pm.area(rect)]
        if siblings is None:
            if owned:continue
        else:
            owned=[q for q in owned if not getattr(q,'parallel_read',False)]
            if (len(owned)>1
                    or not any(abs(angle-q.angle)<3 and .32*h<q.size[1]<3*h and
                               abs(q[1]-rect[1])<9*h and abs(q[0]-rect[0])<14*h for q in slopes)):continue
        m=cv.getRotationMatrix2D(center,angle,1)
        pad=max(2,round(h*.14))
        size=(round(w)+2*pad,round(h)+2*pad)
        m[:,2]+=(np.array(size)-1)/2-np.array(center)
        im=cv.warpAffine(rgb,m,size,flags=cv.INTER_CUBIC,borderValue=(255,255,255))
        if (im.min(2)>190).mean()<.42:continue
        text=agree(im,w/h,print_gaps.READER,cancel,progress)
        if owned:
            prior=next((s for q,s,lang in rows if q is owned[0] and lang=='일본어'),None)
            if not prior or not .36*pm.area(owned[0])<pm.area(rect)<1.3*pm.area(owned[0]):continue
            if pm.key(prior)!=pm.key(text or ''):
                s,p=vision.read(im,'japan')
                if p<.94 or pm.key(s)!=pm.key(prior):continue
            text=prior
        if not text:continue
        coverage_log.add('parallel_read',rect,text)
        box=strip(rgb,rect,m,size,pad,angle,colored)
        if box is None:continue
        x,y,r,b=box
        overlap=np.zeros_like(box.mask)
        for q in taken:
            if owned and q is owned[0]:continue
            l,t,u,v=q
            if pm.overlap(box,(l,t,u,v)):
                if getattr(q,'ink_line',False):
                    overlap[max(0,t-y):v-y,max(0,l-x):u-x]|=q.mask[max(0,y-t):b-t,max(0,x-l):r-l]
                else:
                    p=min(u-l,v-t)//9
                    if min(b,v-p)>max(y,t+p) and min(r,u-p)>max(x,l+p):
                        overlap[max(0,t+p-y):v-p-y,max(0,l+p-x):u-p-x]=1
        if (overlap&box.mask).sum()>.12*box.mask.sum():continue
        box.parallel_read=True
        if owned:
            box.replaces=owned[0]
            taken=[q for q in taken if q is not owned[0]]
        taken.append(box)
        yield box,text

def reconcile(pic,rows,cancel,progress):
    import coverage_log
    out=list(rows)
    initial=list(lines(pic,[q for q,_,_ in rows],cancel,progress))
    for q,s in initial:
        coverage_log.event('separate_ink',box=tuple(q),source=s)
        out.append((q,s,'일본어'))
    slopes=[q for q,s in initial if abs(q.angle)>4]
    if len(slopes)<2 or cancel():return out
    for q,s in lines(pic,[b for b,_,_ in out],cancel,progress,(slopes,rows)):
        original=getattr(q,'replaces',None)
        if original is not None:
            i=next((i for i,(b,_,_) in enumerate(out) if b is original),None)
            if i is None:continue
            out[i]=(q,s,'일본어')
            del q.replaces
        else:out.append((q,s,'일본어'))
        coverage_log.event('shared_slope',box=tuple(q),source=s)
    return out

def agree(im,ratio,reader,cancel,progress=None):
    import vision
    votes={}
    for view in range(2):
        if cancel():return
        if view:
            if not votes:return
            # Lighten paper, isolate ink regardless of hue and enlarge small type.
            gray=im.min(2)
            im=cv.cvtColor(cv.resize(gray,None,fx=2,fy=2,interpolation=cv.INTER_CUBIC),cv.COLOR_GRAY2RGB)
        for engine in ('japan',reader):
            s,c=vision.read(im,engine)
            if engine=='japan' and not pm.JP.search(s) and c>.85:break
            k=pm.key(s)
            if (c<.65 or (len(pm.JP.findall(s))<2 and not re.fullmatch('[ぁ-ゖ][A-Za-z0-9]{2,}',k))
                    or not .53*ratio<=len(k)<=1.72*ratio
                    or re.search(r'([^\d])\1{3}|[가-힣]',s)):continue
            pair=votes.setdefault(k,{})
            pair[engine]=max(pair.get(engine,(0,'')),(c,s))
            if len(pair)==2 and min(pair.values())[0]>=.75 and max(pair.values())[0]>=.90:
                return max(pair.values())[1]
    if votes and getattr(progress,'precise',False) and not cancel():
        candidates=set(engine for group in votes.values() for engine in group)
        if len(candidates)<2:return
        crop=Image.fromarray(im)
        text=pm.crop_read(crop,(0,0,*crop.size),progress)
        k=pm.key(text)
        if k in votes and max(votes[k].values())[0]>.78:return text
        if (len(k)>=3 and pm.JP.search(text) and not re.search('[가-힣]',text)
                and any(pm.similarity(alt,k)>.68 for alt in votes) and not cancel()):
            extra=Image.fromarray(cv.copyMakeBorder(im,3,3,4,4,cv.BORDER_CONSTANT,value=(255,255,255)))
            if pm.key(pm.crop_read(extra,(0,0,*extra.size),progress))==k:return text

def draw(pic,out,box,text):
    """Mask old ink on the actual rotated strip, never its axis-aligned corners."""
    import api_typeset as ts
    from PIL import ImageDraw
    raw=np.asarray(pic.crop(box).convert('RGB'))
    ink=box.mask>0
    if not ink.any() or not box.paper.any():return False
    h,w=ink.shape
    paper=np.median(raw[box.paper],axis=0)
    fg=raw[ink]
    strength=np.abs(fg-paper).max(1)
    color=tuple(map(int,np.median(fg[strength>=np.percentile(strength,60)],axis=0)))
    width,height=box.size
    if min(width,height)<4 or not text.strip():return False
    # Keep one baseline. The line may lie in the empty corners of a neighbour.
    font=ts.face(min(480,max(48,height*4)),True)
    value=' '.join(text.split())
    x,y,r,b=font.getbbox(value)
    if r<=x or b<=y or (r-x)*(b-y)>16000000:return False
    alpha=Image.new('L',(r-x,b-y))
    ImageDraw.Draw(alpha).text((-x,-y),value,font=font,fill=255)
    extent=alpha.getbbox()
    if not extent:return False
    alpha=alpha.crop(extent)
    tw=min(max(1,width-3),max(1,round(alpha.width*height/alpha.height)))
    th=min(max(1,height-1),max(1,round(tw*alpha.height/alpha.width*1.18)))
    glyph=Image.new('L',box.size)
    glyph.paste(alpha.resize((tw,th),Image.Resampling.LANCZOS),((width-tw)//2,(height-th)//2))
    a=cv.warpAffine(np.asarray(glyph),box.matrix,(w,h),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR)
    if not np.any(a):return False
    base=out.crop(box).convert('RGB')
    clear=cv.dilate(box.mask,np.ones((3,3),np.uint8))>0
    adjacent=(np.ptp(raw,2)>28) if np.ptp(color)>55 else (np.ptp(raw,2)<50)
    clear&=ink|box.paper|adjacent
    base.paste(tuple(map(int,paper)),mask=Image.fromarray(np.uint8(clear)*255))
    base.paste(color,mask=Image.fromarray(a))
    out.paste(base,box[:2])
    return True

def column_groups(pic,detected):
    rgb=np.asarray(pic);h,w=rgb.shape[:2]
    for light in (False,True):
        if light:
            mask=np.uint8(rgb.min(2)>190)
            cs=cv.connectedComponentsWithStats(cv.dilate(mask,np.ones((6,1),np.uint8)))[2]
            cells=[(x,y+2,x+u,y+v-2) for x,y,u,v,a in cs.tolist() if 4<=u<=16 and v>=2.3*u and a/(u*v)>.42]
        else:
            cells=[q for q in detected if 6<=q[2]-q[0]<=18 and 2*q[2]-2*q[0]<=q[3]-q[1]<=14*(q[2]-q[0])]
        if not 7<=len(cells)<=400:continue
        seen=[]
        for x,y,r,b in sorted(cells,key=lambda q:-pm.area(q)):
            if any(pm.overlap((x,y,r,b),z) for z in seen):continue
            unit=r-x
            group=sorted([q for q in cells if .58*unit<q[2]-q[0]<1.6*unit and abs(q[3]-b)<(1 if light else 2.2)*unit and abs(q[0]-x)<36*unit and not any(pm.overlap(q,z) for z in seen)])
            if len(group)<7:continue
            if light:
                group=[(max(0,l-2),max(0,t-2),min(w,u+2),min(h,d+2)) for l,t,u,d in group]
            else:
                tile=rgb[min(z[1] for z in group):max(z[3] for z in group),group[0][0]:group[-1][2]]
                if (tile.min(2)>180).mean()<.5:continue
                centers=[(l+u)//2 for l,t,u,d in group]
                group=[(max(l,(l+u+2*centers[i-1])//4 if i else 0),t,min(u,(l+u+2*centers[i+1])//4 if i<len(group)-1 else w),d) for i,(l,t,u,d) in enumerate(group)]
            group=[q for q in group if q[2]-q[0]>=6 and q[3]-q[1]>=1.75*(q[2]-q[0])]
            if len(group)<6:continue
            if light and np.median(np.diff([q[0] for q in group]))>5*unit:continue
            seen.extend(group)
            yield light,group

def read_columns(pic,known,detected,progress,cancel):
    """Look for closely spaced narrow columns with staggered baselines."""
    import credit_grid,coverage_log
    if not getattr(progress,'precise',False) or cancel():return
    for light,group in column_groups(pic,detected):
        if cancel():return
        def owned(q):
            return any(pm.overlap(q,a)>.13*min(pm.area(q),pm.area(a)) for a in known)
        todo=[q for q in group if not owned(q)]
        if len(todo)<4:continue
        progress('작은 세로 명단을 묶어서 두 번 대조 중…')
        for start in range(0,len(group),10):
            if cancel():return
            batch=group[start:start+10]
            if len(batch)<3 or all(owned(q) for q in batch):continue
            first=credit_grid.montage(pic,batch,progress)
            if cancel():return
            # Separate letters with different margins, retaining colour and
            # adjacent columns as context rather than decoding isolated names.
            alt=[(max(0,l-1),max(0,t-1),min(pic.width,r+1),min(pic.height,b+1)) for l,t,r,b in batch]
            second=dict(credit_grid.montage(pic,alt,progress))
            for q,s in first:
                if owned(q):continue
                k=pm.key(s)
                if (len(k)<2 or re.search('[가-힣]|(.)\\1{3}',s)
                        or not .45*(q[3]-q[1])<=len(k)*(q[2]-q[0])<=2*(q[3]-q[1])):continue
                coverage_log.add('credit_retry',q,s,reason='세로 명단 교차 판독')
                if k!=pm.key(second.get(alt[batch.index(q)],'')):continue
                if sum(pm.key(t)==k for _,t in first)>1:continue
                box=pm.PrintBox(q)
                box.credit=True
                box.narrow_stock=not light
                known.append(box)
                yield box,s
        if cancel():return

def column_patch(pic,q,text):
    """Confine upright replacement to a single narrow column on pale stock."""
    import api_typeset
    from PIL import ImageDraw
    raw=np.asarray(pic.crop(q).convert('RGB'))
    h,w=raw.shape[:2]
    paper=np.percentile(raw.reshape(-1,3),86,axis=0)
    delta=np.linalg.norm(raw-paper,axis=2)
    if paper.min()<172 or (delta<34).mean()<.22 or (delta>68).sum()<h*.45:return
    core=raw[delta>=max(64,np.percentile(delta,88))]
    if not len(core):return
    ink=np.median(core,axis=0)
    if np.linalg.norm(ink-paper)<74:return
    word=''.join(text.split())
    if not word or h<4*len(word):return
    font=api_typeset.face(56,True)
    alpha=Image.new('L',(w,h))
    for i,letter in enumerate(word):
        y=round(i*h/len(word))
        b=round((i+1)*h/len(word))
        a,t,r,d=font.getbbox(letter)
        if r<=a or d<=t:return
        glyph=Image.new('L',(r-a,d-t))
        ImageDraw.Draw(glyph).text((-a,-t),letter,font=font,fill=255)
        size=min(w-1,max(4,round((b-y)*1.1)))
        height=min(b-y-1,round(size*(d-t)/(r-a)))
        alpha.paste(glyph.resize((size,max(1,height)),Image.Resampling.LANCZOS),
                    ((w-size)//2,(y+b-max(1,height))//2))
    # Small type was antialiased into the surrounding paper. Preserve hue,
    # extrapolating the dense centre slightly to keep the new strokes legible.
    color=tuple(np.clip(paper+1.28*(ink-paper),0,255).astype(int).tolist())
    layer=Image.new('RGBA',(w,h),color+(255,))
    layer.putalpha(alpha)
    return np.uint8(delta>27),layer

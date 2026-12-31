"""Plan erasure from source pixels first, then typeset Korean on the cleaned page."""
import math
import re
import lettering
import surface
import print_layout
import optical_type
import print_runs
import print_overlap
import display_type
import print_surface
import mark_layout
import dialogue_ink

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
from text_regions import Speech, backdrop, distance, expand


def font(n,bold,spec=None):
    return lettering.face(n,spec or lettering.choose(lettering.SANS,700 if bold else 400,''))


def _wrap(text,f,width,split):
    words = text.split()
    fit = lambda s: f.getlength(s)<=width
    # Do not force Korean words down a single character column just because
    # the original language was set vertically.
    if not split and any(not fit(s) for s in words):
        return []
    lines = []
    line = ''
    for word in words:
        trial = (line+' '+word).strip()
        if fit(trial):
            line = trial
            continue
        if line:
            lines.append(line)
        line = word
        if split and not fit(word):
            line = ''
            for c in word:
                if line and not fit(line+c):
                    lines.append(line)
                    line = ''
                line += c
    if line:
        lines.append(line)
    # Keep auxiliary verbs together when there is space on the last line.
    if len(lines)>1 and ' ' in lines[-2]:
        prev,tail = lines[-2].rsplit(' ',1)
        trial = tail+' '+lines[-1]
        if fit(trial) and (lines[-1].startswith(('주세','줘','드리','싶','있어','있습')) or
                           abs(f.getlength(trial)-f.getlength(prev)) <
                           abs(f.getlength(lines[-1])-f.getlength(lines[-2]))):
            lines[-2:] = [prev,trial]
    return lines


def layout(text,w,h,bold,cap=120,speech=False,spec=None):
    max_size = min(int(cap),math.floor(h*.87),max(1,w))
    leading = 1.24 if speech else 1.14
    # Prefer whole words; permit a break inside a very long word if the
    # alternative would shrink all other words to unreadable sizes.
    best = None
    for split in (False,True):
        low,high = 4,max_size
        while low<=high:
            size = (low+high)//2
            f = font(size,bold,spec)
            lines = _wrap(text,f,w,split)
            if (lines and (len(lines)-1)*size*leading+size*1.06<=h
                    and all(f.getlength(s)<=w for s in lines)):
                score = size * (.73 if split else 1)
                orphan=len(lines)>1 and any(re.fullmatch(r'[!?！？.,…~]+',s) for s in lines)
                if orphan:score *= .42
                if split and speech and len(text.split())>1 and any(s not in text.split() for s in lines) and len(text)<=9:
                    score *= .75
                if split and any(len(re.sub(r'\W','',s))==1 for s in lines):
                    score *= .87
                if best is None or score>best[0]:
                    best = score,f,lines
                # Bare punctuation indicates the final syllable and its marks
                # no longer fit together. Try a smaller face before accepting it.
                if orphan:high=size-1
                else:low=size+1
            else:
                high=size-1
        if best and best[0]>=.75*max_size:
            break
    return best[1:] if best else (None,[])


def _line_pixels(crop,bg):
    h,w = crop.shape[:2]
    diff = distance(crop,bg)
    peak = np.percentile(diff,97)
    ink = (diff>=max(15,peak*.27)).astype(np.uint8)
    n,labels,stats,_ = cv.connectedComponentsWithStats(ink)
    keep = np.ones(n,np.uint8)
    keep[0] = 0
    for i,(a,c,u,v,_) in enumerate(stats[1:].tolist(),1):
        # Horizontal separators, vertical box borders, icons cut off by the
        # crop edge and adjacent text are not part of this line.
        if ((u>=w*.87 and u>v*4) or (v>=h*.94 and v>u*4) or
            (v<h*.25 and (c+v<=h*.15 or c>=h*.85)) or
            (u<w*.1 and (a+u<=min(w*.035,h*.15) or a>=w-min(w*.035,h*.15)))):
            keep[i] = 0
    core = keep[labels]
    if not core.any():
        return core
    size = min(3,max(1,round(min(h,w)*.036)))
    mask = cv.dilate(core,np.ones((size*2+1,)*2,np.uint8))
    # Do not let dilation spill into a nearby protected line.
    mask[(ink>0)&(core==0)] = 0
    return mask


def _emphasis(crop,mask,bg,source,target):
    """Recover a coloured number/percentage inside otherwise neutral type."""
    tokens=re.findall(r'\d+(?:[.,]\d+)?[%％]?',source)
    if len(tokens)!=1 or len(source)<6 or np.ptp(bg)>25:
        return
    token=tokens[0].replace('％','%')
    if token not in target:
        return
    vivid=(np.ptp(crop,axis=2)>80)&(mask>0)
    if not .06<vivid.sum()/max(1,mask.sum())<.6:
        return
    l,_,width,_=cv.boundingRect(vivid.astype(np.uint8))
    mid=(source.index(tokens[0])+.5*len(token))/len(source)*crop.shape[1]
    if l<=mid<=l+width:
        return token,tuple(map(int,np.median(crop[vivid],axis=0)))


def _space(src,box,bg,occupied,ratio=.11,relax=False):
    x,y,r,b = box
    h = b-y
    p = box.pitch
    # Reserve the middle of the balloon. Measure usable, continuous empty
    # space outwards to avoid crossing an outline or another caption.
    growth = round(min(max(23,1.65*p),h*.53) if p<=30 and h<150 else min(p*1.65,h*.48))
    if r-x>2.1*p:
        growth=min(growth,round(.88*p))
    margin = max(2,round(p*.15))
    left,right = max(0,x-growth-margin),min(src.shape[1],r+growth+margin)
    t,d = y+int(h*ratio),b-int(h*ratio)
    for l,u,z,v in occupied:
        if v<=t or u>=d:
            continue
        if z<=x:
            left=max(left,(x+z)//2)
        if l>=r:
            right=min(right,(l+r)//2)
    def available(strip):
        if not strip.size:
            return 0
        # Compare with the nearest background along each scan line so that
        # a vertical colour gradient alone does not close off a speech bubble.
        ref=strip[:,:1].astype('int16')
        edges=(abs(strip.astype('int16')-ref).max(2)>23)|(distance(strip,bg)>42)
        marks = np.flatnonzero(edges.any(axis=0))
        return max(0,(int(marks[0]) if len(marks) else strip.shape[1])-margin)
    dl=available(src[t:d,left:x][:,::-1].copy())
    dr=available(src[t:d,r:right])
    # Center on the source, with a limited shift for narrow cropped bubbles.
    shift=max(5,int((1.05 if relax else .6)*p))
    dl,dr = min(dl,dr+shift),min(dr,dl+shift)
    return x-dl,t,r+dr,d


def _prepare(src,box,styled,siblings):
    x,y,r,b=box
    crop=src[y:b,x:r]
    if not crop.size:
        return
    speech=isinstance(box,Speech)
    if speech:
        mask,bg=box.mask,box.bg
        drawbox=_space(src,box,bg,siblings)
    elif getattr(box,'handwritten',False):
        mask,bg,drawbox=box.mask,box.bg,box.drawbox
    else:
        bg=backdrop(crop)
        mask=surface.isolate(crop,bg,_line_pixels(crop,bg))
        drawbox=box
    diff=distance(crop,bg)
    if type(box)==tuple and diff.max()<32:
        import region_recovery
        recovered=region_recovery.faint(crop,bg,diff,box)
        if recovered:return recovered
    if not mask.any():
        return
    peak=np.percentile(diff[mask>0],88)
    if peak<13:
        return
    foreground=crop[(mask>0)&(diff>=peak*.84)]
    fg=np.median(foreground,axis=0)
    remaining=diff[mask==0]
    flat=not remaining.size or np.mean(remaining<14)>.93
    if speech:
        cap=round(box.pitch*.76)
        bold=np.mean(diff>peak*.48)>.14
    else:
        _,_,_,ink_h=cv.boundingRect(mask)
        cap=max(8,round(ink_h*1.09))
        bold=np.mean(diff>peak*.48)>.18
    # Luminance alone loses pale and saturated lettering. Both modes use
    # the ink core; only fall back when different colours cancel in the median.
    if np.max(np.abs(fg-bg))<12:
        fg=foreground[np.argmax(np.max(np.abs(foreground.astype(float)-bg),axis=1))]
    return (drawbox,bg,mask,tuple(map(int,fg)),bold,cap,flat)


def _letterband(text,spec,ink,box,scale,align='center',run_height=None,available=None):
    """Fit a single printed line by its optical bounds, not font line metrics."""
    x,y,w,h=cv.boundingRect(ink)
    if h<8 or w<1.75*h or len(text)>190:return
    n=max(40,min(h*scale*2,240))
    f=lettering.face(n,spec)
    left,top,right,bottom=f.getbbox(text)
    if right-left>16000 or right<=left or bottom<=top:return
    glyph=Image.new('L',(right-left+8,bottom-top+8))
    ImageDraw.Draw(glyph).text((4-left,4-top),text,font=f,fill=255)
    bounds=glyph.getbbox()
    if not bounds:return
    glyph=glyph.crop(bounds)
    aspect=glyph.width/glyph.height
    size=run_height or h
    if available and aspect*size*.86>w:
        expanded=min(available,round(aspect*size*.86))
        if align=='right':x-=expanded-w
        w=expanded
    if aspect*size>w*1.5:return
    glyph=optical_type.fit(glyph,w,size,scale,1.045 if run_height else 1.10)
    target_w,target_h=glyph.size
    anchor={'left':0,'center':.5,'right':1}[align]
    pos=(round((box[0]+x)*scale+(w*scale-target_w)*anchor),round((box[1]+y+h/2)*scale-target_h/2))
    return glyph,pos


def _symbols(tile,line,face,missing,fg,cy):
    """Insert missing math or punctuation from a fallback face at optical height."""
    from itertools import groupby
    pieces=[]
    h=max(1,face.getbbox('한')[3]-face.getbbox('한')[1])
    for supported,chars in groupby(line,key=lambda c:lettering.supports(missing,c)):
        part=''.join(chars)
        f=face if supported else lettering.face(max(6,round(h*1.08)),lettering.choose(lettering.SANS,400,part))
        width=math.ceil(f.getlength(part))
        pieces.append((part,f,width))
    ww=sum(piece[2] for piece in pieces)
    ink=Image.new('L',(max(1,ww+6),round(face.size*1.6)+4))
    pen=ImageDraw.Draw(ink)
    x=3
    for part,f,width in pieces:
        _,a,_,d=f.getbbox('한')
        pen.text((x,(ink.height-d-a)/2),part,fill=255,font=f)
        x+=width
    bounds=ink.getbbox()
    if not bounds:return
    ink=ink.crop(bounds)
    if ink.width>tile.width:
        ink=ink.resize((tile.width,ink.height),Image.Resampling.LANCZOS)
    x,y=(tile.width-ink.width)//2,round(cy-ink.height/2)
    tile.paste(fg,(x,y,x+ink.width,y+ink.height),ink)


def render(pic,rows,translations,styled,scale=1,family=None,logo_mode=0,unplaced=None,notify=None):
    """Composite at native size, or draw fresh type at 2× for small-page preview."""
    if unplaced is None:unplaced=[]
    if scale not in (1,2):
        raise ValueError('지원하지 않는 배율입니다.')
    src=np.asarray(pic)
    erased=src.copy()
    restore=np.zeros(src.shape[:2],np.uint8)
    isolated=[]
    detail=np.zeros_like(restore)
    styles=[]
    bands=[]
    displays=[]
    marks=[]
    ink_plans={}
    labels={}
    seams=[]
    pen_family=family or lettering.pen_family(src,rows,translations)
    boxes=[row[0] for row in rows]
    display_info={}
    active_display={b for (b,s,_),v in zip(rows,translations) if v and v.strip()!=s.strip()
                    and getattr(b,'display',False)}
    for candidate in boxes:
        if getattr(candidate,'display',False) and not getattr(candidate,'caption',False):
            l,t,z,d=candidate
            data=display_type.measure(src[t:d,l:z])
            if data:display_info[candidate]=data
    dialogue_page=sum(isinstance(b,Speech) and not getattr(b,'effect',False) for b in boxes)>1
    plans={}
    rects={}
    bounded=set()
    faint=set()
    # Review/export can receive cached pre-reconciliation OCR. Do not let a
    # duplicate substring veto an entire correctly translated line.
    duplicates=print_overlap.duplicates(rows,translations)
    confirmed=print_runs.confirmed_lines(src,rows,translations,duplicates)
    deferred=[]
    for idx,((box,source,_),text) in enumerate(zip(rows,translations)):
        if idx in duplicates or getattr(box,'local_ink',False):continue
        if getattr(box,'pigment',False):
            if not text or text==source:continue
            import pigment
            x,y,r,b=box
            result=pigment.plan(src[y:b,x:r],box,' '.join(text.split()),scale,family)
            if result:
                mask,band=result
                restore[y:b,x:r]|=mask
                bands.append(band)
            elif unplaced is not None:unplaced.append(idx)
            continue
        if getattr(box,'evidence_note',False) and idx not in confirmed:
            if unplaced is not None and text and text!=source:unplaced.append(idx)
            continue
        if getattr(box,'isolated_type',False):
            import run_type
            if not text or text==source or (box.caption and logo_mode!=0):continue
            run=run_type.plan(box,text,family,scale,boxes)
            if not run:
                if unplaced is not None:unplaced.append(idx)
                continue
            x,y,r,b=box
            # Thin downsampled strokes can lack a fully opaque centre.
            near=cv.dilate(box.mask,np.ones((9,9),'uint8'))
            core=box.mask | (near & (distance(src[y:b,x:r],box.color)<85))
            mask=cv.dilate(core,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
            detail[y:b,x:r]|=mask
            isolated.append((run,box.color))
            continue
        if getattr(box,'panel',False) or (getattr(box,'caption',False) and
                (not (getattr(box,'display',False) or getattr(box,'multicolor',False)) or logo_mode!=0)):continue
        text=' '.join(text.split())
        if (not text or text.casefold()==source.strip().casefold() or
                not re.search('[가-힣ㄱ-ㅎㅏ-ㅣa-zA-Z0-9]',text)):
            continue
        if getattr(box,'tiled_word',False):
            import tile_words
            x,y,r,b=box
            cells=tile_words.plan(src[y:b,x:r],box,text,scale,family)
            if not cells:
                if unplaced is not None:unplaced.append(idx)
                continue
            for a,c,w,h,mask,bg,runs in cells:
                erased[y+c:y+c+h,x+a:x+a+w][mask]=bg
                marks.extend(runs)
            continue
        if getattr(box,'ink_line',False):
            import ink_lines
            x,y,r,b=box
            result=ink_lines.plan(src[y:b,x:r],box,text,family,scale)
            if not result:
                if unplaced is not None:unplaced.append(idx)
                continue
            ink_plans[idx]=result
            continue
        if getattr(box,'event_line',False) or getattr(box,'printed',False):
            import poster_lines
            x,y,r,b=box
            res=poster_lines.plan(src[y:b,x:r],box,source,text,family,scale)
            if not res:
                if unplaced is not None:unplaced.append(idx)
                continue
            mask,run=res
            tile=src[y:b,x:r]
            bg=backdrop(tile)
            paper=surface.paper_mask(tile,mask,bg,run[1]) if isinstance(run[1],tuple) else None
            if paper is not None:
                erased[y:b,x:r][paper>0]=bg
            else:
                fill=poster_lines.rebuild(tile,mask) if styled!=2 and not getattr(box,'subtitle',False) else None
                if fill is None:restore[y:b,x:r]|=mask
                else:erased[y:b,x:r][mask>0]=fill[mask>0]
            bands.append(run)
            continue
        if getattr(box,'multicolor',False):
            x,y,r,b=box
            res=mark_layout.plan(src[y:b,x:r],box,text,scale,family)
            if not res:
                if unplaced is not None:unplaced.append(idx)
                continue
            take,color,runs=res
            erased[y:b,x:r][take]=color
            marks.extend(runs)
            continue
        if (type(box)==tuple or isinstance(box,print_surface.Label) or getattr(box,'poster',False)) and re.search('[A-Za-z]{2}',source) and re.search('[ぁ-ヺ一-鿿]',source):
            import source_guard
            parts=source_guard.split_plan(src,box,source,text,scale,family)
            if parts:
                for (l,t,z,d),info,band in parts:
                    region=info.mask>0
                    erased[t:d,l:z][region]=info.ground[region]
                    bands.append(band)
                continue
        if type(box)==tuple and len(source.strip())==1:
            # A lone glyph with an oversized detection must not replace
            # multiple independently recognized neighbouring labels.
            l,t,u,d=box
            if u-l>1.4*(d-t) and sum(l<=a and t<=c and u>=e and d>=f
                    for a,c,e,f in boxes if (a,c,e,f)!=box)>=2:
                deferred.append(idx)
                continue
        if type(box)==tuple and not re.search('[A-Za-z]',source):
            import outline_print
            outlined=outline_print.plan(src,box,boxes,text,family,scale)
            if outlined is not None:
                (x,y,r,b),clear,color,band=outlined
                erased[y:b,x:r][clear]=color
                bands.append(band)
                continue
        if idx in confirmed or isinstance(box,print_surface.Label) or type(box)==tuple or getattr(box,'subtitle',False):
            measured=confirmed.get(idx) or print_runs.components(src,box,boxes)
            if measured is None and type(box)==tuple:
                measured=print_runs.decorated(src,box,source)
            if measured is not None:
                bounds,bg,mask,fg,ink=measured
                x,y,r,b=bounds
                u,v,w,h=cv.boundingRect(ink)
                if w>1.45*h and h>=6:
                    plan=(bounds,bg,mask,fg,ink.mean()>.18,max(8,round(h*1.09)),True)
                    plans[idx]=(bounds,source,text,plan,ink)
                    rects[idx]=(x+u,y+v,w,h)
                    bounded.add(idx)
                    continue
        if isinstance(box,print_surface.Label) or type(box)==tuple:
            x,y,r,b=box
            info=print_surface.measure(src[y:b,x:r])
            if info is not None:
                labels[idx]=(box,source,text,info)
                l,t,w,h=info.area
                rects[idx]=(x+l,y+t,w,h)
                continue
        if getattr(box,'display',False):
            x,y,r,b=box
            roi=src[y:b,x:r]
            if getattr(box,'caption',False):
                res=display_type.mark(roi,text,family,scale)
            else:
                info=display_info.get(box)
                res=display_type.prepare(roi,info,text,family,scale) if info else None
            if not res:
                if unplaced is not None:unplaced.append(idx)
                continue
            mask,run=res
            if box in display_info:
                left,top,right,bottom=display_info[box][0]
                for other,data in display_info.items():
                    if other==box:continue
                    if other in active_display:continue
                    l,t,z,d=data[0]
                    if min(x+right,other[0]+z)<=max(x+left,other[0]+l):continue
                    if y+bottom<=other[1]+t<b:
                        mask[(y+bottom+other[1]+t)//2-y:]=0
                    if y<other[1]+d<=y+top:
                        mask[:(y+top+other[1]+d)//2-y]=0
            if styled==2 or not display_type.backdrop(src,erased,box,mask):
                restore[y:b,x:r]|=mask
            if styled!=2:seams.append((box,mask))
            displays.append((box,run))
            continue
        plan=_prepare(src,box,styled,boxes)
        if not plan:
            if unplaced is not None:unplaced.append(idx)
            continue
        drawbox,bg,mask,fg,bold,cap,flat=plan
        x,y,r,b=box
        # A dense photographic region is not a solid rectangle of ink.
        # Keep the translation available separately when the mask would
        # destroy nearly all the source inside a large detection.
        if type(box)==tuple and min(r-x,b-y)>30 and (mask>0).mean()>.77:
            palette=src[y:b:2,x:r:2].astype('int32')//32
            bins=np.bincount((palette@np.array([64,8,1])).ravel())
            if np.sort(bins)[-4:].sum()<.81*bins.sum():
                if unplaced is not None:unplaced.append(idx)
                continue
        if not (getattr(box,'effect',False) or getattr(box,'handwritten',False)):
            soft=print_runs.faint_ink(src[y:b,x:r],mask,bg,fg,isinstance(box,Speech))
            if soft is not None:
                mask,flat=soft,True
                plan=(drawbox,bg,mask,fg,bold,cap,flat)
                faint.add(idx)
        if (not flat and type(box)==tuple and r-x>3*(b-y) and len(source)>3
                and (mask.mean()<.045 or cv.boundingRect(mask)[2]<.38*(r-x))):
            if unplaced is not None:unplaced.append(idx)
            continue
        delta=distance(src[y:b,x:r],bg)
        ink=((mask>0)&(delta>=np.percentile(delta[mask>0],88)*.5)).astype('uint8')
        plans[idx]=(box,source,text,plan,ink)
        u,v,w,h=cv.boundingRect(ink)
        if w>1.45*h and not (isinstance(box,Speech) or getattr(box,'handwritten',False)):
            rects[idx]=(x+u,y+v,w,h)
    # OCR padding can overlap. Compare measured ink, not the padded boxes.
    # An unresolved pair must not erase the same background twice.
    import text_regions as tx
    occupied={}
    for i,record in plans.items():
        if type(record[0])!=tuple:continue
        x,y,_,_=record[0]
        l,t,w,h=cv.boundingRect(record[-1])
        if w and h:occupied[i]=(x+l,y+t,x+l+w,y+t+h)
    for i in labels:
        x,y,w,h=rects[i]
        occupied[i]=(x,y,x+w,y+h)
    conflicts=set()
    for i,a in occupied.items():
        for j,b in occupied.items():
            if i<j and max(tx.covered(a,b),tx.covered(b,a))>.30:
                conflicts.update((i,j))
        if any(getattr(box,'ink_line',False) and
               max(tx.covered(a,box),tx.covered(box,a))>.25 for box in boxes):
            conflicts.add(i)
    for i in sorted(conflicts):
        labels.pop(i,None)
        plans.pop(i,None)
        rects.pop(i,None)
        if unplaced is not None:unplaced.append(i)
    # Padded rectangles may overlap on rotated or staggered lines. Test
    # actual coverage before committing either cleanup operation.
    blocked=set()
    for i,(_,_,(alpha,_,(x,y))) in ink_plans.items():
        for j,(_,_,(other,_,(l,t))) in ink_plans.items():
            if i>=j:continue
            u,v=max(x,l),max(y,t)
            r,b=min(x+alpha.width,l+other.width),min(y+alpha.height,t+other.height)
            if u>=r or v>=b:continue
            first=np.asarray(alpha.crop((u-x,v-y,r-x,b-y)))
            second=np.asarray(other.crop((u-l,v-t,r-l,b-t)))
            if np.minimum(first,second).max()>24:blocked.update((i,j))
    for idx,(clear,bg,run) in ink_plans.items():
        if idx in blocked:
            if unplaced is not None:unplaced.append(idx)
            continue
        x,y,r,b=boxes[idx]
        erased[y:b,x:r][clear]=bg
        marks.append(run)
    align=print_layout.anchors(rects)
    ordinary={i:(plan[3],plan[1],ink) for i,(box,_,_,plan,ink) in plans.items()
              if i in rects and plan[-1] and (i in bounded or type(box)==tuple)}
    groups=print_runs.common_faces(rects,ordinary,family,{i:plans[i][1] for i in ordinary})
    for idx,(box,source,text,info) in labels.items():
        band=print_surface.plan(info,source,text,box,family,scale,align[idx])
        if not band:
            if unplaced is not None:unplaced.append(idx)
            continue
        x,y,r,b=box
        erase=info.mask>0
        if np.ptp(info.ground.reshape(-1,3),axis=0).max()<10:
            paper=surface.paper_mask(src[y:b,x:r],info.mask,info.ground[0,0],info.color)
            if paper is not None:erase=paper>0
        pattern=surface.label_texture(src,box,erase) if isinstance(box,print_surface.Label) else None
        erased[y:b,x:r][erase]=info.ground[erase] if pattern is None else pattern
        bands.append(band)
    speech_specs=optical_type.dialogue_faces(plans,family) if dialogue_page else {}
    for idx,(box,source,text,plan,ink) in plans.items():
        drawbox,bg,mask,fg,bold,cap,flat=plan
        x,y,r,b=box
        l,t,z,d=drawbox
        speech=isinstance(box,Speech)
        weight=bold
        width,height=z-l,d-t
        gap=1 if min(width,height)<100 else 2
        effect=getattr(box,'effect',False)
        compact=speech and not effect
        if compact:
            estimated=math.sqrt((r-x)*(b-y)/max(1,len(source)))
            cap=max(cap,min(30,round(estimated*.94)))
        if effect:
            drawbox=getattr(box,'effect_area',box)
            width,height=drawbox[2]-drawbox[0],drawbox[3]-drawbox[1]
            cap=min(round(width*.54),round(height*.55))
            weight=True
        hand=getattr(box,'handwritten',False)
        info=None if hand or effect else print_layout.columns(ink,source,getattr(box,'pitch',None))
        run_height=available=None
        if idx in groups:
            name,stroke_weight,edge,run_height,_=groups[idx]
            available=print_runs.available(src,rects[idx],boxes,groups[idx],bg)
            spec=lettering.choose(name,stroke_weight,text)
            align[idx]=edge
        elif info:
            spec=speech_specs.get(idx) or print_layout.column_face(ink,info,text,family)
            typical=float(np.median([col[2] for col in info[0]]))
            cap=round(1.10*min(typical*1.12,info[1]))
        else:
            spec=lettering.match(ink,text,speech,weight,hand,pen_family if hand else family)
            if idx in rects:
                spec=print_layout.horizontal(ink,source,text,spec,family)
                if flat and getattr(box,'notice',False) and not family:
                    # Avoid alternating faces within a run of small print.
                    spec=lettering.choose('Noto Serif KR' if getattr(box,'serif',False) else lettering.SANS,
                                          getattr(box,'weight',450),text)
        accent=_emphasis(src[y:b,x:r],mask,bg,source,text) if not speech else None
        band=None
        if not (speech or accent or hand or info):
            band=_letterband(text,spec,ink,box,scale,align.get(idx,'center'),run_height,available)
        # Allow slight horizontal compression before breaking short words.
        stretch=1.13 if compact and cap<30 else 1
        if band:
            f,lines=None,[text]
        else:
            f,lines=layout(text,int((width-gap*2)*stretch),height-gap*2,weight,cap,speech,spec)
        if compact:
            def score(face,parts):
                if not face:return 0
                if len(parts)>1 and any(re.fullmatch(r'[!?！？.,…~]+',s) for s in parts):return .5*face.size
                broken=sum(1 for line in parts[:-1] if line and line[-1] not in '!?.,~'
                           and not any(w.endswith(line.split()[-1]) for w in text.split()))
                return face.size*(1-.14*min(2,broken))-.15*len(parts)
            for ratio in (.045,.18,.24,.30):
                rect=_space(src,box,bg,boxes,ratio)
                alt,parts=layout(text,int((rect[2]-rect[0]-2)*stretch),rect[3]-rect[1]-2,weight,cap,True,spec)
                if score(alt,parts)>score(f,lines):
                    drawbox,f,lines=rect,alt,parts
            # Word-boundary penalties can rank a 5px face above a legible
            # split. Retry against the same measured walls and sibling limits,
            # allowing asymmetric empty space before giving up on a bubble.
            if not f or f.size<6:
                best=0
                for ratio in (.045,.11,.18,.24,.30):
                    rect=_space(src,box,bg,boxes,ratio,relax=True)
                    room=int((rect[2]-rect[0])*1.19)
                    limit=rect[3]-rect[1]-2
                    for size in range(min(cap,limit,room,24),5,-1):
                        alt=font(size,weight,spec)
                        parts=_wrap(text,alt,room,True)
                        if (not parts or (len(parts)-1)*size*1.24+size*1.06>limit
                                or any(alt.getlength(s)>room for s in parts)
                                or max(map(len,parts))<2):continue
                        whole=all(part in text.split() for part in parts)
                        value=score(alt,parts)+(4 if whole else 0)
                        if value>best:
                            best=value
                            drawbox,f,lines=rect,alt,parts
                        if whole:break
        # Korean reads horizontally by default, including multi-column Japanese.
        # Only use upright type for genuinely narrow, isolated display strips.
        if (info and len(info[0])==1 and not effect and b-y>=2.85*(r-x)
                and not (speech and dialogue_page)
                and (not speech or (typical>=16 and not flat) or typical>=24)
                and (not f or f.size<.72*typical or all(len(s)==1 for s in lines))
                and drawbox[2]-drawbox[0]<2.16*typical):
            band=print_layout.upright(ink,box,info,text,spec,scale)
            if band:drawbox,lines=box,[text]
        if not lines or (not band and f.size<6):
            if unplaced is not None:unplaced.append(idx)
            continue   # Never erase the source unless the translation fits.
        colored=None
        if compact and not band:
            if len(lines)>1:
                limit=(drawbox[2]-drawbox[0]-2)*stretch
                if ' '.join(lines)==text:
                    lines=optical_type.balanced(lines,f,limit)
                else:
                    lines=optical_type.split_dialogue(text,lines,f,limit)
            colored=dialogue_ink.colour_plan(src[y:b,x:r],box,mask,bg,text,spec,drawbox,scale)
            if hand and not colored:
                colored=dialogue_ink.pen_plan(box,lines,fg,spec,drawbox,scale)
        delta=distance(src[y:b,x:r],bg)
        if idx in faint:
            pass  # A second expansion could cross the measured printed boundary.
        elif speech and flat and box.pitch>30 and not band and not hand:
            # Also eliminate faint compression halos in a flat balloon.
            # Keep all strong unselected structures, including frame rules.
            mask=(mask>0)|(distance(src[y:b,x:r],bg)<16)
        elif idx not in bounded and flat and not (speech or hand) and max(np.ptp(bg),np.ptp(fg))>45:
            # JPEG ringing can extend several pixels outside an ink mask.
            # Limit cleanup to an almost flat surround without strong edges.
            rest=delta[mask==0]
            if rest.size and np.percentile(rest,90)<=11:
                limit=min(18,np.max(np.abs(np.asarray(fg)-bg))*.32)
                near=cv.dilate(mask,np.ones((13,13),np.uint8))
                mask=(mask>0)|((near>0)&(delta<=limit))
        if idx not in bounded and idx not in faint and not (speech or hand or accent):
            paper=surface.paper_mask(src[y:b,x:r],mask,bg,fg)
            if paper is not None:
                mask,flat=paper,True
        plane=surface.plane(src[y:b,x:r],mask) if idx not in faint and ((styled and not speech) or (band and not flat)) else None
        if idx in bounded and plane is None:
            rest=delta[mask==0]
            if rest.size and np.median(rest)>7:
                # Preserve subtle colour transitions on non-uniform labels.
                flat=False
        if compact and hand and not flat:
            plane=dialogue_ink.backdrop(src,box,mask,bg)
        if styled==3 and not flat and plane is None:
            ax,ay,ar,ab=drawbox
            slab=erased[ay:ab,ax:ar]
            slab[:]=cv.addWeighted(slab,.28,np.full_like(slab,19),.72,0)
            fg=(255,255,255);bg=(19,19,19);accent=None
        elif plane is not None:
            erased[y:b,x:r][mask>0]=plane[mask>0]
        elif flat:
            erased[y:b,x:r][mask>0]=bg
        else:
            restore[y:b,x:r]|=mask
        if colored:
            bands.extend(colored)
        elif band:
            bands.append((band,fg,surface.effects(src[y:b,x:r],mask,fg,bg) if styled and not info else None))
        else:
            edge=align.get(idx,'center')
            if edge!='center':
                ax,_,aw,_=rects[idx]
                left,top,right,bottom=drawbox
                needed=max(f.getlength(line) for line in lines)+gap*2
                if edge=='left':
                    left=max(left,min(ax,round(right-needed)))
                else:
                    right=min(right,max(ax+aw,round(left+needed)))
                drawbox=(left,top,right,bottom)
            styles.append((drawbox,tuple(map(int,bg)),fg,f,lines,speech,flat,weight,accent,spec,edge))
    if detail.any():
        erased=surface.repair(erased,detail,styled in (1,2),notify)
    if restore.any():
        erased=surface.repair(erased,restore,styled==2,notify)
    if seams:
        combined=np.zeros_like(restore)
        for (x,y,r,b),mask in seams:combined[y:b,x:r]|=mask
        for box,mask in seams:display_type.soften(erased,src,box,mask,combined)
    canvas=Image.fromarray(erased)
    if scale>1:
        canvas=canvas.resize((canvas.width*scale,canvas.height*scale),Image.Resampling.LANCZOS)
    for (alpha,(x,y)),fg,rim in bands:
        if rim:
            color,kind,sx,sy=rim
            m=max(scale,round(alpha.height*.042))
            if kind=='rim':
                extra=Image.fromarray(cv.dilate(np.pad(np.asarray(alpha),m),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*m+1,)*2)))
                canvas.paste(color,(x-m,y-m,x+alpha.width+m,y+alpha.height+m),extra)
            else:
                canvas.paste(color,(x+sx*m,y+sy*m,x+sx*m+alpha.width,y+sy*m+alpha.height),alpha)
        canvas.paste(fg,(x,y,x+alpha.width,y+alpha.height),alpha)
    for (x,y,r,b),bg,fg,f,lines,speech,flat,weight,accent,spec,edge in styles:
        if scale>1:
            x,y,r,b=x*scale,y*scale,r*scale,b*scale
            f=font(f.size*scale,weight,spec)
        tile=canvas.crop((x,y,r,b))
        w,h=tile.size
        pen=ImageDraw.Draw(tile)
        step=f.size*(1.24 if speech else 1.14)
        for i,line in enumerate(lines):
            cy=h/2+(i-(len(lines)-1)/2)*step
            missing=lettering.mixed_face(spec,line)
            if missing:
                _symbols(tile,line,f,missing,fg,cy)
                continue
            if speech and f.size<30*scale:
                # Smooth small strokes without resampling the artwork.
                face=font(f.size*4,weight,spec)
                l,t,z,d=face.getbbox(line)
                glyph=Image.new('L',(z-l+8,d-t+8))
                ImageDraw.Draw(glyph).text((4-l,4-t),line,font=face,fill=255)
                width=max(1,min(w,round(glyph.width/4)))
                height=max(1,round(glyph.height/4))
                alpha=glyph.resize((width,height),Image.Resampling.LANCZOS)
                pos=(round((w-width)/2),round(cy-height/2))
                tile.paste(fg,(*pos,pos[0]+width,pos[1]+height),alpha)
                continue
            l,t,z,d=f.getbbox(line)
            tx={'left':-l,'right':w-z,'center':(w-z-l)/2}[edge]
            ty=cy-(t+d)/2
            stroke=int(styled and not flat and f.size>=14)
            if accent and accent[0] in line:
                left,highlight,right=line.partition(accent[0])
                for part,start,ink in [(left,'',fg),(highlight,left,accent[1]),(right,left+highlight,fg)]:
                    pen.text((round(tx+f.getlength(start)),round(ty)),part,font=f,fill=ink)
            else:
                pen.text((round(tx),round(ty)),line,font=f,fill=fg,
                         stroke_width=stroke,stroke_fill=bg)
        canvas.paste(tile,(x,y))
    for run,ink in isolated:run_type.paint(canvas,run,ink,scale)
    for box,run in displays:
        display_type.paint(canvas,box,run,scale)
    for alpha,fill,pos in marks:canvas.paste(fill,pos,alpha)
    if logo_mode==0 and any(getattr(box,'caption',False) for box,_,_ in rows):
        import logo_type
        logo_type.apply(canvas,src,rows,translations,scale,family,unplaced)
    if any(getattr(b,'panel',False) for b,_,_ in rows):
        import panel_text
        panel_text.paint(canvas,src,rows,translations,scale,family,logo_mode,unplaced)
    for idx,((box,s,_),t) in enumerate(zip(rows,translations)):
        if getattr(box,'local_ink',False) and idx not in duplicates and t and t.strip() and t!=s:
            import label_ink
            label_ink.paint(canvas,src,box,' '.join(t.split()),scale,family)
    # Check the final bitmap too. A translation string or a completed plan
    # doesn't establish that the user can see it. Check stacked roles separately.
    if unplaced is not None and scale==1:
        import logo_type
        actual=np.asarray(canvas)
        for i,((box,s,_),t) in enumerate(zip(rows,translations)):
            if (i in duplicates or i in deferred or i in unplaced or not t or t==s or not re.search('[가-힣]',t)
                    or (getattr(box,'caption',False) and logo_mode!=0)):continue
            logo=getattr(box,'logo',None)
            areas=logo_type._parts(logo)[box.kind] if hasattr(logo,'parts') else [box]
            if any(np.array_equal(actual[y:b,x:r],src[y:b,x:r]) for x,y,r,b in areas):
                unplaced.append(i)
    if unplaced:
        import second_ink
        records=[(tuple(q),s,t,type(q).__name__) for (q,s,_),t in zip(rows,translations)]
        done=second_ink.recover(pic,canvas,records,unplaced,scale,family)
        if done:unplaced[:]=[idx for idx in unplaced if idx not in done]
        if unplaced and styled!=1:
            import inset_text
            captions=inset_text.apply(pic,canvas,records,unplaced,scale,family)
            if captions:unplaced[:]=[idx for idx in unplaced if idx not in captions]
    if styled in (0,1,2):
        import legibility
        legibility.repair(src,canvas,rows,translations,scale,family,unplaced,set(duplicates)|set(deferred))
        import poster_delivery
        poster_delivery.retry(src,canvas,rows,translations,unplaced,scale,family,set(duplicates)|set(deferred))
    if styled in (0,1) and any(getattr(q,'typeset_block',False) for q in boxes):
        import block_type
        block_type.finish(src,canvas,rows,translations,scale,family,unplaced,set(duplicates)|set(deferred))
    if styled in (0,1) and logo_mode==0:
        import offer_ink
        offer_ink.finish(src,canvas,rows,translations,scale,family,set(duplicates)|set(deferred)|set(unplaced))
    if unplaced is not None:unplaced.extend(deferred)
    return canvas

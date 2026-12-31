"""Read stylized wordmarks through their outline and keep surface detail outside glyphs."""
import re
from difflib import SequenceMatcher
import cv2 as cv
import numpy as np
from PIL import Image
from text_regions import covered
import coverage_log as log

class Outlined(tuple):
    pass

def grow(mask,n):
    return cv.dilate(mask.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,)*2))>0

def crosses(raw,s):
    if not re.fullmatch('[メ乂又×Xx✕✖〆]{2,12}',s) or raw.size>800000:return False
    a=cv.cvtColor(raw,cv.COLOR_RGB2GRAY)
    if np.median(a)<125:a=255-a
    _,m=cv.threshold(a,0,1,cv.THRESH_BINARY_INV+cv.THRESH_OTSU)
    n,ids,stats,_=cv.connectedComponentsWithStats(m)
    pieces=[]
    for i,(x,y,w,h,k) in enumerate(stats[1:].tolist(),1):
        if w<4 or h<.31*len(a) or k<.18*w*h:continue
        if not .74<w/h<1.35:return False
        g=(ids[y:y+h,x:x+w]==i).astype('float32')
        yy,xx=np.nonzero(g)
        d=np.abs(np.abs((yy+.5)/h-.5)-np.abs((xx+.5)/w-.5))
        if np.mean(d<.21)<.87 or (g*g[:,::-1]).sum()/k<.61:return False
        pieces.append([x+w/2,y+h/2,w,h])
    if len(pieces)<2 or abs(len(pieces)-len(s))>1:return False
    xs,ys,ws,hs=np.array(sorted(pieces)).T
    return np.ptp(ys)<.25*hs.mean() and max(hs)/min(hs)<1.35 and np.ptp(np.diff(xs))<ws.mean()*.45

def flat(raw):
    # An isolated ink colour, a light stroke and a stable backing. Find the
    # actual colour on the core, not a displaced shadow or its brighter outline.
    h,w=raw.shape[:2]
    if h<13 or w<3*h or h*w>550000:return
    bg=np.median(raw.reshape(-1,3),axis=0)
    diff=abs(raw-bg).max(2)
    if (diff<12).mean()<.43 or bg.min()<100:return
    core=(diff>66)&(np.ptp(raw,2)>51)&(raw.min(2)<bg.min()-50)
    if not .045<core.mean()<.36:return
    fg=np.median(raw[core&(diff>=np.percentile(diff[core],65))],axis=0)
    if (abs(raw[core]-fg).max(1)<56).mean()<.54:return
    if min(m.mean() for m in np.array_split(core,5,axis=1))<.014:return
    edge=max(1,round(h*.06))
    ring=grow(core,edge+1)&~core
    light=(raw.min(2)>bg.min()+min(12,(255-bg.min())*.5))&(raw.min(2)>210)
    if (ring&light).sum()<core.sum()*.15:return
    wipe=grow(core,edge+2)
    ground=raw[~wipe]
    if not len(ground) or (abs(ground-bg).max(1)<16).mean()<.81:return
    left,top,a,c=cv.boundingRect(core.astype('uint8'))
    if c<h*.4:return
    # Reconstruct faint grid lines under the lettering by projecting both
    # ends of a scanline. Leave all other pixels alone.
    result=raw.copy()
    for axis in (0,1):
        tile=result if axis==0 else result.transpose(1,0,2)
        hole=wipe if axis==0 else wipe.T
        for line,cut in zip(tile,hole):
            keep=line[~cut]
            if not cut.any():continue
            value=bg
            if len(keep)>=3:
                sample=np.median(keep,axis=0)
                if abs(sample-bg).max()<65 and np.min(sample-bg)>-4:value=sample
            if axis==0:line[cut]=value
            else:line[cut]=np.maximum(line[cut],value)
    return result,wipe,tuple(map(int,fg)),(left,top,a,c),edge

def strokes(raw):
    """Extract saturated strokes which repeatedly touch a light rim."""
    h,w=raw.shape[:2]
    if h<18 or w<h*1.4 or w>11*h or w*h>360000:return
    hue,sat,val=cv.split(cv.cvtColor(raw,cv.COLOR_RGB2HSV))
    edge=max(1,round(min(h,w/5)*.07))
    white=raw.min(2)>221
    near=grow(white,edge+1)
    seed=(sat>52)&(val>142)&near
    if seed.mean()<.027:return
    hist=np.bincount(hue[seed],minlength=180)
    peak=int(np.argmax(sum(np.roll(hist,j) for j in range(-4,5))))
    same=abs((hue.astype('int16')-peak+90)%180-90)<8
    ink=same&(sat>43)&(val>135)
    n,ids,stats,_=cv.connectedComponentsWithStats(ink.astype('uint8'))
    support=np.bincount(ids[near],minlength=n)/np.maximum(1,stats[:,4])
    ok=(support>.51)&(stats[:,4]>=max(3,edge))&(stats[:,2]<.58*w)&(stats[:,3]<.91*h)
    ok[0]=False
    ink=ok[ids]
    if ok.sum()<4 or not .045<ink.mean()<.39:return
    x,y,a,c=cv.boundingRect(ink.astype('uint8'))
    if a<.60*w or c<.41*h or np.any([v.sum()<.018*ink.sum() for v in np.array_split(ink[:,x:x+a],5,axis=1)]):return
    ring=grow(ink,edge+1)&~ink
    if (white&ring).sum()<.38*ring.sum():return
    # Do not claim a portion of an adjoining word or a decorative frame.
    if min(x,y,w-x-a,h-y-c)<1:return
    fg=np.median(raw[ink&(sat>=np.percentile(sat[ink],62))],0)
    return ink,(x,y,a,c),tuple(map(int,fg)),edge

def select(pic,rows,trace,progress):
    import panel_text
    out=[]
    for q,s,l in rows:
        if l=='일본어' and crosses(np.asarray(pic.crop(q)),s):
            log.event('protected_symbols',box=tuple(q),source=s)
            continue
        out.append([q,s,l])
    out=remove_blank_echoes(pic,out)
    if getattr(progress,'no_visual',False):return out
    candidates=[(tuple(q),s) for q,s,l in out if type(q)==tuple and l=='일본어']
    for v in trace.get('candidates',[]):
        if v['box'] and any(k in v['stages'] for k in ('check4','check5','crop')):candidates.append((tuple(v['box']),v['source']))
    reads=0
    seen=[]
    tried=set()
    for q,s in sorted(candidates,key=lambda v:-(v[0][2]-v[0][0])*(v[0][3]-v[0][1])):
        if not re.fullmatch('[ぁ-ヺー0-9]{3,18}',s) or len(re.findall('[ぁ-ヺ]',s))<3:continue
        if (q,s) in tried or any(covered(q,p)>.5 for p in seen) or reads>=4:continue
        tried.add((q,s))
        hits=[i for i,(p,_,_) in enumerate(out) if covered(p,q)>.38 or covered(q,p)>.55]
        if any(type(out[i][0])!=tuple or covered(out[i][0],q)<.62 or not re.fullmatch('[ぁ-ヺー0-9]{1,18}',out[i][1]) for i in hits):continue
        if not hits and not re.search(r'(.)\1',s):continue
        x,y,r,b=q
        if min(x,y)<0 or r>pic.width or b>pic.height or max(r-x,b-y)>1500:continue
        raw=np.asarray(pic.crop(q))
        info=strokes(raw)
        if not info and r-x<3*(b-y):
            pad=round((b-y)*.18)
            y,b=max(0,y-pad),min(pic.height,b+pad)
            x,r=max(0,x-pad),min(pic.width,r+pad)
            q=(x,y,r,b)
            raw=np.asarray(pic.crop(q))
            info=strokes(raw)
            if any(covered(p,q)>.12 for i,(p,_,_) in enumerate(out) if i not in hits):continue
        if not info:continue
        ink,(a,c,w,h),fg,edge=info
        pad=edge+3
        rect=(max(x,x+a-pad),max(y,y+c-pad),min(r,x+a+w+pad),min(b,y+c+h+pad))
        reads+=1
        lines=panel_text.visual_read(pic,rect,progress) or []
        valid=[v for v in lines if re.fullmatch('[ぁ-ヺー]{3,18}',v) and SequenceMatcher(None,v,s).ratio()>=.50]
        if not valid:continue
        best=max(valid,key=lambda v:(SequenceMatcher(None,v,s).ratio(),len(v)))
        best=voicing(best,s)
        if re.match(r'^(.)\1',best):
            best=detached_letter(ink,edge,best,progress)
        box=Outlined(q)
        box.print_info=info
        out=[v for j,v in enumerate(out) if j not in hits]
        out.insert(hits[0] if hits else len(out),[box,best,'일본어'])
        log.event('outline_read',box=q,source=best,previous=s)
        seen.append(q)
    return out

def detached_letter(ink,pad,word,progress):
    """Check whether an offset hollow character vanished from a repeated run."""
    import panel_text
    n,ids,stats,_=cv.connectedComponentsWithStats(ink.astype('uint8'))
    x,y,w,h=cv.boundingRect(ink.astype('uint8'))
    if h<.31*w:return word
    for i,(l,t,a,c,count) in enumerate(stats.tolist()[1:],1):
        if not (.72*c<a<1.38*c and .32*h<c<.70*h and a<w*.35):continue
        if abs(t+c*.5-(y+h*.5))<.17*h:continue
        contours=cv.findContours((ids==i).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        if sum(map(cv.contourArea,contours))<1.35*count:continue
        glyph=cv.drawContours(np.zeros_like(ids,dtype='uint8'),contours,-1,1,-1)>0
        def read(mask):
            u,v,r,b=cv.boundingRect(mask.astype('uint8'))
            image=Image.fromarray(np.uint8(~mask)*255).convert('RGB')
            return panel_text.visual_read(image,(max(0,u-pad),max(0,v-pad),min(image.width,u+r+pad),min(image.height,v+b+pad)),progress)
        if read(ink&glyph)!=[word[0]]:return word
        if read(ink&~glyph)!=[word]:return word
        length=len(word)-len(word.lstrip(word[0]))
        if (l+a*.5-x)/w>length/len(word):return word
        log.event('detached_glyph',glyph=word[0],other=word)
        return word[0]+word
    return word

def luminous(raw,t,family):
    """A continuous, varying fill on nearly solid dark ground, e.g. gold print."""
    import form_paint
    h,w=raw.shape[:2]
    if not (24<h<500 and 2.7*h<w<18*h) or h*w>850000:return
    bg=np.median(raw.reshape(-1,3),0)
    if bg.max()>62:return
    delta=abs(raw-bg).max(2)
    if (delta<8).mean()<.54:return
    core=delta>76
    if not .10<core.mean()<.48:return
    hsv=cv.cvtColor(raw,cv.COLOR_RGB2HSV)
    vivid=core&(hsv[:,:,1]>68)
    if vivid.sum()<core.sum()*.93:return
    hue=hsv[:,:,0][vivid].astype(float)
    if np.percentile(abs(hue-np.median(hue)),97)>7:return
    left,top,a,c=cv.boundingRect(core.astype('uint8'))
    if min(left,top,w-left-a,h-top-c)<2 or a<w*.65 or c<h*.4:return
    if np.max(core.mean(1))>.86:return
    bands=[]
    for part in np.array_split(np.arange(left,left+a),10):
        lit=raw[:,part][vivid[:,part]]
        if len(lit)<len(part)*c*.06:return
        bands.append(np.percentile(lit,67,axis=0))
    if np.max(np.ptp(bands,axis=0))<24:return
    glyph=form_paint.glyphs(t,a,c,family,840)
    if glyph is None:return
    col=left+(a-glyph.width)//2
    row=top+(c-glyph.height)//2
    clean=grow(core,2)
    base=raw.copy()
    base[clean]=bg
    tile=Image.fromarray(base)
    tile.paste(Image.fromarray(cv.resize(np.uint8([bands]),glyph.size)),(col,row),glyph)
    clean[row:row+glyph.height,col:col+glyph.width]|=np.asarray(glyph)>0
    return tile,Image.fromarray(np.uint8(clean)*255)

def paint(pic,rows,tr,family):
    import form_paint,surface
    patches={}
    for i,((q,s,l),t) in enumerate(zip(rows,tr)):
        if not t or t==s or l!='일본어' or not re.search('[가-힣]',t) or '\n' in t:continue
        if type(q) not in (Outlined,tuple) and type(q).__name__ not in ('PrintRun','Block','Field'):continue
        raw=np.asarray(pic.crop(q))
        if type(q) is not Outlined and not any(covered(p,q)>.04 for j,(p,_,_) in enumerate(rows) if j!=i):
            lit=luminous(raw,t,family)
            if lit:
                patches[i]=(tuple(q),*lit,None,None)
                log.event('gradient_fit',index=i)
                continue
        if type(q).__name__=='Field':continue
        h,w=raw.shape[:2]
        if isinstance(q,Outlined):
            ink,(x,y,a,c),fg,edge=q.print_info
            wipe=grow(ink,edge+2)
            # Include the face inside hollow lettering and the outside contour.
            contours=cv.findContours(wipe.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
            wipe=cv.drawContours(wipe.astype('uint8'),contours,-1,1,-1)>0
            clean=surface.repair(np.asarray(pic),full_mask(pic,q,wipe),ai=True)
            base=clean[q[1]:q[3],q[0]:q[2]]
            weight=830
        else:
            if any(covered(p,q)>.12 for j,(p,_,_) in enumerate(rows) if j!=i):continue
            info=flat(raw)
            if not info:continue
            base,wipe,fg,(x,y,a,c),edge=info
            if y<=1 or y+c>=h-1:
                # A short OCR rectangle can end inside a glyph. Follow the
                # same ink band, but stop at the first adjacent text row.
                pad=max(3,round(h*.31))
                wide=(q[0],max(0,q[1]-pad),q[2],min(pic.height,q[3]+pad))
                if not any(covered(p,wide)>.04 for j,(p,_,_) in enumerate(rows) if j!=i):
                    expanded=flat(np.asarray(pic.crop(wide)))
                    if expanded:
                        _,ty,_,th=expanded[3]
                        if th<=1.36*h and ty>0 and ty+th<wide[3]-wide[1]:
                            q=wide
                            h=q[3]-q[1]
                            base,wipe,fg,(x,y,a,c),edge=expanded
            weight=490
            edge=max(1,round(.054*c))
        letters=form_paint.glyphs(t,min(w-2*edge,a),min(h-2*edge,c),family,weight)
        if letters is None:continue
        left=max(edge,min(w-edge-letters.width,x+(a-letters.width)//2))
        top=max(edge,min(h-edge-letters.height,y+(c-letters.height)//2))
        alpha=np.zeros((h,w),np.uint8)
        alpha[top:top+letters.height,left:left+letters.width]=np.asarray(letters)
        stroke=cv.dilate(alpha,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*edge+1,)*2))
        tile=Image.fromarray(base)
        tile.paste((255,255,255),(0,0,w,h),Image.fromarray(stroke))
        tile.paste(fg,(0,0,w,h),Image.fromarray(alpha))
        patches[i]=(tuple(q),tile,Image.fromarray(np.uint8(wipe|(stroke>0))*255),None,None)
        log.event('outline_fit',index=i,ink=fg,edge=edge)
    return patches

def remove_blank_echoes(pic,rows):
    from page_evidence import key
    kept=[]
    for i,(q,s,l) in enumerate(rows):
        x,y,r,b=q
        if l=='일본어' and len(key(s))>=4 and r-x>2*(b-y):
            for j,(p,u,_) in enumerate(rows):
                if i==j or key(s)!=key(u) or abs(y+b-p[1]-p[3])>3*(b-y):continue
                if min(p[2],r)-max(x,p[0])<.65*(r-x):continue
                raw=np.asarray(pic.crop(q))
                other=np.asarray(pic.crop(p))
                if (np.max(np.ptp(raw,axis=(0,1)))<45 and np.std(raw,axis=(0,1)).max()<4
                        and np.std(other,axis=(0,1)).max()>30):
                    log.event('blank_duplicate',box=tuple(q),other=tuple(p),source=s)
                    break
            else:
                kept.append([q,s,l])
            continue
        kept.append([q,s,l])
    return kept

def voicing(best,other):
    import unicodedata
    from second_reading import lexicon
    def base(word):
        return ''.join(ch for ch in unicodedata.normalize('NFD',word) if not unicodedata.combining(ch))
    if not re.fullmatch('[ぁ-ゖー]{6,16}',best) or len(best)!=len(other):return best
    for i in range(2,len(best)-3):
        if not re.fullmatch(r'(.{1,3})\1',best[:i]):continue
        if SequenceMatcher(None,base(best[i:]),base(other[i:])).ratio()<.8:continue
        choices=set()
        for end in (best[i:],other[i:]):
            kana=''.join(chr(ord(c)+96) if 'ぁ'<=c<='ゖ' else c for c in end)
            for j,c in enumerate(kana):
                for mark in ('','\u3099','\u309a'):
                    alt=kana[:j]+unicodedata.normalize('NFC',base(c)+mark)+kana[j+1:]
                    if alt in lexicon():choices.add(alt)
        if len(choices)==1:
            return best[:i]+''.join(chr(ord(c)-96) if 'ァ'<=c<='ヶ' else c for c in choices.pop())
    return best

def full_mask(pic,q,wipe):
    mask=np.zeros((pic.height,pic.width),np.uint8)
    mask[q[1]:q[3],q[0]:q[2]]=wipe
    return mask


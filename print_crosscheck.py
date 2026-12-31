"""Bounded second readings of short labels and disconnected print."""
import re
import unicodedata
import numpy as np
from collections import Counter

def plain(s):
    return unicodedata.normalize('NFKC',s).replace(' ','')

def outlined_labels(pic,known,cancel):
    """Recheck short high-contrast labels missed by ordinary line recognition."""
    import cv2 as cv
    try:
        yield from _outlined_labels(pic,known,cancel)
    except (OSError,RuntimeError,cv.error,ValueError):
        # An optional read must not discard the primary OCR result.
        return

def _outlined_labels(pic,known,cancel):
    import cv2 as cv,vision
    from page_inventory import overlap,area
    if not all((vision.BASE/'models/ocr'/f).is_file() for f in
               ('encoder_model_quantized.onnx','decoder_model_quantized.onnx','vocab.txt')):return
    rgb=np.asarray(pic)
    budget=5
    for q in vision.boxes(rgb):
        if cancel() or budget<=0:return
        x,y,r,b=q
        w,h=r-x,b-y
        if (130<=h<=640 and .82*h<w<3*h and w>.32*pic.width):
            # A broad detector box may enclose a white headline and touch
            # neighbouring dark text. Check just the aligned bright glyphs.
            crop=rgb[y:b,x:r]
            mask=np.uint8(crop.min(2)>220)
            if not .06<mask.mean()<.42:continue
            stats=cv.connectedComponentsWithStats(mask)[2][1:]
            letters=[(int(l),int(t),int(l+u),int(t+v)) for l,t,u,v,n in stats
                     if v>.24*h and .45*v<u<1.34*v and .28*u*v<n<.91*u*v]
            if not 2<=len(letters)<=5:continue
            l,t,u,v=[f(col) for col,f in zip(zip(*letters),(min,min,max,max))]
            if min(d-c for _,c,_,d in letters)<.8*(v-t) or u-l<.4*w:continue
            rect=x+l-2,y+t-2,x+u+2,y+v+2
            if min(l,t,w-u,h-v)<3 or any(overlap(rect,p)>.06*min(area(rect),area(p)) for p in known):continue
            budget-=1
            word=lambda tile:plain(vision.vertical(tile)).strip("`'’‘")
            text=word(crop)
            if len(text)!=len(letters) or not re.fullmatch('[一-鿿]+',text):continue
            if cancel() or word(np.repeat((255-255*mask)[:,:,None],3,2))!=text:continue
            pad=round(.24*(v-t))
            if cancel() or word(crop[max(0,t-pad):v+pad,max(0,l-pad):u+pad])!=text:continue
            yield rect,text,'일본어'
            known=known+[rect]
            continue
        if not (15<=h<=94 and 1.55*h<w<7*h and w<=.56*pic.width):continue
        if any(overlap(q,p)>.12*min(area(q),area(p)) for p in known):continue
        crop=rgb[y:b,x:r]
        gray=cv.cvtColor(crop,cv.COLOR_RGB2GRAY)
        white=gray>220
        black=gray<65
        if not (.065<white.mean()<.64 and .055<black.mean()<.70):continue
        if np.mean(cv.dilate(black.astype('uint8'),np.ones((5,5),'uint8'))[white])<.34:continue
        budget-=1
        text=plain(vision.vertical(crop))
        if not re.fullmatch('[ぁ-ヺー一-鿿]{3,12}',text) or len(set(text))<2:continue
        if not re.search('[ァ-ヺ一-鿿]',text) or not .36<len(text)*h/w<2.35:continue
        binary=cv.cvtColor(np.uint8(~white)*255,cv.COLOR_GRAY2RGB)
        if cancel() or plain(vision.vertical(binary))!=text:continue
        if cancel() or plain(vision.vertical(255-crop))!=text:continue
        yield q,text,'일본어'
        known=known+[q]

def repeated_heading(pic,rows,cancel):
    """Confirm both lines of outlined lettering against a separate full caption."""
    from poster_map import PrintBox,overlap
    from difflib import SequenceMatcher
    import cv2 as cv,vision
    if len(rows)>16 or max(pic.size)>2200:return rows
    pairs=[]
    for i,(box,s,lang) in enumerate(rows):
        if lang!='일본어' or len(plain(s))<3:continue
        for q,text,l in rows:
            if (l==lang and box[3]<q[1] and q[2]-q[0]>4*(q[3]-q[1])
                and re.fullmatch('[ぁ-ヺー一-鿿]{6,24}',plain(text))
                and plain(text).startswith(plain(s)) and len(plain(text))-len(plain(s))>=3):
                pairs.append((i,box,plain(s),plain(text),q))
    if not pairs:return rows
    rgb=np.asarray(pic)
    try:
        stats=cv.connectedComponentsWithStats(np.uint8(rgb.min(2)>218))[2]
        for x,y,w,h,n in stats[1:]:
            if not (64<h<440 and 1.65*h<w<4*h and .11*h*w<n<.48*w*h):continue
            x,y,w,h=map(int,(x,y,w,h))
            mid=y+h//2
            top=(x,y,x+w,mid)
            bottom=(x,mid,x+w,y+h)
            for i,p,stem,text,full in pairs:
                if cancel():return rows
                if y+h>full[1] or overlap(p,top)<.55*(p[2]-p[0])*(p[3]-p[1]):continue
                # A short first reading may end before particles printed in smaller type.
                head,confidence=vision.read(rgb[y:mid,x:x+w],'japan')
                if stem not in plain(head) or confidence<.63:continue
                split=max(k for k in range(len(stem),len(text)+1) if text[:k] in plain(head))
                suffix=text[split:]
                if len(suffix)<3:continue
                block=rgb[mid:y+h,x:x+w]
                reads=[vision.read(tile,'japan') for tile in (block,255-block)]
                if not all(score>=.74 and SequenceMatcher(None,suffix,plain(v)).ratio()>=.85
                           for v,score in reads):continue
                siblings=[j for j,(q,s,l) in enumerate(rows) if i!=j and overlap(q,bottom)
                          and l=='일본어' and plain(s)==suffix]
                if len(siblings)>1:continue
                if any(overlap(q,(x,y,x+w,y+h)) for j,(q,_,_) in enumerate(rows)
                       if j!=i and j not in siblings):continue
                result=list(rows)
                for j,rect,word in ((i,top,text[:split]),(siblings[0] if siblings else len(rows),bottom,suffix)):
                    line=PrintBox(rect) if isinstance(p,PrintBox) else rect
                    if isinstance(line,PrintBox):line.repeated_outline=True
                    row=(line,word,lang)
                    if j==len(rows):result.append(row)
                    else:result[j]=row
                return result
    except (OSError,RuntimeError,ValueError,cv.error):
        return rows
    return rows

def crosscheck_page(pic,rows,cancel):
    from poster_map import PrintBox,area,overlap
    import vision
    rows=repeated_heading(pic,rows,cancel)
    # A tight recognizer can find the right word but only part of its ink.
    # Only replace it with a larger independent read of the same word.
    printed=bool(rows) and all(isinstance(q,PrintBox) for q,_,_ in rows)
    tight={i for i,(q,s,l) in enumerate(rows) if printed and l=='일본어'
           and q[3]-q[1]<=32 and 3<=len(plain(s))<=12 and q[2]-q[0]<pic.width*.46}
    updated=list(rows)
    if printed and len(rows)<=16 and max(pic.size)<=2200:
        for i,(q,s,l) in enumerate(rows):
            if cancel():break
            if l!='일본어' or not re.fullmatch('[ァ-ヺー]{5,20}',s):continue
            if not any(p[1]>q[3] and plain(w).startswith(s) for p,w,_ in rows):continue
            try:
                fixed=outlined_run(pic,q,s)
            except (RuntimeError,OSError,ValueError):
                continue
            if fixed and not any(j!=i and overlap(fixed,p) for j,(p,_,_) in enumerate(rows)):
                box=PrintBox(fixed)
                box.outlined_run=True
                updated[i]=(box,s,l)
    known=[q for i,(q,_,_) in enumerate(rows) if i not in tight]
    for q,text,lang in outlined_labels(pic,known,cancel):
        hits=[i for i,(p,_,_) in enumerate(updated) if overlap(q,p)>.06*min(area(q),area(p))]
        if hits:
            if len(hits)!=1 or hits[0] not in tight:continue
            i=hits[0]
            p,s,l=updated[i]
            if not (text==plain(s) and overlap(q,p)>.82*area(p) and 1.5*area(p)<area(q)<4.8*area(p)):continue
            box=PrintBox(q)
            box.contrast_label=True
            updated[i]=(box,s,l)
        else:
            updated.append((PrintBox(q) if printed else q,text,lang))
    return vision._reading_order(updated) if len(updated)>len(rows) else updated

def outlined_run(pic,box,word):
    """Locate aligned coloured islands enclosed by a white keyline."""
    import cv2 as cv,vision
    from difflib import SequenceMatcher
    l,t,r,b=box
    h=b-t
    if not 36<h<180 or r-l<2*h:return
    x,y=max(0,l-h),max(0,t-h//2)
    tile=np.asarray(pic)[y:b+h//2,x:r+h]
    stats=cv.connectedComponentsWithStats(np.uint8(tile.min(2)<210))[2]
    parts=[(u,v,u+w,v+d) for u,v,w,d,n in stats[1:]
           if .43*h<d<h and w>1.25*d and .18*d*w<n<.82*d*w
           and abs(v+y+d/2-(t+b)/2)<.33*h]
    if not 2<=len(parts)<=6:return
    a,c,e,f=[int(fn(col)) for col,fn in zip(zip(*parts),(min,min,max,max))]
    if not .73*(r-l)<e-a<1.35*(r-l) or f-c>h:return
    if min(a,c,tile.shape[0]-f,tile.shape[1]-e)<5:return
    crop=tile[c:f,a:e]
    reading,score=vision.read(crop,'japan')
    if score<.55 or not reading.startswith(word[:3]) or SequenceMatcher(None,word,reading).ratio()<.75:return
    return x+a-5,y+c-5,x+e+5,y+f+5

def compact_labels(pic,rows,cores,read):
    """A matching Japanese stem and an independently read different suffix."""
    from poster_map import overlap,area
    labels=[]
    for box,text,lang in rows:
        m=re.fullmatch(r'([一-鿿ぁ-ヺー]{2,6})([A-Z0-9])',plain(text))
        if m and lang=='일본어' and 13<=box[3]-box[1]<=85:
            labels.append((box,*m.groups()))
    if not labels or len(labels)>8:return rows
    extra=[]
    replaced=set()
    rgb=np.asarray(pic)
    for (x,y,r,b),stem,suffix in labels:
        if len(extra)>=6:break
        w,h=r-x,b-y
        for l,t,u,d in cores[:70]:
            if not (.35*w<u-l<1.2*w and abs(t+d-y-b)<.55*h and abs(l-x)>w):continue
            cx=round((l+u)/2)
            q=(max(0,cx-round(w*.59)),max(0,y-1),min(pic.width,cx+round(w*.38)),min(pic.height,b+1))
            neighbors=[j for j,(p,_,_) in enumerate(rows+extra) if overlap(q,p)>.1*min(area(q),area(p))]
            if len(neighbors)>1:continue
            if neighbors:
                j=neighbors[0]
                if j>=len(rows) or not re.fullmatch('[A-Z0-9]',plain(rows[j][1])):continue
            crop=rgb[y:b,q[0]:q[2]]
            if crop.size==0:continue
            for tile in (crop,255-crop):
                word,conf=read(tile,'japan')
                word=plain(word)
                if (conf>=.86 and word[:-1]==stem and word[-1]!=suffix
                        and re.fullmatch(r'[A-Z0-9]',word[-1])):
                    if neighbors and plain(rows[j][1])!=word[-1]:continue
                    if neighbors:replaced.add(j)
                    extra.append([q,word,'일본어'])
                    break
            if len(extra)>=6:break
    return [v for j,v in enumerate(rows) if j not in replaced]+extra if extra else rows

def banners(pic,rows):
    """Resolve Latin tokens attached to katakana using two OCR passes."""
    import vision,cv2 as cv
    from ink_repair import Reverse
    from display_type import Display
    new=list(rows)
    budget=3
    for i,(q,text,lang) in enumerate(rows):
        if not budget:break
        if (lang=='일본어' and q[2]-q[0]>4*(q[3]-q[1])
                and re.fullmatch(r'[ぁ-ヺー]{3,24}/[一-鿿ァ-ヺA-Za-z!]{2,14}',plain(text))
                and re.search('[A-Za-z]',text) and not plain(text).split('/')[1].isascii()):
            # A credit or brand can turn into a mixture of kanji and Latin
            # letters. Require both polarities to agree before changing it.
            from difflib import SequenceMatcher
            crop=np.asarray(pic.crop(q))
            budget-=1
            try:
                alt=plain(vision.vertical(crop))
                if (re.fullmatch('[ぁ-ヺー]{3,24}/[A-Za-z]{2,14}',alt)
                        and alt==plain(vision.vertical(255-crop))
                        and SequenceMatcher(None,plain(text),alt).ratio()>=.55):
                    new[i]=[q,alt,lang]
            except (OSError,RuntimeError,ValueError):pass
            continue
        if not isinstance(q,Reverse) or lang!='일본어':continue
        m=re.fullmatch(r'([ァ-ヺー]{4,24}?)[ッャュョ]?[sS]([a-zA-Z0-9]{2,15})',plain(text))
        if not m or q[2]-q[0]<4*(q[3]-q[1]):continue
        budget-=1
        crop=np.asarray(pic.crop(q))
        mono=np.where(cv.cvtColor(crop,cv.COLOR_RGB2GRAY)>214,0,255).astype(np.uint8)
        mono=np.repeat(mono[:,:,None],3,axis=2)
        value,conf=vision.read(mono,'japan')
        if conf<.75 or not plain(value).startswith(m[1]):continue
        h=max(1,round(.13*len(crop)))
        votes=[plain(vision.vertical(tile)) for tile in (crop,crop[h:-h],mono)]
        target=m[1]+'vs'+m[2]
        if sum(v.casefold()==target.casefold() for v in votes)<2:continue
        tokens=[v[-len(m[2]):] for v in votes+[plain(value)] if v.casefold().endswith(m[2].casefold())]
        new[i]=[q,m[1]+' vs '+Counter(tokens).most_common(1)[0][0],lang]
        for j,(p,s,l) in enumerate(rows):
            if not isinstance(p,Display) or l!=lang or p[3]>q[1]:continue
            if abs(p[0]+p[2]-q[0]-q[2])>.25*(q[2]-q[0]):continue
            if len(s)<5 or not re.fullmatch('[ァ-ヿー]{4,}の?',s):continue
            if not .7<len(s)/len(m[1])<1.25 or s[0]!=m[1][0]:continue
            tile=np.asarray(pic.crop(p))
            pad=max(1,len(tile)//8)
            check,score=vision.read(tile[pad:-pad],'japan')
            if .44<score<.74 and plain(check).startswith(m[1][:2]) and plain(vision.vertical(tile)).startswith(m[1][:2]):
                new[j]=[p,m[1],l]
    return new

def captions(pic,rows,items,progress):
    """Re-anchor a clipped byline when a longer physical line confirms it."""
    import local_engine
    from poster_map import PrintBox,area,overlap,dims
    result=list(rows)
    for i,(p,s,lang) in enumerate(rows):
        if not isinstance(p,PrintBox) or not 2<=len(s)<=5 or lang!='일본어':continue
        w,h=dims(p)
        if w<1.45*h or h>pic.height*.09:continue
        for q,t,score in items:
            u,v=dims(q)
            if not (2*w<u<7*w and u>3*v and .95*h<=v<=3*h and score>.55):continue
            if not plain(t).startswith(plain(s)) or len(t)<=len(s)+1:continue
            if abs(p[0]-q[0])>.55*v or abs(p[1]+p[3]-q[1]-q[3])>1.25*v:continue
            pad=round(v*.17)
            rect=max(0,q[0]-pad//2),q[1]+pad+2,min(pic.width,q[2]+pad//4),min(pic.height,q[3]-pad+3)
            if any(j!=i and overlap(rect,b)>.08*min(area(b),area(rect)) for j,(b,_,_) in enumerate(result)):continue
            try:word=local_engine.read_line(np.asarray(pic.crop(rect)),progress)
            except (RuntimeError,OSError):continue
            if plain(word).startswith(plain(s)) and plain(word).endswith(plain(t)[-2:]) and len(t)<=len(plain(word))<=len(t)+4:
                result[i]=[PrintBox(rect),word,lang]
                break
    return result


def large_marks(pic,rows,hints,progress):
    """Require two levelled reads before accepting a dropped short headline.

    A full-page reader can see only one character of a sloping brush line.
    OCR on the entire rectangular area tends to repeat smaller nearby words.
    Exclude known captions, then cross-check two viewing angles of the line.
    """
    import local_engine
    from poster_map import PrintBox,area,overlap,dims
    from PIL import Image
    if len(rows)>12 or max(pic.size)>1700:return rows
    result=list(rows)
    budget=2
    for original,s in hints:
        if not budget:break
        w,h=dims(original)
        if (not re.fullmatch('[ぁ-ヺ一-鿿]{1,3}',s) or w<.38*pic.width
                or h<.24*pic.height or not 1.45<w/h<3.5):continue
        if any(overlap(original,p)>.52*area(original) for p,_,_ in result):continue
        x,y,r,b=original
        if len(s)==1:
            x=max(0,x-round(.36*h))
            b=min(pic.height,b+round(.12*h))
        else:
            # A tiny duplicate title is often printed beside the large one.
            # Its individual contours must not become part of the main title.
            for p,word,_ in result:
                if word==s and x+.60*w<p[0]<r and overlap(original,p):
                    r=min(r,p[0]-round(.48*h))
                    y=max(0,y-round(.14*h))
                    b=min(pic.height,b+round(.10*h))
        for p,_,_ in result:
            if (p[0]>x+.55*w and p[1]<y+.36*h and p[3]>y+.26*h and p[3]-p[1]>.31*h):
                r=min(r,p[0])
        rect=(x,y,r,b)
        if r-x<1.18*h:continue
        if any(overlap(rect,p)>.09*area(rect) for p,_,_ in result):continue
        im=pic.crop(rect)
        for p,_,_ in result:
            if overlap(rect,p):
                im.paste('white',(p[0]-x,p[1]-y,p[2]-x,p[3]-y))
        dark=np.max(np.asarray(im),2)<103
        if not .075<dark.mean()<.46:continue
        # Infer slope from the ink centroids in the outer thirds.
        left,right=np.array_split(dark,3,axis=1)[::2]
        if min(left.mean(),right.mean())<.04:continue
        angle=np.degrees(np.arctan2(np.nonzero(right)[0].mean()-np.nonzero(left)[0].mean(),2*im.width/3))
        if not 7<=abs(angle)<=42:continue
        budget-=1
        votes=[]
        for tilt in (round(angle),round(angle*1.2)):
            tile=im.rotate(tilt,Image.Resampling.BICUBIC,expand=False,fillcolor='white')
            try:word=plain(local_engine.read_line(np.asarray(tile),progress))
            except (RuntimeError,OSError):break
            if not re.fullmatch('[ぁ-ヺー一-鿿]{2,9}',word) or s not in word:break
            if len(s)>1 and word!=s:break
            votes.append(word)
        if len(votes)!=2 or votes[0]!=votes[1]:continue
        # Use an interior line for the translated text. Leave the artwork
        # and overlapping portions of independently captioned regions intact.
        cy=(y+b)//2
        height=min(h//3,(r-x)//(len(votes[0])+1))
        band=(x,cy-height//2,r,cy+height//2)
        for p,_,_ in result:
            if not overlap(band,p):continue
            if p[0]>x+.55*(r-x):band=(*band[:2],p[0],band[3])
        if any(overlap(band,p) for p,_,_ in result) or min(dims(band))<18:continue
        box=PrintBox(band)
        box.reading_band=True
        result.append([box,votes[0],'일본어'])
    return result

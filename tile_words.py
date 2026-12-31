"""Text printed one glyph per repeated decorative tile."""
import cv2 as cv
import numpy as np
import re
from PIL import Image
import text_regions as tx


class TileWord(tuple):
    tiled_word=True


def recover(rgb,rows,proposals):
    import vision
    if not proposals or min(rgb.shape[:2])<32:return rows
    out=list(rows)
    for field in (rgb.min(2)>212,rgb.max(2)<46):
        stats=cv.connectedComponentsWithStats(field.astype('uint8'))[2]
        cells=sorted((x,y,w,h) for x,y,w,h,s in stats[1:].tolist()
                     if 18<=w<=320 and .82<w/h<1.21 and .43*w*h<s<.96*w*h)
        if not 2<=len(cells)<=100:continue
        chains=[]
        for x,y,w,h in cells:
            for chain in chains:
                a,c,u,v=chain[-1]
                if (.76<w/u<1.3 and .76<h/v<1.3 and abs(2*y+h-2*c-v)<.26*h
                    and .94*u<=x-a<=1.6*u):
                    chain.append((x,y,w,h))
                    break
            else:chains.append([(x,y,w,h)])
        for chain in chains:
            if not 3<=len(chain)<=14:continue
            l=min(x for x,y,w,h in chain);t=min(y for x,y,w,h in chain)
            r=max(x+w for x,y,w,h in chain);b=max(y+h for x,y,w,h in chain)
            box=TileWord((l,t,r,b))
            if sum(tx.covered(q,box)>.8 for q in proposals)<2:continue
            hits=[row for row in out if max(tx.covered(row[0],box),tx.covered(box,row[0]))>.25]
            if any(len(s)>1 or tx.covered(q,box)<.83 for q,s,_ in hits):continue
            letters=[]
            for x,y,w,h in chain:
                crop=rgb[y:y+h,x:x+w]
                s,p=vision.read(crop,'japan')
                if p<.79 or not re.fullmatch('[ぁ-ヺ一-鿿ー]',s):break
                bg=tuple(map(int,np.median(crop.reshape(-1,3),0)))
                letters.append((x-l,y-t,w,h,bg,s,p))
            if len(letters)!=len(chain) or np.mean([z[-1] for z in letters])<.89:continue
            s=''.join(z[-2] for z in letters)
            if len(set(s))<2:continue
            box.cells=letters
            out=[row for row in out if row not in hits]
            out.append([box,s,'일본어'])
    return out


def plan(tile,box,text,scale,family):
    import lettering,print_layout
    text=''.join(text.split())
    if not text or len(text)>3*len(box.cells):return
    out=[]
    count=len(box.cells)
    for i,(x,y,w,h,bg,_,_) in enumerate(box.cells):
        crop=tile[y:y+h,x:x+w]
        delta=tx.distance(crop,bg)
        yy,xx=np.ogrid[:h,:w]
        inside=((xx+.5)/w-.5)**2+((yy+.5)/h-.5)**2<.47**2
        core=inside&(delta>45)
        if core.sum()<.025*h*w:return
        color=tuple(map(int,np.median(crop[core&(delta>=np.percentile(delta[core],48))],0)))
        if len(text)<count:
            start=i-(count-len(text))//2
            part=text[start:start+1] if start>=0 else ''
        else:
            part=text[round(i*len(text)/count):round((i+1)*len(text)/count)]
        runs=[]
        if part:
            face=lettering.face(130,lettering.choose(family or lettering.SANS,650,part))
            glyphs=[print_layout.glyph(c,face) for c in part]
            if not all(glyphs):return
            d=min(h*.6,w*.66/len(part))*scale
            for k,g in enumerate(glyphs):
                width=max(1,round(d*.94))
                height=max(1,round(min(h*.59*scale,d*g.height/g.width)))
                a=round((box[0]+x+w/2)*scale+(k-len(part)/2)*d)
                c=round((box[1]+y+h/2)*scale-height/2)
                runs.append((g.resize((width,height),Image.Resampling.LANCZOS),color,(a,c)))
        out.append((x,y,w,h,inside&(delta>6),bg,runs))
    return out

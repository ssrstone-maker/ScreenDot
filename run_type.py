"""Typeset independently recognised rows using the measured source ink."""
import cv2 as cv
import numpy as np
from PIL import Image,ImageFilter
import re
import print_layout
import lettering

def plan(box,text,family,scale,boxes):
    mask=box.mask
    x,y,r,b=box
    l,t,w,h=cv.boundingRect(mask)
    if not w or not h:return
    spec=lettering.choose(family or 'Noto Serif KR',650 if box.column else 700,text)
    face=lettering.face(160,spec)
    if box.column:
        words=re.findall(r'[^\s,，、.!?。…]+',text)
        units=print_layout.units(''.join(words))
        if not units:return
        punct=text[-1] if text[-1] in ',，、.!?。…' else ''
        if len(units)>1 and w<1.9*h/len(units):
            gap=min(w*.42,h*.1) if punct else 0
            step=(h-gap)/len(units)
            size=min(step*.95,w*.92)
            if size<9:return
            alpha=Image.new('L',(w*scale,h*scale))
            # Preserve gaps between separate blocks of the artwork. Additional
            # syllables share the last block instead of filling a blank face.
            from print_regions import _runs
            sections=[]
            for top,bottom in _runs(mask.any(1)):
                if sections and top-sections[-1][1]<w*.44:sections[-1]=(sections[-1][0],bottom)
                else:sections.append((top,bottom))
            slots=[]
            if 1<len(sections)<=len(units) and len(units)<=2*len(sections):
                for i,(u,v) in enumerate(sections):
                    count=1+int(i>=2*len(sections)-len(units))
                    height=(v-u-(gap*.75 if i==len(sections)-1 else 0))/count
                    slots.extend((u-t+(k+.5)*height,height) for k in range(count))
            for j,char in enumerate(units):
                glyph=print_layout.glyph(char,face)
                if not glyph:return
                center,slot=slots[j] if slots else ((j+.5)*step,step)
                a=max(1,round(min(.92*slot,size)*scale))
                d=max(1,round(min(slot*.89,size*1.45)*scale))
                left=(alpha.width-a)//2
                if slots and len(units)>len(sections):
                    # Splitting one source glyph into two syllables can put
                    # ink into empty space beside its narrow upper strokes.
                    row=mask[round(t+center-.4*slot):round(t+center+.4*slot),l:l+w]
                    coverage=row.sum(axis=0)
                    cols=np.flatnonzero(coverage>.08*slot)
                    if len(cols)>1:
                        width=max(.65*w,cols[-1]-cols[0]+1)
                        a=min(a,round(width*scale))
                        left=max(0,min(alpha.width-a,round((cols[0]+cols[-1]+1)*scale/2-a/2)))
                top=round(center*scale-d/2)
                alpha.paste(glyph.resize((a,d),Image.Resampling.LANCZOS),(left,top))
            if punct:
                glyph=print_layout.glyph(punct,face)
                if glyph:
                    d=max(2,round(gap*.52*scale))
                    a=max(2,min(alpha.width//3,round(d*glyph.width/glyph.height)))
                    alpha.paste(glyph.resize((a,d),Image.Resampling.LANCZOS),(alpha.width-a,alpha.height-d))
            return alpha,(x+l)*scale,(y+t)*scale
    if box.caption:
        # Avoid a smaller line placed over one end of a larger title.
        for other in boxes:
            if other is box or not getattr(other,'isolated_type',False) or not other.caption:continue
            if min(r,other[2])>max(x,other[0]) and other[3]-other[1]<.6*h and y<=other[3]<y+t+h*.55:
                cut=max(0,other[3]-y-t+1)
                h-=cut;t+=cut
    glyph=print_layout.glyph(text,face)
    if not glyph or h<5:return
    aspect=glyph.width/glyph.height
    height=min(h,round(w/(aspect*.76)))
    width=min(w,round(height*aspect*1.34))
    if height<6 or width<5:return
    alpha=glyph.resize((width*scale,height*scale),Image.Resampling.LANCZOS)
    return alpha,round((x+l+(w-width)*.5)*scale),round((y+t+(h-height)*.5)*scale)

def paint(canvas,run,ink,scale):
    alpha,x,y=run
    edge=max(1,round(min(alpha.size)*.022))
    fg=(12,15,24) if np.mean(ink)>135 else (255,255,255)
    soft=Image.fromarray(np.pad(np.asarray(alpha),edge*3)).filter(ImageFilter.GaussianBlur(edge*1.35))
    canvas.paste(fg,(x-3*edge,y-3*edge,x+alpha.width+3*edge,y+alpha.height+3*edge),soft)
    canvas.paste(ink,(x,y,x+alpha.width,y+alpha.height),alpha)

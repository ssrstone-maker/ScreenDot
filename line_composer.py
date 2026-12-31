"""Bounded line replacement. Pixels outside the source mask and the new glyphs
remain untouched. The caller keeps the actual image for zoom and export."""
import re
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw
import lettering,coverage_log
from page_plan import Line,measure,covered,height,width

def _type(text,ink,family):
    h,w=ink.shape
    thick,straight,contrast,variation=lettering.features(ink)
    style='Noto Serif KR' if contrast>1.29 and thick<.115 else lettering.SANS
    weight=int(np.interp(thick,[.035,.058,.10,.16],[300,400,660,900]))
    spec=lettering.choose(family or style,weight,text)
    font=lettering.face(min(720,max(48,round(h*1.5))),spec)
    n=len(text.replace(' ',''))
    padding=max(1,font.size//18)
    glyphs=[]
    for c in text:
        if c.isspace():
            glyphs.append(None)
            continue
        x,y,r,b=font.getbbox(c)
        g=Image.new('L',(r-x+padding*2,b-y+padding*2))
        ImageDraw.Draw(g).text((padding-x,padding-y),c,font=font,fill=255)
        if not g.getbbox():return
        glyphs.append((g.crop(g.getbbox()),y+g.getbbox()[1]-padding))
    if not n:return
    top=min(y for g,y in filter(None,glyphs))
    bottom=max(y+g.height for g,y in filter(None,glyphs))
    scale=h/(bottom-top)
    lengths=[g[0].width*scale if g else .32*h for g in glyphs]
    # Preserve the baseline, use tracking before changing glyph aspect.
    gap=max(.04*h,min(.85*h,(w-sum(lengths))/max(1,n-1)))
    span=sum(lengths)+gap*(n-1)
    sx=min(1.,w/span)
    sy=min(1.,sx*1.25)
    if sy<.55:return
    cursor=(w-span*sx)/2
    mask=Image.new('L',(w,h))
    for g,advance in zip(glyphs,lengths):
        if g:
            img,y=g
            a=max(1,round(img.width*scale*sx))
            b=max(1,round(img.height*scale*sy))
            img=img.resize((a,b),Image.Resampling.LANCZOS)
            mask.paste(img,(min(w-a,round(cursor)),min(h-b,round((y-top)*scale*sy+(1-sy)*h/2))))
            cursor+=gap*sx
        cursor+=advance*sx
    return mask,spec

def _accent(rgb,ink,bg,fg):
    # Secondary paint has to be a repeated saturated colour inside the glyph
    # band. Fine rules and low-contrast watermarks are left intact.
    h,w=ink.shape
    if h<28:return
    a=rgb.astype('int16')
    v=(np.ptp(a,axis=2)>68)&(np.abs(a-bg).max(2)>90)&(np.abs(a-fg).max(2)>60)
    if v.sum()<.035*ink.sum():return
    color=np.median(rgb[v],axis=0)
    m=(np.abs(a-color).max(2)<35).astype('uint8')
    rad=max(1,h//150)
    m=cv.morphologyEx(m,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(rad*2+1,)*2))
    if not .03*ink.sum()<m.sum()<.7*ink.sum():return
    if sum(p.any() for p in np.array_split(m,3,axis=1))<2:return
    return m,tuple(map(int,color))

def restore_rules(tile,wipe,bg):
    """Continue faint printed rules through erased strokes only when a matching
    low-contrast segment is visible on both sides. Leave all outside pixels intact."""
    a=np.asarray(tile)
    base=a.copy()
    base[wipe!=0]=bg
    h,w=wipe.shape
    if h<48 or h*w>4000000:return Image.fromarray(base)
    d=cv.absdiff(base,np.broadcast_to(bg,base.shape)).max(2)
    faint=(d>32)&(d<155)
    if not .001<faint.mean()<.075:return Image.fromarray(base)
    field=np.where(faint,d,0).astype('uint8')
    reach=min(92,round(h*.18))
    bridges=np.zeros_like(field)
    # Oriented closing connects both ends of narrow strokes without spreading
    # a single endpoint across the full erased region.
    for angle in np.arange(0,np.pi,np.pi/30):
        x=round(.5*reach*np.cos(angle))
        y=round(.5*reach*np.sin(angle))
        kernel=np.zeros((abs(y)*2+1,abs(x)*2+1),'uint8')
        cv.line(kernel,(abs(x)-x,abs(y)-y),(abs(x)+x,abs(y)+y),1)
        joined=cv.morphologyEx(field,cv.MORPH_CLOSE,kernel,borderType=cv.BORDER_CONSTANT,borderValue=0)
        np.maximum(bridges,joined,out=bridges)
    keep=(bridges>32)&(wipe!=0)
    if keep.any():
        # Propagate the colour of the closest surviving line, never of the text.
        _,ids=cv.distanceTransformWithLabels((~faint).astype('uint8'),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
        palette=np.zeros((ids.max()+1,3),'uint8')
        palette[ids[faint]]=base[faint]
        base[keep]=palette[ids[keep]]
    return Image.fromarray(base)

def patch(pic,q,text,family=None):
    if not text or not re.search('[가-힣]',text) or len(text)>100 or '\n' in text:return
    info=measure(pic,q)
    if info is None:return
    p,bg,fg,ink=info
    if min(covered(q,p),covered(p,q))<.76:return
    x,y,r,b=p
    w,h=width(p),height(p)
    typeset=_type(text.strip(),ink,family)
    if typeset is None:return
    mask,spec=typeset
    color=tuple(map(int,fg))
    fill=Image.new('RGB',(w,h),color)
    raw=np.asarray(pic.crop(p))
    extra=_accent(raw,ink,bg,fg)
    if extra:
        accent,tone=extra
        ink=ink|accent
        # Match the proportion of emphasis using independent strokes of
        # the new glyphs. Never transfer outlines of the original alphabet.
        binary=(np.asarray(mask)>100).astype('uint8')
        n,labels,stats,_=cv.connectedComponentsWithStats(binary)
        chosen=np.zeros(n,'uint8')
        for label in sorted(range(1,n),key=lambda i:-np.count_nonzero(accent[labels==i])):
            if stats[label,4]>.24*binary.sum():continue
            if np.count_nonzero(accent[labels==label])<3:break
            chosen[label]=1
            if stats[chosen>0,4].sum()>=.82*binary.sum()*accent.sum()/ink.sum():break
        select=cv.dilate(chosen[labels],np.ones((3,3),'uint8'))
        fill.paste(tone,(0,0,w,h),Image.fromarray(select*255))
    pad=max(2,min(5,h//45))
    rect=(max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad))
    tile=pic.crop(rect)
    dx,dy=x-rect[0],y-rect[1]
    source=np.zeros((tile.height,tile.width),'uint8')
    source[dy:dy+h,dx:dx+w]=ink
    wipe=cv.dilate(source,np.ones((2*pad+1,2*pad+1),'uint8'))
    tile=restore_rules(tile,wipe,bg)
    tile.paste(fill,(dx,dy),mask)
    wipe[dy:dy+h,dx:dx+w]|=(np.asarray(mask)>0).astype('uint8')
    coverage_log.event('compose_line',ink=tuple(p),font=spec[0],weight=spec[2],color=color,accent=extra and extra[1])
    return rect,tile,Image.fromarray(wipe*255),color,tuple(p)

def plan(pic,rows,tr,family):
    import row_delivery
    patches={}
    for i,(q,s,_) in enumerate(rows):
        if not isinstance(q,Line) or not tr[i] or isinstance(tr[i],row_delivery.Pending):continue
        v=patch(pic,q,tr[i],family)
        if v and not any(i!=j and covered(v[4],p)>.02 for j,(p,_,_) in enumerate(rows)):
            patches[i]=v
    return patches

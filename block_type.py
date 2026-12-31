"""Fit an entire verified multi-line group, with contrast sampled inside the group."""
import re
import numpy as np
from PIL import Image,ImageDraw
import legibility,lettering,text_regions as tx

def palette(raw):
    # Quantize only for finding supported colours. Typeset with measured RGB.
    flat=raw[::max(1,len(raw)//160),::max(1,raw.shape[1]//260)].reshape(-1,3).astype(np.int32)
    bins=(flat//32)@np.array([64,8,1])
    hist=np.bincount(bins,minlength=512)
    mode=int(hist.argmax())
    bg=np.median(flat[bins==mode],axis=0)
    core=np.max(np.abs(flat-bg),axis=1)<35
    if core.mean()<.37:
        # Low-contrast print on a light or dark tonal gradient.
        gray=flat.mean(1)
        if (gray>175).mean()>.78:return (248,249,250),(36,51,68)
        if (gray<85).mean()>.78:return (24,29,39),(248,249,250)
        return None
    bg=np.median(flat[core],axis=0)
    lum=np.array([.299,.587,.114])
    # Where a light foreground and a saturated background each occupy a
    # substantial fraction, favour the colour of the surrounding field.
    fg=None
    for i in np.argsort(-hist)[:25]:
        if hist[i]<len(flat)*.009:break
        color=np.median(flat[bins==i],axis=0)
        if abs((color-bg)@lum)<72:continue
        fg=color
        break
    if fg is None:fg=np.array([34,31,42] if bg@lum>134 else [255]*3)
    if abs((fg-bg)@lum)<123:
        end=np.array([0]*3 if bg@lum>=128 else [255]*3)
        for a in (.25,.45,.65,.85,1.):
            mixed=(1-a)*fg+a*end
            if abs((mixed-bg)@lum)>=118:
                fg=mixed
                break
    return tuple(map(int,bg)),tuple(map(int,fg))

def fit(raw,text,scale,family,colors=None,outline=None):
    import composite
    colors=colors or palette(raw)
    if colors is None:
        # Dense captions on photographic backgrounds need a stable local surface.
        if len(text.strip())<9:return
        field=np.median(raw.reshape(-1,3),axis=0)
        if field.mean()>135:
            colors=tuple((field*.18+207).astype(int)),(34,34,42)
        else:colors=tuple((field*.30).astype(int)),(251,251,253)
    bg,fg=colors
    h,w=raw.shape[:2]
    step=1.14
    pad=max(1,round(.045*min(w,h)))
    spec=lettering.choose(family or lettering.SANS,750,text)
    f,lines=composite.layout(text,w-2*pad,h-2*pad,True,min(146,h*.84),False,spec)
    if not f or f.size<8 or len(lines)>10:return
    # Keep digits and units on the same line where space permits.
    if len(lines)>1 and w>2*h:
        size=min(f.size,int((w-2*pad)*f.size/max(f.getlength(text),1)))
        if size>=max(8,f.size*.73):
            f=lettering.face(size,spec)
            lines=[text]
    fac=max(2,scale)
    tile=Image.new('L',(w*fac,h*fac),0)
    font=lettering.face(f.size*fac,spec)
    pen=ImageDraw.Draw(tile)
    for i,line in enumerate(lines):
        a,c,e,g=font.getbbox(line)
        left=(tile.width-e-a)//2
        top=round((tile.height-g-c)/2+(i-(len(lines)-1)*.5)*step*f.size*fac)
        if min(left+a,top+c)<0 or left+e>tile.width or top+g>tile.height:return
        width=min(max(1,round(font.size*.055)),left+a,top+c,tile.width-left-e,tile.height-top-g) if outline else 0
        pen.text((left,top),line,font=font,fill=255)
    import ink_repair
    alpha=tile.resize((w*scale,h*scale),Image.Resampling.LANCZOS) if scale!=fac else tile
    return ink_repair.compose(raw,alpha,scale,fg,outline)

def ink_extent(src,rect):
    # Extend a clipped, two-colour horizontal line only while ink continues.
    x,y,r,b=rect
    if r-x<1.8*(b-y) or b-y<12:return rect
    raw=src[y:b,x:r]
    pair=palette(raw)
    if pair is None:return rect
    margin=round((b-y)*.39)
    start=max(0,y-margin)
    part=src[start:b+margin,x:r].astype(np.int16)
    a,c=[(abs(part-color).max(2)<39).mean(1) for color in pair]
    stable=(a+c>.78)&(np.minimum(a,c)>.045)
    if stable[y-start:b-start].mean()<.55:return rect
    while y>start and stable[y-start-1] and stable[y-start]:y-=1
    while b-start<len(part) and stable[b-start] and stable[b-start-1]:b+=1
    return x,y,r,b

def finish(src,canvas,rows,tr,scale,family,unplaced,skip):
    for i,((q,s,l),value) in enumerate(zip(rows,tr)):
        if not getattr(q,'typeset_block',False) or i in skip or not value or not re.search('[가-힣]',value):continue
        rect=ink_extent(src,tuple(q))
        for j,(other,_,_) in enumerate(rows):
            if j==i or not tx.covered(rect,other):continue
            before=rect
            rect=legibility.split_edges(rect,other)
            if rect and not getattr(other,'typeset_block',False):
                # Only two verified blocks can share a midpoint. Preserve all
                # pixels belonging to a neighbour that will not be redrawn.
                ox,oy,oe,og=other
                rect=tuple(bound if changed!=old else old for old,changed,bound in
                           zip(before,rect,(oe,og,ox,oy)))
                if rect[0]>=rect[2] or rect[1]>=rect[3]:rect=None
            if not rect:break
        if not rect or tx.area(rect)<.7*tx.area(q):continue
        x,y,r,b=rect
        if min(r-x,b-y)<14:continue
        raw=src[y:b,x:r]
        tile=fit(raw,' '.join(value.split()),scale,family)
        if tile is None:continue
        canvas.paste(tile,(x*scale,y*scale))
        if unplaced is not None and i in unplaced:unplaced.remove(i)

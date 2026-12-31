"""Readable, in-place Korean for quick captions and failed local ink removal."""
import re
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw


def edge_contrast(panel, layer, dx, dy, protected=None):
    """Support low-contrast strokes without changing the colour of the text."""
    w,h=layer.size
    if min(w,h)<5 or w*h>1800000 or dx<0 or dy<0:return
    if dx+w>panel.width or dy+h>panel.height:return
    alpha=np.asarray(layer.getchannel('A'))
    core=alpha>=150
    if core.sum()<8:return
    paper=np.asarray(panel.crop((dx,dy,dx+w,dy+h)).convert('L'),np.int16)
    ink=np.asarray(layer.convert('L'),np.int16)
    weak=core & (np.abs(ink-paper)<74)
    if weak.sum()<max(6,.12*core.sum()):return
    # Only trace the weak parts. Two adjacent colours may need opposite rims.
    for dark,tone in ((False,(20,20,20)),(True,(255,255,255))):
        strokes=weak & ((ink<128)==dark)
        if not strokes.any():continue
        # Expand anti-aliased coverage, so the outline follows curved letters
        # continuously instead of drawing dots around their opaque centres.
        neighbourhood=cv.dilate(np.uint8(strokes),np.ones((5,5),np.uint8))
        rim=cv.dilate(alpha,np.ones((3,3),np.uint8))*neighbourhood
        rim[alpha>=150]=0
        if protected is not None:rim[protected]=0
        mask=Image.fromarray(np.uint8(rim*.86))
        panel.paste(tone,(dx,dy,dx+w,dy+h),mask)


def palette(tile):
    """Estimate the paper from the outer band, not the ink-heavy centre."""
    raw = np.asarray(tile.convert('RGB'))
    h, w = raw.shape[:2]
    edge = max(1, min(w, h) // 8)
    rim = np.concatenate([a.reshape(-1, 3) for a in
                          (raw[:edge], raw[-edge:], raw[:, :edge], raw[:, -edge:])])
    samples = np.concatenate((rim[::max(1,len(rim)//3000)],
                              raw.reshape(-1,3)[::max(1,w*h//1500)]))
    r, g, b = (samples.astype(np.int32) // 24).T
    codes = (r*11+g)*11+b
    bg = tuple(map(int, np.median(samples[codes == np.bincount(codes).argmax()], axis=0)))
    rgb = np.array(bg)/255
    light = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    luminance = light @ [.2126,.7152,.0722]
    return bg, ('#101010' if luminance > .19 else '#ffffff')


def safe_box(i, rows, size):
    """Trim minor OCR padding overlaps. Never paint over a neighbouring label."""
    x,y,r,b = map(int,rows[i][0])
    w,h = r-x,b-y
    if x<0 or y<0 or r>size[0] or b>size[1] or min(w,h)<9 or w*h>1800000:
        return None
    for j,(other,*_) in enumerate(rows):
        if j == i:continue
        l,t,u,v = map(int,other)
        if l>=r or t>=b or u<=x or v<=y:continue
        if v<=y+.18*h:y=v
        elif t>=b-.18*h:b=t
        elif u<=x+.14*w:x=u
        elif l>=r-.14*w:r=l
        else:return None
    if (r-x)*(b-y) < .74*w*h:return None
    return x,y,r,b


def paper_bounds(pic, box):
    """Stop at a continuous margin or frame beside a flat line of text."""
    x,y,r,b = box
    w,h = r-x,b-y
    if w < 2*h or h < 15:return box
    tile = pic.crop(box).convert('RGB')
    bg,_ = palette(tile)
    near = np.max(np.abs(np.asarray(tile,np.int16)-np.array(bg,np.int16)),2)<55
    if near.mean()<.52:return box
    bands = near.mean(0)<.08
    edges = np.flatnonzero(np.diff(np.r_[False,bands,False]))
    left,right = 0,w
    for start,end in edges.reshape(-1,2):
        if end-start<max(4,h*.12):continue
        if end<=.16*w:left=int(end)
        if start>=.84*w:right=min(right,int(start))
    if right-left<.80*w:return box
    return x+left,y,x+right,b


def panel(pic, box, text, family):
    import composite,lettering
    text = ' '.join(text.split())
    if not text or len(text)>480:return None
    x,y,r,b = box
    w,h = r-x,b-y
    pad = min(5,max(1,min(w,h)//14))
    spec = lettering.choose(family or lettering.SANS,700,text)
    if not spec[1]:return None
    # Fit glyph bounds including descenders; keep spaces when wrapping Korean.
    f,lines = composite.layout(text,w-2*pad,h-2*pad,True,spec=spec)
    if not lines or f.size<9:return None
    bounds = [f.getbbox(line) for line in lines]
    gap = max(1,round(f.size*.18))
    height = sum(d-t for l,t,u,d in bounds)+gap*(len(lines)-1)
    if height>h or any(u-l>w for l,t,u,d in bounds):return None
    bg,fg = palette(pic.crop(box))
    plate = Image.new('RGB',(w,h),bg)
    draw = ImageDraw.Draw(plate)
    top = (h-height)//2
    for line,(l,t,u,d) in zip(lines,bounds):
        draw.text(((w-u+l)//2-l,top-t),line,font=f,fill=fg)
        top += d-t+gap
    return plate


def apply(pic, image, rows, tr, active, fallback, mode, family, quick):
    """Apply only to independent rows. Keep grouped dialogue and protected art."""
    import print_overlap, row_delivery
    from text_regions import Speech
    from delivery_checks import residual
    seen = print_overlap.duplicates(rows,tr)
    placed = set()
    for i in active:
        q,source,lang = rows[i]
        text = tr[i]
        if (i in seen or lang!='일본어' or not text or text==source
                or isinstance(text,row_delivery.Pending) or not re.search('[가-힣]',text)
                or (mode and getattr(q,'caption',False))
                or getattr(q,'panel',False) or getattr(q,'parallel_read',False)):
            continue
        box = safe_box(i,rows,pic.size)
        if not box:continue
        x,y,r,b = box
        w,h = r-x,b-y
        # A broad panel can contain illustrations, not just a line of type.
        if w*h>pic.width*pic.height*.32 and h>pic.height*.44:continue
        box = paper_bounds(pic,box)
        if i not in fallback:
            if not quick or h>w or isinstance(q,Speech):
                if w<h*1.35 or h>max(88,pic.height*.12):continue
                raw = np.asarray(pic.crop(box))
                final = np.asarray(image.crop(box))
                # A frame outside the line is not leftover text. On tightly
                # cropped paper, even a third of the old strokes obscures it.
                threshold = .32 if box!=(x,y,r,b) else .40
                if residual(raw,final)<threshold:continue
        tile = panel(pic,box,text,family)
        if tile is None:continue
        # Discard fragments of the previous rendering in a trimmed margin.
        # The safe rectangle already excludes every neighbouring row.
        if box[0]>x:image.paste(pic.crop((x,y,box[0],b)),(x,y))
        if box[2]<r:image.paste(pic.crop((box[2],y,r,b)),(box[2],y))
        image.paste(tile,box)
        placed.add(i)
    if placed:fallback[:]=[i for i in fallback if i not in placed]
    return placed

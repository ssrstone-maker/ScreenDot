"""Locate upright handwritten columns using the current page only."""
from difflib import SequenceMatcher
import cv2 as cv
import numpy as np


def upright(a):
    return (a.get('vertical') and not a.get('angle') and
            a.get('role') in ('title','text') and not a.get('outline'))


def recover(pic, entries, lines, found):
    from source_map import key, area, common, union
    # For short, isolated headings the OCR can miss interspersed glyphs.
    # Only accept an ordered subsequence of three or more characters
    # starting at the same character on a free, plausible single line.
    for i,z in enumerate(entries):
        if i in found or z.get('role')!='title' or z.get('angle') or z.get('vertical'):
            continue
        target=key(z['source'])
        if not 5<=len(target)<=12:
            continue
        hits=set()
        for q,words in lines:
            x,y,r,b=q
            if b<=y or not .48*len(target)<(r-x)/(b-y)<1.8*len(target):
                continue
            if any(common(q,p)>.25*min(area(p),area(q)) for p in found.values()):
                continue
            for word in words:
                s=key(word)
                if len(s)<max(3,.4*len(target)) or not target.startswith(s[0]):
                    continue
                it=iter(target)
                if all(ch in it for ch in s):
                    hits.add(q)
        if len(hits)==1:
            found[i]=hits.pop()
    vertical = [i for i,z in enumerate(entries) if upright(z)]
    if len(vertical)<4:
        return
    rgb=np.asarray(pic)
    # A short OCR box may own the top of a longer column. Match the suffix
    # against the longer reading and split where the first box ends.
    for i in vertical:
        if i in found:
            continue
        target=key(entries[i]['source'])
        if len(target)<4:
            continue
        options=[]
        for (l,t,r,b),words in lines:
            if b-t<2.5*(r-l):
                continue
            for j in found:
                if entries[j].get('role')!='text' or entries[j].get('angle'):
                    continue
                x,y,u,v=found[j]
                if min(r,u)-max(x,l)<.65*(r-l) or abs(y-t)>r-l or not t+.16*(b-t)<v<b-.28*(b-t):
                    continue
                lead=key(entries[j]['source'])
                if len(lead)<2:
                    continue
                if not any(key(w).startswith(lead) for w in words) or not any(SequenceMatcher(None,target,key(w)).ratio()>.55 for w in words):
                    continue
                z=(l,v,r,b)
                if not any(common(z,q)>.30*min(area(q),area(z)) for q in found.values()):
                    options.append(z)
        if len(set(options))==1:
            found[i]=options[0]
    # A run of adjacent columns can enclose a gap even when two different
    # readers disagree on the characters. Require real tall ink on paper
    # between *both* matched neighbours, never extrapolate into the artwork.
    for i in vertical:
        if i in found or i-1 not in found or i+1 not in found:
            continue
        if not upright(entries[i-1]) or not upright(entries[i+1]):
            continue
        before,after=found[i-1],found[i+1]
        left,right=sorted((before,after))
        l,t,r,b=left[2],min(left[1],right[1]),right[0],max(left[3],right[3])
        if not 14<r-l<.46*(b-t) or abs(left[1]-right[1])>r-l:
            continue
        if not 2.5<(b-t)/min(right[2]-right[0],left[2]-left[0])<22:
            continue
        if len(key(entries[i]['source']))<9:
            continue
        hits=[q for q,words in lines if l<(q[0]+q[2])*.5<r and q[3]-q[1]>.60*(b-t)
              and abs(q[1]-t)<.25*(b-t) and q[2]-q[0]<1.1*(r-l)
              and any(len(key(w))>=4 for w in words)]
        if not hits:
            continue
        x,y,u,v=union(hits)
        z=(l,y,r,v)
        if x>l+.2*(r-l) or u<r-.2*(r-l) or any(common(z,q)>.05*area(z) for q in found.values()):
            continue
        tile=rgb[y:v,l:r]
        if (tile.min(2)>185).mean()<.50 or (np.ptp(tile,axis=2)>55).mean()>.05:
            continue
        if any((p.max(2)<150).mean()<.025 for p in np.array_split(tile,3,axis=1)):
            continue
        found[i]=z


def select(pic,regions,found):
    """Use a new response only during first layout. Never used on re-detect."""
    from source_map import area,common
    for i,q in list(found.items()):
        a=regions[i]
        if a.get('local') or a.get('role') in ('caption','dialogue','logo'):
            continue
        if a.get('role')=='title' and (a.get('emphasis') or a.get('outline')):
            if area(q)>1.12*area(a['box']) and common(q,a['box'])>.85*area(a['box']):
                del found[i]
            continue
        if not a.get('angle'):
            continue
        if common(q,a['box'])<.68*max(area(q),area(a['box'])):
            del found[i]
    active=[i for i,a in enumerate(regions) if upright(a) and not a.get('local')]
    if len(active)<4:
        return
    rgb=np.asarray(pic)
    for i in active:
        if i not in found:
            continue
        q=regions[i]['box']
        l,t,r,b=q
        if not 0<=l<r<=pic.width or not 0<=t<b<=pic.height or b-t<1.4*(r-l):
            continue
        tile=rgb[t:b,l:r]
        if not .018<(tile.max(2)<155).mean()<.65 or (tile.min(2)>183).mean()<.35:
            continue
        # Reject a loose OCR replacement if it swallows an independent
        # neighbour, drops part of a column, or moves the text off its ink.
        candidate=found[i]
        same=common(candidate,q)
        if (same<.84*max(area(candidate),area(q)) or
            any(common(candidate,regions[j]['box'])>common(q,regions[j]['box'])+.025*area(q)
                for j in active if j!=i)):
            del found[i]


def columns(pic,regions,claimed,protected,render):
    """Remove ink components, preserving drawings extending beyond a column."""
    candidates=[i for i,a in enumerate(regions) if i not in claimed and upright(a)
                and a.get('auto_margin') and a.get('ink') and len(a['ink'])==7
                and a['box'][3]-a['box'][1]>1.6*(a['box'][2]-a['box'][0])>18]
    if len(candidates)<5:
        return
    import letter_pass,decorated_stock
    from paper_layout import Patch
    from source_map import common
    from PIL import Image
    if pic.width*pic.height>4600000:
        return
    rgb=np.asarray(pic)
    neutral=np.ptp(rgb,axis=2)
    pen=(rgb.max(2)<147)&(neutral<46)
    n,ids,st,_=cv.connectedComponentsWithStats(np.uint8(pen))
    owner=np.zeros(pen.shape,np.uint8)
    for i in candidates:
        l,t,r,b=regions[i]['box']
        if 0<=l<r<=pic.width and 0<=t<b<=pic.height:
            owner[t:b,l:r]=1
    # A slanted final letter can drift into the gutter below a shorter
    # column. Only bridge narrow gaps flanked by two recognised columns.
    typical=int(np.median([regions[i]['box'][2]-regions[i]['box'][0] for i in candidates]))
    span=min(45,2*(typical//2)+1)
    owner=cv.morphologyEx(owner,cv.MORPH_CLOSE,np.ones((1,span),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)|owner
    coverage=np.bincount(ids[owner>0],minlength=n)/np.maximum(1,st[:,4])
    sizes=st[:,2:4].max(1)
    for i in candidates:
        a=regions[i]
        color=decorated_stock.ink(a['ink'])
        if not color or max(color)>103 or not any('가'<=c<='힣' for c in a['ko']):
            continue
        l,t,r,b=a['box']
        w,h=r-l,b-t
        if w>140 or h>1300 or not 0<=l<r<=pic.width or not 0<=t<b<=pic.height:
            continue
        pad=min(16,max(5,w//2))
        q=(max(0,l-pad),max(0,t-pad),min(pic.width,r+pad),min(pic.height,b+pad))
        if any(common(q,z) for z in protected):
            continue
        raw=np.asarray(pic.crop(q))
        x,y=l-q[0],t-q[1]
        focus=raw[y:y+h,x:x+w]
        if (focus.min(2)>190).mean()<.44 or (np.ptp(focus,axis=2)>54).mean()>.16:
            continue
        paper=focus[focus.min(2)>190]
        if np.median(paper)<216:
            continue
        sub=ids[q[1]:q[3],q[0]:q[2]]
        # Follow complete connected strokes through shared column seams.
        # Ink that continues far outside the union belongs to the drawing.
        valid=(coverage>.59)&(sizes<max(68,2.65*w))
        valid[0]=False
        kept=valid[sub]
        if kept.mean()<.006:
            continue
        # Preserve thin contours connected to nearby art and its coloured fills.
        guard=decorated_stock.grow(((sub>0)&~kept)|(np.ptp(raw,axis=2)>49),1)
        mask=decorated_stock.grow(kept,3)&~guard
        neutral=np.median(paper,axis=0)
        tile=raw.copy()
        tile[mask]=neutral
        panel=Image.fromarray(tile)
        try:
            layer=render(dict(a,align='center'),w-2,h-2)
        except (ValueError,cv.error,OSError):
            continue
        if a.get('_pen') and not isinstance(render,letter_pass.LetterPass):
            # Check the actual surviving drawing after erasure. A hand, bowl
            # or other outline may protrude into the bottom of the column.
            free=tile[y:y+h,x:x+w].min(2)>170
            room=cv.erode(np.uint8(free),np.ones((3,3),np.uint8))
            for x0,y0,x1,y1 in a.get('guards',[]):
                if x0<r and y0<b and x1>l and y1>t:
                    room[max(0,y0-t-1):y1-t+1,max(0,x0-l-1):x1-l+1]=0
            offset=fit_clear(layer,room,a.get('_top_aligned'))
            if offset is None and h>90:
                for ratio in (.95,.90,.85,.78,.70):
                    try:
                        smaller=render(dict(a,align='center'),round((w-2)*ratio),round(h*ratio))
                    except (ValueError,OSError,cv.error):
                        break
                    offset=fit_clear(smaller,room,a.get('_top_aligned'))
                    if offset is not None:
                        layer=smaller
                        break
        else:
            offset=None
        dx,dy=offset if offset is not None else ((w-layer.width)//2,(h-layer.height)//2)
        letter_pass.place(render,panel,layer,(x+dx,y+dy))
        yield Patch([i],q,None,panel)


def fit_clear(layer,room,top=False):
    h,w=room.shape
    if layer.width>w or layer.height>h:
        return
    x=(w-layer.width)//2
    y=min((h-layer.height)//2,max(1,w//8)) if top else (h-layer.height)//2
    ink=np.uint8(np.asarray(layer.getchannel('A'))>40)
    if not np.any(ink & (1-room[y:y+layer.height,x:x+layer.width])):
        return x,y
    score=cv.matchTemplate(1-room,ink,cv.TM_CCORR)
    yy,xx=np.where(score<.5)
    if len(xx):
        j=np.argmin((yy-y)**2+2*(xx-x)**2)
        return int(xx[j]),int(yy[j])

def place_on_clean(page,staged,pens,regions,protected,scale):
    """Test actual glyph alpha against finished art, not a partially cleaned tile."""
    from PIL import Image
    from stroke_ownership import stencil
    occupied=[]
    for index,i in pens:
        a=regions[i]
        coords=a['box']
        rect=tuple(c*scale for c in coords)
        left,top,right,bottom=rect
        layer,at=staged.overlays[index]
        if layer.width>right-left or layer.height>bottom-top:continue
        tile=np.asarray(page.crop(rect))
        light=(tile.min(2)>170)&(np.ptp(tile,axis=2)<75)
        if light.mean()<.45:continue
        guards=[tuple(c*scale for c in q) for q in (*protected,*a.get('guards',[]))]
        if a.get('role')=='title' or a.get('face')=='brush':
            for z in regions:
                if z is a or not z.get('_pen') or not z.get('vertical'):continue
                x,y,r,b=z['box']
                if y>coords[1]+.55*(coords[3]-coords[1]) and y<coords[3] and r>coords[0] and x<coords[2]:
                    guards.append(tuple(c*scale for c in z['box']))
        room=np.uint8(light & ~stencil(rect,guards+occupied))
        room=cv.erode(room,np.ones((2*scale+1,)*2,np.uint8))
        placed=None
        for ratio in (1,.95,.90,.85,.8,.75,.7,.65,.6):
            shape=tuple(max(1,round(d*ratio)) for d in layer.size)
            if ratio<1 and min(shape)<11*scale:break
            image=layer if ratio==1 else layer.resize(shape,Image.Resampling.LANCZOS)
            offset=fit_clear(image,room,a.get('_top_aligned'))
            if offset is None:continue
            dx,dy=offset
            placed=image,(left+dx,top+dy)
            break
        if placed is not None:
            staged.overlays[index]=placed
            layer,at=placed
        else:
            import layout_proof
            layout_proof.warn(a,'그림과 손글씨 간격 확인')
        occupied.append((*at,at[0]+layer.width,at[1]+layer.height))

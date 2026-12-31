"""Reconstruct continuous printed lines split into multiple translation entries."""
import math
import re
import cv2 as cv
import numpy as np
from PIL import Image
import letter_pass


def repeated(pic, ink, rim, count):
    """Find equally sized repetitions bearing the same colored keyline."""
    rgb = np.asarray(pic)
    def near(color, tol):
        return cv.inRange(rgb, tuple(max(0,c-tol) for c in color),
                          tuple(min(255,c+tol) for c in color))
    seed = near(ink, 55) & cv.dilate(near(rim, 50), np.ones((7,7), np.uint8))
    if not seed.any():
        return []
    for pad in (3, 6, 10, 15):
        fused = cv.dilate(seed, np.ones((2*pad+1,)*2, np.uint8))
        _, _, stats, _ = cv.connectedComponentsWithStats(fused)
        candidates = []
        for x,y,w,h,size in stats[1:].tolist():
            w -= 2*pad
            h -= 2*pad
            if min(w,h) < 9 or size < 160 or not .26 < w/h < 3.8:
                continue
            x += pad
            y += pad
            if (seed[y:y+h,x:x+w]>0).mean() < .08:
                continue
            candidates.append((x,y,w,h))
        options = set()
        for _,_,w,h in candidates:
            group = tuple(sorted((x,y,u,v) for x,y,u,v in candidates
                                 if .81 < u/w < 1.22 and .81 < v/h < 1.22))
            if len(group) == count:
                options.add(group)
        if len(options) == 1:
            return [(max(0,x-2),max(0,y-2),min(pic.width,x+w+2),min(pic.height,y+h+2))
                    for x,y,w,h in sorted(options.pop(),key=lambda p:p[1])]
    return []


def find_strips(rgb, y0, y1, slope, colors):
    crop = rgb[y0:y1]
    marks = np.zeros(crop.shape[:2], np.uint8)
    for k, ink in enumerate(colors, 1):
        mask = cv.inRange(crop, tuple(max(c-92,0) for c in ink), tuple(min(c+92,255) for c in ink))
        marks[mask>0] = k
    _, ids, stats, _ = cv.connectedComponentsWithStats(np.uint8(marks>0))
    x,y,w,h,size = stats.T
    valid = (size>=3)&(w<rgb.shape[1]*.16)&(h<rgb.shape[1]*.15)&(size>.14*w*h)
    valid[0] = False
    yy,xx = np.where(valid[ids])
    if not len(xx):
        return
    tone = marks[yy,xx]
    flat = np.rint(yy-slope*xx).astype(int)
    offset = flat.min()
    flat -= offset
    from speech_runs import bands
    for top,bottom in bands(np.bincount(flat) > .014*rgb.shape[1]):
        if bottom-top < 7:
            continue
        inside = (flat>=top-2)&(flat<bottom+2)
        xs,ys,inks = xx[inside], yy[inside], tone[inside]
        hist = np.zeros((crop.shape[1],len(colors)),np.int32)
        np.add.at(hist,(xs,inks-1),1)
        active = np.flatnonzero(hist.max(1)>0)
        order = hist.argmax(1)[active]
        cuts = (np.diff(order)!=0)|(np.diff(active)>max(9, .65*(bottom-top)))
        row = []
        for seg in np.split(active,np.flatnonzero(cuts)+1):
            l,r = int(seg[0]),int(seg[-1])+1
            portion = (xs>=l)&(xs<r)
            if portion.sum()<10 or r-l<3:
                continue
            t,b = int(ys[portion].min())+y0,int(ys[portion].max())+y0+1
            if b-t < max(5, .34*(bottom-top)):
                continue
            color = colors[hist[seg].sum(0).argmax()]
            row.append((color,(l,t,r,b)))
        if row:
            yield row


def split_joined(pic, entries, lines):
    """Split one exact multi-phrase OCR match at a measured fill transition."""
    from source_map import key
    result=[]
    pairs={}
    for a,b in zip(entries,entries[1:]):
        if (a['role']!=b['role'] or a['role'] not in ('title','caption','text') or
                a['angle'] or b['angle'] or a['ink']==b['ink']):
            continue
        if not all(re.fullmatch('#[a-fA-F0-9]{6}',z['ink']) and key(z['source']) for z in (a,b)):
            continue
        pairs[key(a['source'])+key(b['source'])]=(a,b)
    if not pairs:
        return lines
    rgb=np.asarray(pic)
    for q,words in lines:
        pair=next((pairs[key(w)] for w in words if key(w) in pairs),None)
        x,y,r,b=q
        if pair and r-x>2*(b-y):
            palette=[tuple(bytes.fromhex(z['ink'][1:])) for z in pair]
            strips=list(find_strips(rgb[:,:r],y,b,0,palette))
            runs=[(color,box) for row in strips for color,box in row if box[0]>=x-2]
            if [color for color,_ in runs]==palette:
                result.extend((box,[z['source']]) for (_,box),z in zip(runs,pair))
                continue
        result.append((q,words))
    return result


def recover(pic, entries, found):
    # Do not use stale API rectangles. Require two independent OCR anchors
    # bracketing the gap, and an exact pigment sequence across all the runs.
    import source_map as sm
    start = 0
    while start < len(entries):
        first = entries[start]
        end = start+1
        while end < len(entries) and entries[end]['role']==first['role'] and abs(entries[end]['angle']-first['angle'])<=2:
            end += 1
        group = list(range(start,end))
        start = end
        if first['role'] not in ('title','caption','text') or abs(first['angle'])>24:
            continue
        anchors = [i for i in group if i in found]
        if len(anchors)<2 or len(anchors)==len(group):
            continue
        group = list(range(anchors[0],anchors[-1]+1))
        if len(group)<3 or any(not re.fullmatch('#[0-9a-fA-F]{6}',entries[i]['ink']) for i in group):
            continue
        expected = [tuple(bytes.fromhex(entries[i]['ink'][1:])) for i in group]
        colors = list(dict.fromkeys(expected))
        if not 2<=len(colors)<=4 or not any(np.ptp(c)>100 for c in colors):
            continue
        if any(min(c)>130 for c in colors):
            continue
        x,t,r,b = sm.union([found[i] for i in anchors])
        if b-t > .50*pic.height or (not first['angle'] and b-t>100):
            continue
        rgb = np.asarray(pic)
        pad = max(6,round(.10*(b-t)))
        slope = math.tan(math.radians(first['angle']))
        strips = list(find_strips(rgb,max(t-pad,0),min(b+pad,pic.height),slope,colors))
        spans = [item for row in strips for item in row]
        for j in range(len(spans)-len(group)+1):
            sample = spans[j:j+len(group)]
            if [c for c,q in sample]!=expected:
                continue
            proposals = dict(zip(group,[q for c,q in sample]))
            if any(sm.common(found[i],proposals[i])<.48*min(sm.area(found[i]),sm.area(proposals[i])) for i in anchors):
                continue
            if any((rgb[v:d,u:s].min(2)>215).mean()<.36 for u,v,s,d in proposals.values()):
                continue
            if any(sm.common(z,q)>.30*min(sm.area(z),sm.area(q)) for q in proposals.values()
                   for i,z in found.items() if i not in proposals):
                continue
            found.update(proposals)
            break


def rows(pic, regions, protect, render):
    """Lay out tilted runs on their own baselines, keeping adjacent rows apart."""
    from paper_layout import Patch
    from source_map import union, common
    rgb = np.asarray(pic)
    start = 0
    while start < len(regions):
        a = regions[start]
        end = start+1
        while end<len(regions) and regions[end]['role']==a['role'] and abs(regions[end]['angle']-a['angle'])<=2:
            end += 1
        group = list(range(start,end))
        start = end
        if a['role'] not in ('title','caption') or not 4<=abs(a['angle'])<=22 or len(group)<3:
            continue
        if any(not regions[i].get('reidentified') or regions[i]['outline'].upper() not in ('','#FFFFFF') or
               not re.fullmatch('#[a-fA-F0-9]{6}',regions[i]['ink']) for i in group):
            continue
        keys = []
        for i in group:
            z = regions[i]
            src = z['source'].splitlines()
            ko = z['ko'].splitlines()
            if len(src)!=len(ko):
                keys = []
                break
            keys.extend((i,tuple(bytes.fromhex(z['ink'][1:])),text) for text in ko)
        colors = list(dict.fromkeys(c for _,c,_ in keys))
        if len(colors)!=2 or max(min(c) for c in colors)>105:
            continue
        l,t,r,b = union(regions[i]['box'] for i in group)
        if (b-t)*(r-l)>1500000:
            continue
        slope = math.tan(math.radians(a['angle']))
        spans = list(find_strips(rgb[:,:min(pic.width,r+max(20,(r-l)//10))],max(0,t-5),b+5,slope,colors))
        proposals = []
        for row in spans:
            for j,(color,q) in enumerate(row):
                if len(proposals)>=len(keys):
                    break
                i,expected,text = keys[len(proposals)]
                if color!=expected:
                    if proposals and not re.search(r'\w',text) and set(text)<=set('!！?？'):
                        proposals.append((i,text,color,q))
                    elif proposals and re.search('[!！?？]$',proposals[-1][1]) and q[2]-q[0]<1.4*(q[3]-q[1]):
                        k,prev,ink,box = proposals[-1]
                        proposals[-1]=(k,prev,ink,union((box,q)))
                    continue
                proposals.append((i,text,color,q))
        if len(proposals)!=len(keys):
            continue
        if any(common(q,z) for _,text,c,q in proposals if re.search('[가-힣]',text) for z in protect):
            continue
        if any(common(q,regions[i]['box'])==0 for i,text,c,q in proposals):
            continue
        # Use the observed, unskewed ink height for fitting, not the tall
        # axis-aligned rectangle enclosing a long diagonal line.
        prepared = []
        for i,text,c,q in proposals:
            if not re.search('[가-힣]',text):
                continue
            x,y,u,v = q
            tile = rgb[y:v,x:u]
            if (tile.min(2)>210).mean()<.40:
                break
            match = (np.max(abs(tile.astype(np.int16)-c),2)<110)
            py,px = np.where(match)
            if not len(px):
                break
            flat = py-slope*px
            center = (v-y-1-slope*(u-x-1))/2
            expected = max(7,v-y-abs(slope)*(u-x)*.83)
            band = flat[abs(flat-center)<.72*expected+2]
            if not len(band):
                break
            lo,hi = np.percentile(band,[.5,99.5])
            h = int(hi-lo+1)
            if h<7:
                break
            middle = int(y+(lo+hi+slope*(u-x))/2)
            style = dict(regions[i],ko=text,align='center',angle=0,outline='',single_line=True)
            try:
                layer = render(style,u-x,h+4)
            except (OSError,ValueError,cv.error):
                break
            layer = layer.rotate(-a['angle'], Image.Resampling.BICUBIC, expand=True)
            margin = 3
            x0,y0 = max(0,x-margin), max(0,y-margin)
            x1,y1 = min(pic.width,u+margin),min(pic.height,v+margin)
            region = rgb[y0:y1,x0:x1]
            yy,xx = np.indices(region.shape[:2])
            z = yy+y0-y-slope*(xx+x0-x)
            target = np.max(abs(region.astype(np.int16)-c),2)<120
            if re.search('[!！?？]$',text):
                target |= region.max(2)<120
            core = np.uint8(target&(z>=lo-4)&(z<=hi+4))
            mask = (cv.dilate(core,np.ones((5,5),np.uint8))>0)&(region.min(2)<249)
            if (region[mask].size==0 or mask.mean()>.64):
                break
            mask &= (xx+x0>=x-1)&(xx+x0<=u)
            # Keep decorative pigments beside a monochrome run.
            if max(c)<96:
                mask &= (np.ptp(region,axis=2)<36)
            prepared.append(((x0,y0,x1,y1),mask,layer,((x+u-layer.width)//2,middle-layer.height//2)))
        else:
            if not prepared:
                continue
            rect = union(q for q,_,_,_ in prepared)
            left,top,right,bottom = rect
            panel = pic.crop(rect)
            for (x,y,u,v),mask,layer,(lx,ly) in prepared:
                panel.paste((255,255,255),(x-left,y-top,u-left,v-top),Image.fromarray(mask))
                letter_pass.place(render,panel,layer,(lx-left,ly-top))
            yield Patch([i for i in group if re.search('[가-힣]',regions[i]['ko'])],rect,None,panel)


def keyline(pic,a,*,mask_only=False):
    """Remove a repeated effect with a dark chromatic rim and white outer keyline."""
    if not ((mask_only or a.get('reidentified')) and a['role']=='effect' and a['vertical'] and
            all(re.fullmatch('#[a-fA-F0-9]{6}',a[k]) for k in ('ink','outline'))):
        return
    fill,rim = [tuple(bytes.fromhex(a[k][1:])) for k in ('ink','outline')]
    if min(np.ptp(fill),np.ptp(rim))<60:
        return
    l,t,r,b = a['box']
    p = max(4,min(20,(r-l)//4))
    margin = 3*p
    q = max(0,l-margin),max(0,t-margin),min(pic.width,r+margin),min(pic.height,b+margin)
    rgb = np.asarray(pic.crop(q))
    def near(color):
        return cv.inRange(rgb,tuple(max(0,c-63) for c in color),tuple(min(255,c+63) for c in color))
    kernel = np.ones((2*p+1,)*2,np.uint8)
    strokes = near(fill)
    if mask_only:
        # The API may round a pastel fill to the fully saturated hue.
        strokes=cv.inRange(rgb,tuple(max(0,c-85) for c in fill),tuple(min(255,c+113) for c in fill))
    yy,xx = np.indices(strokes.shape)
    strokes[(xx+q[0]<l)|(xx+q[0]>=r)|(yy+q[1]<t)|(yy+q[1]>=b)] = 0
    outline = near(rim)&cv.dilate(strokes,kernel)
    if min((strokes>0).mean(),(outline>0).mean())<(.018 if mask_only else .035):
        return
    white = np.uint8((rgb.min(2)>190)&(np.ptp(rgb,axis=2)<35))*255
    if mask_only:
        # A surrounding garment may have the same hue as the outline.
        # Limit the rim to the local glyph stroke and the pale fringe to
        # a second, narrower band. Keep the white panel beyond it intact.
        radius=max(2,round(.55*p))
        close=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
        outline &= cv.dilate(strokes,close)
        if np.count_nonzero(outline)<.24*np.count_nonzero(strokes):
            return
        radius=max(2,round(.31*p))
        kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
    wipe = strokes|outline|(white&cv.dilate(outline,kernel))
    wipe = cv.morphologyEx(wipe,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    wipe = cv.dilate(wipe,np.ones((5,5),np.uint8))
    if (wipe>0).mean()>.70:
        return
    if mask_only:
        return q,wipe
    return q, Image.fromarray(cv.inpaint(rgb,wipe,5,cv.INPAINT_NS)), Image.fromarray(wipe)


def complete_lines(pic,regions,protected,render,claimed):
    """Restore a single mixed-ink row using its own deskewed baseline."""
    from paper_layout import Patch
    from source_map import common
    from speech_runs import bands
    for i,a in enumerate(regions):
        if (i in claimed or a['role'] not in ('title','caption','text') or a.get('vertical')
                or not a.get('auto_margin') or a['outline'].upper() not in ('','#FFFFFF') or abs(a['angle'])>26
                or not re.fullmatch('#[a-fA-F0-9]{6}',a['ink']) or '\n' in a['ko']):
            continue
        x,y,r,b=a['box']
        w,h=r-x,b-y
        if w<1.7*h or min(w,h)<10 or w*h>1700000 or any(common(a['box'],q) for q in protected):
            continue
        # Adjacent plain lines at the same angle must also avoid erasing
        # their neighbours when the axis-aligned OCR rectangles intersect.
        if not a.get('emphasis') and not (a['angle'] and any(
            z.get('emphasis') and abs(a['angle']-z['angle'])<3 and (common(a['box'],z['box']) or abs(y-z['box'][3])<4*h)
            for z in regions)):
            continue
        palette=[tuple(bytes.fromhex(value[1:])) for value in [a['ink']]+[c for _,c in a.get('emphasis',[])]]
        if any(min(c)>125 for c in palette):
            continue
        pad=3
        q=(max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad))
        rgb=np.asarray(pic.crop(q))
        if (rgb.min(2)>211).mean()<.4:
            continue
        labels=np.zeros(rgb.shape[:2],np.uint8)
        for j,c in enumerate(palette,1):
            mask=cv.inRange(rgb,tuple(max(0,ch-93) for ch in c),tuple(min(255,ch+93) for ch in c))
            labels[mask>0]=j
        yy,xx=np.indices(labels.shape)
        slope=math.tan(math.radians(a['angle']))
        axis=yy-slope*xx
        strip=np.rint(axis-axis.min()).astype(int)
        projection=np.bincount(strip[labels>0])
        runs=bands(projection>=max(2,.018*w))
        if not runs:
            continue
        center=float((strip.max()+strip.min())*.5)
        lo,hi=max(runs,key=lambda z:(z[1]-z[0])-.95*abs((z[1]+z[0])*.5-center))
        if hi-lo<7 or abs((lo+hi)*.5-center)>.32*h:
            continue
        core=(labels>0)&(strip>=lo-3)&(strip<=hi+2)
        if not core.any() or np.ptp(xx[core])<w*.6:
            continue
        field=cv.dilate(np.uint8(core),np.ones((5,5),np.uint8))>0
        if not a.get('emphasis'):
            field &= np.ptp(rgb,axis=2)<50
        if field.mean()>.96:
            continue
        style=dict(a,angle=0,single_line=True,align='center',outline='')
        try:
            layer=render(style,w,min(h,hi-lo+4))
        except (ValueError,cv.error,OSError):
            continue
        if a['angle']:
            layer=layer.rotate(-a['angle'],Image.Resampling.BICUBIC,expand=True)
        layer=layer.crop(layer.getbbox())
        factor=min(1,rgb.shape[1]/layer.width,rgb.shape[0]/layer.height)
        if factor<1:
            layer=layer.resize((max(1,int(factor*layer.width)),max(1,int(factor*layer.height))),Image.Resampling.LANCZOS)
        arr=rgb.copy()
        arr[field]=np.median(rgb[rgb.min(2)>211],axis=0)
        tile=Image.fromarray(arr)
        letter_pass.place(render,tile,layer,((tile.width-layer.width)//2,(tile.height-layer.height)//2))
        yield Patch([i],q,None,tile)


def effects(pic,regions,claimed,protected,render,texture):
    """Share restoration context across a repeated, outlined sound effect."""
    from collections import defaultdict
    from paper_layout import Patch
    from source_map import union,common
    import decorated_stock
    groups=defaultdict(list)
    for i,a in enumerate(regions):
        if (i not in claimed and a.get('auto_margin') and a['role']=='effect' and
                a.get('vertical') and not a['angle'] and a['outline'] and re.search('[가-힣]',a['ko'])):
            groups[a['source'],a['ink'],a['outline']].append(i)
    for group in groups.values():
        if len(group)<2:
            continue
        rect=union([regions[i]['box'] for i in group])
        if max(rect[2]-rect[0],rect[3]-rect[1])>650:
            continue
        layers=[]
        for i in group:
            a=regions[i]
            x,y,r,b=a['box']
            if not 14<r-x<160 or not 25<b-y<360:
                break
            data=keyline(pic,a,mask_only=True)
            if not data:
                break
            q,wipe=data
            if any(common(q,z) for z in protected):
                break
            try:
                layer=render(a,r-x,b-y)
            except (ValueError,OSError,cv.error):
                break
            # Follow the effect's ink axis, even when the model returned
            # upright glyphs. Add a second rim only if white surrounds the ink.
            raw=np.asarray(pic.crop(q))
            yy,xx=np.where(wipe>0)
            if yy.size>30 and np.ptp(yy)>1.1*np.ptp(xx):
                axis=np.linalg.eigh(np.cov(xx,yy))[1][:,-1]
                angle=math.degrees(math.atan2(-axis[0],axis[1]))
                angle=(angle+90)%180-90
                if 6<=abs(angle)<=32:
                    layer=layer.rotate(-angle,Image.Resampling.BICUBIC,expand=True)
            if (raw[wipe>0].min(1)>210).mean()>.07:
                radius=max(1,min(6,(r-x)//19))
                margin=radius+1
                alpha=np.pad(np.asarray(layer.getchannel('A')),margin)
                rim=cv.dilate(alpha,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2))
                white=Image.new('RGBA',(rim.shape[1],rim.shape[0]),'white')
                white.putalpha(Image.fromarray(rim))
                white.alpha_composite(layer,(margin,margin))
                layer=white
            layers.append((q,wipe,layer,((x+r-layer.width)//2,(y+b-layer.height)//2)))
        if len(layers)!=len(group):
            continue
        rect=union([z[0] for z in layers])
        l,t,r,b=rect
        mask=np.zeros((b-t,r-l),bool)
        for (u,v,x,y),wipe,_,_ in layers:
            mask[v-t:y-t,u-l:x-l]|=wipe>0
        tile=decorated_stock.restore(pic,rect,mask,texture)
        for _,_,layer,(x,y) in layers:
            letter_pass.place(render,tile,layer,(x-l,y-t))
        yield Patch(group,rect,None,tile)


def slanted_pen(pic,regions,claimed,protected,render):
    """A dark effect spanning more than one light panel colour."""
    from paper_layout import Patch
    from source_map import common
    import decorated_stock
    for i,a in enumerate(regions):
        if i in claimed or not (a.get('vertical') and a.get('role')=='effect'
                and a.get('auto_margin') and not a['outline'] and re.search('[가-힣]',a['ko'])):
            continue
        color=decorated_stock.ink(a['ink'])
        q=a['box']
        l,t,r,b=q
        if not color or max(color)>80 or any(common(q,z) for z in protected):
            continue
        if not 24<r-l<210 or not 1.4*(r-l)<b-t<430:
            continue
        tile=np.asarray(pic.crop(q))
        core=tile.max(2)<127
        if not .025<core.mean()<.35 or (tile.mean(2)>178).mean()<.55:
            continue
        _,idx,st,_=cv.connectedComponentsWithStats(np.uint8(core))
        keep=(st[:,2]<.65*(r-l))&(st[:,3]<.46*(b-t))&(st[:,4]>2)
        keep &= (st[:,0]>0)&(st[:,1]>0)&(st[:,0]+st[:,2]<r-l)&(st[:,1]+st[:,3]<b-t)
        keep[0]=False
        core=keep[idx]
        yy,xx=np.where(core)
        if len(yy)<60 or np.ptp(yy)<.6*(b-t):
            continue
        slope,offset=np.polyfit(yy,xx,1)
        angle=-math.degrees(math.atan(slope))
        if not 8<abs(angle)<37 or np.std(xx-slope*yy)>.19*(r-l):
            continue
        mask=decorated_stock.grow(core,2)
        panel=Image.fromarray(cv.inpaint(tile,np.uint8(mask)*255,3,cv.INPAINT_NS))
        try:
            layer=render(dict(a,angle=0,one_column=True),max(12,round(4*np.std(xx-slope*yy))),int(np.ptp(yy)))
        except (ValueError,OSError,cv.error):
            continue
        layer=layer.rotate(-angle,Image.Resampling.BICUBIC,expand=True)
        if layer.width>r-l or layer.height>b-t:
            layer.thumbnail((r-l,b-t),Image.Resampling.LANCZOS)
        cx=offset+slope*(b-t)/2
        letter_pass.place(render,panel,layer,(min(r-l-layer.width,max(0,round(cx-layer.width/2))),(b-t-layer.height)//2))
        yield Patch([i],q,None,panel)

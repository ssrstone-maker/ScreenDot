"""Second pass for contiguous display lettering and ink crossing an illustration.

The source image is authoritative. Rebuild the local background from the
original strokes only, before scaling, restoring guards and placing glyphs.
"""
import math
import cv2 as cv
import numpy as np
from PIL import Image


def grow(mask,r):
    return cv.dilate(np.uint8(mask),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1)))!=0


def adjacent(a,b,pad):
    x,y,r,d=a
    l,t,u,v=b
    return min(r,u)+pad>max(x,l) and min(d,v)+pad>max(y,t)


def groups(ids,regions):
    todo=set(ids)
    while todo:
        group=[min(todo)]
        todo.remove(group[0])
        for i in group:
            x,y,r,b=regions[i]['box']
            for j in sorted(todo):
                z=regions[j]['box']
                if adjacent((x,y,r,b),z,.95*min(r-x,b-y,z[2]-z[0],z[3]-z[1])):
                    todo.remove(j)
                    group.append(j)
        yield group


def rect_mask(shape,q):
    a=np.zeros(shape,bool)
    l,t,r,b=q
    a[max(0,t):max(0,b),max(0,l):max(0,r)]=True
    return a


def restore_print(raw,current,entries):
    # A saturated title crossing a change of stock (e.g. paper to photo).
    # Component ownership, not the order of overlapping boxes, decides removal.
    if len(entries)<2 or len(entries)>18:return
    hue=cv.cvtColor(raw,cv.COLOR_RGB2HSV)
    ink=np.zeros(hue.shape[:2],bool)
    for a,q in entries:
        rgb=np.array(list(bytes.fromhex(a['ink'][1:])),np.uint8)
        h,s,v=map(int,cv.cvtColor(rgb[None,None,:],cv.COLOR_RGB2HSV)[0,0])
        if s<105 or v<120:return
        dist=np.abs(hue[:,:,0].astype(int)-h)
        same=(np.minimum(dist,180-dist)<10)&(hue[:,:,1]>max(60,s*.48))&(hue[:,:,2]>v*.54)
        _,lab,stats,_=cv.connectedComponentsWithStats(np.uint8(same))
        field=rect_mask(same.shape,q)
        votes=np.bincount(lab[field],minlength=len(stats))
        owned=(votes>.90*stats[:,4])&(votes>max(6,field.sum()*.001))
        owned[0]=False
        picked=owned[lab]
        if not .13<picked[field].mean()<.79:return
        ink|=picked
    # Only supersede the existing method if substantial original color survived.
    delta=cv.absdiff(raw,current).max(2)
    if (delta[ink]<45).mean()<.065:return
    holes=grow(ink,max(2,min(5,round(math.sqrt(ink.sum())/80))))
    if holes.mean()>.75:return
    fill=cv.inpaint(raw,np.uint8(holes),4,cv.INPAINT_NS)
    return fill,holes


def restore_logo(raw,current,entries):
    # Enclosed light stroke shared by a display word. The API can split a
    # single connected keyline into pieces with an unassigned gap between them.
    if len(entries)>18:return
    white=np.uint8(raw.min(2)>230)
    contours,_=cv.findContours(white,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    field=np.zeros(white.shape,bool)
    for a,q in entries:field|=rect_mask(field.shape,q)
    mask=np.zeros_like(white)
    for c in contours:
        x,y,w,h=cv.boundingRect(c)
        if w<24 or h<16 or cv.contourArea(c)<.18*w*h:continue
        inside=np.zeros_like(white)
        cv.drawContours(inside,[c],0,1,cv.FILLED)
        inside=inside>0
        if field[inside].mean()>.78 and .09<white[inside].mean()<.68:
            mask[inside]=1
    if mask.sum()<field.sum()*.32:return
    for a,q in entries:
        if mask[rect_mask(field.shape,q)].mean()<.21:return
    if (np.mean(current[mask>0].min(1)>225)<.02 and
            np.mean(cv.absdiff(current,raw)[mask>0].max(1)<38)<.08):return
    # Cover the shared colored rim but leave exterior ornaments intact.
    radius=max(3,min(14,round(min(q[3]-q[1] for _,q in entries)*.115)))
    holes=grow(mask,radius)
    holes=cv.morphologyEx(np.uint8(holes),cv.MORPH_CLOSE,cv.getStructuringElement(
        cv.MORPH_ELLIPSE,(radius*2+1,)*2),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
    fringe=grow(holes,4)&~holes
    if not fringe.any():return
    paper=raw[fringe]
    # Use the surrounding stock's light tone and a smooth edge transition.
    light=paper[paper.min(1)>np.percentile(paper.min(1),52)]
    if len(light)<40:
        # A perfectly flat stock has no pixels strictly above its median.
        if len(paper)<40 or np.ptp(paper,axis=0).max()>12:return
        light=paper
    tone=np.percentile(light,65,axis=0)
    # Feather the outer edge only. Sampling across the original dark
    # keyline would leave dark silhouettes behind the translated word.
    weight=np.clip(cv.distanceTransform(np.uint8(holes),cv.DIST_L2,3)/2,0,1)
    fill=raw+(tone-raw)*weight[:,:,None]
    return np.uint8(fill),holes


def restore_pen(raw,current,entries):
    # Find brush cores within the tilted writing band. Thin outlines from
    # the illustration can touch a character and must not be flood-filled.
    if len(entries)>14:return
    dark=raw.max(2)<148
    yy,xx=np.indices(dark.shape)
    holes=np.zeros_like(dark)
    for a,(x,y,r,b) in entries:
        ang=math.radians(a.get('angle',0))
        w,h=r-x,b-y
        em=max(10,min(h,a.get('em') or h,220))
        d=(yy-(y+b)/2)*math.cos(ang)-(xx-(x+r)/2)*math.sin(ang)
        extra=round(em*.45) if not ang and a['source'].strip().startswith(('"','“','「','『')) else 2
        band=(np.abs(d)<max(em*.70,h*.47 if not ang else 0))&(xx>=x-extra)&(xx<r+extra)&(yy>=y-2)&(yy<b+2)
        thick=max(1,round(em*.034))
        cores=cv.erode(np.uint8(dark),np.ones((thick*2+1,)*2,np.uint8))
        _,labels,stats,_=cv.connectedComponentsWithStats(cores)
        votes=np.bincount(labels[band],minlength=len(stats))
        owned=(votes>.74*stats[:,4])&(votes>=2)
        owned[0]=False
        core=owned[labels]
        if not .012<core[band].mean()<.42:return
        strokes=grow(core,thick+2)&dark
        # Where lettering lies mainly on one color, separate adjoining
        # artwork by the distance to the nearest different paper pigment.
        margin=np.zeros_like(band)
        if ang:
            stock=raw[band&~dark]
            if len(stock)>0:
                tone=np.median(stock,axis=0)
                delta=np.abs(raw.astype(np.float32)-tone).max(2)
                if (delta[band]<43).mean()>.34:
                    foreign=(delta>78)&(raw.max(2)>136)
                    foreign=cv.medianBlur(np.uint8(foreign),7)
                    foreign=cv.morphologyEx(np.uint8(foreign),cv.MORPH_OPEN,np.ones((3,3),np.uint8))
                    _,clusters,props,_=cv.connectedComponentsWithStats(foreign)
                    large=props[:,4]>em*em*.035
                    large[0]=False
                    margin=grow(large[clusters],thick+1)&~grow(core,thick+1)
        pigment=(raw.min(2)<168)&(raw.max(2)<205)
        for _ in range(max(4,round(em*.11))):
            strokes|=grow(strokes,2)&band&pigment&~margin
        # Include isolated fine marks such as quotes or kana voicing.
        _,thin,stats,_=cv.connectedComponentsWithStats(np.uint8(dark))
        votes=np.bincount(thin[band],minlength=len(stats))
        owned=(votes>.90*stats[:,4])&(votes>3)&(votes<em*em*.22)
        owned[0]=False
        strokes|=owned[thin]
        strokes=cv.morphologyEx(np.uint8(strokes),cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
        wipe=grow(strokes,max(2,round(em*.04)))&~margin
        if ang:
            # Close tiny enclosed holes (paint highlights within an ink stroke).
            _,cc,sz,_=cv.connectedComponentsWithStats(np.uint8(~wipe))
            small=sz[:,4]<em*em*.013
            small[0]=False
            wipe|=small[cc]&~margin
            # Remove anti-aliased islands next to the ends of rough strokes.
            _,cc,sz,_=cv.connectedComponentsWithStats(np.uint8(dark&~wipe))
            nearby=grow(wipe,4)&~margin&band
            votes=np.bincount(cc[nearby],minlength=len(sz))
            loose=(sz[:,4]<em*em*.015)&(votes>.45*sz[:,4])
            loose[0]=False
            wipe|=grow(loose[cc],2)&~margin
        holes|=wipe
    if not .025<holes.mean()<.65:return
    fill=cv.inpaint(raw,np.uint8(holes),4,cv.INPAINT_NS)
    return fill,holes


def kind(a,color):
    x,y,r,b=a['box']
    if min(r-x,b-y)<22 or max(r-x,b-y)>1600:return
    ink=color(a.get('ink') or '')
    if not ink:return
    outline=color(a.get('outline') or '')
    if (a.get('role')=='logo' and (a.get('fx') or {}).get('rim') and
        outline and min(outline)>215 and not a.get('vertical') and not a.get('angle')):
        return restore_logo
    if (a.get('role')=='title' and min(r-x,b-y)>=48 and max(ink)-min(ink)>95
            and outline and min(outline)>210 and a.get('surface')=='art'):
        return restore_print
    if (a.get('face') in ('brush','pen') and not outline and not a.get('vertical')
            and max(ink)<100 and a.get('surface')=='art' and abs(a.get('angle',0))<40
            and a.get('role') in ('title','caption')):
        return restore_pen


def repair(pic,result,regions,items,fixed,color,texture=None):
    ids={}
    for _,i,_ in items:ids[i]=ids.get(i,0)+1
    plans={}
    for i,count in ids.items():
        if count!=1:continue
        a=regions[i]
        method=kind(a,color)
        if method:plans.setdefault(method,[]).append(i)
    pen_mask=None
    for method,indices in plans.items():
        for group in groups(indices,regions):
            boxes=[regions[i]['box'] for i in group]
            pad=min(48,max(20,min(min(r-x,b-y) for x,y,r,b in boxes)//2))
            x=max(0,min(q[0] for q in boxes)-pad)
            y=max(0,min(q[1] for q in boxes)-pad)
            r=min(pic.width,max(q[2] for q in boxes)+pad)
            b=min(pic.height,max(q[3] for q in boxes)+pad)
            if (r-x)*(b-y)>1250000 or min(r-x,b-y)<8:continue
            rect=x,y,r,b
            def local(q):return q[0]-x,q[1]-y,q[2]-x,q[3]-y
            entries=[(regions[i],local(regions[i]['box'])) for i in group]
            raw=np.asarray(pic.crop(rect))
            current=np.asarray(result.crop(rect))
            candidate=method(raw,current,entries)
            if candidate is None:continue
            fill,holes=candidate
            # Reset only the previous repair at these boxes, never unrelated edits.
            area=holes.copy()
            for a,(l,t,u,v) in entries:
                area|=rect_mask(area.shape,(l-5,t-5,u+5,v+5))
            blocked=fixed+[a['box'] for j,a in enumerate(regions) if j not in group]
            for q in blocked:
                if adjacent(q,rect,0):area[rect_mask(area.shape,local(q))]=False
            panel=raw.copy()
            panel[holes]=fill[holes]
            if method is restore_pen and texture and getattr(texture,'remaining',0):
                if pen_mask is None:pen_mask=Image.new('L',pic.size)
                pen_mask.paste(255,rect,Image.fromarray(holes&area))
            result.paste(Image.fromarray(panel),rect,Image.fromarray(area))
            for i in group:regions[i]['repair']=method.__name__
    if pen_mask is not None and (rect:=pen_mask.getbbox()):
        if max(rect[2]-rect[0],rect[3]-rect[1])<=620:
            mask=pen_mask.crop(rect)
            base=np.asarray(result.crop(rect))
            patch=texture.apply(rect,np.asarray(mask),base)
            result.paste(Image.fromarray(patch),rect,mask)

def align_credits(pic,result,regions,lines,fixed):
    """Share the available width and vertical spacing of crowded credit rows."""
    candidates=[]
    for i,a in enumerate(regions):
        x,y,r,b=a['box']
        if (i in lines and a.get('role') in ('text','caption') and a.get('align')=='left'
                and 7<=b-y<=30 and r-x<9*(b-y) and not a.get('vertical')
                and not a.get('angle') and not a.get('outline') and '\n' not in a['ko']
                and a.get('auto_margin') and not a.get('guards')):
            candidates.append(i)
    banks=[]
    for i in sorted(candidates,key=lambda j:regions[j]['box'][0]):
        x,y,r,b=regions[i]['box']
        if not banks or x-regions[banks[-1][0]]['box'][0]>.50*(b-y):banks.append([])
        banks[-1].append(i)
    for group in (g for bank in banks for g in groups(bank,regions)):
        if len(group)<5:continue
        group.sort(key=lambda i:regions[i]['box'][1])
        boxes=[regions[i]['box'] for i in group]
        h=int(np.median([b-y for x,y,r,b in boxes]))
        if np.ptp([q[0] for q in boxes])>.55*h:continue
        mids=[(q[1]+q[3])//2 for q in boxes]
        if np.min(np.diff(mids))<.50*h or np.max(np.diff(mids))>2.3*h:continue
        if not any(q[3]>p[1] for q,p in zip(boxes,boxes[1:])):continue
        l=max(0,min(q[0] for q in boxes)-3)
        t=max(0,boxes[0][1]-2)
        r=min(pic.width,max(q[2] for q in boxes)+h*2)
        b=min(pic.height,boxes[-1][3]+2)
        rect=l,t,r,b
        if any(adjacent(rect,q,0) for q in fixed+[a['box'] for i,a in enumerate(regions) if i not in group]):continue
        raw=np.asarray(pic.crop(rect))
        if (raw.min(2)>236).mean()<.68 or np.percentile(np.ptp(raw,axis=2),97)>20:continue
        ink=raw.min(2)<210
        if ink[:,:2].any() or ink[:,-h:].any() or ink[0].any() or ink[-1].any():continue
        if any(not ink[q[1]-t:q[3]-t].any() for q in boxes):continue
        bounds=[t]+[(x+y)//2 for x,y in zip(mids,mids[1:])]+[b]
        if min(np.diff(bounds))<7:continue
        result.paste(tuple(int(v) for v in np.median(raw[~ink],axis=0)),rect)
        for i,y,d in zip(group,bounds,bounds[1:]):
            lines[i]=((l+3,y,r,d),dict(lines[i][1],single_line=True))
            regions[i]['repair']='credit_rows'


def bands(pic,result,regions,lines,fixed):
    """Keep the border of a solid button if the selected box includes it."""
    for i,(box,style) in list(lines.items()):
        a=regions[i]
        x,y,r,b=q=a['box']
        w,h=r-x,b-y
        if (a.get('auto_margin') or a.get('angle') or a.get('vertical')
                or a.get('role') not in ('title','caption') or a.get('guards')
                or not a.get('outline') or w<5*h or h<18 or w*h>400000):continue
        if any(adjacent(q,p,0) for p in fixed+[z['box'] for j,z in enumerate(regions) if i!=j]):continue
        raw=np.asarray(pic.crop(q))
        color=np.median(raw.reshape(-1,3),axis=0)
        same=np.abs(raw-color).max(2)<20
        if same.mean()<.26:continue
        side=max(3,w//65)
        # End caps curve inwards at the top and bottom. Look for the
        # same background color on both flanks, inside the outline.
        rows=(same[:,:w//10].sum(1)>=side)&(same[:,-w//10:].sum(1)>=side)
        runs=np.flatnonzero(np.diff(np.r_[False,rows,False])).reshape(-1,2)
        if not len(runs):continue
        start,end=map(int,max(runs,key=lambda p:p[1]-p[0]))
        if end-start<.53*h or start>h*.3 or end<h*.7:continue
        if not (same[start:start+3].mean()>.59 and same[end-3:end].mean()>.59):continue
        if np.ptp(color)<24 and same[start:end].mean()<.38:continue
        if max(color)<160 and same[start:end].mean()<.32:continue
        if raw.max(2)[start:end].std()<36:continue
        # Do not paint a new rectangle across end caps or a border.
        cleaned=raw.copy()
        inner=cleaned[start:end]
        first=same[start:end].argmax(1)
        last=w-same[start:end,::-1].argmax(1)
        for row,left,right in zip(inner,first,last):
            row[left:right]=color
        result.paste(Image.fromarray(cleaned),q)
        inset=max(1,(end-start)//8)
        lines[i]=((x+side,y+start+inset,r-side,y+end-inset),dict(style,single_line=True))
        a['repair']='solid_band'


def arrange(pic,result,regions,final,slots,fixed):
    lines={}
    seen=set()
    for box,i,a in final+slots:
        if i in seen:lines.pop(i,None)
        else:lines[i]=(box,a)
        seen.add(i)
    align_credits(pic,result,regions,lines,fixed)
    bands(pic,result,regions,lines,fixed)
    for i,(box,style) in list(lines.items()):
        a=regions[i]
        x,y,r,b=box
        if a.get('repair')=='restore_print' and len(a['ko'].strip())==1:
            # Keep rotated single syllables at the size of their neighbours.
            lines[i]=(box,dict(style,full_cell=True))
        if a.get('repair')=='restore_pen' and not a.get('angle') and a.get('role')=='caption':
            lines[i]=(box,dict(style,outline='#FFFFFF',rim=5))
        if (a.get('role')=='logo' and a.get('vertical') and not a.get('angle')
                and len(a['ko'])==2 and all('가'<=s<='힣' for s in a['ko'])
                and len(a.get('guards',[]))==1):
            l,t,u,v=a['guards'][0]
            left,top,right,bottom=a['box']
            width=right-left
            if (l<=left+width*.10 and u>=right-width*.10 and 0<v-t<width*.25
                    and min(t-top,bottom-v)>.52*width and max(t-top,bottom-v)<1.4*width
                    and x<=left and y<=top and r>=right and b>=bottom
                    and not any(j!=i and adjacent(a['box'],q,0) for q,j,_ in final+slots)):
                lines.pop(i)
                for collection in (final,slots):
                    for index,(_,j,_) in enumerate(collection):
                        if j!=i:continue
                        collection[index:index+1]=[
                            ((left,top,right,t),i,dict(style,ko=a['ko'][0],vertical=False,align='center')),
                            ((left,v,right,bottom),i,dict(style,ko=a['ko'][1],vertical=False,align='center'))]
                        a['repair']='divided_cells'
                        a['placement_note']='구분선 양쪽에 배치'
                        break
    # Short gaps inside the same keyline belong to the adjacent words.
    logos=[i for i in lines if regions[i].get('repair')=='restore_logo']
    for i in logos:
        for j in logos:
            if i==j:continue
            (x,y,r,b),left=lines[i]
            (l,t,u,v),right=lines[j]
            height=min(b-y,v-t)
            if not (height*.28<l-r<height*1.5 and min(b,v)-max(y,t)>.7*height):continue
            bridge=(r,max(y,t),l,min(b,v))
            if any(adjacent(bridge,q,0) for q in fixed+[a['box'] for k,a in enumerate(regions) if k not in (i,j)]):continue
            mid=(r+l)//2
            lines[i]=((x,max(y,t),mid,b),dict(left,align='right'))
            lines[j]=((mid,t,u,v),dict(right,align='left'))
    for collection in (final,slots):
        for k,(q,i,a) in enumerate(collection):
            if i in lines:
                rect,style=lines[i]
                collection[k]=rect,i,style

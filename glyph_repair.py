"""Image-wide validation for automatically located paid text.

Geometry is evidence, not an erase mask. Use the original pixels for all
decisions. A failed candidate must never prevent delivery of a translation.
"""
import re
import cv2 as cv
import numpy as np
from PIL import Image
from stroke_ownership import stencil, dilate, window
from layout_proof import warn


def rgb(s):
    if isinstance(s,str) and re.fullmatch('#[0-9a-fA-F]{6}',s):
        return np.array(list(bytes.fromhex(s[1:])),dtype=np.int16)


def palette(src,a):
    """Distance to a face, its gradient segment and any emphasis colours."""
    start=rgb(a.get('ink'))
    if start is None:return None
    fx=a.get('fx') or {}
    end=rgb((fx.get('gradient') or [''])[0])
    diff=src.astype(np.float32)-start
    if end is not None:
        v=(end-start).astype(np.float32)
        diff-=np.clip((diff@v)/max(1,v@v),0,1)[:,:,None]*v
    d=np.max(abs(diff),axis=2)
    for _,code in a.get('emphasis',()):
        c=rgb(code)
        if c is not None:d=np.minimum(d,np.max(abs(src-c),axis=2))
    return d


def compare_bounds(pic,regions,found):
    """Veto an OCR crop losing supported ends. Never override manual edits."""
    from source_map import area,common
    for i,q in list(found.items()):
        a=regions[i]
        if (not a.get('auto_margin') or a.get('unlocated') or a.get('vertical')
                or a.get('role') in ('effect','dialogue') or a.get('local')):continue
        old=a['box']
        x,y,r,b=old
        if not 0<area(old)<1750000 or common(q,old)<.5*area(q):continue
        if r-x<1.1*(b-y) or q[2]-q[0]>.96*(r-x):continue
        if any(common(old,z['box'])>common(q,z['box'])+.25*area(z['box'])
               for z in regions if z is not a and z.get('role') not in ('title','logo')):continue
        src=np.asarray(pic.crop(old))
        d=palette(src,a)
        if d is None:continue
        ink=d<48
        if not .009<ink.mean()<.81:continue
        head=ink.copy()
        head[:,max(0,q[0]-x):min(r-x,q[2]-x)]=False
        marked=head.sum()
        end_mark=a.get('source','').strip().endswith(('。','！','？','!','?','♪','、'))
        if marked<(5 if end_mark else max(5,ink.sum()*.055)):continue
        if not end_mark and (head.any(1).sum()<.3*(b-y) or head.any(0).sum()<.035*(r-x)):continue
        # Both ends must be on the same baseline as the retained run.
        if head[max(0,q[1]-y):q[3]-y].sum()<marked*.38:continue
        found.pop(i)


def probability(pic):
    """Use the optional CTD *stroke* head independently of block orientation."""
    try:
        import comic_regions,vision
        if not comic_regions._MODEL.is_file():return
        net=vision.session(comic_regions._MODEL)
        if net is None or 'DmlExecutionProvider' not in net.get_providers():return
        side=comic_regions._SIDE
        factor=min(side/max(pic.size),1.)
        w,h=[max(1,round(s*factor)) for s in pic.size]
        x,y=(side-w)//2,(side-h)//2
        canvas=np.full((side,side,3),114,np.uint8)
        canvas[y:y+h,x:x+w]=np.asarray(pic.resize((w,h),Image.Resampling.LANCZOS))
        p=net.run(['seg'],{'images':cv.dnn.blobFromImage(canvas,1/255.)})[0][0,0,y:y+h,x:x+w]
        if p.shape==(h,w) and np.isfinite(p).all():
            return cv.resize((np.clip(p,0,1)*255).astype('uint8'),pic.size)
    except Exception:
        # The portable build can run without the optional model or DirectML.
        return None


def components(candidate,seeds):
    count,label,stats,_=cv.connectedComponentsWithStats(np.uint8(candidate))
    support=np.bincount(label[seeds],minlength=count)
    accept=(support>=np.maximum(1,stats[:,4]*.025))
    accept[0]=False
    return accept[label]


def matte(src,inside,blocked,a,p):
    d=palette(src,a)
    if d is None:return
    l,t,r,b=a['box']
    h=min(b-t,r-l)
    fx=a.get('fx') or {}
    outline=rgb(a.get('outline'))
    strong=(d<44)&inside&~blocked
    n=strong.sum()
    if n<max(6,.008*inside.sum()) or n>.83*inside.sum():return
    # Prefer the independent stroke head in busy regions. A confident mask
    # for part of a word does not cancel distant colours on the same line.
    solid=(d<62)&~blocked
    if p is not None:
        support=(p>72)&inside&~blocked
        strong|=support&(d<98)
        solid|=(p>55)&(d<112)&~blocked
    key=components(solid,strong)
    border=~inside&~blocked
    if border.any() and key[border].mean()>.34 and outline is None:return
    # Clipping the surrounding art matters on high-contrast stroke crossings.
    key&=dilate(inside,max(1,min(5,round(h*.08))))
    core=key.copy()
    if outline is not None:
        for col in [outline]+[rgb(fx[k][0]) for k in ('rim','shadow') if k in fx]:
            if col is None:continue
            connected=(np.max(np.abs(src-col),2)<59)&~blocked
            if border.any() and connected[border].mean()>.28:continue
            width=max(2,min(16,round(h*.14)))
            key|=dilate(key,width)&connected&dilate(inside,max(2,width//2))
        key=cv.morphologyEx(np.uint8(key),cv.MORPH_CLOSE,np.ones((3,3),np.uint8))>0
    edge=1 if h<30 else min(4,round(h*.045))
    return core,dilate(key,edge)&~blocked


def score(src,tile,core,mask):
    # Penalize both unremoved strokes and sharp seams at the repair edge.
    unchanged=(np.max(abs(src.astype(np.int16)-tile),2)<18)&core
    rim=mask&dilate(~mask,1)
    grad=cv.morphologyEx(cv.cvtColor(tile,cv.COLOR_RGB2GRAY),cv.MORPH_GRADIENT,
                         np.ones((3,3),np.uint8))
    return 2*unchanged.sum()/max(1,core.sum())+(grad[rim].mean()/255 if rim.any() else 0)


def choose(src,old,mask,core,neural):
    import surface
    hole=np.uint8(mask)
    remaining=src[~mask]
    if len(remaining)<64:return old,'original'
    base=np.median(remaining[::max(1,len(remaining)//4096)],0)
    flat=np.mean(np.max(abs(remaining-base),1)<20)
    options=[('current',old)]
    if flat>.68:
        plane=surface.plane(src,hole) if flat<.94 else None
        fill=src.copy()
        fill[mask]=np.uint8(base) if plane is None else np.uint8(np.clip(plane[mask],0,255))
        options.append(('plane',fill))
    # Evaluate against the same support, never against an already damaged crop.
    if flat<.86:
        fill=cv.inpaint(src,hole,3,cv.INPAINT_NS)
        options.append(('local',fill))
        if neural and max(src.shape[:2])<=1800 and min(src.shape[:2])>=36:
            try:
                guess=surface.neural(src,hole)
                fill=src.copy()
                fill[mask]=guess[mask]
                options.append(('texture',fill))
            except Exception:pass
    def cost(pair):
        name,tile=pair
        extra=(np.max(abs(src.astype(np.int16)-tile),2)>32)&~mask
        cost=score(src,tile,core,mask)+min(.32,extra.sum()/max(1,mask.sum()))
        if name=='local':cost+=.13 if flat<.65 else .065
        if name=='plane' and flat>.73:cost-=.12
        if name=='current':cost+=.1
        return cost
    name,tile=min(options,key=cost)
    return tile,name


def protect_contours(src,old,inside,p,blocked):
    # A white balloon can touch a white character. Preserve line art entering
    # from outside and returning through the same edge even inside the balloon.
    gray=cv.cvtColor(src,cv.COLOR_RGB2GRAY)
    ink=gray<132
    if np.mean(gray[inside]>215)<.48:return
    labels=components(ink,ink&~inside)
    lost=labels&(cv.cvtColor(old,cv.COLOR_RGB2GRAY)>210)&inside&~blocked
    if p is not None:lost&=components(labels,labels&~inside&(p<45))
    if lost.sum()<4 or lost.sum()>.18*inside.sum():return
    keep=dilate(lost,1)&(gray<238)&~blocked
    old[keep]=src[keep]


def joint_labels(pic,page,eligible,blocked,prob,budget):
    """Erase adjacent styled lines in one context, without borrowing other letters."""
    from source_map import union
    import surface
    items={i:a for i,a in eligible if (a.get('outline') or a.get('fx')) and not a.get('vertical')
           and not (a.get('angle') and re.fullmatch(r'[a-zA-Z ]+',a.get('source','')))
           and a.get('role') not in ('effect','dialogue') and a.get('surface') in ('pattern','art','gradient')
           and a['box'][3]-a['box'][1]>=14}
    done=set()
    while items and budget:
        i,a=items.popitem()
        group={i:a}
        # Traverse adjacent lines bottom up, starting at inset subtitles.
        for j,z in sorted(items.items(),key=lambda e: e[1]['box'][1],reverse=True):
            x,y,r,b=z['box']
            for v in list(group.values()):
                l,t,u,w=v['box']
                if min(u,r)-max(l,x)<.44*min(u-l,r-x):continue
                if max(t,y)-min(b,w)>max(5,.25*min(w-t,b-y)):continue
                group[j]=items.pop(j)
                break
        if len(group)<2 or not any(v.get('fx') for v in group.values()):continue
        bounds=union([z['box'] for z in group.values()])
        x,y,r,b=bounds
        if not 35<=b-y<=360 or r-x>1200:continue
        rect=window(pic,bounds,min(170,max(50,b-y)))
        l,t,u,v=rect
        if (u-l)*(v-t)>1400000:continue
        hard=stencil(rect,blocked+[z['box'] for k,z in eligible if k not in group])
        src=np.asarray(pic.crop(rect))
        old=np.array(page.crop(rect))
        p=None if prob is None else prob[t:v,l:u]
        mask=np.zeros(hard.shape,bool)
        core=mask.copy()
        for z in group.values():
            inside=stencil(rect,[z['box']])
            layers=matte(src,inside,hard,z,p)
            if layers is None:continue
            strokes,hole=layers
            reach=max(2,min(7,round(.07*(z['box'][3]-z['box'][1]))))
            mask|=dilate(hole,reach)&dilate(inside,reach+2)
            core|=strokes
        mask&=~hard
        if core.sum()<220 or mask.mean()>.52:continue
        budget-=1
        try:fill=surface.neural(src,np.uint8(mask))
        except Exception:continue
        candidate=src.copy()
        candidate[mask]=fill[mask]
        if score(src,candidate,core,mask)>score(src,old,core,mask)+.1:continue
        old[mask]=fill[mask]
        page.paste(Image.fromarray(old),rect)
        done.update(group)
        for z in group.values():z['glyph_repair']='joint'
    return done,budget


def sloped_line(src,old,inside,protect,a,rect):
    x,y,r,b=a['box']
    slope=np.tan(np.radians(a['angle']))
    tilt=abs(slope)*(r-x)
    if not (r-x>2*(b-y) and .36*(b-y)<tilt<.90*(b-y)):return
    yy,xx=np.indices(inside.shape)
    off=np.abs(yy+rect[1]-(b+y)/2-slope*(xx+rect[0]-(r+x)/2))
    margin=max(4,(b-y-tilt)*.75)
    d=palette(src,a)
    if d is None:return
    letters=(d<50)&inside
    if (letters&(off<margin)).sum()<max(20,.6*letters.sum()):return
    restore=(off>margin+3)&~protect&dilate(inside,5)&~dilate(letters,2)
    old[restore]=src[restore]
    inside[off>margin]=False
    protect|=restore


def refine(pic,page,regions,blocked,issues,preserve):
    """Compare existing and independent repairs before lettering, in source pixels."""
    import surface
    eligible=[(i,a) for i,a in enumerate(regions) if i not in issues and not preserve(a)
              and a.get('auto_margin') and a.get('source_bounds') and not a.get('unlocated')]
    if not eligible:return
    prob=probability(pic) if pic.width*pic.height<=14000000 else None
    budget=0
    if surface.MODEL.is_file():
        import pc_specs
        if not pc_specs.advice('restore',pc_specs.machine()):budget=4
    for _,a in eligible:
        a.pop('glyph_repair',None)
    grouped,budget=joint_labels(pic,page,eligible,blocked,prob,budget)
    for i,a in eligible:
        if i in grouped:continue
        x,y,r,b=a['box']
        h=min(r-x,b-y)
        if h<9 or (r-x)*(b-y)>1300000:continue
        rect=window(pic,a['box'],min(105,max(7,round(h*.38))))
        l,t,u,v=rect
        inside=stencil(rect,[a['box']])
        hard=stencil(rect,blocked)
        neighbours=stencil(rect,[z['box'] for z in regions if z is not a])
        protect=hard|neighbours
        src=np.asarray(pic.crop(rect))
        old=np.array(page.crop(rect))
        p=None if prob is None else prob[t:v,l:u]
        if a.get('role')=='dialogue':
            protect_contours(src,old,inside,p,protect)
            page.paste(Image.fromarray(old),rect)
            continue
        if a.get('vertical') or a.get('role')=='effect':continue
        if a.get('angle') and a.get('role')=='text':
            sloped_line(src,old,inside,protect,a,rect)
            page.paste(Image.fromarray(old),rect)
        if a.get('angle') and np.any(protect&inside):
            # Rectangles of parallel oblique lines overlap even when no
            # painted pixels do. Assign shared pixels to the closer ink.
            d=palette(src,a)
            if d is not None:
                shared=inside&protect&~hard
                for z in regions:
                    if z is a:continue
                    overlap=shared&stencil(rect,[z['box']])
                    if not overlap.any():continue
                    other=palette(src,z)
                    if (other is None or z.get('angle')!=a['angle'] or
                            not z.get('auto_margin') or preserve(z)):
                        shared[overlap]=False
                    else:shared[overlap&(other<=105)]=False
                # Clear the antialiasing fringe only on the shared paper.
                owned=shared&(d<56)
                protect[owned|(shared&dilate(owned,2)&(src.max(2)>222))]=False
        layers=matte(src,inside,protect,a,p)
        if layers is None:continue
        core,hole=layers
        if a.get('surface')=='plain' and (a.get('fx') or {}).get('shadow'):
            rim=src[~inside&~protect]
            if len(rim)>50 and (rim.min(1)>243).mean()>.78:
                # Bound the halo by the line box so an underline is left intact.
                halo=dilate(core,max(2,min(19,round(.22*h))))&~protect&dilate(inside,3)
                near_white=(src.min(2)>145)&(np.ptp(src,axis=2)<22)
                old[halo&(near_white|dilate(core,2))]=255
                page.paste(Image.fromarray(old),rect)
                a['glyph_repair']='halo'
                continue
        if not core.any() or hole.mean()>.78:continue
        same=np.max(abs(src.astype(np.int16)-old),2)<18
        residual=(same&core).sum()
        uncertain=~hole&inside&~protect&~same
        wide=uncertain.sum()>.10*inside.sum() and h>32
        cutoff=.012 if h>=40 else .055
        textured_title=(a.get('role')=='title' and a.get('surface')=='art'
                        and h>42 and not a.get('outline') and not a.get('angle')
                        and (core&inside).sum()>.12*inside.sum() and budget>0)
        if residual<max(5,cutoff*core.sum()) and not wide and not textured_title:continue
        if (core&inside).sum()<.025*inside.sum() and h>35:continue
        if np.mean(core[inside])>.64 and not a.get('fx'):continue
        use_ai=budget>0 and h>=33 and hole.sum()>700
        if a.get('angle') and (src.min(2)>240).mean()>.56 and not a.get('outline'):
            # Rotated prices can touch another line's rectangle. Fit a
            # high-confidence white ground only underneath the coloured ink.
            tile=src.copy()
            tile[hole]=255
            name='paper'
        else:
            tile,name=choose(src,old,hole,core,use_ai)
        if use_ai:budget-=1
        if name!='current' and name!='original':
            # Retain overlapping neighbours and any explicitly excluded art.
            changed=hole&~protect
            if name=='texture' or (not a.get('angle') and a.get('role')=='logo'):
                changed|=inside&~protect&~dilate(neighbours,1)
            old[changed]=tile[changed]
            page.paste(Image.fromarray(old),rect)
            a['glyph_repair']=name
        left=(np.max(abs(src.astype(np.int16)-old),2)<18)&core
        if left.sum()>=max(6,.09*core.sum()):warn(a,'원문 잔여 의심')


def preserve_edges(pic,page,regions,blocked,preserve):
    """Protect continuous art entering a large headline from outside its box."""
    for a in regions:
        if (not a.get('source_bounds') or not a.get('auto_margin') or a.get('vertical')
                or a.get('role') not in ('logo','title') or a.get('angle')
                or a.get('unlocated') or preserve(a)):continue
        x,y,r,b=a['box']
        h=b-y
        if not (h>=96 and r-x>=h and (r-x)*h<=1300000):continue
        rect=window(pic,a['box'],max(16,min(80,h//3)))
        src=np.asarray(pic.crop(rect))
        tile=np.array(page.crop(rect))
        d=palette(src,a)
        if d is None:continue
        inside=stencil(rect,[a['box']])
        exclude=stencil(rect,blocked+[z['box'] for z in regions if z is not a])
        face=(d<36)&~exclude
        if not .05<face[inside].mean()<.75:continue
        # The earlier remover dilates beyond the reported rectangle too.
        near=dilate(inside,min(20,max(5,h//15)))&~exclude
        outer=~dilate(inside,max(5,h//13))
        if not a.get('outline') and not a.get('fx'):
            # A solid object with substantial mass outside is not a letter.
            count,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(face))
            support=np.bincount(labels[outer],minlength=count)
            keep=(support>np.maximum(h*2,stats[:,4]*.28))
            keep[0]=False
            exterior=keep[labels]
            if not np.any(exterior&near):continue
            # Reconnect stippled edges while excluding disconnected glyphs.
            halo=dilate(exterior,min(8,h//25))&~dilate(face&~exterior,2)
            art=near&halo
        elif a.get('role')=='logo' and a.get('outline') and not (a.get('fx') or {}).get('gradient'):
            # A thin coloured outline can join a much larger object. Trace
            # the face first, reserving only the supported width of its rim.
            inner=face&inside
            thickness=max(3,min(32,round(h*(.025+.01*a.get('rim',0)))))
            outside=~dilate(inner,thickness)
            if not outer.any():continue
            vivid=(np.ptp(src,axis=2)>65)&(src.min(2)<180)
            art=components(outside&vivid&~exclude,outer&vivid)&near
            art=dilate(art,4)&outside&near
        else:continue
        if (art.sum()<12 or art.sum()>.32*inside.sum()):continue
        tile[art]=src[art]
        page.paste(Image.fromarray(tile),rect)


def punctuation(pic,page,regions,blocked,preserve):
    """A hollow Japanese full stop is often outside the last OCR letter."""
    for a in regions:
        if (not a.get('source_bounds') or not a.get('auto_margin') or a.get('vertical')
                or a.get('angle') or not a.get('source','').rstrip().endswith('。')
                or a.get('unlocated') or preserve(a)):continue
        x,y,r,b=a['box']
        h=b-y
        if not 18<=h<=300 or r-x<h:continue
        end=min(a['source_bounds'][2]+int(h*.12),r+int(h*.42),pic.width)
        if end<=r:continue
        rect=(max(x,r-int(h*.22)),y,end,b)
        src=np.asarray(pic.crop(rect))
        d=palette(src,a)
        if d is None:continue
        contours,tree=cv.findContours(np.uint8(d<90),cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)
        if tree is None:continue
        exclude=stencil(rect,blocked+[q['box'] for q in regions if q is not a])
        for j,c in enumerate(contours):
            l,t,w,v=cv.boundingRect(c)
            if (tree[0,j,2]<0 or l+rect[0]+w<=r or t<.5*h or not .7<w/v<1.4
                or not max(4,h*.065)<=v<=h*.29 or cv.contourArea(c)<.48*w*v):continue
            mask=cv.drawContours(np.zeros(d.shape,'uint8'),[c],0,1,-1)
            hole=dilate(mask,2)
            if (exclude&hole).any():continue
            tile=np.array(page.crop(rect))
            tile[hole]=cv.inpaint(src,np.uint8(hole),3,cv.INPAINT_NS)[hole]
            page.paste(Image.fromarray(tile),rect)
            break


def verify(pic,page,regions,guards,scale,preserve):
    """Look for unchanged face pixels after artwork guards have been restored."""
    for a in regions:
        if not a.get('source_bounds') or not a.get('auto_margin') or preserve(a):continue
        x,y,r,b=a['box']
        if min(r-x,b-y)<8 or (r-x)*(b-y)>1300000:continue
        rect=tuple(v*scale for v in a['box'])
        src=np.asarray(pic.crop(a['box']))
        d=palette(src,a)
        if d is None:continue
        core=(d<36)&~stencil(a['box'],[z['box'] for z in regions if z is not a])
        for (l,t,u,v),mask in guards:
            if l>=rect[2] or u<=rect[0] or t>=rect[3] or v<=rect[1]:continue
            if mask is None:core&=~stencil(rect,[(l,t,u,v)])[::scale,::scale]
            else:
                cut=mask.crop((rect[0]-l,rect[1]-t,rect[2]-l,rect[3]-t))
                core&=np.asarray(cut.resize((r-x,b-y),Image.Resampling.NEAREST))==0
        if not .012<core.mean()<.65:continue
        bg=np.asarray(page.crop(rect).resize((r-x,b-y),Image.Resampling.NEAREST))
        same=(np.max(abs(src.astype(np.int16)-bg),2)<16)&core
        if same.sum()>=max(14,.12*core.sum()):warn(a,'원문 잔여 의심')

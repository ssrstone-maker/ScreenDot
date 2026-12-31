"""Remove printed titles as coherent runs before drawing the Korean layer."""
import re
import cv2 as cv
import numpy as np
from PIL import Image
from glyph_repair import palette, rgb, components
from stroke_ownership import stencil, dilate, window
from layout_proof import warn


def eligible(a):
    return (a.get('auto_margin') and a.get('source_bounds') and not a.get('unlocated')
            and not a.get('keep_logo') and not a.get('local') and not a.get('vertical')
            and abs(a.get('angle',0))<25 and a.get('role') not in ('effect','dialogue'))


def intersects(a,b):
    return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])


def stencil_contains(outer,inner):
    l,t,r,b=outer
    x,y,u,v=inner
    return l<=x and t<=y and r>=u and b>=v


def prepare(pic,regions,explicit):
    for a in regions:
        for k in ('_fragment_art','_reletter','display_repair','guard_offset'):a.pop(k,None)
        if not eligible(a):continue
        box=a['box']
        if any(intersects(box,q) for q in explicit):continue
        src=a.get('source','').strip()
        # An OCR line can grow sideways onto a coloured rating or badge.
        # Keep the tight API bounds when only the extension has this hue.
        l,t,r,b=box
        x,y,u,v=a['source_bounds']
        if (a.get('reidentified') and a['role']=='caption' and a.get('outline')
                and not a.get('angle') and 12<=v-y<=90 and 0<u-x<.76*(r-l)
                and r-l<1200 and abs(l-x)<.3*(v-y) and abs(t-y)<.4*(v-y)
                and abs(b-v)<.4*(v-y) and r-u>=v-y):
            tile=np.asarray(pic.crop(box))
            d=palette(tile,a)
            edge=rgb(a['outline'])
            if d is not None and edge is not None:
                accent=(np.ptp(tile,axis=2)>135)&(d>95)&(np.max(abs(tile-edge),2)>85)
                if accent[:,u-l:].mean()>.14 and accent[:,:u-l].mean()<.04:
                    a['box']=box=(l,t,u,b)
                    a['placement_note']='문구 옆 장식 분리'
        # Do not turn fragments of cropped Latin decoration into new labels.
        if (a.get('role')=='text' and '원문 일부 판독' in (a.get('warnings') or [])
                and a.get('surface')=='art' and re.fullmatch('[a-zA-Z ]{1,12}',src)
                and (box[0]<=1 or box[2]>=pic.width-1 or a.get('angle'))):
            a['_fragment_art']=True
        # A numeric part of an interlocking heading must be drawn too.
        if (a.get('role')=='logo' and a.get('outline') and a.get('fx')
                and src==a.get('ko','').strip() and re.fullmatch(r'\d[\d.,]*[A-Za-z%]{0,3}',src)
                and any(eligible(z) and z is not a and intersects(box,z['box'])
                        and z.get('role')=='logo' and z['ko']!=z['source'] for z in regions)):
            a['_reletter']=True


def steer(box,layer,style,guards,a):
    """Search for a clear position for actual ink, not just the enclosing box."""
    l,t,r,b=box
    if not any(intersects(rect,box) for rect,_ in guards):return layer
    w,h=r-l,b-t
    if min(w,h)<5 or w*h>2000000 or layer.width>w or layer.height>h:return layer
    mask=np.zeros((h,w),'uint8')
    for rect,m in guards:
        if not intersects(rect,box):continue
        x,y,u,v=rect
        if m is None:mask[stencil(box,[rect])]=1
        else:mask[np.asarray(m.crop((l-x,t-y,r-x,b-y)))>0]=1
    if not mask.any():return layer
    dx=(w-layer.width)//2;dy=(h-layer.height)//2
    if not style.get('angle') and not style.get('vertical'):
        inset=min(style.get('inset',0),w-layer.width)
        if style.get('align')=='left':dx=inset
        if style.get('align')=='right':dx=w-layer.width-inset
    alpha=layer.getchannel('A')
    bounds=alpha.getbbox()
    if not bounds:return layer
    if not np.any(mask[dy:dy+layer.height,dx:dx+layer.width] & (np.asarray(alpha)>120)):return layer
    tile=layer.crop(bounds)
    center=(dx+bounds[0]+tile.width/2,dy+bounds[1]+tile.height/2)
    for factor in (1,.92,.82,.72,.62):
        fg=tile if factor==1 else tile.resize((max(1,round(tile.width*factor)),max(1,round(tile.height*factor))),Image.Resampling.LANCZOS)
        if fg.height<8:break
        ink=np.uint8(np.asarray(fg)[:,:,3]>100)
        overlap=cv.matchTemplate(mask,ink,cv.TM_CCORR)
        yy,xx=np.nonzero(overlap<.5)
        if not len(xx):continue
        cost=((xx+fg.width/2-center[0])/w)**2+((yy+fg.height/2-center[1])/h)**2
        j=cost.argmin()
        x,y=int(xx[j]),int(yy[j])
        canvas=Image.new('RGBA',(w,h))
        canvas.paste(fg,(x,y))
        a['guard_offset']=(x,y,factor)
        a['placement_note']='장식과 겹치지 않게 조정'
        return canvas
    warn(a,'장식과 글자 겹침 확인')
    return layer


def adjacent(a,z):
    x,y,r,b=a['box'];l,t,u,v=z['box']
    h=min(b-y,v-t)
    if ((a['role']=='caption' and r-x>2.4*(u-l) and r-x>12*(b-y))
            or (z['role']=='caption' and u-l>2.4*(r-x) and u-l>12*(v-t))):
        if min(b,v)-max(y,t)<.2*h:return False
    return (min(r,u)-max(x,l)>-max(3,.28*h) and min(b,v)-max(y,t)>-max(4,.32*h))


def groups(rows):
    todo=list(rows)
    while todo:
        group=[todo.pop()]
        for a in group:
            for i in reversed(range(len(todo))):
                if adjacent(a,todo[i]):group.append(todo.pop(i))
        yield group


def cluster_mask(src,rect,rows,exclude):
    """Grow supported keylines and extrusion together rather than filling a box."""
    mask=np.zeros(exclude.shape,bool)
    for a in rows:
        x,y,r,b=a['box']
        inside=stencil(rect,[a['box']])
        h=min(r-x,b-y)
        d=palette(src,a)
        if d is None:continue
        face=(d<78)&inside&~exclude
        if face.sum()<8:continue
        fx=a.get('fx') or {}
        outer=dilate(inside,max(3,min(14,round(.12*h))))
        edge=face
        for k in [a.get('outline')]+[fx[key][0] for key in ('rim','shadow','glow') if key in fx]:
            col=rgb(k)
            if col is None:continue
            match=(np.max(abs(src-col),2)<78)&outer&~exclude
            reach=max(3,min(17,round(.18*h)))
            edge=edge|(dilate(edge,reach)&match)
        # Fill counters and very narrow gaps. Avoid clipped rectangular corners.
        span=max(3,min(23,round(h*.23)))
        key=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*span+1,2*span+1))
        joined=cv.morphologyEx(edge.astype('uint8'),cv.MORPH_CLOSE,key,borderType=cv.BORDER_CONSTANT,borderValue=0)>0
        mask|=dilate(joined|edge,max(2,min(8,round(.085*h))))&outer
    return mask&~exclude


def blend(src,guess,mask,soft=3):
    alpha=cv.GaussianBlur(mask.astype('float32'),(0,0),soft)
    alpha=np.maximum(mask,alpha)[:,:,None]
    return np.uint8(src*(1-alpha)+guess*alpha+.5)


def flat_title(src,rect,a,exclude):
    """On uniform paper follow the plate beyond the ink to remove its fringe."""
    inside=stencil(rect,[a['box']])
    band=~inside&~exclude
    if band.sum()<100:return
    paper=np.median(src[band][::max(1,band.sum()//3000)],0)
    dist=np.max(abs(src-paper),2)
    if (dist[band]<23).mean()<.62:return
    d=palette(src,a)
    if d is None:return
    if np.max(abs(rgb(a['ink'])-paper))<75:
        # In hollow display type the outlines, not the fill, identify ink.
        edge=rgb(a.get('outline'))
        if (edge is None or a.get('surface')!='plain' or np.max(abs(edge-paper))<120
                or (dist[band]<16).mean()<.94 or (dist[inside]<20).mean()<.55):return
        d=np.max(abs(src.astype('int16')-edge),2)
    face=(d<65)&inside&~exclude
    if face.sum()<.035*inside.sum():return
    thick=(dist>32)&~exclude
    external=components(thick,thick&~dilate(inside,10))
    # Keep artwork that goes through the crop, including white-on-white print.
    keep=dilate(external,5)
    if (keep&face).sum()>.36*face.sum():return
    mask=dilate(inside,6)&~keep&~exclude
    if not mask.any():return
    fill=src.copy()
    if not a.get('outline') and not a.get('fx'):
        # An apparently plain field can still carry wood grain, gradients,
        # or a narrow line. Interpolate only through the actual ink.
        spread=mask&dilate(face,6)
        if spread.mean()>.45:return
        fill=cv.inpaint(src,np.uint8(spread),5,cv.INPAINT_NS)
        # Interpolate weak grain across narrow strokes instead of preserving
        # the previous paint in the counters between strokes.
        if np.percentile(dist[band],75)<24:
            low=cv.GaussianBlur(fill,(0,0),3.5)
            fill[spread]=low[spread]
        mask&=dilate(face,10)
    else:
        fill[mask]=np.uint8(paper)
    return fill,mask


def outline_title(src,rect,a,exclude):
    """Find a solid printed face by connected area; reject same-colour costumes."""
    x,y,r,b=a['box']
    h=b-y
    inside=stencil(rect,[a['box']])
    d=palette(src,a)
    if d is None:return
    solid=(d<60)&~exclude
    count,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(solid))
    support=np.bincount(labels[inside],minlength=count)
    accept=(support>max(12,.0006*inside.sum()))&(support>.92*stats[:,4])
    accept[0]=False
    core=accept[labels]
    if core.sum()<.09*inside.sum():return
    outline=rgb(a.get('outline'))
    if outline is not None:
        grow=max(2,min(30,int(.04*h+.01*h*a.get('rim',0))))
        outer=np.max(abs(src-outline),2)<75
        shadow=rgb(((a.get('fx') or {}).get('shadow') or [''])[0])
        if shadow is not None and np.max(abs(shadow-outline))<32:
            # Printed extrusion may be considerably deeper than its keyline.
            reach=max(grow,min(60,int(.24*h)))
            shadow_band=outer&dilate(inside,5)&~exclude
            core|=components(shadow_band,dilate(core,grow)&shadow_band)&dilate(core,reach)
        core|=outer&dilate(core,grow)&~exclude
    return dilate(core,max(2,min(5,h//50)))&~exclude


def soften(guess,mask,depth):
    # Bound hallucinated fine detail in the interior of densely inked areas.
    blur=cv.GaussianBlur(guess.astype('float32'),(0,0),min(9,max(2,depth/20)))
    dist=cv.distanceTransform(mask.astype('uint8'),cv.DIST_L2,3)
    weight=np.clip((dist-1)/9,0,.78)[:,:,None]
    return np.uint8(guess*(1-weight)+blur*weight+.5)


def credits(pic,page,rows,blocked):
    """Remove tiny orphaned light strokes only on a confirmed dark field."""
    labels=[a for a in rows if a.get('role')=='caption' and not a.get('outline')
            and 8<=a['box'][3]-a['box'][1]<=34 and not a.get('angle')]
    if len(labels)<5:return
    for a in labels:
        col=rgb(a.get('ink'))
        if col is None or min(col)<155:continue
        rect=window(pic,a['box'],6)
        src=np.asarray(pic.crop(rect))
        inside=stencil(rect,[a['box']])
        if inside.sum()<100 or (src[inside].max(1)<95).mean()<.5:continue
        plate=np.asarray(page.crop(rect)).copy()
        dark=plate.max(2)<95
        if dark[inside].mean()<.80:continue
        bg=np.median(plate[inside&dark],0)
        if np.mean(np.max(abs(plate[inside]-bg),1)<24)<.7:continue
        # A narrow line continuing outside the label is part of the artwork.
        bright=(plate.min(2)>89)&~stencil(rect,blocked)
        outside=components(bright,bright&~dilate(inside,3))
        ink=(np.max(abs(src-col),2)<103)&bright&inside
        specks=components(bright,ink)&~outside
        if not specks.any():continue
        wipe=dilate(specks,1)&inside&~outside&~stencil(rect,blocked)
        plate[wipe]=bg
        page.paste(Image.fromarray(plate),rect)


def preserve_badges(pic,page,rows,blocked):
    """Reattach saturated decoration crossing the edge of an outlined label."""
    for a in rows:
        l,t,r,b=a['box']
        if (a['role']!='caption' or a.get('angle') or a.get('display_repair') or not a.get('outline')
                or not 18<=b-t<=100 or r-l>min(900,8*(b-t)) or a.get('rim',0)<6):continue
        rect=window(pic,a['box'],16)
        src=np.asarray(pic.crop(rect))
        edge=rgb(a['outline'])
        d=palette(src,a)
        if edge is None or d is None:continue
        inside=stencil(rect,[a['box']])
        mark=(d<66)&inside
        if mark.sum()<.025*inside.sum():continue
        rim=np.max(abs(src-edge),axis=2)<49
        art=(np.ptp(src,axis=2)>100)&~rim&~dilate(mark,2)
        exterior=art&~dilate(inside,2)
        if not exterior.any():continue
        through=components(art,exterior)
        mask=through&dilate(inside,10)&~stencil(rect,blocked+[z['box'] for z in rows if z is not a])
        if not mask.any():continue
        out=np.array(page.crop(rect))
        out[mask]=src[mask]
        page.paste(Image.fromarray(out),rect)


def rim_fragments(pic,page,rows,blocked):
    """Catch short coloured ends outside a dark gradient face on a light field."""
    for a in rows:
        x,y,r,b=a['box']
        fx=a.get('fx') or {}
        if not (a['role']=='title' and 'rim' in fx and 'gradient' in fx and not a.get('angle')
                and 65<=b-y<=400 and 2*(b-y)<r-x<=1800 and not a.get('guards')):continue
        rect=window(pic,a['box'],18)
        src=np.asarray(pic.crop(rect))
        out=np.array(page.crop(rect))
        d=palette(src,a)
        if d is None or np.median(out.min(2))<120:continue
        inside=stencil(rect,[a['box']])
        face=(d<66)&inside
        near=dilate(face,16)&~stencil(rect,blocked+[z['box'] for z in rows if z is not a])
        lum=cv.GaussianBlur(cv.cvtColor(out,cv.COLOR_RGB2GRAY),(5,5),1.3)
        # Isolated darker remnants within the original keyline are bounded on
        # both sides by clean background. Do not follow long lines into art.
        dark=(cv.morphologyEx(lum,cv.MORPH_CLOSE,np.ones((21,21),'uint8')).astype('int16')-lum)>43
        marks=components(dark,near&dark)
        if not 0<marks.sum()<.04*inside.sum():continue
        mask=dilate(marks,5)&near
        page.paste(Image.fromarray(cv.inpaint(out,np.uint8(mask),5,cv.INPAINT_NS)),rect)


def rebuild(pic,page,regions,blocked,issues,preserve):
    import surface
    from source_map import union
    rows=[a for i,a in enumerate(regions) if eligible(a) and i not in issues and not preserve(a)]
    def display(a):
        x,y,r,b=a['box']
        return (a.get('role') in ('title','logo') and b-y>=26 and r-x>=.78*(b-y)
                and (a.get('outline') or b-y>=90 or a.get('fx')))
    if not any(display(a) for a in rows):return
    credits(pic,page,rows,blocked)
    main=[a for a in rows if display(a) or (a.get('outline') and a.get('fx') and a['box'][3]-a['box'][1]>=14)]
    budget=3 if surface.MODEL.is_file() else 0
    if budget:
        import pc_specs
        if pc_specs.advice('restore',pc_specs.machine()):budget=0
    for group in sorted(groups(main),key=lambda g:-sum(a['role']=='logo' for a in g)):
        if not any(display(a) for a in group):continue
        # Rebuilding across protected ornament holes introduces rectangular seams.
        # Retain the existing pixel-level repair in that case.
        guarded=any(a.get('guards') for a in group)
        bounds=union([z['box'] for z in group])
        x,y,r,b=bounds
        if r-x>1800 or b-y>560 or (r-x)*(b-y)>680000:continue
        rect=window(pic,bounds,max(32,min(195,round((b-y)*.85))))
        src=np.asarray(pic.crop(rect))
        other=[a['box'] for a in regions if all(z is not a for z in group)
               and not (a.get('role')=='caption' and eligible(a) and not preserve(a)
                        and any(stencil_contains(z['box'],a['box']) for z in group))]
        exclude=stencil(rect,blocked+other)
        inside=stencil(rect,[bounds])
        if b-y>=60 and (len(group)==1 or
                (len({z.get('ink') for z in group})==1 and not any(z.get('outline') or z.get('fx') for z in group))):
            a=dict(group[0],box=bounds)
            flat=flat_title(src,rect,a,exclude)
            if flat is not None:
                fill,mask=flat
                tile=np.array(page.crop(rect))
                tile[mask]=fill[mask]
                page.paste(Image.fromarray(tile),rect)
                for z in group:z['display_repair']='paper'
                continue
        single=([a for a in group if a['box'][3]-a['box'][1]>=105 and a['role']=='logo'
                 and (a.get('fx') or {}).get('gradient') is None])
        if single and len(group)<=2:
            a=max(single,key=lambda z:z['box'][3]-z['box'][1])
            if (a['box'][2]-a['box'][0])*(a['box'][3]-a['box'][1])<.62*inside.sum():continue
            mask=outline_title(src,rect,a,exclude)
            if mask is None:continue
            inside=stencil(rect,[a['box']])
            exclude|=stencil(rect,[z['box'] for z in group if z is not a])
            repair='contour'
        elif (len(group)>=2 or (group[0]['role']=='logo' and b-y>=45)) and any(a.get('fx') and a.get('outline') for a in group):
            if guarded:continue
            if not any(a['role']=='logo' or a.get('angle') or a.get('_reletter')
                       or 'rim' in (a.get('fx') or {}) for a in group) and b-y<120:continue
            mask=cluster_mask(src,rect,group,exclude)
            repair='group'
        else:continue
        if mask.sum()<.06*inside.sum() or mask.mean()>.58:continue
        if not budget:continue
        budget-=1
        try:
            guess=surface.neural(src,mask)
        except Exception:continue
        if repair=='group' and any(z.get('outline') and (z.get('fx') or {}).keys()&{'glow','rim'} for z in group):
            guess=soften(guess,mask,b-y)
        candidate=blend(src,guess,mask)
        tile=np.array(page.crop(rect))
        use=(dilate(inside,round(min(42,.18*(b-y))) if repair=='contour' else 6)|mask)&~exclude
        tile[use]=candidate[use]
        page.paste(Image.fromarray(tile),rect)
        for a in group:a['display_repair']=repair
    preserve_badges(pic,page,rows,blocked)
    rim_fragments(pic,page,rows,blocked)

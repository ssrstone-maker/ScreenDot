"""Recover the support underneath type without borrowing pixels from adjacent type."""
from PIL import Image
import numpy as np
import cv2 as cv


def grow(a,n):
    return cv.dilate(np.uint8(a),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,)*2))>0


def paired_rims(a,b):
    """Allow a narrow shared baseline only between active, matching keylines."""
    if not (a.get('outline') and a['outline']==b.get('outline') and
            all(z.get('auto_margin') and z.get('role') in ('logo','title') and
                not z.get('angle') and not z.get('vertical') for z in (a,b))):return False
    l,t,r,d=a['box']
    x,y,u,v=b['box']
    height=min(d-t,v-y)
    return (height>=28 and max(d-t,v-y)<1.6*height and
            min(r,u)-max(l,x)>.54*min(r-l,u-x) and
            0<min(d,v)-max(t,y)<.3*height)

def finish_pigment(pic,page,a,ink,outline,blocked):
    """Native-resolution repair before lettering. Never edit another label's area."""
    if not ink or a.get('vertical') or not a.get('auto_margin'):return
    l,t,r,b=a['box']
    w,h=r-l,b-t
    if min(w,h)<12 or w*h>900000 or w<h:return
    role=a.get('role')
    brush=(a.get('face') in ('brush','pen') and max(ink)<105 and not outline
           and role in ('title','text','caption'))
    rim=(role in ('logo','title') and outline and min(outline)>205
         and np.ptp(ink)>55 and h>=28 and not a.get('angle'))
    strip=(role in ('caption','text') and min(ink)>185 and outline and max(outline)<115
           and w>4*h and h<52 and not a.get('angle'))
    if not (brush or rim or strip):return
    pad=max(4,min(12,h//6))
    rect=max(0,l-pad),max(0,t-pad),min(pic.width,r+pad),min(pic.height,b+pad)
    x,y=rect[:2]
    raw=np.asarray(pic.crop(rect))
    clean=np.asarray(page.crop(rect))
    yy,xx=np.indices(raw.shape[:2],dtype=np.float32)
    xx+=x;yy+=y
    inside=(xx>=l)&(xx<r)&(yy>=t)&(yy<b)
    safe=np.ones_like(inside)
    for u,v,c,d in blocked:
        if u<rect[2] and v<rect[3] and c>x and d>y:
            safe[max(0,v-y):d-y,max(0,u-x):c-x]=False
    change=cv.absdiff(raw,clean).max(2)
    if np.mean(change[inside]>30)<.06:return
    plane=clean.copy()
    if brush:
        # A rotated axis-aligned rectangle often clips the illustration on
        # opposite corners. Estimate paper from outside the dark strokes.
        bright=(raw.max(2)>175)&(np.ptp(raw,2)>75)
        if np.mean(bright[inside])<.24:return
        paper=np.median(raw[inside&bright],axis=0)
        surface=np.abs(raw.astype(np.int16)-paper).max(2)<50
        if np.mean(surface[inside])<.21:return
        dark=raw.max(2)<134
        theta=np.deg2rad(a.get('angle',0))
        normal=(yy-(t+b)/2)*np.cos(theta)-(xx-(l+r)/2)*np.sin(theta)
        em=min(h,max(h*.44,a.get('em',0) or h))
        track=np.abs(normal)<.64*em
        near=grow(surface,max(4,round(.21*em)))
        core=dark&track&near&inside&safe
        if core.sum()<.035*w*h or (change[core]>45).mean()<.68:return
        holes=grow(core,2)&safe
        # Only repaint where the surrounding paper has the same pigment.
        # Borrow actual nearby paper, preserving grain instead of a flat box.
        sigma=min(12,max(2,.09*em))
        support=cv.GaussianBlur(surface.astype('float32'),(0,0),sigma)
        repair=holes&(support>.065)
        field=cv.GaussianBlur(raw.astype('float32')*surface[:,:,None],(0,0),sigma)
        plane[repair]=np.clip(field[repair]/support[repair,None],0,255).astype('uint8')
        preserve=surface&safe&inside&~grow(dark,2)
        if abs(a.get('angle',0))>=12:
            # Keep neighbouring illustration and repair lighter scuffs in ink.
            neutral=(np.ptp(raw,2)<43)&(raw.max(2)<205)
            flecks=grow(core,min(12,max(2,round(.11*em))))&neutral&inside&track&safe
            plane[(flecks|holes)&~repair&(support>.025)]=paper
            preserve|=safe&(change>0)&~grow(flecks|holes,2)&~surface&(~track|~neutral)
            # The restoration pass can spread beyond the slanted baseline.
            # Keep fine coloured detail on the opposite side of the stroke.
            preserve|=safe&(change>0)&~surface&~neutral&~grow(core,2)&(raw.max(2)>183)
        elif role=='caption' and w>3*h:
            # Reconstruct across paper/illustration transitions using native
            # pixels around the strokes, not a single estimated paper colour.
            letters=dark&inside&safe
            if letters.sum()<.4*w*h and (change[letters]>45).mean()>.65:
                mask=grow(letters,2)&safe
                mended=cv.inpaint(raw,np.uint8(mask),max(2,min(6,round(em*.1))),cv.INPAINT_NS)
                region=inside&safe
                plane[region]=mended[region]
                preserve&=~mask
        plane[preserve]=raw[preserve]
    elif rim:
        # Find remnants of a white keyline on a dark, already restored band.
        field=clean[inside&(change>48)]
        if len(field)<.35*w*h:return
        base=np.median(field,axis=0)
        if max(base)>183 or np.median(np.abs(field-base).max(1))>23:return
        white=raw.min(2)>208
        if white[inside].mean()<.11:return
        left=np.abs(clean.astype(np.int16)-base).max(2)>23
        trace=grow(white,min(16,round(.17*h)))&grow((change>48)&inside,min(16,round(.18*h)))
        # Wide stems may have no white pixels near their centre.
        pigment=np.abs(raw.astype(np.int16)-ink).max(2)<38
        trace|=pigment&inside&grow((change>48)&inside,min(24,round(.38*h)))
        residual=left&trace&safe&inside
        if not .001<residual.mean()<.35:return
        repair=grow(residual,2)&safe&inside
        plane[repair]=base
        # Blur within the restored field only. Sampling the original edge
        # again here would bleed strokes back into the cleared area.
        tint=plane.copy()
        tint[~inside|~safe|left]=base
        soften=(grow(repair,3)|trace)&inside&safe
        plane[soften]=cv.GaussianBlur(tint,(0,0),min(10,.11*h))[soften]
        # A dark drop shadow can dominate the interior of a bright plaque.
        # Sample the plaque on multiple sides, excluding white and saturated
        # fills. Only extend it along the outer edge of the original letters.
        margin=(~inside)&safe
        light=(raw.max(2)>176)&(raw.min(2)>123)&(raw.min(2)<216)&(np.ptp(raw,2)<72)
        points=raw[light&margin]
        if len(points)>.14*(~inside).sum() and len(points)>40:
            paper=np.median(points,axis=0)
            support=light&(np.abs(raw.astype(np.int16)-paper).max(2)<30)
            sides=sum((margin&support&side).sum()>pad*min(w,h)*.05
                      for side in (xx<l,xx>=r,yy<t,yy>=b))
            if sides>=3 and min(paper)>max(base)+22 and (support&margin).sum()>.085*(~inside).sum():
                weight=cv.GaussianBlur(support.astype('float32'),(0,0),9)
                pigment=cv.GaussianBlur(raw.astype('float32')*support[:,:,None],(0,0),9)
                smooth=(pigment+.08*paper)/(weight[:,:,None]+.08)
                halo=grow(white&inside,min(8,round(.09*h)))
                area=safe&(inside|(halo&((change>12)|(raw.max(2)<175))))
                plane[area]=np.clip(smooth[area],0,255).astype('uint8')
    else:
        # Thin light type with a dark halo on a low-variance caption strip.
        field=raw[inside&(change<8)]
        if len(field)<.34*w*h:return
        base=np.median(field,axis=0)
        if max(base)>155 or np.percentile(np.abs(field-base).max(1),60)>21:return
        core=(raw.min(2)>165)&inside
        if core.sum()<.025*w*h:return
        repair=grow(core,max(2,round(.28*h)))&safe&grow(inside,2)
        # Use the brighter part of the matching band, away from dark halos.
        band=field[np.abs(field-base).max(1)<32]
        plane[repair]=np.percentile(band,76,axis=0)
    touched=cv.absdiff(plane,clean).max(2)>0
    if touched.any():
        page.paste(Image.fromarray(plane),rect)
        a['pigment_repair']=int(touched.sum())


def isolated(pic,box,a,ink,edge):
    # Small outlined sound effects can touch a balloon AND the drawing.
    # Start at the coloured fill. An outline alone never establishes ownership.
    l,t,r,b=box
    w,h=r-l,b-t
    effect=(a.get('role')=='effect' and edge and max(edge)<105 and np.ptp(ink)>85)
    plain=(not edge and max(ink)<110 and not a['vertical'] and h<=90 and (w>2*h or a['role'] in ('dialogue','effect')))
    shadow=(a.get('role')=='title' and max(ink)<100 and edge and np.ptp(edge)>52)
    if not (a.get('auto_margin') and (effect or plain or shadow) and 10<=min(w,h)<=110
            and max(w,h)<800):return
    p=max(6,min(18,h//2))
    x,y,u,v=rect=max(0,l-p),max(0,t-p),min(pic.width,r+p),min(pic.height,b+p)
    raw=np.asarray(pic.crop(rect))
    bounds=np.zeros(raw.shape[:2],bool)
    bounds[t-y:b-y,l-x:r-x]=True
    rgb=raw.astype(np.int16)
    delta=np.abs(rgb-ink).max(2)
    if effect:
        hue=int(cv.cvtColor(np.uint8([[ink]]),cv.COLOR_RGB2HSV)[0,0,0])
        diff=abs(cv.cvtColor(raw,cv.COLOR_RGB2HSV)[:,:,0].astype(int)-hue)
        core=(delta<77)&(np.minimum(diff,180-diff)<11)&(np.ptp(rgb,axis=2)>72)
        width=max(2,round(.064*min(w,h)))
        rim=(raw.max(2)<130)
        seed=core&grow(rim,width+1)&grow(bounds,width+1)
        if not .025*w*h<seed.sum()<.43*w*h:return
        # Follow the whole rim, including shadow pixels beyond the OCR box.
        # Unrelated black outlines must not propagate through a single contact.
        _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(rim))
        halo=grow(seed,width+1)
        n=np.bincount(ids[halo],minlength=len(stats))
        keep=n>.53*stats[:,4]
        keep[0]=False
        stroke=seed|(grow(seed,width+2)&rim)|keep[ids]
        # A rim can share a single antialiased pixel with an illustration.
        # Separate it by the fill's measured distance instead of following
        # that connected component all the way into the drawing.
        local=grow(seed,width)
        take=grow(stroke,1)&~(rim&~keep[ids]&~local)
        if (take&bounds).sum()>.84*w*h:return
        # Do not let flat fields bleed across a line into nearby illustrations.
        out=cv.inpaint(raw,np.uint8(take)*255,3,cv.INPAINT_NS)
        # Residual outline samples can turn the filled glyph into a dark smudge.
        # Exclude those from the interpolation without expanding the write mask.
        if ((out.max(2)<136)&seed).sum()>.04*seed.sum():
            exclude=grow(take,2)|(rim&grow(take,4))
            out=cv.inpaint(raw,np.uint8(exclude)*255,3,cv.INPAINT_NS)
        return rect,Image.fromarray(out),Image.fromarray(np.uint8(take)*255)
    bg=np.median(raw[bounds],axis=0)
    if max(bg)<185 or np.max(abs(bg-ink))<115:return
    distance=np.abs(rgb-bg).max(2)
    if (distance[bounds]<27).mean() < (.39 if shadow else .52):return
    if shadow and min(bg)<210:return
    if min(bg)>208:bg=np.percentile(raw[bounds],85,axis=0)
    # Follow disconnected punctuation and the far end of a clipped glyph.
    # Reject components travelling out of this line into a drawing or frame.
    dark=(delta<112)&(distance>59)
    if min(bg)>218:dark|=raw.max(2)<198
    if shadow:
        dark |= (np.abs(rgb-edge).max(2)<69)&(distance>48)
    n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(dark))
    xs,ys,ws,hs,sizes=stats.T
    overlap=np.bincount(ids[bounds],minlength=n)
    keep=((overlap>=.24*sizes)&(ys>=t-y-2)&(ys+hs<=b-y+2)&
          (xs>=l-x-p*.9)&(xs+ws<=r-x+p*.9)&(ws<.84*w)&(hs<=h+2))
    if a['role']=='dialogue' and w<h:
        keep |= (xs>=l-x)&(xs+ws<=r-x+2)&(ys>=t-y)&(ys+hs<=b-y)&(ws<w*.42)&(hs<h*.43)
    if w>2*h:
        ends=(xs>=l-x-2*p//3)&(xs+ws<=r-x+2*p//3)&(ys>=t-y)&(ys+hs<=b-y)
        keep |= ends&(ws<=h)&(hs<=h)&(sizes>1)
    keep[0]=False
    if (overlap[keep].sum()<(.24 if a['role']=='effect' else .58)*dark[bounds].sum() or keep.sum()<2 or
            overlap[keep].sum()<.012*w*h):return
    core=keep[ids]
    fence=grow(dark&~core,1)
    fringe=grow(core,3 if shadow else 2)&~fence
    if not shadow:
        # Accept only tones on the line between the paper and the ink.
        d=np.asarray(ink)-bg
        opacity=((rgb-bg)@d)/(d@d)
        fringe &= (np.abs(rgb-bg-opacity[:,:,None]*d).max(2)<55)
    take=core|fringe
    if shadow:
        # The final character may touch a dark drawing. Recover its red
        # pen strokes, stopping at neutral black strokes outside the type.
        red=(rgb[:,:,0]-rgb[:,:,1]>18)&bounds
        take |= grow(red,2)&(grow(core,6)|red|((rgb[:,:,0]>95)&bounds))
        # Fine pencil strokes can sit just below a coloured handwritten fill.
        # Protect dense artwork continuous with the outside of the label.
        solid=cv.morphologyEx(np.uint8(raw.max(2)<141),cv.MORPH_OPEN,np.ones((3,3),np.uint8))
        _,pieces,shapes,_=cv.connectedComponentsWithStats(solid)
        outside=np.bincount(pieces[~bounds],minlength=len(shapes))
        art=(outside>=8)&(shapes[:,4]>24)
        art[0]=False
        hard=art[pieces]
        tail=grow(red,min(8,max(3,h//7)))&bounds&(raw.min(2)<231)
        take |= grow(tail,1)&~grow(hard,1)
        take &= ~hard
    if not take.any() or (take&bounds).sum()>.92*w*h:return
    out=raw.copy()
    out[take]=bg
    return rect,Image.fromarray(out),Image.fromarray(np.uint8(take)*255)


def blend_stock(raw,mask,samples,h):
    shade=cv.GaussianBlur(raw,(0,0),max(4,h*.14))
    # Sample the local stock and feather into detail outside the lettering.
    # Keep any bright source strokes out of the reconstruction.
    holes=np.uint8(mask)*255
    restored=cv.inpaint(raw,holes,4,cv.INPAINT_NS)
    field=.42*restored+.53*np.median(samples,axis=0)+.05*shade
    alpha=cv.GaussianBlur(np.float32(mask),(0,0),1.35)[:,:,None]
    return Image.fromarray(np.uint8(raw*(1-alpha)+alpha*field))


def dense(tile,style,ink,edge,texture,box):
    """Dense logotypes need surrounding samples beyond the last outline."""
    w,h=tile.size
    if (not edge or not style.get('reidentified') or style['angle'] or
            not 32<=min(w,h) or max(w,h)>720):return
    raw=np.asarray(tile)
    rgb=raw.astype(np.int16)
    bright=raw.min(2)>200
    near=np.abs(rgb-ink).max(2)<54
    rim=np.abs(rgb-edge).max(2)<51
    if not .022<near.mean()<.62 or rim.mean()<.03:return
    reverse=min(ink)>215 and np.ptp(edge)>70
    if min(edge)>212 and np.ptp(ink)>55 and style['role'] in ('title','logo'):
        # Find the backing colour beyond both the fill and white outline.
        # A neighbouring, unrelated black bar is never used as a fill.
        samples=raw[~grow(near,2)&~bright&(np.ptp(rgb,axis=2)>66)&(raw.max(2)<205)]
        if len(samples)<.045*w*h:return
        tone=np.median(samples,axis=0)
        if (abs(samples-tone).max(1)<34).mean()<.6:return
        spread=max(4,round(h*.105))
        core=(np.abs(rgb-ink).max(2)<95)&(raw.max(2)>195)
        core&=grow(near,spread)
        # Do not flood adjacent icons or approximate the support by a rectangle.
        colored=raw.max(2)>205
        soft=colored & (np.abs(rgb-ink).max(2)<102)
        body=soft&grow(near,spread)
        mask=body|(grow(body,spread)&bright)
        mask=grow(mask,2)
        mask &= (np.abs(rgb-tone).max(2)>20)
        # Stop at a separate support or dark frame.
        mask[raw.max(2)<65]=False
        out=raw.copy()
        out[mask]=tone
        return Image.fromarray(out)
    if reverse and max(edge)<190 and w>4*h:
        # A repeated white face inside a continuous coloured shadow.
        pigment=(np.abs(rgb-edge).max(2)<36)
        if pigment.mean()<.09:return
        base=np.median(raw[pigment],axis=0)
        # A bright glyph can fade toward the outline colour at its foot.
        # Track it only between measured keylines, leaving rules and the
        # white margin on the outside of the shadow untouched.
        support=(np.abs(rgb-base).max(2)<53)
        # Allow horizontal displacement between the top and the foot.
        anchor=cv.dilate(np.uint8(support),np.ones((1,9),np.uint8))>0
        foot=np.maximum.accumulate(anchor[::-1],axis=0)[::-1]
        inside=near&grow(pigment,round(.23*h))
        face=(raw.max(2)>170)&(raw.min(2)>86)
        mask=(inside|(face&grow(inside,max(3,h//5))))&foot
        if mask.sum()<.25*near.sum():return
        out=raw.copy()
        mask=cv.morphologyEx(np.uint8(mask),cv.MORPH_CLOSE,np.ones((5,5),np.uint8))>0
        field=grow(mask,3)
        field|=grow(field,3)&(raw.min(2)>100)&np.maximum.accumulate(anchor,axis=0)&foot
        out[field&(raw.max(2)>106)]=base
        return Image.fromarray(out)
    if reverse and style['role']=='logo' and w>2*h:
        mask=grow(rim,4)|((raw.min(2)>146)&grow(rim,9))
        mask=grow(mask,2)
    elif style['role']=='title' and w>2.7*h and min(ink)<210 and min(edge)<210:
        # Keep the dark decorative backing. Only cover outlines supported
        # by the contrasting colour of the interior of the same letter.
        dist=max(3,round(h*.075))
        relevant=near&grow(rim,dist+1)
        if relevant.sum()<near.sum()*.54:return
        mask=grow(relevant|((grow(relevant,dist+1))&rim),2)
        mask=cv.morphologyEx(np.uint8(mask),cv.MORPH_CLOSE,np.ones((7,7),np.uint8))>0
        # Metallic faces often shift from ivory to bronze, or bright red
        # to burgundy. Do not source replacement pixels from adjacent titles.
        if min(ink)>145 and max(edge)<60 and np.ptp(ink)>24:
            gold=(rgb[:,:,0]>rgb[:,:,2]+13)&(rgb[:,:,1]>rgb[:,:,2]+7)&(rgb[:,:,1]>92)
            body=near|(gold&grow(near,5))
            surround=grow(body,3)&rim
            if surround.mean()>.08 and body.mean()>.12:
                # Stop the light face at the dark outer keyline. A large
                # light component touching the edge is surrounding artwork.
                _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(gold))
                x0,y0,bw,bh,pixels=stats.T
                keep=(pixels>2)&(y0>0)&(y0+bh<h)
                keep[0]=False
                body=keep[ids]&grow(near,6)
                mask=cv.morphologyEx(np.uint8(grow(body,5)),cv.MORPH_CLOSE,
                                     np.ones((9,9),np.uint8))>0
                if mask.mean()>.16:
                    return blend_stock(raw,mask,raw[surround],h)
        if np.ptp(ink)>100 and max(ink)<215 and min(edge)>140:
            soft=np.max(abs(rgb-ink),2)<99
            body=near|(grow(near,4)&soft)
            mask=grow(body|((grow(body,dist+1))&rim),2)
            dark=raw.max(2)<72
            if dark.mean()>.25:
                body=(rim|((rgb[:,:,0]>160)&(rgb[:,:,1]>136)&(rgb[:,:,2]>90)))&grow(near,dist+4)
                mask=cv.morphologyEx(np.uint8(grow(body|near,5)),cv.MORPH_CLOSE,
                                     np.ones((11,11),np.uint8))>0
                return blend_stock(raw,mask,raw[dark],h)
    else:return
    if not .14<mask.mean()<.94:return
    l,t,r,b=box
    pad=min(64,h)
    x,y=max(0,l-pad),max(0,t-pad)
    patch=np.asarray(texture.pic.crop((x,y,min(texture.pic.width,r+pad),min(texture.pic.height,b+pad))))
    cut=np.s_[t-y:b-y,l-x:r-x]
    holes=np.zeros(patch.shape[:2],np.uint8)
    holes[cut]=np.uint8(mask)*255
    holes=cv.dilate(holes,np.ones((5,5),np.uint8))
    base=cv.inpaint(patch,holes,5,cv.INPAINT_NS)
    fill=texture.apply((x,y,x+patch.shape[1],y+patch.shape[0]),holes,base)[cut]
    out=raw.copy()
    out[mask]=fill[mask]
    return Image.fromarray(out)


def rules(pic,restored,entries):
    """Protect thin rules that traverse a detected box and continue on both sides."""
    for a in entries:
        if not a.get('reidentified'):continue
        l,t,r,b=a['box']
        pad=max(7,min(22,round(min(r-l,b-t)*.32)))
        x,y,u,v=rect=max(0,l-pad),max(0,t-pad),min(pic.width,r+pad),min(pic.height,b+pad)
        tile=np.asarray(pic.crop(rect))
        if min(tile.shape[:2])<8 or tile.size>5000000:continue
        dark=tile.max(2)<139
        mask=np.zeros_like(dark)
        value=tile.max(2).astype(np.int16)
        for lines,m,left,right,level in ((dark,mask,l-x,u-r,value),(dark.T,mask.T,t-y,v-b,value.T)):
            if min(left,right)<4:continue
            crossing=lines.all(1)
            runs=np.diff(np.r_[0,crossing,0])
            for top,end in zip(np.flatnonzero(runs==1),np.flatnonzero(runs==-1)):
                if end-top>max(3,pad//3):continue
                # A textured dark surface can straddle the threshold in
                # hundreds of narrow stripes. A rule has two visible edges.
                if top==0 or end>=len(lines):continue
                inside=level[top:end].min(0)
                above=level[max(0,top-3):top].max(0)
                below=level[end:end+3].max(0)
                if (np.minimum(above,below)-inside>=24).mean()>=.55:
                    m[top:end]=True
        if a.get('role') in ('dialogue','effect') and max(r-l,b-t)<320:
            # Protect surviving curved illustration strokes from the new
            # foreground as well. Never copy back removed source glyphs.
            _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(tile.max(2)<130))
            xs,ys,ws,hs,sizes=stats.T
            through=(xs<l-x-3)|(ys<t-y-3)|(xs+ws>r-x+3)|(ys+hs>b-y+3)
            through&=(sizes>=12)
            through[0]=False
            stable=np.all(tile==np.asarray(restored.crop(rect)),axis=2)
            mask |= through[ids]&stable
        if mask.any():
            safe=grow(mask,1)&np.all(tile==np.asarray(restored.crop(rect)),axis=2)
            yield rect,Image.fromarray(np.uint8(safe|mask)*255)


def clean_seams(pic,page,regions):
    """Catch surviving marks at a shared vertical OCR seam before lettering."""
    for a,b in zip(regions,regions[1:]):
        if any(z.get('role')!='effect' or not z.get('vertical') or not z.get('reidentified')
               or z.get('outline') or z.get('angle') for z in (a,b)):
            continue
        x,y,r,d=a['box']
        l,t,u,v=b['box']
        if x!=u or v!=d or not 8<r-l<110 or abs(y-t)>8:
            continue
        if a.get('ink')!=b.get('ink') or not a.get('ink'):
            continue
        try:ink=tuple(bytes.fromhex(a['ink'].lstrip('#')))
        except ValueError:continue
        if len(ink)!=3 or max(ink)>100:continue
        box=max(0,l-5),max(0,min(t,y)-5),min(pic.width,r+5),min(pic.height,d+5)
        clean=np.asarray(page.crop(box))
        before=np.asarray(pic.crop(box))
        left,top=box[:2]
        yy,xx=np.indices(clean.shape[:2])
        inside=(xx+left>=l)&(xx+left<r)&(yy+top>=min(t,y))&(yy+top<d+2)
        near=np.abs(clean.astype(np.int16)-ink).max(2)<91
        old=np.abs(before.astype(np.int16)-ink).max(2)<91
        if (old&inside&~near).sum()<24:continue
        n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(near))
        wipe=np.zeros_like(near)
        for j,(px,py,w,h,size) in enumerate(stats[1:].tolist(),1):
            if size>max(12,.022*inside.sum()) or max(w,h)>.33*(r-l):continue
            mark=ids==j
            if (inside&old&mark).sum()<.8*size:continue
            if not (grow(mark,4)&inside&old&~near).any():continue
            wipe |= mark
        if wipe.any():
            mask=np.uint8(grow(wipe,1)&inside)*255
            page.paste(Image.fromarray(cv.inpaint(clean,mask,2,cv.INPAINT_NS)),box)

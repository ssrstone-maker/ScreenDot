"""Separate lettering from the actual support colour, including rotated signs."""
import numpy as np
import letter_pass
import re
import cv2 as cv
from PIL import Image

def dilate(m,r):
    return cv.dilate(m.astype(np.uint8),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2))>0

def dist(rgb,c):
    return np.max(np.abs(rgb-c),axis=2)

def peak(samples):
    # A median over the whole box would include both paper and illustration.
    bins=(samples//24).astype(np.int32)@np.int32([121,11,1])
    index=np.bincount(bins).argmax()
    c=np.median(samples[bins==index],axis=0)
    return np.median(samples[np.max(abs(samples-c),1)<26],axis=0)

def joined_titles(pic,regions,protect):
    """Remove matching display ink across a turn before drawing either run."""
    candidates=[]
    for i,a in enumerate(regions):
        if (a.get('role')!='title' or a.get('angle') or not a.get('auto_margin')
                or not re.fullmatch('#[a-fA-F0-9]{6}',a.get('ink') or '')):continue
        x,y,r,b=a['box']
        ink=np.array(list(bytes.fromhex(a['ink'][1:])),np.float32)
        if not (0<=x<r<=pic.width and 0<=y<b<=pic.height):continue
        if min(r-x,b-y)<56 or np.ptp(ink)<95:continue
        candidates.append((i,ink,x,y,r,b))
    claimed=set()
    for i,ink,x,y,r,b in candidates:
        if i in claimed or r-x<1.32*(b-y):continue
        for j,other,l,t,u,v in candidates:
            if j in claimed or v-t<1.65*(u-l) or max(abs(other-ink))>30:continue
            unit=min(u-l,b-y)
            if abs(l-r)>.18*unit or abs(t-y)>.23*unit or abs(u-l-b+y)>.42*unit:continue
            if (u-x)*(v-min(t,y))>1200000:continue
            pad=min(32,round(unit*.17))
            left=max(0,x-pad);top=max(0,min(t,y)-pad)
            right=min(pic.width,u+pad);bottom=min(pic.height,v+pad)
            rect=(left,top,right,bottom)
            rgb=np.array(pic.crop(rect))
            core=dist(rgb,ink)<55
            n,ids,stats,_=cv.connectedComponentsWithStats(core.astype('uint8'))
            owned=np.zeros(core.shape,bool)
            for e,f,g,h in (regions[i]['box'],regions[j]['box']):
                owned[f-top:h-top,e-left:g-left]=True
            hits=np.bincount(ids[owned],minlength=n)
            keep=(hits>.3*stats[:,4])&(stats[:,4]>.002*unit*unit)
            keep[0]=False
            core=keep[ids]
            if any(not .10<core[f-top:h-top,e-left:g-left].mean()<.70
                   for e,f,g,h in (regions[i]['box'],regions[j]['box'])):continue
            if not (~core).any() or (rgb[~core].min(1)>212).mean()<.48:continue
            margin=max(3,min(6,round(unit*.026)))
            mask=dilate(core,margin)
            for a,c,d,e in list(protect)+[z['box'] for k,z in enumerate(regions) if k not in (i,j)]:
                if a<right and c<bottom and d>left and e>top:
                    mask[max(0,c-top):e-top,max(0,a-left):d-left]=False
            if (core&~mask).sum()>.01*core.sum():continue
            # Preserve straight edges of the photograph behind the text.
            # Continue paper only if clean samples agree on opposite sides.
            out=cv.inpaint(rgb,mask.astype('uint8'),4,cv.INPAINT_NS)
            best=np.full(core.shape,32.)
            for src,m,dst,score in [(rgb,mask,out,best),(rgb.transpose(1,0,2),mask.T,out.transpose(1,0,2),best.T)]:
                for row in np.flatnonzero(m.any(1)):
                    edges=np.flatnonzero(np.diff(np.r_[False,m[row],False])).reshape(-1,2)
                    for start,end in edges:
                        if start<2 or end+2>m.shape[1]:continue
                        a=src[row,start-2:start].mean(0);z=src[row,end:end+2].mean(0)
                        err=max(abs(a-z))+(end-start)*.08
                        if err>=32:continue
                        take=score[row,start:end]>err
                        dst[row,start:end][take]=np.linspace(a,z,end-start)[take]
                        score[row,start:end][take]=err
            # Smooth streaks in reconstructed photographic texture without
            # crossing strong edges or changing a single source pixel outside.
            smooth=cv.bilateralFilter(out,11,32,4)
            out[mask]=smooth[mask]
            claimed.update((i,j))
            yield (i,j),rect,Image.fromarray(out),Image.fromarray(mask)
            break

def credit_width(pic,box,a,ink,obstacles):
    """Borrow only verified empty paper to fit multi-line cast lists."""
    x,y,r,b=box
    lines=[s.strip() for s in a['ko'].splitlines() if s.strip()]
    if (not ink or max(ink)>105 or a.get('align')!='left' or a.get('role') not in ('text','caption')
            or a['angle'] or a['vertical'] or a['outline'] or not 3<=len(lines)<=18
            or not 5<=(b-y)/len(lines)<=20 or not 24<=r-x<=180):return box
    goal=round(max(len(s.replace(' ','')) for s in lines)*(b-y)/len(lines)*.90)
    end=min(pic.width,r+65,x+goal)
    if end<=r or np.mean(np.asarray(pic.crop(box)).min(2)>225)<.50:return box
    for l,t,u,v in obstacles:
        if l>=r and t<b and v>y:end=min(end,l)
        elif l<r and u>x and t<b and v>y:return box
    if end<=r:return box
    empty=np.asarray(pic.crop((r,y,end,b))).min((0,2))>227
    return x,y,r+int(np.cumprod(empty).sum()),b

def bridge(rgb,mask):
    """Interpolate across wide brush strokes without flattening colour transitions."""
    weight=np.float32(~mask)
    values=rgb*weight[:,:,None]
    pyramid=[]
    while min(weight.shape)>6 and (weight<.1).any():
        pyramid.append((values,weight))
        values=cv.pyrDown(values)
        weight=cv.pyrDown(weight)
    base=values/np.maximum(weight[:,:,None],.00001)
    while pyramid:
        samples,weight=pyramid.pop()
        base=cv.pyrUp(base,dstsize=weight.shape[::-1])
        base=samples+base*(1-weight[:,:,None])
        for _ in range(4):
            base=samples+cv.GaussianBlur(base,(5,5),1)*(1-weight[:,:,None])
    return Image.fromarray(np.uint8(np.clip(base,0,255)))

def support(tile,a,ink,outline):
    if not a.get('auto_margin') or not ink or tile.width*tile.height>1600000:return
    w,h=tile.size
    angle=a['angle']
    # Slightly skewed handwriting on an open sheet is not a slanted
    # sign. Its outer strokes can touch the boundary of the crop.
    if 0<abs(angle)<10:return
    if min(w,h)<6 or a.get('role') in ('effect','dialogue') or a.get('paper'):return
    if outline and not (min(outline)>213 and np.ptp(ink)>90):return
    rgb=np.asarray(tile).astype(np.float32)
    delta=dist(rgb,ink)
    if (not angle and not outline and a.get('role') in ('caption','text')
            and a.get('align')=='left' and max(ink)<105 and not a['vertical']
            and a['ko'].count('\n')>=2 and w<=205 and h<=220
            and (np.ptp(rgb,axis=2)<28).mean()>.995):
        paper=rgb.min(2)>230
        if paper.mean()>.50 and (rgb.max(2)<160).mean()>.04:
            out=np.array(tile)
            mask=dilate(rgb.max(2)<193,1)
            out[mask]=np.uint8(peak(rgb[paper]))
            return Image.fromarray(out)
    if a.get('bullet_ink'):
        paper=rgb.min(2)>235
        if paper.mean()>.40:
            out=np.array(tile)
            mask=dilate((rgb.max(2)<190)|(dist(rgb,a['bullet_ink'])<76),2)
            out[mask]=np.uint8(peak(rgb[paper]))
            return Image.fromarray(out)
    if (not angle and not outline and w>9*h and h<=24 and max(ink)<155
            and (rgb.min(2)>217).mean()>.46 and (np.ptp(rgb,axis=2)<35).mean()>.97):
        # Very small grayscale print may have no fully opaque pixels.
        # A separate logo at the end of the line is protected by compose().
        dark=rgb.max(2)<160
        if .025<dark.mean()<.42 and cv.connectedComponents(dark.astype('uint8'))[0]>=8:
            src=np.array(tile)
            pale=rgb.min(2)>232
            if pale.mean()>.28:
                bg=np.median(rgb[pale],axis=0)
                mask=dilate(rgb.max(2)<198,2)&(dist(rgb,bg)>9)
                src[mask]=np.uint8(bg)
                return Image.fromarray(src)
    core=delta<43
    if not .006<core.mean()<.81:return
    if not angle and not outline and min(ink)>215 and 22<=h<=90 and w>=5*h:
        # Light letters over a near-uniform coloured background with
        # horizontal grain. Reconnect the grain across each stroke.
        level=np.median(rgb.reshape(-1,3),axis=0)
        stock=dist(rgb,level)<42
        if (np.ptp(level)>53 and max(level)<198 and .46<stock.mean()<.93
                and (stock|(rgb.min(2)>level.min()+25)).mean()>.98):
            holes=dilate(~stock,1)
            if np.min((~holes).sum(1))>w*.15:
                base=rgb.copy()
                for row,mask in enumerate(holes):
                    xx=np.flatnonzero(mask)
                    clean=np.flatnonzero(~mask)
                    for channel in range(3):
                        base[row,xx,channel]=np.interp(xx,clean,rgb[row,clean,channel])
                return Image.fromarray(np.uint8(base))
    if (a.get('headline') or a.get('brush_title')) and min(w,h)>=65:
        # Large display type on graded stock needs local paper samples.
        # Copying a single median colour would leave a visible silhouette.
        clean=delta>62
        if clean.mean()>.20:
            base=peak(rgb[clean])
            paper=dist(rgb,base)
            if (paper[clean]<40).mean()>.86 and np.ptp(base)>80:
                mask=dilate(core,3)
                if (clean&~mask).mean()>.14:return bridge(rgb,mask)
            if a.get('headline') and (paper[clean]<40).mean()<.85 and np.ptp(ink)>80:
                return Image.fromarray(cv.inpaint(np.asarray(tile),dilate(core,2).astype('uint8'),4,cv.INPAINT_NS))
    # Find the colour at a small distance from the strokes. Reject rims,
    # pictures, multicolour printing and irregularly textured surroundings.
    radius=min(7,max(2,round(min(w,h)*.05)))
    ring=dilate(core,radius+1)&~dilate(core,1)
    letters=(not angle and not outline and w>5*h and h<62 and np.ptp(ink)>64
             and np.mean(rgb.min(2)>213)>.29 and np.mean(rgb.max(2)<54)<.05)
    if letters:
        light=rgb[rgb.min(2)>216]
        bg=peak(light)
        # Dense red or blue print often has no neutral ring between stems.
        vec=np.float32(ink)-bg
        opacity=(rgb-bg)@vec/max(1,vec@vec)
        err=dist(rgb-bg,opacity[:,:,None]*vec)
        if (err<60).mean()>.94 and np.mean(opacity>.25)>.03:
            result=np.array(tile)
            mask=(opacity>.048)&(err<78)
            result[dilate(mask,1)&(err<90)]=np.uint8(bg)
            return Image.fromarray(result)
    if ring.sum()<12:return
    bg=peak(rgb[ring])
    paper=dist(rgb,bg)
    if (paper[ring]<28).mean()<(.54 if angle else .65):return
    if outline and min(bg)<220:return
    if not angle and (paper<30).mean()<.16:return
    if not angle and min(w,h)>50 and np.ptp(ink)<52 and np.ptp(bg)<52 and 39<np.mean(bg)<211:return
    vec=np.float32(ink)-bg
    if abs(vec).max()<68:return
    alpha=(rgb-bg)@vec/(vec@vec)
    err=dist(rgb-bg,alpha[:,:,None]*vec)
    similar=(err<40)&(alpha>.074)&(alpha<1.45)
    if angle:
        # An axis-aligned crop of a slanted tag contains unrelated colours
        # in opposite corners. Work within its measured support polygon.
        contours=cv.findContours((paper<41).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        shape=max(contours,key=cv.contourArea)
        if cv.contourArea(shape)<w*h*.32:return
        near=cv.drawContours(np.zeros((h,w),np.uint8),[shape],0,1,-1)>0
        near=dilate(near,1)
        seeds=core&near
        if seeds.sum()<30:return
        n,ids,stats,_=cv.connectedComponentsWithStats(core.astype('uint8'))
        counts=np.bincount(ids[seeds],minlength=n)
        keep=counts>.67*stats[:,4]
        keep[0]=False
        core=keep[ids]
        if core.sum()<20:return
        similar&=near
    else:
        if ((paper<39)|similar|core).mean()<(.70 if outline else .85):return
        if (paper<32).mean()<.30 and (delta<35).mean()<.26:return
    # Fringes from resizing, print bleed and JPEG colour subsampling.
    seed=core|(similar&dilate(core,4))
    mask=dilate(seed,2 if min(w,h)>=12 else 1)
    if angle:mask&=near
    elif outline:mask&=(paper<75)|core|similar|(delta<110)
    else:
        mask&=(paper<50)|similar|core|((err<50)&(alpha>0)&(alpha<1.4))
        if np.ptp(ink)>75 and np.mean(paper<36)>.20:
            # Saturated edge pixels on white are heavily desaturated after JPEG.
            mask|=dilate(seed,3)&(err<85)&(alpha>.02)&(alpha<1.2)
        # In a two-colour print, allow for the JPEG fringe along the ink.
        if ((paper<40)|similar|core).mean()>.985:
            mask|=dilate(seed,2)&(err<95)
    if not angle and min(h,w)>=45:
        # Respect the real edges of rectangular stock within a padded box.
        belongs=(paper<35)|core
        for valid,strip in ((belongs,mask),(belongs[::-1],mask[::-1]),
                            (belongs.T,mask.T),(belongs.T[::-1],mask.T[::-1])):
            for j,amount in enumerate(valid[:max(2,len(strip)//6)].mean(1)):
                if amount>.48:break
                strip[j]=False
    if not mask.any():return
    if a.get('keep_marks') and min(w,h)>60:
        # A detached issue number can share the wordmark's ink colour.
        # Keep small isolated corner marks out of both erase and draw masks.
        _,groups,stats,_=cv.connectedComponentsWithStats(dilate(core,1).astype('uint8'))
        for j,(x,y,u,v,size) in enumerate(stats[1:],1):
            if (x>.76*w and y>.72*h and .018*w<u<.16*w and .04*h<v<.22*h
                    and size>max(12,.0005*w*h)):
                mask[dilate(groups==j,2)]=False
    out=np.array(tile)
    # Interpolate low-frequency paper variations only from clean samples.
    # Hard replacement by the median leaves a silhouette on textured stock.
    good=(paper<24)&~mask
    if good.mean()>.08 and np.std((rgb-bg)[good])>1.6:
        k=min(14,max(2,round(min(w,h)*.13)))
        wt=cv.GaussianBlur(good.astype(np.float32),(0,0),k)
        diff=cv.GaussianBlur((rgb-np.float32(bg))*good[:,:,None],(0,0),k)
        values=bg+diff[mask]/np.maximum(wt[mask,None],.015)
        out[mask]=np.clip(values.round(),0,255).astype('uint8')
    else:
        out[mask]=np.rint(bg).astype('uint8')
    if not angle and not outline and min(w,h)>64 and max(bg)<90:
        # Do not replace another surface behind the top of a headline
        # with the median of the dark lower band.
        for base,draw,seed,chosen,distances in ((np.asarray(tile),out,core,mask,paper),
              (np.asarray(tile)[::-1],out[::-1],core[::-1],mask[::-1],paper[::-1])):
            width=min(h//2,120)
            outside=(distances[:width]>51)&~chosen[:width]
            if outside[:6].mean()<.12 or outside.mean()<.045:continue
            edge=dilate(outside,8)&chosen[:width]
            if not edge.any() or seed[:width].mean()>.65:continue
            repaired=cv.inpaint(np.ascontiguousarray(base),chosen.astype('uint8'),4,cv.INPAINT_NS)
            mix=cv.GaussianBlur(outside.astype(np.float32),(0,0),9)
            weight=np.minimum(1,mix*6)[...,None]*chosen[:width,:,None]
            draw[:width]=np.rint(draw[:width]*(1-weight)+repaired[:width]*weight).astype('uint8')
    if not angle and min(w,h)>48 and min(ink)>185 and max(bg)<110:
        # Where white type crosses a photo/strip boundary, restore the
        # photographic side from its own neighbours instead of dark stock.
        for a0,dest,band,selected,belong in ((np.array(tile),out,core,mask,belongs),
                         (np.array(tile)[::-1],out[::-1],core[::-1],mask[::-1],belongs[::-1])):
            k=0
            for score in belong[:h//6].mean(1):
                if score>.83:break
                k+=1
            if k<4 or not selected[:k].any():continue
            erase=dilate(band[:k],1)&selected[:k]
            if erase.mean()<.45:
                patched=cv.inpaint(np.ascontiguousarray(a0[:k]),erase.astype('uint8'),3,cv.INPAINT_NS)
                dest[:k]=patched
    return Image.fromarray(out)

def numeral_mask(tile,ink,overlaps):
    """Separate a heavy display numeral from finer print crossing its margin."""
    w,h=tile.size
    if not ink or min(w,h)<130 or w*h>1400000:return
    src=np.asarray(tile).astype(np.float32)
    core=dist(src,ink)<55
    if not .24<core.mean()<.82:return
    bg=peak(src[~core])
    if ((dist(src,bg)<42)|core).mean()<.94:return
    k=min(40,round(min(w,h)*.102))
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*k+1,)*2)
    # Pad the lateral edge so a neighbouring headline clipped by the
    # numeral box cannot grow into a thick stem through border reflection.
    thick=cv.morphologyEx(core.astype('uint8'),cv.MORPH_OPEN,kernel,
                          borderType=cv.BORDER_CONSTANT,borderValue=0)>0
    if thick.sum()<.84*core.sum():return
    keep=np.ones_like(core)
    near=dilate(thick,3)
    for x,y,r,b in overlaps:
        if (r-x)*(b-y)>.08*w*h or min(r-x,b-y)>.15*min(w,h):continue
        # Fit the exterior arc of the heavy stroke instead of restoring a
        # thin neighbouring character joined to the numeral at its margin.
        section=near[y:b,x:r].copy()
        if x==0 and 0<r<w//4 and b-y>=2*k:
            starts=np.where(thick.any(1),np.argmax(thick,1),w)
            floor=np.argmax(core[b:min(h,b+k)],1) if b<h else []
            anchor=int(np.median(floor)) if len(floor) and np.ptp(floor)<=2 else 0
            for j in range(y,b):
                edge=round(np.median(starts[max(0,j-3):j+4]))
                if edge<w//3:
                    section[j-y,:max(anchor if j>b-k else 0,edge)]=False
        keep[y:b,x:r]=section
    return Image.fromarray(keep)

def layout(style,w,h):
    if style.get('auto_margin') and abs(style['angle'])>=15 and len(style['ko'].strip())==1:
        style=dict(style,single_line=True)
    if style.get('auto_margin') and not style.get('paper') and not style['angle']:
        if h>4*w and len(style['ko'].strip())>=2 and not style.get('vertical'):
            style=dict(style,vertical=True)
        elif h>1.55*w and style.get('role') in ('title','logo') and not style['vertical']:
            style=dict(style,vertical=True)
    return style

def slanted(tile):
    """Find a solid, rotated label inside a padded detector box."""
    a=np.asarray(tile)
    h,w=a.shape[:2]
    if not 56<=min(h,w)<=520 or max(h,w)>840:return
    for low in (True,False):
        sample=a.max(2)<80 if low else a.min(2)>195
        if not .10<sample.mean()<.72:continue
        contours=cv.findContours(sample.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        contour=max(contours,key=cv.contourArea)
        (x,y),(u,v),angle=cv.minAreaRect(contour)
        if u<v:u,v=v,u;angle-=90
        if not (12<abs(angle)<60 and u>1.42*v and v>24 and cv.contourArea(contour)>.80*u*v):continue
        inside=cv.drawContours(np.zeros_like(sample,dtype=np.uint8),[contour],0,1,-1)>0
        text=inside&(a.min(2)>174 if low else a.max(2)<85)
        if .055*u*v<text.sum()<.50*u*v:
            return inside,text,round(angle),round(x),round(y),round(u),round(v)

def stock_patch(tile,a,fit,paste):
    """Use independently measured colours when the local reader supplies none."""
    w,h=tile.size
    if min(w,h)<7 or w*h>800000 or a.get('role')=='effect':return
    raw=np.asarray(tile).astype(np.float32)
    border=np.concatenate((raw[0],raw[-1],raw[:,0],raw[:,-1]))
    bg=peak(border)
    delta=dist(raw,bg)
    if (np.max(abs(border-bg),1)<32).mean()<.51:return
    if (delta<26).mean()<.23 or (delta>75).mean()<.018:return
    ink=peak(raw[delta>max(65,np.percentile(delta,88)-30)])
    if dist(raw,ink).min()>30 or abs(ink-bg).max()<74:return
    if h<=18 and w>9*h and min(bg)>215 and max(ink)<155 and np.ptp(ink)<22:
        # Sample the dark stems, not the lighter antialiasing halo.
        ink=np.minimum(ink,np.percentile(raw,3,axis=(0,1)))
    style=dict(a,auto_margin=True,ink='#'+bytes(np.uint8(ink)).hex(),outline='',keep_marks=True,
               bold=(delta>75).mean()>.17,role='title' if min(w,h)>39 else 'caption')
    paper=support(tile,style,tuple(map(int,ink)),None)
    if paper is None:return
    if (dist(np.asarray(paper),bg)>70).mean()>.056:return
    if 1.6*w>h and 1.5*h<w<3.5*h and h>60 and len(a['ko'])>=4:
        s=a['ko'].strip()
        if ' ' not in s:
            k=len(s)//2
            style['ko']=s[:k]+'\n'+s[k:]
    layer=fit(style,w,h)
    paste(paper,style,layer)
    return paper

def turn_label(pic,box,a,fit):
    x,y,r,b=box
    tile=pic.crop(box)
    label=slanted(tile)
    if not label:return
    inside,text,angle,cx,cy,w,h=label
    src=np.array(tile)
    bg=peak(src[inside&~text].astype(np.float32))
    ink=peak(src[text].astype(np.float32))
    style=dict(a,auto_margin=True,angle=0,vertical=False,role='title',
               ink='#'+bytes(ink.astype('uint8')).hex(),outline='',single_line=True)
    layer=fit(style,round(w*.91),round(h*.80)).rotate(-angle,Image.Resampling.BICUBIC,expand=True)
    p,q=cx-layer.width//2,cy-layer.height//2
    matte=Image.new('L',tile.size)
    matte.paste(layer.getchannel('A'),(p,q))
    if (np.asarray(matte)[~inside]>24).any():return
    src[dilate(text,2)&inside]=bg
    out=Image.fromarray(src)
    out.paste(layer,(p,q),layer)
    return out,inside

def credit_bounds(pic,boxes):
    """Recover clipped ends of narrow lines within a common print column."""
    adjusted=[]
    for x,y,r,b in boxes:
        h=b-y;w=r-x
        if h<=25 and w>=h*9:
            if 8<=h<=18 and w>24*h:
                # A tiny boxed emblem sometimes shares a scanner line
                # with its adjacent credits. Keep the frame and its contents.
                data=np.asarray(pic.crop((x,y,r,b)))
                dark=(data.max(2)<160).astype('uint8')
                if (data.min(2)>212).mean()>.40:
                    stats=cv.connectedComponentsWithStats(dark)[2]
                    for l,t,u,v,_ in stats[1:]:
                        if (l>.78*w and l+u>=w-3 and u>3*h and .5*h<v<=h
                            and dark[t:t+v,l:l+u].mean(1).max()>.83):
                            r=x+int(l)-1
                            break
            aligned=[l for l,t,u,v in boxes if abs(t-y)<5*h and abs(u-r)<h and .6*h<v-t<h*1.6]
            if len(aligned)>=3 and 0<x-min(aligned)<.34*w:
                left=min(aligned)
                strip=np.asarray(pic.crop((left,y,x,b))).astype(np.float32)
                if strip.size and strip.shape[1]>4:
                    bg=peak(strip.reshape(-1,3))
                    body=np.asarray(pic.crop((x,y,r,b))).astype(np.float32)
                    ref=dist(body,bg)>60
                    edge=dist(strip,bg)>60
                    if (.035<edge.mean()<.55 and abs(ref.mean()-edge.mean())<.19
                        and not any(l<x and u>left and t<b and v>y for l,t,u,v in boxes)):
                        x=left
        adjusted.append((x,y,r,b))
    return adjusted

def split_edges(pic,boxes):
    """Separate overlapping title and subtitle boxes on a measured blank row."""
    separated=list(boxes)
    for i,(x,y,r,b) in enumerate(boxes):
        if b-y<42 or r-x<b-y:continue
        for j,(l,t,u,v) in enumerate(boxes):
            if (i==j or not 0<b-t<min(17,.42*(v-t)) or v-t>.48*(b-y)
                    or min(u,r)-max(x,l)<.6*(r-x)):continue
            top=max(y,t-6)
            pixels=np.asarray(pic.crop((min(l,x),top,max(u,r),min(v,b+3))))
            blank=(pixels.min(2)>210).mean(1)>.996
            choices=np.flatnonzero(blank[1:]&blank[:-1])+top+1
            if choices.size:
                edge=int(min(choices,key=lambda z:abs(z-t)))
                separated[i]=(x,y,r,edge)
                separated[j]=(l,edge,u,v)
    return separated

def rebuild(pic,regions,fit,paste,clip=None):
    """Compose from original stock only if every detected block has a substrate."""
    if not 2<=len(regions)<=100:return
    boxes=split_edges(pic,credit_bounds(pic,[a['box'] for a in regions]))
    for i,q in enumerate(boxes):
        x,y,r,b=q
        if 15<=b-y<=38 and r-x>=7*(b-y):
            # Include antialiasing just beyond the measured first and
            # last glyph when there is no other label at either edge.
            trial=(max(0,x-4),y,min(pic.width,r+4),b)
            if not any(l<trial[2] and u>trial[0] and t<b and v>y
                       for j,(l,t,u,v) in enumerate(boxes) if i!=j):
                boxes[i]=trial
        if min(r-x,b-y)<50:continue
        a=np.asarray(pic.crop(q)).astype(np.float32)
        edge=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
        bg=peak(edge)
        if (np.max(abs(edge-bg),1)<36).mean()<.67:continue
        fg=a[dist(a,bg)>86]
        if len(fg)<100:continue
        boxes[i]=extend(pic,q,peak(fg),boxes[:i]+boxes[i+1:])
    patches=[];labels=[]
    for i,(a,q) in enumerate(zip(regions,boxes)):
        if a.get('role')=='effect':return
        if clip:
            safe=clip(pic,q,dict(a,role='text'))
            if safe!=q:q=boxes[i]=safe
        if len(a['source'])<=10 and len(a['ko'])<=14:
            label=turn_label(pic,q,a,fit)
            if label:
                labels.append((q,*label))
                continue
        x,y,r,b=q
        if any(min(u,r)-max(l,x)>2 and min(b,v)-max(t,y)>2 for k,(l,t,u,v) in enumerate(boxes)
               if k!=i and not any(z[0]==boxes[k] for z in labels)):return
        panel=stock_patch(pic.crop(q),a,fit,paste)
        if panel is None:return
        patches.append((q,panel))
    out=pic.copy()
    for q,panel in patches:
        out.paste(panel,q)
        edge=split_heavy(pic,q,[z for z in boxes if z!=q])
        if edge:out.paste(edge[1],edge[0])
    for q,panel,mask in labels:out.paste(panel,q,Image.fromarray(mask))
    return out


def split_heavy(pic,q,other):
    """Cut a small letter from the left of a heavier, touching display glyph."""
    x,y,r,b=q
    w,h=r-x,b-y
    if (not 72<=h<=420 or w<2.3*h or pic.width-r<1.18*h
            or pic.height-y<1.65*h or w*h>500000):return
    end=min(pic.width,r+3*h)
    top=max(0,y-h//3)
    rgb=np.asarray(pic.crop((x,top,end,min(pic.height,b+2*h))))
    bg=peak(rgb[:y-top+h,:w].astype('float32').reshape(-1,3))
    if min(bg)<217:return
    src=rgb.astype('float32')
    sample=src[y-top:b-top,:w]
    dark=dist(sample,bg)>112
    if not .23<dark.mean()<.63 or dark[:,-1].mean()<.06:return
    ink=peak(sample[dark])
    core=dist(src,ink)<54
    if core[y-top:b-top,:w].sum()<.74*dark.sum():return
    _,cc,stats,_=cv.connectedComponentsWithStats(np.uint8(core))
    for idx,(l,t,u,v,count) in enumerate(stats[1:].tolist(),1):
        if (not w-.97*h<l<w or u<1.5*h or v<1.64*h or count<.32*u*v
                or t+top>y+.35*h or l+u>=rgb.shape[1]):continue
        k=round(.23*h)
        kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*k+1,)*2)
        solid=cv.morphologyEx(np.uint8(cc==idx),cv.MORPH_OPEN,kernel,
                               borderType=cv.BORDER_CONSTANT,borderValue=0)>0
        if solid.sum()<.72*count or not solid[y-top:b-top,w:].any():continue
        limit=min(end,r+round(.41*h))
        if any(a<limit and c>r and d>y and z<b for a,z,c,d in other):continue
        left=np.where(solid.any(1),np.argmax(solid,1),rgb.shape[1])
        edge=int(left.min())
        if not w<=edge<=w+.16*h:continue
        starts=np.argmax(cc[b-top:b-top+k]==idx,1)
        if not len(starts) or abs(np.median(starts)-edge)>.06*h:continue
        start=round(np.median(starts))
        strip=rgb[y-top:b-top,w:limit-x].copy()
        changed=0
        for j in range(y-top,b-top):
            pos=max(start,int(np.median(left[j-2:j+3])))
            if j>b-top-k:pos=start
            portion=strip[j-y+top,:max(0,pos-w)]
            changed+=int((portion.min(1)<180).sum())
            portion[:]=bg
        if changed>.012*h*h:return (r,y,limit,b),Image.fromarray(strip)

def extend(pic,box,ink,other):
    """Follow only components crossing a truncated boundary. Stop at a neighbour."""
    x,y,r,b=box
    pad=min(42,max(5,round(min(r-x,b-y)*.23)))
    left=max(0,x-pad);top=max(0,y-pad)
    crop=pic.crop((left,top,min(r+pad,pic.width),min(b+pad,pic.height)))
    core=dist(np.asarray(crop).astype(np.float32),ink)<43
    n,ids,stats,_=cv.connectedComponentsWithStats(core.astype('uint8'))
    hits=np.bincount(ids[y-top:b-top,x-left:r-left].ravel(),minlength=n)
    bounds=list(box)
    for j,(l,t,w,h,size) in enumerate(stats[1:].tolist(),1):
        if hits[j]<max(12,size*.37) or hits[j]==size:continue
        if ((not l and left) or (not t and top) or (l+w==crop.width and left+crop.width<pic.width)
                or (t+h==crop.height and top+crop.height<pic.height)):continue
        l+=left;t+=top
        for s,edge in enumerate((max(0,l-1),max(0,t-1),min(pic.width,l+w+1),min(pic.height,t+h+1))):
            if (edge-bounds[s])*(1 if s<2 else -1)>=0:continue
            trial=bounds.copy();trial[s]=edge
            a,c,u,v=trial
            if not any(z>a and d>c and m<u and k<v for m,k,z,d in other):bounds=trial
    return tuple(bounds)

def follow_sound(pic,a,others,fit):
    """Fit a short diagonal or clipped run by measuring detached glyphs."""
    x,y,r,b=a['box']
    w,h=r-x,b-y
    n=len(a['source'])
    ko=''.join(a['ko'].split())
    if (not 26<=w<=114 or not .8*w<h<1.13*n*w or not 2<=n<=8
            or not re.fullmatch('[ァ-ヺーッ]+',a['source']) or not 2<=len(ko)<=8):return
    span=round((n*.46+.45)*w)
    l,t,u,v=max(0,x-span),max(0,y-w//2),min(pic.width,r+span),min(pic.height,y+round((n*1.2+.5)*w))
    rgb=np.asarray(pic.crop((l,t,u,v)))
    if np.median(rgb[:min(v-t,n*w),x-l:r-l])<182:return
    dark=np.uint8(rgb.max(2)<131)
    _,ids,stats,centers=cv.connectedComponentsWithStats(dark)
    if len(stats)>2000:return
    candidates=[]
    for i,(dx,dy,cw,ch,size) in enumerate(stats.tolist()[1:],1):
        if (not dx or not dy or dx+cw>=u-l or dy+ch>=v-t or not .017*w*w<size<.46*w*w
                or not .21*w<=cw<=1.01*w or not .08*w<=ch<=1.04*w or size<.16*cw*ch):continue
        candidates.append(i)
    best=None
    for step in np.arange(.74,1.25,.05):
        for tilt in np.arange(-.52,.53,.05):
            pitch=step*w
            group=[]
            score=0
            for j in range(n):
                xx=x-l+.50*w+tilt*pitch*j
                yy=y-t+pitch*(j+.45)
                chosen=[i for i in candidates if abs(centers[i,1]-yy)<.48*pitch and abs(centers[i,0]-xx)<.61*w]
                if not chosen:break
                sx,sy=stats[chosen,:2].min(0)
                cw,ch=(stats[chosen,:2]+stats[chosen,2:4]).max(0)-[sx,sy]
                if not .35*w<=cw<=1.38*w or not .4*w<=ch<1.32*w:break
                score+=sum(stats[i,4] for i in chosen)/w**2-.1*(abs(sx+cw/2-xx)+abs(sy+ch/2-yy))/w
                group.append(chosen)
            if len(group)==n and (best is None or score>best[0]):best=(score,group)
    if not best:return
    core=np.isin(ids,sum(best[1],[]))
    dx,dy,cw,ch=cv.boundingRect(np.uint8(core))
    if cw>2.9*w or not .57*n*w<ch<1.27*n*w:return
    if y-t+h>=dy+ch-.18*w and dx>=x-l-.18*w and dx+cw<=r-l+.18*w:return
    # Recover the actual baseline after grouping the components.
    points=np.array([cv.boundingRect(np.uint8(np.isin(ids,g))) for g in best[1]])
    xy=points[:,:2]+.5*points[:,2:]
    if np.any(np.diff(xy[:,1])<.51*w):return
    k,d=np.polyfit(xy[:,1],xy[:,0],1)
    if abs(k)>.59 or max(abs(xy[:,0]-xy[:,1]*k-d))>.24*w:return
    mask=dilate(core,max(2,round(.056*w)))
    tiny=np.unique(ids[mask&~core])
    core|=np.isin(ids,tiny[stats[tiny,4]<.006*w*w])
    mask=dilate(core,max(2,round(.06*w)))
    if (mask&(dark>0)&~core).any():return
    surrounding=rgb[dilate(mask,3)&~mask]
    if not len(surrounding) or (surrounding.max(1)<146).mean()>.08:return
    matte=mask.copy()
    matte[y-t:b-t,x-l:r-l]=True
    clean=cv.inpaint(rgb,np.uint8(mask),4,cv.INPAINT_NS)
    panel=Image.fromarray(clean)
    radius=min(round(.44*w),int(ch/len(ko)*.46))
    style=dict(a,role='effect',vertical=False,bold=True,align='center',single_line=True,angle=0,outline='',ink='#1A191A')
    for j,c in enumerate(ko):
        y0=dy+(j+.5)*ch/len(ko)
        x0=k*y0+d
        layer=fit(dict(style,ko=c),2*radius,2*radius)
        layer=layer.rotate(np.degrees(np.arctan(k)),expand=True,resample=Image.Resampling.BICUBIC)
        pos=round(x0-layer.width/2),round(y0-layer.height/2)
        if min(pos)<0 or pos[0]+layer.width>u-l or pos[1]+layer.height>v-t:return
        dest=np.s_[pos[1]:pos[1]+layer.height,pos[0]:pos[0]+layer.width]
        strokes=np.array(layer.getchannel('A'))>0
        if np.any((dark[dest]>0)&~core[dest]&strokes):return
        panel.paste(layer,pos,layer)
        matte[dest]|=strokes
    for aa,bb,cc,dd in others:
        if aa<u and bb<v and cc>l and dd>t and matte[max(0,bb-t):dd-t,max(0,aa-l):cc-l].any():return
    return (l,t,u,v),panel,Image.fromarray(matte)

def touching_effect(pic,a,others,fit):
    """Separate short repeated kana on flat coloured paper from a touching contour."""
    if (a.get('role')!='effect' or not a.get('vertical') or abs(a.get('angle',0))>15
            or not re.fullmatch(r'([ァ-ヺー]{1,4})\1+',a['source'])):return
    x,y,r,b=a['box']
    w,h=r-x,b-y
    word=''.join(a['ko'].split())
    if not (12<=w<=75 and 1.25*w<h<=4*w and 2<=len(word)<=6 and re.fullmatch('[가-힣]+',word)):return
    pad=max(4,w//4)
    rect=l,t,u,v=max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)
    arr=np.array(pic.crop(rect).convert('RGB'))
    tile=arr[y-t:b-t,x-l:r-l]
    bg=np.median(tile.reshape(-1,3),axis=0)
    if np.ptp(bg)<55 or bg.mean()<155:return
    paper=np.abs(arr-bg).max(2)<28
    if paper.mean()<.54:return
    dark=arr.max(2)<146
    # Preserve dark silhouette edges next to a second fill colour.
    outside=(np.abs(arr-bg).max(2)>76)&(arr.max(2)>175)&(np.ptp(arr,axis=2)>58)
    outside&=np.linalg.norm(arr-arr.mean(2,keepdims=True)-(bg-bg.mean()),axis=2)>96
    if outside.sum()<.035*w*h:return
    fence=dilate(outside,max(2,round(w*.083)))
    zone=np.zeros_like(dark)
    zone[y-t:b-t,x-l:r-l]=True
    core=zone&dark&~fence
    if not .065<core.sum()/(w*h)<.33:return
    xx,yy,cw,ch=cv.boundingRect(np.uint8(core))
    if cw<.52*w or ch<.78*h:return
    if not all(z.any() for z in np.array_split(core[yy:yy+ch],len(word),axis=0)):return
    restore=dilate(core,max(1,round(w*.055)))&~fence
    matte=np.uint8(restore)*255
    arr[restore]=np.uint8(bg)
    panel=Image.fromarray(arr)
    style=dict(a,bold=True,vertical=True,one_column=True,angle=0,ink='#211D1A',outline='')
    width=min(cw,round(1.22*ch/len(word)))
    layer=fit(style,width,ch)
    py=yy+(ch-layer.height)//2
    if py<0 or py+layer.height>v-t:return
    mx=round(float(np.median(np.nonzero(core)[1]))-layer.width/2)
    options=sorted(range(max(0,xx-1),min(u-l,xx+cw+1)-layer.width+1),key=lambda z:abs(z-mx))
    for px in options:
        alpha=np.asarray(layer.getchannel('A'))
        if np.any(fence[py:py+layer.height,px:px+layer.width]&(alpha>24)):continue
        letter_pass.place(fit,panel,layer,(px,py))
        matte[py:py+layer.height,px:px+layer.width][alpha>0]=255
        for ox,oy,oright,ob in others:
            if ox<u and oy<v and oright>l and ob>t and matte[max(0,oy-t):ob-t,max(0,ox-l):oright-l].any():return
        return rect,panel,Image.fromarray(matte)

def sound_patch(pic,a,others,fit,paste):
    """Keep the panel frame intact when a vertical sound touches the box edge."""
    run=touching_effect(pic,a,others,fit) or follow_sound(pic,a,others,fit)
    if run:return run
    x,y,r,b=a['box']
    w,h=r-x,b-y
    narrow=a.get('role')=='effect' and a.get('vertical') and len(a['source'])==2
    if not (h>(1.24 if narrow else 1.6)*w and w>=16 and w*h<240000 and re.fullmatch('[ァ-ヺーッ]{2,10}',a['source'])):return
    pad=max(5,min(42,round(.30*w)))
    rect=l,t,u,v=max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)
    src=np.array(pic.crop(rect))
    gray=cv.cvtColor(src,cv.COLOR_RGB2GRAY)
    if np.median(gray)<160:return
    dark=(src.max(2)<105).astype('uint8')
    frame=dark.mean(1)>.84
    dark[frame]=0
    n,ids,stats,centers=cv.connectedComponentsWithStats(dark)
    keep=np.zeros(n,bool)
    for k,(m,z,d,e,area) in enumerate(stats[1:].tolist(),1):
        if not m or not z or m+d>=u-l or z+e>=v-t or area<max(4,w*w*.003):continue
        cx,cy=centers[k]+[l,t]
        if not (x-.07*w<cx<r+.07*w and y<=cy<=b):continue
        if (d<.20*w and (e>.65*h or (e>2*d and abs(cx-(x+r)/2)>.34*w))) or d>1.3*w:continue
        keep[k]=True
    core=keep[ids]
    if not .035<core.sum()/(w*h)<.42:return
    ex,ey,ew,eh=cv.boundingRect(core.astype('uint8'))
    if ew<.36*w or eh<.55*h:return
    restore=dilate(core,max(2,min(5,round(w*.036))))
    restore[frame]=False
    if np.any(restore&(ids>0)&~core&(stats[ids,4]>w*w*.18)):return
    filling=restore.copy()
    filling[frame]=True
    material=cv.inpaint(src,filling.astype(np.uint8),max(2,min(8,w//12)),cv.INPAINT_NS)
    material[~restore]=src[~restore]
    stamp=Image.fromarray(material)
    style=dict(a,angle=0,vertical=True,bold=True,ink='#151515',outline='',role='effect')
    if narrow:style['one_column']=True
    layer=fit(style,ew,eh)
    px=ex+(ew-layer.width)//2;py=ey+(eh-layer.height)//2
    stamp.paste(layer,(px,py),layer)
    matte=np.ones(gray.shape,np.uint8)
    for aa,bb,cc,dd in others:
        if l<cc and t<dd and u>aa and v>bb:
            matte[max(0,bb-t):dd-t,max(0,aa-l):cc-l]=0
    if (matte[restore]==0).any() or not matte[py:py+layer.height,px:px+layer.width].all():return
    return rect,stamp,Image.fromarray(matte*255)

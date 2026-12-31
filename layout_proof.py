"""Checks on the restored raster and the final raster. No network or disk access."""
import re
import cv2 as cv
import numpy as np
from PIL import Image,ImageFilter,ImageOps
from layout_contract import flag


def warn(a,why):
    flag(a,why,'proof')


def effects(layer,a,em,ink):
    fx=a.get('fx')
    if not fx:return layer
    if 'gradient' in fx:
        c,_,angle=fx['gradient']
        arr=np.array(layer)
        y,x=np.ogrid[:layer.height,:layer.width]
        d=np.deg2rad(angle)
        ramp=x*np.cos(d)+y*np.sin(d)
        ramp=(ramp-ramp.min())/max(1,np.ptp(ramp))
        mask=(arr[:,:,3]>0)&(np.abs(arr[:,:,:3].astype(int)-ink).max(2)<14)
        arr[mask,:3]=ink+(np.array(tuple(bytes.fromhex(c[1:])))-ink)*ramp[mask,None]
        layer=Image.fromarray(arr)
    if 'curve' in fx or 'taper' in fx:
        bow=np.clip(fx.get('curve',('',0))[1],-45,45)*layer.height/100
        taper=np.clip(fx.get('taper',('',0))[1],-55,55)/100
        pad=int(abs(bow)+abs(taper)*layer.height/2)+2
        y,x=np.indices((layer.height+2*pad,layer.width),dtype=np.float32)
        u=2*x/max(1,layer.width-1)-1
        cy=layer.height/2
        v=cy+(y-pad-cy-bow*(1-u*u))/(1+taper*u/2)
        layer=Image.fromarray(cv.remap(np.asarray(layer.convert('RGBa')),x,v.astype('float32'),cv.INTER_LINEAR),'RGBa').convert('RGBA')
    for k in ('rim','glow','shadow'):
        if k not in fx:continue
        c,m,d=fx[k]
        radius=min(18,max(1,round(em*min(abs(m),20)/100)))
        pad=radius*3
        base=ImageOps.expand(layer,pad)
        mask=base.getchannel('A')
        if k=='rim':mask=mask.filter(ImageFilter.MaxFilter(2*radius+1))
        elif k=='glow':mask=mask.filter(ImageFilter.GaussianBlur(radius))
        else:
            offset=(round(radius*np.cos(np.deg2rad(d))),round(radius*np.sin(np.deg2rad(d))))
            shifted=Image.new('L',base.size)
            shifted.paste(mask,offset)
            mask=shifted.filter(ImageFilter.GaussianBlur(radius*.35))
        under=Image.new('RGBA',base.size,c)
        under.putalpha(mask)
        layer=Image.alpha_composite(under,base)
    return layer


def safe_move(pic,a,q,rows):
    from source_map import area,common
    old=a['box']
    if not area(old):return True
    from api_typeset import preserve
    if preserve(a):return False
    # A confident OCR hit may cover only one column of a multi-ink utterance.
    if a.get('emphasis') or a.get('flow')=='columns' or a.get('face') in ('pen','brush'):
        if common(q,old)<.70*area(old):
            warn_box=pic.crop(old)
            if area(old)<=1600000:
                rgb=np.asarray(warn_box,dtype=np.int16)
                mask=np.zeros(rgb.shape[:2],bool)
                for c in [a['ink']]+[v for _,v in a.get('emphasis',[])]:
                    if re.fullmatch('#[a-fA-F0-9]{6}',c):
                        mask|=np.abs(rgb-tuple(bytes.fromhex(c[1:]))).max(2)<56
                before=mask.sum()
                l,t,_,_=old
                mask[max(0,q[1]-t):max(0,q[3]-t),max(0,q[0]-l):max(0,q[2]-l)]=False
                if mask.sum()>max(6,before*.065):return False
    barriers=[*a.get('guards',[]),*(z['box'] for z in rows if z is not a and not z.get('unlocated'))]
    if any(common(q,b)>common(old,b)+.22*min(area(q),area(b)) for b in barriers):return False
    if not re.fullmatch('#[a-fA-F0-9]{6}',a.get('ink','')):return True
    ink=tuple(bytes.fromhex(a['ink'][1:]))
    def density(box):
        tile=pic.crop(box)
        tile.thumbnail((350,350))
        return (np.abs(np.asarray(tile,dtype=np.int16)-ink).max(2)<50).mean()
    return density(old)<.025 or density(q)>.006


def restore(pic,page,a,isolated,others=()):
    """Only re-mask connected residual letter fragments on supported backgrounds."""
    from api_typeset import color
    box=a['box']
    x,y,r,b=box
    h,w=b-y,r-x
    ink=color(a['ink'])
    if not ink or min(h,w)<5 or h*w>1800000:
        warn(a,'배경 검사 범위 확인')
        return
    original=np.asarray(pic.crop(box))
    clean=np.array(page.crop(box))
    def near(rgb,c,tol):
        return np.abs(rgb.astype(np.int16)-c).max(2)<tol
    core=near(original,ink,43)
    for _,c in a.get('emphasis',[]):
        if color(c):core|=near(original,color(c),37)
    if not .002<core.mean()<.69:
        warn(a,'원문 획 판별 확인')
        return
    border=np.concatenate((original[0],original[-1],original[:,0],original[:,-1]))
    bg=np.median(border,axis=0)
    simple=(np.abs(border-bg).max(1)<18).mean()>.81 and np.max(abs(bg-ink))>84
    # A rule is supported by ink continuing on both sides outside the box.
    rules=np.zeros_like(core)
    if x>=2 and r+2<=pic.width and w>=25:
        out=np.asarray(pic.crop((x-2,y,r+2,b)))
        across=(np.ptp(out[:,[0,1,-2,-1]].astype(int),axis=1).max(1)<25)&(np.abs(out[:,0]-bg).max(1)>52)
        across&=(np.abs(original.astype(int)-out[:,:1]).max(2)<25).mean(1)>.965
        across&=~cv.erode(np.uint8(across[:,None]),np.ones((5,1),np.uint8)).ravel().astype(bool)
        rules[across,:]=(np.abs(original[across].astype(int)-out[across,:1]).max(2)<25)
    if y>=2 and b+2<=pic.height and h>=25:
        out=np.asarray(pic.crop((x,y-2,r,b+2)))
        across=(np.ptp(out[[0,1,-2,-1]].astype(int),axis=0).max(1)<25)&(np.abs(out[0]-bg).max(1)>52)
        across&=(np.abs(original.astype(int)-out[:1]).max(2)<25).mean(0)>.965
        across&=~cv.erode(np.uint8(across[None,:]),np.ones((1,5),np.uint8)).ravel().astype(bool)
        rules[:,across]|=(np.abs(original[:,across].astype(int)-out[:1,across]).max(2)<25)
    changed=np.abs(original.astype(np.int16)-clean).max(2)>20
    if (rules&changed).any():
        clean[rules]=original[rules]
        a['rules_restored']=int((rules&changed).sum())
    core&=~rules
    left=core&~changed
    complex_bg=a.get('surface') in ('pattern','art','translucent','gradient')
    if a.get('face') in ('pen','brush') and complex_bg and not a.get('outline') and max(ink)<112:
        # A long pen stroke can connect to a second glyph or frame. Select
        # remaining dark strokes in the restored image instead of the old mask.
        gray=cv.cvtColor(clean,cv.COLOR_RGB2GRAY)
        shade=np.median(gray)
        dark=(gray<shade-46)&(np.ptp(clean,axis=2)<65)
        seed=dark&core&~rules
        if 104<shade<218 and .002<seed.mean()<.18 and (core&changed).sum()>.22*core.sum():
            support=cv.dilate(np.uint8(seed),np.ones((5,5),np.uint8))>0
            strokes=dark&support
            # Exclude long uninterrupted rules from all sampling.
            for plane in (strokes,strokes.T):
                plane[plane.mean(1)>.84]=False
            mask=(cv.dilate(np.uint8(strokes),np.ones((3,3),np.uint8))>0)&~rules
            if mask.any() and mask.mean()<.31:
                clean[mask]=cv.inpaint(clean,np.uint8(mask)*255,3,cv.INPAINT_NS)[mask]
                a['second_mask']=int(mask.sum())
    if a.get('role')=='dialogue' and (original.min(2)>230).mean()>.50 and .01<core.mean()<.46:
        bright=original.min(2)>224
        # Preserve frames connected to the outer edge. Interior kana can be
        # a different colour from the base even when the model missed a span.
        count,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(~bright))
        l,t,ww,hh,pixels=stats.T
        eligible=(l>0)&(t>0)&(l+ww<w)&(t+hh<h)&(pixels<.13*w*h)
        eligible&=np.bincount(ids[core],minlength=count)>1
        mask=eligible[ids]&~rules
        if (mask&left).sum()>=3:
            clean[mask]=np.median(original[bright],axis=0)
            a['second_mask']=int(mask.sum())
    if isolated and simple and not complex_bg and left.sum()>=3 and (changed&core).sum()>.20*core.sum():
        # Grow from the remaining strokes only. Never repeat the original rectangle.
        fg=(np.abs(original-bg).max(2)>27)&~rules
        count,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(fg))
        accept=np.zeros(count,bool)
        for i in np.unique(ids[left]):
            if not i:continue
            l,t,ww,hh,area=stats[i]
            if l==0 or t==0 or l+ww>=w or t+hh>=h or area>.24*w*h:continue
            if max(ww,hh)>15*min(ww,hh):continue
            accept[i]=True
        mask=cv.dilate(np.uint8(accept[ids]),np.ones((3,3),np.uint8)).astype(bool)&~rules
        if mask.any() and mask.mean()<.32:
            clean[mask]=cv.inpaint(clean,np.uint8(mask)*255,3,cv.INPAINT_NS)[mask]
            a['second_mask']=int(mask.sum())
    if isolated and complex_bg and not a.get('outline') and not a.get('fx') and not a.get('emphasis'):
        radius=max(2,min(9,round(.09*min(h,w))))
        far=cv.dilate(np.uint8(core),np.ones((2*radius+1,)*2,np.uint8))==0
        if far.sum()>64 and (far&changed).sum()>.22*far.sum():
            if original[far].std(0).mean()>12 and clean[far].std(0).mean()<original[far].std(0).mean()*.48:
                clean[far]=original[far]
                warn(a,'무늬 복원 대조')
    import repair_candidates
    repair_candidates.paper(original,clean,core,rules,a,others,pic)
    repair_candidates.retry(original,clean,core,rules,a,others)
    repair_candidates.faint_fringe(original,clean,core,rules,a,others)
    page.paste(Image.fromarray(clean),box)
    remain=core&(np.abs(original.astype(np.int16)-clean).max(2)<26)
    a['residual_pixels']=int(remain.sum())
    if remain.sum()>=max(4,.025*core.sum()):warn(a,'원문 잔여 의심')


def inspect(a,bg,after):
    diff=np.abs(np.asarray(after,dtype=np.int16)-np.asarray(bg)).max(2)
    changed=diff>=24
    if not changed.any():
        warn(a,'원위치 글자 확인')
        return
    contrast=int(np.percentile(diff[changed],75))
    glyph=np.uint8(diff>=max(22,contrast*.48))
    _,_,stats,_=cv.connectedComponentsWithStats(glyph)
    heights=stats[1:,3][stats[1:,4]>2]
    height=int(np.percentile(heights,85)) if heights.size else 0
    dt=cv.distanceTransform(np.pad(glyph,1),cv.DIST_L2,3)
    peaks=dt[(dt>0)&(dt>=cv.dilate(dt,np.ones((3,3),np.uint8)))]
    stroke=round(float(np.median(peaks))*2-.8,1) if peaks.size else 0
    a['legibility']=(height,stroke,contrast)
    if height<8:warn(a,'실제 글자 높이 확인')
    if stroke<1.25 and height>=12:warn(a,'획 굵기 확인')
    if contrast<67:warn(a,'배경 대비 확인')


def balance(text,source):
    # Use measured widths. Keep markers, proper name pairs, times and prices atomic.
    from api_typeset import face
    words=re.findall(r'(?:※\s*)?(?:\d{2,4}[-./년]\s*\d{1,2}[-./월]\s*\d{1,2}일?(?:\([월화수목금토일]\))?|\d{1,2}:\d{2}(?:\s*[~–-]\s*\d{1,2}:\d{2})?|[\d,]+\s*(?:원|엔|개|매|명|시|분|세트)|\S+)',text)
    count=len(source)
    if not count<=len(words)<=90:return []
    f=face(24,True)
    widths=[f.getlength(w) for w in words]
    space=f.getlength(' ')
    weights=[max(1,len(t.strip())) for t in source]
    dp={0:(0,[])}
    for i,n in enumerate(weights):
        goal=(sum(widths)+space*(len(words)-count))*n/sum(weights)
        next_dp={}
        for start,(cost,parts) in dp.items():
            width=-space
            for end in range(start+1,len(words)-(count-i-1)+1):
                width+=space+widths[end-1]
                total=cost+(width-goal)**2
                if end not in next_dp or total<next_dp[end][0]:
                    next_dp[end]=(total,parts+[' '.join(words[start:end])])
        dp=next_dp
    lines=dp[len(words)][1]
    return lines if ''.join(''.join(lines).split())==''.join(text.split()) else []


def protected_mask(pic,a,q):
    # A coarse box may include the word behind an ornament. Remove likely
    # type from the protection mask only where fill and rim support each other.
    from api_typeset import color
    fill,rim=color(a['ink']),color(a['outline'])
    if not fill or not rim or min(q[2]-q[0],q[3]-q[1])<4:return None
    raw=np.asarray(pic.crop(q),dtype=np.int16)
    def near(c):return np.abs(raw-c).max(2)<48
    core,edge=near(fill),near(rim)
    if not core.any() or not edge.any():return None
    grow=lambda m:cv.dilate(np.uint8(m),np.ones((7,7),np.uint8))>0
    text=(core&grow(edge))|(edge&grow(core))
    x,y,r,b=a['box']
    u,v=np.ogrid[q[1]:q[3],q[0]:q[2]]
    # Pale inner strokes can be isolated from their keyline by a glow.
    if max(rim)>208 and min(rim)>146 and edge.mean()<.45:text|=edge
    text=grow(text)&(u>=y)&(u<b)&(v>=x)&(v<r)
    if not text.any():return None
    warn(a,'장식과 원문 경계 대조')
    # Light faceted inlays and saturated stones on a cord can be mistaken
    # for the outline and fill of the title underneath. Match their separate
    # highlights inside the explicit guard, keeping any edge-crossing type out.
    h,w=text.shape
    if (a.get('role')=='title' and a.get('auto_margin') and w>=1.45*h
            and 8<=h<=64 and edge.mean()>.10 and np.ptp(fill)>85):
        glint=(raw.min(2)>208)&(np.ptp(raw,axis=2)<44)
        jewel=(np.ptp(raw,axis=2)>150)&(raw.max(2)>200)&~edge
        if glint.sum()>=3 and jewel.sum()>=3:
            centers=[]
            for m in (glint,jewel):
                n,ids,stats,means=cv.connectedComponentsWithStats(np.uint8(m))
                valid=[k for k in range(1,n) if stats[k,4]>=3 and
                       .16*w<means[k,0]<.88*w and .18*h<means[k,1]<.82*h]
                if valid:centers.append(means[max(valid,key=lambda k:stats[k,4])])
            if len(centers)==2 and .23*w<np.linalg.norm(centers[0]-centers[1])<.7*w:
                j,i=np.ogrid[:h,:w]
                for cx,cy in centers:
                    text&=((i-cx)**2+(j-cy)**2>(h*.415)**2)
                # Restore only the thin arc between the two glints and its
                # anchors, excluding the tall strokes along the guard edges.
                span=i/max(w-1,1)
                cord=h*(.05+1.52*span*(1-span))
                text&=~((abs(j-cord)<max(1,h*.105))&(raw.max(2)>102))
    return Image.fromarray(np.uint8(~text)*255)

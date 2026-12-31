"""Joint restoration and lettering. Only stroke masks and glyph alpha are pasted."""
import re
import numpy as np
import cv2 as cv
from PIL import Image,ImageDraw
import surface,lettering,composite
import print_geometry as geometry
import print_accents as accents
import ink_transfer
import ink_margin
import ink_tracks
import ink_relief
import ink_glow
import ink_badges

def palette(tile):
    h,w=tile.shape[:2]
    border=np.concatenate((tile[0],tile[-1],tile[:,0],tile[:,-1]))
    def peaks(p):
        a=p.reshape(-1,3).astype(np.int32)//24
        bins=a[:,0]*121+a[:,1]*11+a[:,2]
        counts=np.bincount(bins)
        return [(np.median(p.reshape(-1,3)[bins==k],axis=0),counts[k]/len(bins))
                for k in counts.argsort()[::-1][:9] if counts[k]>0]
    bg,rate=peaks(border)[0]
    def distance(a,b):return np.linalg.norm(a-b,axis=-1)
    colors=peaks(tile)
    def score(z):
        c,freq=z
        return freq*min(1,distance(c,bg)/130)*(1+np.ptp(c)/340)
    ink=max(colors,key=score)[0]
    tone=None
    if rate<.52:
        for c,freq in colors:
            if freq>.09 and distance(c,ink)>175:
                tone=c
                break
    # White edging can occupy more pixels than the thinner lettering.
    # Sample the centres immediately beside it, excluding the page colour.
    if ink.min()>221 and bg.mean()>158 and distance(ink,bg)<178:
        white=tile.min(2)>224
        near=cv.dilate(white.astype('uint8'),disk(max(2,min(7,min(w,h)//12))))>0
        centers=tile[near & ~white & (np.max(abs(tile-bg),axis=2)>42) &
                     ((np.ptp(tile,axis=2)>95)|(tile.max(2)<110))]
        if len(centers)>.045*w*h:
            c,freq=peaks(centers)[0]
            if freq>.18 and distance(c,ink)>113:
                tone,ink=ink,c
    if tone is None and ink.mean()>195 and distance(ink,bg)>135:
        tone=bg if rate>.32 else None
    return ink,bg,tone,rate

def color(c):return tuple(map(int,c))
def disk(n):return cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,2*n+1))

def repeated_ink(tile):
    """Find aligned runs of coloured glyphs over an illustration."""
    h,w=tile.shape[:2]
    if min(h,w)<35 or w<1.45*h:return
    a=tile.astype('int32')
    bins=a//24
    ids=(bins[:,:,0]*11+bins[:,:,1])*11+bins[:,:,2]
    freq=np.bincount(ids.ravel())
    if freq.max()>.48*w*h or (freq>.005*w*h).sum()<12:return
    for k in freq.argsort()[::-1][:10]:
        if freq[k]<.016*w*h:break
        c=np.median(a[ids==k],0)
        if np.ptp(c)<80:continue
        core=(np.max(abs(a-c),axis=2)<32).astype('uint8')
        if not .06<core.mean()<.34:continue
        grown=cv.dilate(core,np.ones((3,3),'uint8'))
        _,labels,stats,_=cv.connectedComponentsWithStats(grown)
        tall=[j for j,(x,y,u,v,n) in enumerate(stats) if j and
              v>=.44*h and .06*h<=u<=1.4*h and .075*u*v<n<.91*u*v]
        if len(tall)<3:continue
        line=stats[tall]
        if np.ptp(line[:,1]+line[:,3])>.26*h or np.ptp(line[:,0])<.4*w:continue
        if (core & np.isin(labels,tall)).sum()<.56*core.sum():continue
        # Ignore background objects in the same hue beyond the baseline.
        margin=round(.11*h)
        core[:max(0,min(line[:,1])-margin)]=0
        core[max(line[:,1]+line[:,3])+margin:]=0
        rim=max(2,round(.026*h))
        if core.mean()>.17:continue
        return cv.dilate(core,disk(rim)),c

def strokes(tile):
    h,w=tile.shape[:2]
    d=min(h,w)
    ink,bg,tone,rate=palette(tile)
    diff=np.max(np.abs(tile.astype(np.float32)-bg),axis=2)
    if rate>.68 and (diff<32).mean()>.44 and np.max(abs(ink-bg))>52:
        mask=cv.dilate((diff>27).astype('uint8'),disk(1))
        return mask,ink,bg,tone,True
    glyphs=repeated_ink(tile)
    if glyphs is not None:
        mask,c=glyphs
        return mask,c,bg,tone if tone is not None and np.linalg.norm(tone-c)>105 else None,False
    edges=cv.Canny(tile,52,119)
    mask=cv.dilate(edges,disk(max(2,min(16,round(d*.085)))))
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,disk(max(1,round(d*.06))))
    # Fill counters and interiors of broad strokes without filling unrelated
    # empty space inside a loose text detector bounding rectangle.
    contours=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    cv.drawContours(mask,contours,-1,255,-1)
    return mask,ink,bg,tone,False

def gradient(tile,ink):
    """Fit a vertical colour ramp from recurring ink across the line."""
    h,w=tile.shape[:2]
    if min(h,w)<45 or np.ptp(ink)<90:return
    ramp=[]
    for j,stripe in enumerate(np.array_split(tile,16)):
        pts=stripe[(np.ptp(stripe,axis=2)>88)&(stripe.max(2)>138)].astype('int32')
        if len(pts)<.12*stripe.shape[0]*w:continue
        k=pts//32
        idx=(k[:,0]*8+k[:,1])*8+k[:,2]
        counts=np.bincount(idx)
        peak=counts.argmax()
        if counts[peak]<.16*len(idx) or counts[peak]<.04*w*stripe.shape[0]:continue
        c=np.median(pts[idx==peak],axis=0)
        if ramp and np.linalg.norm(c-ramp[-1][1])>102:continue
        ramp.append((j,c))
    if len(ramp)<9:return
    ys,colors=zip(*ramp)
    if np.linalg.norm(np.ptp(colors,axis=0))<65:return
    if np.linalg.norm(np.median(colors[:3],axis=0)-np.median(colors[-3:],axis=0))<42:return
    if min(np.linalg.norm(c-ink) for c in colors)>45:return
    y=np.linspace(-.5,15.5,h)
    return np.stack([np.interp(y,ys,v) for v in zip(*colors)],axis=-1).astype('float32')

def color_layer(run,ink,ramp):
    a=np.array(run)
    near=np.max(np.abs(a[:,:,:3].astype('float32')-ink),axis=2)
    mix=np.clip((84-near)/72,0,1)[:,:,None]
    ramp=cv.resize(ramp[:,None,:],(1,run.height))
    a[:,:,:3]=np.rint(a[:,:,:3]*(1-mix)+ramp*mix)
    return Image.fromarray(a)

def horizontal_colors(tile,ink,run):
    """Carry broad changes in fill colour across a single line."""
    h,w=tile.shape[:2]
    if h<24 or w<2.4*h or np.ptp(ink)<91:return run
    # Detect sustained colour bands, not isolated picture details.
    stripes=np.array_split(tile,16,axis=1)
    colors=[]
    for part in stripes:
        pts=part[(np.ptp(part,axis=2)>93)&(part.max(2)>180)].astype(np.int32)
        if len(pts)<.095*part.size/3:
            colors.append(None)
            continue
        k=pts//36
        ids=(k[:,0]*8+k[:,1])*8+k[:,2]
        counts=np.bincount(ids)
        peak=counts.argmax()
        colors.append(np.median(pts[ids==peak],axis=0) if counts[peak]>.35*len(pts) else None)
    if sum(c is not None and np.linalg.norm(c-ink)<55 for c in colors)<4:return run
    bands=np.tile(ink,(run.width,1))
    changed=False
    for j in range(14):
        group=colors[j:j+3]
        if any(c is None for c in group) or np.max(np.ptp(group,axis=0))>48:continue
        c=np.median(group,axis=0)
        if np.linalg.norm(c-ink)<64:continue
        if np.mean(np.max(abs(np.vstack([tile[0],tile[-1]])-c),axis=1)<42)>.10:continue
        bands[round(run.width*j/16):round(run.width*(j+3)/16)]=c
        changed=True
    if not changed:return run
    turn=Image.Transpose.TRANSPOSE
    return color_layer(run.transpose(turn),ink,bands.astype('float32')).transpose(turn)

def colored_mask(tile,ramp):
    # Only contiguous runs of the ramp, antialiasing and thin outlines.
    h,w=tile.shape[:2]
    core=(np.max(np.abs(tile-ramp[:,None,:]),axis=2)<48).astype('uint8')
    if not .1<core.mean()<.68:return
    rad=max(2,round(min(h,w)*.024))
    result=cv.dilate(cv.morphologyEx(core,cv.MORPH_CLOSE,disk(max(1,rad//3))),disk(rad))
    strong=(np.ptp(tile,axis=2)>100)&(tile.max(2)>190)
    if (strong&(result==0)).sum()>.13*strong.sum():return
    return result

def detached_marks(near,attached,height):
    """Same-colour reading marks just above or beside a large glyph."""
    radius=max(2,round(height*.09))
    small=cv.dilate(near,disk(radius))
    _,labels,stats,_=cv.connectedComponentsWithStats(small)
    linked=np.bincount(labels[attached],minlength=len(stats))>0
    linked[0]=False
    return near & linked[labels].astype('uint8')

def untouched(candidates,shape,rows,src=None):
    """Preserve detached codes. A mixed line already owns its own literals."""
    from poster_map import area,overlap
    protected=np.zeros(shape,np.uint8)
    for v in candidates:
        box=v.get('box')
        if not box or 'ground' not in v.get('stages',()):continue
        word=v.get('source','')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9,.+/%: \-]*',word):continue
        if v.get('confidence',0)<(.55 if len(re.findall('[A-Za-z]',word))>=5 else .88):continue
        if any(overlap(q,box)>.26*area(box) for q,_,_ in rows):continue
        x,y,r,b=box
        if min(x,y)<0:continue
        if src is not None and word.isdigit() and b-y>34 and r-x>1.2*(b-y):
            # Padding of a number detection can cut into the adjoining
            # small counter. Release only the margin beyond a valley
            # between luminous glyphs. Preserve the actual numeral pixels.
            for (u,v,z,d),_,_ in rows:
                if not (0<r-u<.16*(b-y) and y<=v<d<=b and z>r):continue
                strip=src[v:d,u:r]
                curve=(strip.min(2)>137).mean(0)
                if not curve.size or curve.min()>.08 or curve[-1]<.2:continue
                cut=int(np.flatnonzero(curve<=curve.min()+.01)[-1])
                if cut+1<len(curve):r=u+cut+1
        protected[y:b,x:r]=1
    return protected

def vertical_columns(q,src,text,family):
    x,y,r,b=q
    if b-y<1.6*(r-x) or len(text)<7:return
    parts=sorted(getattr(q,'parts',()),reverse=True)
    if not 2<=len(parts)<=5:return
    if any((d-t)<2.7*(z-l) or (d-t)<.47*(b-y) for l,t,z,d in parts):return
    if any(c[2]>p[0]+.42*min(c[2]-c[0],p[2]-p[0]) for p,c in zip(parts,parts[1:])):return
    weights=np.array([(d-t)/(z-l) for l,t,z,d in parts])
    compact=re.sub(r'\s+','',text)
    breaks=[len(re.sub(r'\s+','',text[:m.end()])) for m in re.finditer(r'\s+',text)]
    splits=[0]
    for ideal in (np.cumsum(weights)/weights.sum()*len(compact))[:-1]:
        nearest=min(breaks,key=lambda t:abs(t-ideal),default=round(ideal))
        splits.append(nearest if abs(nearest-ideal)<=1.6 else round(ideal))
    splits.append(len(compact))
    if min(np.diff(splits))<2:return
    layer=Image.new('RGBA',(r-x,b-y))
    for j,(l,t,z,d) in enumerate(parts):
        l,t,z,d=max(l,x),max(t,y),min(z,r),min(d,b)
        if j:l0=parts[j-1][0];z=min(z,(l0+z)//2)
        if j+1<len(parts):l=max(l,(l+parts[j+1][2])//2)
        if min(z-l,d-t)<8:return
        tile=src[t:d,l:z]
        ink,bg,tone,rate=palette(tile)
        part=lettering_layer(compact[splits[j]:splits[j+1]],(z-l,d-t),ink,bg,tone,family,rate<.65)
        if not part:return
        ramp=gradient(tile,ink)
        if ramp is not None:part=color_layer(part,ink,ramp)
        layer.paste(part,((l+z-part.width)//2-x,(t+d-part.height)//2-y))
    return layer

def lettering_layer(text,size,ink,bg,tone,family,detail,*,weight=None,outline=None,axis=None,rim=None,fit=False):
    w,h=size
    vertical=h>1.65*w and not re.search('[A-Za-z0-9]{2}',text) if axis is None else axis
    weight=weight or (800 if min(w,h)>40 else 650)
    spec=lettering.choose(family or lettering.SANS,weight,text)
    scale=2
    W,H=w*scale,h*scale
    if axis is None and vertical and w>=.30*h and len(text.replace(' ',''))>=7 and w>=14:
        letters=''.join(text.split())
        half=(len(letters)+1)//2
        parts=[letters[:half],letters[half:]]
        layer=Image.new('RGBA',(w,h))
        for j,t in enumerate(parts):
            part=lettering_layer(t,(w//2,h),ink,bg,tone,family,detail)
            if not part:return
            layer.paste(part,((1-j)*w//2+(w//2-part.width)//2,(h-part.height)//2))
        return layer
    if vertical:
        lines=list(''.join(text.split()))
        face=lettering.face(max(6,int(min(W*.96,H/(max(1,len(lines))*1.04)))),spec)
    elif w>2*h or len(text.replace(' ',''))<=4:
        lines=[text]
        face=lettering.face(min(260,max(10,H)),spec)
    else:
        face,lines=composite.layout(text,W,H,True,260,False,spec)
    if not lines or not face:return
    boxes=[face.getbbox(line) for line in lines]
    width=max(r-x for x,y,r,b in boxes)
    step=max(int(face.size*1.06),max(b-y for x,y,r,b in boxes))
    height=(len(lines)-1)*step+max(b-y for x,y,r,b in boxes)
    if not width or not height:return
    if outline is False:tone=None
    elif tone is None and (detail or np.linalg.norm(ink-bg)<95):
        tone=np.full(3,255 if np.mean(ink)<142 or (np.ptp(ink)>90 and np.mean(bg)>162) else 20)
    stroke=round(face.size*(rim if rim is not None else .052 if detail else .025)) if tone is not None else 0
    border=stroke+3
    layer=Image.new('RGBA',(width+2*border,height+2*border))
    draw=ImageDraw.Draw(layer)
    for i,(line,(x,y,r,b)) in enumerate(zip(lines,boxes)):
        draw.text((border+(width-r+x)/2-x,border+i*step-y),line,font=face,fill=color(ink),
                  stroke_width=stroke,stroke_fill=color(tone if tone is not None else ink))
    bounds=layer.getbbox()
    if not bounds:return
    layer=layer.crop(bounds)
    factor=min(W/layer.width,H/layer.height)
    tw=min(W,int(layer.width*factor*1.17))
    th=min(H,int(layer.height*factor*1.21))
    if fit:tw,th=W,H
    return layer.resize((max(1,round(tw*.96/scale)),max(1,round(th*.94/scale))),Image.Resampling.LANCZOS)

def separate(boxes,src=None):
    # Split encroaching lines at the middle of their common margin.
    result=[list(q) for q in boxes]
    for i,a in enumerate(result):
        for b in result[i+1:]:
            dx=min(a[2],b[2])-max(a[0],b[0])
            dy=min(a[3],b[3])-max(a[1],b[1])
            if min(dx,dy)<=0:continue
            axis=int(dx>dy)
            left,right=sorted((a,b),key=lambda r:r[axis])
            mid=(left[axis+2]+right[axis])//2
            if src is not None:
                # A cut through a glyph leaves its extremities outside the
                # erasure mask. On pale paper look for a real ink-free gap.
                sx,sy=max(a[0],b[0]),max(a[1],b[1])
                patch=src[sy:sy+dy,sx:sx+dx]
                pale=patch.min(2)>209
                if min(dx,dy)>=3 and pale.mean()>.38 and all(p[2]-p[0]>p[3]-p[1] for p in (a,b)):
                    density=(~pale).mean(axis=axis)
                    start=sy if axis else sx
                    cost=density+.048*abs(np.arange(len(density))+start-mid)/len(density)
                    gap=int(np.argmin(cost))
                    if density[gap]<.065 and right[axis]<=gap+start<left[axis+2]:mid=gap+start
            if left[axis]+7<mid<right[axis+2]-7 and left[axis+2]<=right[axis+2]:
                left[axis+2]=right[axis]=mid
    return result

def restore(base,mask):
    if max(base.shape[:2])>1800:
        return surface.repair(base,mask,ai=True)
    radius=max(2,round(max(base.shape[:2])/350))
    cut=cv.dilate(mask,disk(radius))
    try:pred=surface.neural(base,cut)
    except (RuntimeError,ValueError,OSError):return surface.repair(base,mask)
    feather=cv.GaussianBlur(cut.astype('float32'),(0,0),radius*.68)
    feather[mask>0]=1
    feather[cut==0]=0
    return (pred*feather[...,None]+base*(1-feather[...,None])).round().astype('uint8')

def halftone(src,rect,owners):
    """Sample a repeating screen only when two independent margins agree."""
    x,y,r,b=rect
    if min(r-x,b-y)<18 or max(r-x,b-y)<52:return
    H,W=owners.shape
    positions=[]
    for i in range(y,b-19,max(12,(b-y)//10)):
        positions.extend([(x-20,i),(r,i)])
    for i in range(x,r-19,max(12,(r-x)//10)):
        positions.extend([(i,y-20),(i,b)])
    good=[]
    for u,v in positions:
        if u<0 or v<0 or u+20>W or v+20>H or owners[v:v+20,u:u+20].any():continue
        z=src[v:v+20,u:u+20]
        grey=cv.cvtColor(z,cv.COLOR_RGB2GRAY).astype('float32')
        sd=grey.std()
        if sd<16 or cv.blur(grey,(5,5)).std()>min(10,sd*.26):continue
        mean=z.mean((0,1))
        # Shading and picture details vary, whereas a printed screen repeats
        # with the same pitch in both axes.
        grey-=grey.mean()
        lags=[]
        for a in (grey,grey.T):
            scores=[]
            for k in range(3,11):
                high=a[:-k];low=a[k:]
                scores.append(float((high*low).sum()/max(1,np.sqrt((high*high).sum()*(low*low).sum()))))
            lags.append((max(scores),3+int(np.argmax(scores))))
        if min(t[0] for t in lags)<.68:continue
        p,h=lags[0][1],lags[1][1]
        for u0,v0,other,p0,h0 in good:
            if (p,h)!=(p0,h0) or abs(u-u0)+abs(v-v0)<20 or np.linalg.norm(mean-other)>29:continue
            a=src[y:b,x:r].astype('float32')
            # The tone must also occur under the text itself.
            sample=z[(np.arange(y,b)-v)[:,None]%p,(np.arange(x,r)-u)[None,:]%h]
            if ((np.max(np.abs(a-mean),axis=2)<48).mean()<.10 and
                    (np.max(np.abs(a-sample),axis=2)<20).mean()<.22):continue
            return sample
        good.append((u,v,mean,p,h))

def render(pic,rows,visible,family,progress,trace,fallback):
    src=np.asarray(pic.convert('RGB'))
    masks=np.zeros(src.shape[:2],np.uint8)
    solid=np.zeros_like(masks)
    base=src.copy()
    layers=[]
    screens=[]
    flags=trace['placement_review']=[]
    raw=[ink_transfer.trailing(src,tuple(q),s) if visible[i] and visible[i]!=s else tuple(q)
         for i,(q,s,_) in enumerate(rows)]
    # Very short furigana beside a white balloon often fall in the gap
    # between two detections. Grow only into plain paper, up to the next run.
    for j,(x,y,r,b) in enumerate(raw):
        w,h=r-x,b-y
        if not visible[j] or visible[j]==rows[j][1]:continue
        if b==pic.height and pic.width-r<.36*w and .78*w<h<1.55*w and 26<w<80:
            raw[j]=(x,y,pic.width,b)
        if h<2.3*w or w<14:continue
        end=min(pic.width,r+round(.30*w),min((left-1 for left,top,_,bot in raw
                    if left>x and bot>y and top<b),default=pic.width))
        if end<=r or (src[y:b,x:r].min(2)>225).mean()<.46:continue
        margin=src[y:b,r:end]
        if (margin.min(2)>210).mean()>.66 and (margin.max(2)<173).mean()>.011:
            raw[j]=(x,y,end,b)
    paper=ink_relief.fine_print(src,raw,visible,rows,family,lettering_layer)
    boxes=separate(raw,src)
    for j in paper:boxes[j]=raw[j]
    anchored={}
    # When a loose text box contains large unrelated illustration regions,
    # anchor the lettering to the repeated stroke cluster instead of centring
    # the translation over the artwork.
    for j,(x,y,r,b) in enumerate(boxes):
        if j in paper:continue
        if hasattr(rows[j][0],'bright_glyph') or getattr(rows[j][0],'narrow_stock',False):continue
        found=repeated_ink(src[y:b,x:r])
        if found is None:continue
        seed,c=found
        u,v,w,h=cv.boundingRect(seed)
        if h<.82*(b-y) and w>.48*(r-x):
            end=b
            if v+h>=b-y-2:
                for k in range(b,min(pic.height,b+round(.32*h))):
                    if any(t<=k<d and l<r and z>x for l,t,z,d in boxes):break
                    if (np.max(abs(src[k,x:r]-c),axis=1)<36).sum()<.025*w:break
                    end=k+1
            boxes[j]=(x+u,y+v,x+u+w,end if end>b else y+v+h)
            anchored[j]=c
    pen=set(paper)
    rectangles=boxes.copy()
    for i,box in enumerate(rectangles):
        if i in paper or not visible[i] or visible[i]==rows[i][1] or getattr(rows[i][0],'continuation',None):continue
        peers=rectangles[:i]+rectangles[i+1:]
        if getattr(rows[i][0],'narrow_stock',False):
            import missing_lines
            fixed=missing_lines.column_patch(pic,box,visible[i])
            if fixed:
                paper[i]=fixed
                pen.add(i)
                continue
        if hasattr(rows[i][0],'bright_glyph'):
            x,y,r,b=box
            tile=src[y:b,x:r]
            light=rows[i][0].bright_glyph
            core=(tile.min(2)>167) if light else (tile.max(2)<88)
            if .12<core.mean()<.83:
                ink=np.median(tile[core],axis=0)
                bg=np.median(tile[~core],axis=0)
                run=lettering_layer(visible[i],(r-x,b-y),ink,bg,None,family,False,weight=900,outline=False)
                if run is not None:
                    layer=Image.new('RGBA',(r-x,b-y))
                    layer.paste(run,((r-x-run.width)//2,(b-y-run.height)//2))
                    paper[i]=cv.dilate(core.astype('uint8'),disk(2)),layer
                    pen.add(i)
                    continue
        found=ink_badges.medallion(src,box,visible[i],family,lettering_layer)
        if found is not None:pen.add(i)
        if found is None:found=ink_tracks.taper(src,box,visible[i],family,lettering_layer)
        if found is None:found=ink_tracks.effect(src,box,visible[i],family,lettering_layer,peers)
        if found is None:found=accents.column(src,box,visible[i],family,lettering_layer,peers)
        if found is None:
            found=ink_tracks.marker(src,box,visible[i],family,lettering_layer,rectangles[:i]+rectangles[i+1:])
            if found is None:found=ink_tracks.inset(src,box,visible[i],family,lettering_layer)
            if found is not None:pen.add(i)
        if found is not None:
            boxes[i],paper_mask,layer=found
            paper[i]=(paper_mask,layer)
    owners=np.zeros_like(masks,dtype=np.int32)
    for j,(x,y,r,b) in enumerate(boxes):
        if visible[j] and visible[j]!=rows[j][1]:
            if j in paper:owners[y:b,x:r][paper[j][0]>0]=j+1
            else:owners[y:b,x:r]=j+1
        tail=getattr(rows[j][0],'continuation',None)
        if tail and visible[j] and visible[j]!=rows[j][1]:
            u,v,z,d=tail
            owners[max(v,b):d,u:z]=j+1
    for j,(x,y,r,b) in enumerate(boxes):
        if not visible[j] or visible[j]==rows[j][1]:owners[y:b,x:r]=-1
    protected=untouched(trace.get('candidates',()),masks.shape,rows,src)
    prefixes={}
    preserved={}
    for i,((q,s,_),text) in enumerate(zip(rows,visible)):
        if not text or text==s:continue
        prefix=geometry.number_prefix(q,s,text,trace.get('candidates',()))
        if not prefix:continue
        x,y,r,b=boxes[i]
        end,body=prefix
        if not body or not x<end<r-12:continue
        # Overlapping text boxes include padding. Find the actual gap.
        band=src[y:b,x:r].min(2)>122
        width=max(2,round(.19*(b-y)))
        a=max(0,end-x-width)
        curve=band[:,a:end-x+3].sum(0)
        cut=x+a+int(np.argmin(curve))
        if cut<=x or cut>=r-12:continue
        protected[y:b,x:cut]=1
        prefixes[i]=body
        boxes[i]=(cut,y,r,b)
    owners[protected>0]=-1
    for i,((q,s,_),text) in enumerate(zip(rows,visible)):
        if not text or text==s:continue
        text=prefixes.get(i,text)
        x,y,r,b=boxes[i]
        if min(r-x,b-y)<5:
            fallback.append(i)
            continue
        if i in paper:
            paper_mask,layer=paper[i]
            erase=(owners[y:b,x:r]==i+1)&(paper_mask>0)
            if i in pen:
                fixed=cv.inpaint(src[y:b,x:r],erase.astype('uint8'),4,cv.INPAINT_NS)
                base[y:b,x:r][erase]=fixed[erase]
            else:base[y:b,x:r][erase]=255
            solid[y:b,x:r][erase]=1
            layers.append((i,boxes[i],layer))
            continue
        tail=getattr(q,'continuation',None)
        if tail:
            u,v,z,end=tail
            v=max(v,b)
            if min(z-u,end-v)>6:
                piece,c,ground,outline,flat=strokes(src[v:end,u:z])
                pix=(piece>0)&(owners[v:end,u:z]==i+1)
                masks[v:end,u:z][pix]=1
                words=text.rsplit(None,1)
                if len(words)==2 and 1<len(words[1])<=(end-v)*1.5/(z-u):
                    part=lettering_layer(words[1],(z-u,end-v),c,ground,outline,family,not flat)
                    if part is not None and pix.any():
                        text=words[0]
                        l=(u+z-part.width)//2
                        t=(v+end-part.height)//2
                        layers.append((i,(l,t,l+part.width,t+part.height),part))
        tile=src[y:b,x:r]
        transfer=ink_relief.deadline(tile,s,text,family,lettering_layer)
        preserve_date=transfer is not None
        if transfer is None:transfer=ink_relief.parallel(tile,q,text,family,lettering_layer) if tuple(q)==(x,y,r,b) else None
        if transfer is None:transfer=ink_relief.neon(tile,text,family,lettering_layer)
        if transfer is None:transfer=ink_relief.mixed_line(tile,s,text,family,lettering_layer)
        if transfer is None:transfer=ink_badges.curved(tile,text,family,lettering_layer)
        if transfer is None:transfer=ink_glow.lettering(tile,text,family,lettering_layer)
        if transfer is None:transfer=ink_relief.solid_column(tile,text,family,lettering_layer)
        if transfer is None:transfer=ink_relief.clipped_columns(src,(x,y,r,b),text,family,lettering_layer)
        if transfer is None:transfer=ink_transfer.keyed(tile,s,text,family,lettering_layer)
        if transfer is None:transfer=ink_transfer.crest(tile,text,family,lettering_layer)
        if transfer is None and i not in prefixes and not getattr(q,'continuation',None):
            transfer=ink_transfer.plain(tile,s,text,family,lettering_layer)
        if transfer is not None:
            stencil,run,fill=transfer
            used=(stencil>0)&(owners[y:b,x:r]==i+1)
            if used.any():
                if fill is None:masks[y:b,x:r][used]=1
                elif preserve_date or isinstance(fill,tuple):
                    base[y:b,x:r][used]=fill
                    solid[y:b,x:r][used]=1
                else:
                    ink_margin.apply(src,base,solid,owners,i+1,boxes[i],stencil,fill)
                layers.append((i,boxes[i],run))
                continue
        mask,ink,bg,tone,plain=strokes(tile)
        small_light=(b-y<32 and r-x>3*(b-y) and bg.mean()<100
                     and (tile.min(2)>190).mean()>.075 and
                     (np.ptp(ink)<42 or ink.min()>190))
        if small_light:
            # Thin, antialiased text has many more grey edge pixels than
            # fully covered pixels. Use the core for colour and weight.
            ink=np.percentile(tile[tile.min(2)>190],85,axis=0)
            tone=None
        stacked=(len(getattr(q,'parts',()))==2 and b-y>1.25*(r-x) and len(s)==2
                 and all(t>=y and d<=b for l,t,z,d in q.parts)
                 and abs(q.parts[0][1]-q.parts[1][1])>.25*(b-y))
        if stacked and bg.min()>234 and ink.max()<45 and (np.ptp(tile,axis=2)<28).mean()>.96:
            plain=True
            mask=cv.dilate((tile.min(2)<210).astype('uint8'),disk(1))
        fixed=None
        styled=accents.ribbon(tile,text,family,lettering_layer)
        if styled is None:styled=accents.chroma_label(tile,text,family,lettering_layer)
        if styled is None:styled=accents.mixed_title(tile,s,text,family,lettering_layer)
        if styled is not None:
            mask,fixed=styled
            plain=False
        if plain:
            typeset=geometry.plain_runs(tile,s,text,ink,bg,family,lettering_layer)
            if typeset is not None:
                mask,fixed=typeset[:2]
                if len(typeset)>2:preserved[i]=typeset[2]
        tag=geometry.tag(tile,text,family,lettering_layer) or accents.reversed_badge(tile,text,family,lettering_layer)
        if tag is not None:
            mask,fixed,bg=tag
            plain=True
        elif fixed is None and hasattr(q,'parts') and tuple(q)==(x,y,r,b):
            special=geometry.columns(tile,q,ink,bg,text,family,lettering_layer)
            if special is not None:mask,fixed=special
        if fixed is None and not plain:
            special=geometry.luminous(tile,text,family,lettering_layer)
            if special is not None:mask,fixed=special
        if fixed is not None:
            usable=(owners[y:b,x:r]==i+1)&(mask>0)
            if plain:
                base[y:b,x:r][usable]=bg
                solid[y:b,x:r][usable]=1
            else:masks[y:b,x:r][usable]=1
            layers.append((i,(x,y,r,b),fixed))
            continue
        if i in anchored:
            ink=anchored[i]
            mask=cv.dilate((np.max(abs(tile-ink),axis=2)<38).astype('uint8'),disk(2))
            plain=False
            tone=None
        segments=geometry.bands(tile)
        reversed_ink=(ink.max()<50 and (tile.min(2)>225).mean()>.33 and
                      (tile.max(2)<50).mean()>.13 and np.ptp(bg)>48 and b-y>42)
        outline_ink=accents.line_effect(tile,ink) if not plain and not segments and gradient(tile,ink) is None else None
        if outline_ink is not None:
            ink,tone=outline_ink,ink
        if reversed_ink:
            ink,tone=np.full(3,255.),np.zeros(3)
        if segments:
            ink=segments[0][1]
            tone=np.full(3,255.) if bg.mean()>95 else np.zeros(3)
        clean=None
        if not segments and not reversed_ink and i not in anchored and outline_ink is None:
            mask,clean=accents.refine(tile,ink,bg,tone,mask,plain)
        screen=None if plain else halftone(src,boxes[i],owners)
        ramp=gradient(tile,ink) if not plain and r-x>2*(b-y) else None
        if ramp is not None:
            selective=colored_mask(tile,ramp)
            if selective is not None:mask=selective
        # Grow along the ink, not across the entire padded rectangle. Keep
        # adjacent fields and long, straight separators outside the mask.
        pad=max(2,min(15,round(min(r-x,b-y)*.14)))
        x0,y0=max(0,x-pad),max(0,y-pad)
        if r-x>2*(b-y) and np.ptp(ink)>100:
            y0=max(0,y-min(30,round((b-y)*.21)))
        z,d=min(pic.width,r+pad),min(pic.height,b+pad)
        larger=src[y0:d,x0:z]
        owned=owners[y0:d,x0:z]
        extended=np.zeros(owned.shape,np.uint8)
        extended[y-y0:b-y0,x-x0:r-x0]=mask
        adjacent=(np.max(np.abs(larger.astype('float32')-ink),axis=2)<48).astype('uint8')
        if segments:
            for _,c in segments:
                adjacent|=(np.max(np.abs(larger.astype('float32')-c),axis=2)<42).astype('uint8')
        if np.ptp(ink)>60:
            adjacent|=(np.max(np.abs(larger.astype('float32')-ink),axis=2)<76).astype('uint8')
        n,ids,stats,_=cv.connectedComponentsWithStats(adjacent)
        keep=np.bincount(ids[extended>0],minlength=n)>0
        keep[0]=False
        thin=(np.minimum(stats[:,2],stats[:,3])<=2)&(np.maximum(stats[:,2],stats[:,3])>.7*max(b-y,r-x))
        keep[thin]=False
        nearby=keep[ids].astype('uint8')
        if b-y>46 and r-x>2*(b-y) and np.ptp(ink)>100 and adjacent.mean()<.52:
            ruby=detached_marks(adjacent,nearby>0,b-y)
            nearby[:y-y0,x-x0:r-x0]|=ruby[:y-y0,x-x0:r-x0]
        if (b-y>50 and bg.min()>140 and np.ptp(bg)<100 and np.ptp(ink)>85
                and tone is not None and np.min(tone)>220):
            # Accent glyphs may use a different hue, but share the light rim.
            accent=(np.ptp(larger,axis=2)>max(116,np.ptp(bg)+40)) & (larger.max(2)>205)
            rim=cv.dilate((larger.min(2)>225).astype('uint8'),disk(4))
            stroke=(accent & (rim>0)).astype('uint8')
            n,ids,stats,_=cv.connectedComponentsWithStats(cv.dilate(stroke,disk(2)))
            inside=np.bincount(ids[extended>0],minlength=n)
            touch=(inside>4)&(inside>.09*stats[:,4])
            touch[0]=False
            nearby|=touch[ids].astype('uint8')
        if ramp is not None:
            # Illustration accents that share just one shade of a ramp
            # cannot be followed outside the text's vertical span.
            nearby[:y-y0]=0
            nearby[b-y0:]=0
        grow=cv.dilate(nearby,disk(1 if plain else min(6,max(2,round(.04*(b-y)))) if segments else 2))
        extended[(grow>0)&(owned==0)]=1
        extended[owned==-1]=0
        mask=extended
        if not mask.any():
            flags.append(i)
            fallback.append(i)
            continue
        run=vertical_columns(q,src,text,family) if (x,y,r,b)==tuple(q) else None
        if run is None:
            core=np.max(abs(tile.astype('float32')-ink),axis=2)<45
            font,weight=geometry.face(core,family)
            if not .035<core.mean()<.62:font,weight=family,None
            if reversed_ink or segments:
                font,weight=family or ('Jua' if segments and (b-y)>72 else lettering.SANS),900
            if ramp is not None and b-y>=94 and tone is not None and min(tone)>223:
                font,weight=family or 'Black Han Sans',900
            if small_light:
                tone=None
                weight=700
                if any(c.isdigit() for c in s) and b-y>=24:
                    font=family or 'Noto Serif KR'
            if clean and b-y>=30:
                tone=None
                if (core.mean()<.27 and lettering.features(core.astype('uint8'))[2]>1.4):
                    font=family or 'Noto Serif KR'
                    weight=500
            emblem=(not plain and np.ptp(ink)>95 and tone is not None and np.min(tone)>225
                    and b-y<40 and r-x>4*(b-y) and core.mean()>.17)
            if emblem or outline_ink is not None:weight=900
            if clean and np.ptp(ink)>90 and tone is not None and min(tone)>205:
                font=family or 'Noto Serif KR'
            if outline_ink is not None and np.ptp(outline_ink)>32:
                font=family or 'Noto Serif KR'
            if tone is not None and min(tone)>210 and np.ptp(ink)>90 and b-y>46 and clean and font=='Noto Serif KR':
                weight=550
            run=lettering_layer(text,(r-x,b-y),ink,bg,tone,font,not plain,weight=weight,
                                axis=True if stacked else None,outline=False if ((b-y<26 and not emblem) or small_light or clean) else None,
                                rim=.017 if ramp is not None and b-y>=94 else .105 if emblem else .081 if outline_ink is not None else None,fit=bool(emblem or reversed_ink or segments or outline_ink is not None))
            if run is not None and outline_ink is not None:
                # Use a transparent falloff around the outline for luminous lettering.
                a=np.array(run.getchannel('A'))
                halo=Image.new('RGBA',run.size,color(tone)+(0,))
                halo.putalpha(Image.fromarray(cv.GaussianBlur(a,(0,0),max(1,a.shape[0]*.064))))
                halo.alpha_composite(run)
                run=halo
            if reversed_ink and run is not None and r-x>3*(b-y):
                # Match the lean of repeated light strokes inside a dark contour.
                fore=(tile.min(2)>224).astype('uint8')
                shift=round(.16*run.height)
                if shift>2:
                    scores=[]
                    for k in [0,.08,.16,.24,-.08,-.16,-.24]:
                        sheared=cv.warpAffine(fore,np.float32([[1,k,max(0,-k*len(fore))],[0,1,0]]),
                                                (fore.shape[1]+len(fore),len(fore)))
                        scores.append((float(sheared.sum(0).std()),k))
                    _,k=max(scores)
                    if k:
                        run=run.transform(run.size,Image.Transform.AFFINE,(1,k,-k*run.height/2,0,1,0),
                                          resample=Image.Resampling.BICUBIC)
            if run is not None and small_light and not plain:
                a=np.asarray(run.getchannel('A'))
                shadow=cv.GaussianBlur(cv.dilate(a,disk(1)),(0,0),.9)
                shade=Image.new('RGBA',run.size,(0,0,0,0))
                shade.putalpha(Image.fromarray(shadow))
                shade.alpha_composite(run)
                run=shade
        if run is not None and ramp is not None and b-y>=94 and r-x>2.4*(b-y):
            core=(np.max(np.abs(tile-ramp[:,None,:]),2)<44).astype('uint8')
            k=ink_transfer.lean(core)
            # Angular titles can mix upright stems with a pronounced
            # diagonal. Measure the balance of long slashes on their edges.
            h=b-y
            lines=cv.HoughLinesP(cv.Canny(core*255,10,80),1,np.pi/180,threshold=max(10,round(.10*h)),minLineLength=.16*h,maxLineGap=.03*h)
            if not k and lines is not None:
                dx=lines[:,0,0]-lines[:,0,2]
                dy=lines[:,0,3]-lines[:,0,1]
                angled=(abs(dy)>.19*h)&(abs(dx)>.25*abs(dy))&(abs(dx)<.85*abs(dy))
                aligned=abs(dy[angled]).sum()
                if aligned>2.5*h and abs((dx[angled]*np.sign(dy[angled])).sum())>.14*aligned:
                    k=.43*np.median(dx[angled]/dy[angled])
            run=ink_transfer.slope(run,np.clip(k,-.22,.22))
        if run is not None and segments:run=geometry.banded_run(run,segments,ink)
        elif run is not None and ramp is not None:run=color_layer(run,ink,ramp)
        elif run is not None and not plain and outline_ink is None:run=horizontal_colors(tile,ink,run)
        if run is None:
            fallback.append(i)
            continue
        left=(x+r-run.width)//2
        top=(y+b-run.height)//2
        box=(left,top,left+run.width,top+run.height)
        layers.append((i,box,run))
        if screen is not None:screens.append((i,(x,y,r,b),screen))
        if plain:
            base[y0:d,x0:z][mask>0]=bg
            solid[y0:d,x0:z][mask>0]=1
        else:
            masks[y0:d,x0:z][mask>0]=1
    if masks.any():
        progress('원문 획과 주변 배경 복원 중…')
        masks[solid>0]=0
        repaired=restore(base,masks)
        base[(solid==0)&(owners!=-1)]=repaired[(solid==0)&(owners!=-1)]
    # Adjacent columns may have no clear sampling margin of their own.
    for i,(x,y,r,b),screen in screens:
        mean=screen.mean((0,1))
        for j,(u,v,z,d) in enumerate(boxes):
            if j==i or max(u-r,x-z)>4 or min(d,b)-max(y,v)<.8*(d-v):continue
            if abs(v-y)>8 or abs((d-v)-(b-y))>.6*(b-y):continue
            if not any(k==j for k,_,_ in layers) or any(k==j for k,_,_ in screens):continue
            a=src[v:d,u:z].astype('float32')
            if (np.max(np.abs(a-mean),axis=2)<48).mean()<.22:continue
            selected=owners[v:d,u:z]==j+1
            extension=screen[(np.arange(v,d)-y)[:,None]%(b-y),(np.arange(u,z)-x)[None,:]%(r-x)]
            base[v:d,u:z][selected]=extension[selected]
        selected=owners[y:b,x:r]==i+1
        base[y:b,x:r][selected]=screen[selected]
    base[owners==-1]=src[owners==-1]
    # Corrected word bounds can include the outline that survived the
    # first eraser. Recover the ground before compositing the letter layers.
    for i,_,_ in layers:
        q=rows[i][0]
        if getattr(q,'outlined_run',False):
            x,y,r,b=q
            allowed=(owners[y:b,x:r]==0)|(owners[y:b,x:r]==i+1)
            # Interpolate the banner gradient from its two side margins.
            if x>=6 and r+6<=pic.width:
                side=np.concatenate([src[y:b,x-6:x],src[y:b,r:r+6]],axis=1)
                sides=cv.resize(side,(2,4),interpolation=cv.INTER_AREA)
                smooth=cv.resize(sides,(r-x,b-y),interpolation=cv.INTER_LINEAR)
                base[y:b,x:r][allowed]=smooth[allowed]
            continue
        label=getattr(q,'contrast_label',False)
        heading=getattr(q,'repeated_outline',False)
        if not (label or heading):continue
        x,y,r,b=q
        tile=src[y:b,x:r]
        allowed=(owners[y:b,x:r]==0)|(owners[y:b,x:r]==i+1)
        if label:
            # Sample between the white and black strokes of a badge.
            ground=(tile.max(2)<223)&(tile.min(2)>67)&allowed
        else:
            # Avoid using either neighbouring line as background.
            ground=(tile.max(2)>176)&(tile.min(2)>125)&(tile.min(2)<216)&(np.ptp(tile,2)<72)&allowed
        if ground.mean()<.036:continue
        tone=np.median(tile[ground],0)
        near=ground&(np.abs(tile.astype(np.int16)-tone).max(2)<37)
        if near.mean()<.022:continue
        sigma=min(14,max(4,(b-y)*.2))
        weight=cv.GaussianBlur(near.astype('float32'),(0,0),sigma)
        pigment=cv.GaussianBlur(tile.astype('float32')*near[:,:,None],(0,0),sigma)
        clean=(pigment+.05*tone)/(weight[:,:,None]+.05)
        base[y:b,x:r][allowed]=np.clip(clean[allowed],0,255).astype(np.uint8)
    canvas=Image.fromarray(base)
    from reading_plate import edge_contrast
    occupied=np.zeros_like(masks)
    for i,(x,y,r,b),layer in layers:
        q=rows[i][0]
        # A contrasting outline already separates these letters. A second
        # per-pixel contour on top of the keyline makes small glyphs hollow.
        keyed=False
        if getattr(q,'contrast_label',False) or getattr(q,'outlined_run',False):
            fill=np.array([20,20,20])
            if getattr(q,'outlined_run',False):
                tile=src[q[1]:q[3],q[0]:q[2]]
                vivid=tile[(np.ptp(tile,2)>82)&(tile.max(2)>210)]
                if len(vivid)>.05*tile.shape[0]*tile.shape[1]:
                    fill=np.median(vivid,0)
            fresh=lettering_layer(visible[i],(r-x,b-y),fill,np.zeros(3),np.full(3,255),family,
                                   True,weight=850,rim=.06)
            if fresh:
                layer=Image.new('RGBA',(r-x,b-y))
                layer.paste(fresh,((r-x-fresh.width)//2,(b-y-fresh.height)//2))
                keyed=True
        if (owners[y:b,x:r]==-1).any():
            alpha=np.array(layer.getchannel('A'))
            if (alpha[owners[y:b,x:r]==-1]>64).any():flags.append(i)
            alpha[owners[y:b,x:r]==-1]=0
            layer.putalpha(Image.fromarray(alpha))
        alpha=np.asarray(layer.getchannel('A'))>56
        region=occupied[y:b,x:r]
        if (region[alpha]>0).any():
            flags.extend(int(j-1) for j in np.unique(region[alpha]) if j)
            flags.append(i)
        region[alpha]=i+1
        if min(r-x,b-y)<10 or alpha.sum()<10:flags.append(i)
        if not keyed:edge_contrast(canvas,layer,x,y,(owners[y:b,x:r]==-1) | ((region>0)&(region!=i+1)))
        canvas.paste(layer,(x,y),layer)
    from delivery_checks import residual
    after=np.asarray(canvas)
    for i,_,_ in layers:
        x,y,r,b=boxes[i]
        original,composed=src[y:b,x:r],after[y:b,x:r]
        if i in preserved:
            keep=np.zeros(r-x,bool)
            for l,z in preserved[i]:keep[l:z]=True
            if not np.array_equal(original[:,keep],composed[:,keep]):flags.append(i)
            original,composed=original[:,~keep],composed[:,~keep]
        if residual(original,composed)>.24:
            flags.append(i)
    trace['placement_review']=sorted(set(flags))
    return canvas

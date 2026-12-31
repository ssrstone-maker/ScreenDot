"""Use the colour and baseline of connected ink, ignoring rectangular padding."""
from PIL import Image
import numpy as np
import re
import cv2 as cv
from print_geometry import place
from print_accents import expand
from ink_transfer import rim

def fine_print(src,boxes,visible,rows,family,draw):
    """White credits on a slanted edge share a slope and row pitch."""
    result={}
    slopes={}
    for i,(x,y,r,b) in enumerate(boxes):
        w,h=r-x,b-y
        if not (16<=h<=54 and 2.3*h<w<7*h) or visible[i]==rows[i][1] or not visible[i]:continue
        peers=[q for j,q in enumerate(boxes) if i!=j and abs(q[0]-x)<.22*w and
               .68*w<q[2]-q[0]<1.52*w and .36*h<abs(q[1]-y)<.83*h and
               .7*h<q[3]-q[1]<1.33*h]
        if not peers:continue
        pitch=min(abs(q[1]-y) for q in peers)
        patch=src[y:b,x:r].astype('float32')
        white=(patch.min(2)>193)&(np.ptp(patch,2)<57)
        if not .016<white.mean()<.33:continue
        ys,xs=np.where(white)
        def evaluate(k):
            v=np.round(ys-k*(xs-w/2)).astype(int)
            counts=np.bincount(v.clip(0,h-1),minlength=h)
            score=cv.blur(counts.astype('float32')[None,:],(max(3,round(.63*pitch)),1))[0]
            score[:round(h*.31)]=0
            score[round(h*.72):]=0
            return score.max(),k,int(score.argmax())
        peak,k,mid=max(evaluate(j/100) for j in range(-32,33,2))
        slopes[i]=(peak/evaluate(0)[0] if evaluate(0)[0] else 1,k,len(peers))
    for i,(_,k,_) in slopes.items():
        x,y,r,b=boxes[i]
        w,h=r-x,b-y
        peers=[j for j in slopes if i!=j and abs(boxes[j][0]-x)<.22*w and
               .68*w<boxes[j][2]-boxes[j][0]<1.52*w and .36*h<abs(boxes[j][1]-y)<1.7*h]
        if not peers:continue
        pitch=min(abs(boxes[j][1]-y) for j in peers)
        if pitch>.83*h:continue
        # The middle line has fewer interfering highlights at either end.
        score,k,_=max((slopes[j] for j in peers+[i]),key=lambda item:(item[2],item[0]))
        if abs(k)<.055 or score<1.11:continue
        patch=src[y:b,x:r].astype('float32')
        white=(patch.min(2)>171)&(np.ptp(patch,2)<74)
        ys,xs=np.where(white)
        dist=np.rint(ys-k*(xs-w/2)).astype(int)
        mass=np.bincount(dist.clip(0,h-1),minlength=h)
        weight=np.convolve(mass,np.ones(int(.52*pitch)),'same')
        mid=max(range(round(.38*h),round(.66*h)),key=lambda n:weight[n]-.5*abs(n-.5*h))
        center=mid+(np.arange(w)-w/2)*k
        distance=abs(np.arange(h)[:,None]-center)
        strong=white&(distance<=.48*pitch)
        if sum(region.mean()>.009 for region in np.array_split(strong,4,axis=1))<3:continue
        color=np.percentile(patch[strong],87,axis=0)
        length=round(min(.73*pitch,max(.55*pitch,1.3*strong.sum()/w*3)))
        run=draw(visible[i],(w,length),color,np.zeros(3),None,family,False,
                 weight=780,axis=False,outline=False,fit=True)
        if run is None:continue
        layer=Image.new('RGBA',(w,h))
        place(layer,run.rotate(-np.degrees(np.arctan(k)),Image.Resampling.BICUBIC,expand=True),(0,0,w,2*mid))
        # White illustration edges can cross the credit area. Exclude
        # connected highlights taller than the line pitch.
        n,ids,stats,_=cv.connectedComponentsWithStats(white.astype('uint8'))
        strong&=(stats[ids,cv.CC_STAT_HEIGHT]<1.1*pitch)
        result[i]=(expand(strong,2),layer)
    return result

def solid_column(tile,text,family,draw):
    h,w=tile.shape[:2]
    if not 1.9*w<h<8*w or w>85:return
    a=tile.astype('float32')
    bg=np.median(a.reshape(-1,3),axis=0)
    if bg.min()>238 and .055<(a.max(2)<96).mean()<.32 and (a.min(2)>214).mean()>.44:
        # Dense black print and smaller readings sharing a white column.
        mark=a.min(2)<198
        if np.ptp(a,axis=2).mean()>14 or max(np.mean(mark,axis=0))>.84:return
        run=draw(text,(min(round(1.12*h/len(text.replace(' ',''))),w),h),[0]*3,bg,None,family,False,weight=760,
                 outline=False,axis=True,fit=True)
        if run is None:return
        result=Image.new('RGBA',(w,h))
        place(result,run,(0,0,w,h))
        return expand(mark,1),result,bg
    if np.ptp(bg)<110 or bg.mean()>165:return
    bright=(a.min(2)>165)
    if not .09<bright.mean()<.38 or np.min([p.mean() for p in np.array_split(bright,3)])<.04:return
    if (np.max(abs(a-bg),2)<30).mean()<.48:return
    ink=np.percentile(a[bright],86,axis=0)
    run=draw(text,(min(round(.78*w),round(1.13*h/len(text.replace(' ','')))),round(.90*h)),ink,bg,None,family,False,weight=820,
             outline=False,axis=True,fit=True)
    if run is None:return
    result=Image.new('RGBA',(w,h))
    # Follow the centre of a slanted column, ignoring any large paper
    # regions which touch the outside of a round balloon.
    inside=bright.copy()
    inside[:h//13]=inside[-h//13:]=False
    ys,xs=np.where(inside)
    if ys.size and np.ptp(ys)>.53*h:
        k,v=np.polyfit(ys-h/2,xs,1)
        if .07<abs(k)<.28 and abs(v-w*.5)<w*.21:
            width=max(6,min(run.width,int((w-abs(k)*run.height)*.93)))
            run=run.resize((width,run.height),Image.Resampling.LANCZOS).rotate(np.degrees(np.arctan(k)),Image.Resampling.BICUBIC,expand=True)
    place(result,run,(0,0,w,h))
    inner=(expand((np.max(abs(a-bg),2)<53),5)>0)
    n,ids,stats,_=cv.connectedComponentsWithStats(bright.astype('uint8'))
    clipped=(stats[:,cv.CC_STAT_TOP]+stats[:,cv.CC_STAT_HEIGHT]>=h)&(stats[:,cv.CC_STAT_LEFT]+stats[:,cv.CC_STAT_WIDTH]>=w)
    mask=expand(bright&inner&~clipped[ids],2)
    for j,(u,v,ww,hh,n) in enumerate(stats[1:],1):
        if clipped[j] and ww<.64*w and v>.68*h and (ids[v:v+hh,u:u+ww]==j).sum()>.015*h*w:
            # Do not extend into the page outside the curved border.
            mask[(ids==j)&(expand((np.max(abs(a-bg),2)<25),2)>0)]=1
    # A paper-coloured border connected to the edge of the image is
    # outside the ribbon. Do not extend the background past the contour.
    for k in range(h-1,round(.87*h),-1):
        if np.mean(np.max(abs(a[k]-bg),1)<42)<.42:
            mask[k]=0
        else:break
    for k in range(round(.77*h),h):
        end=np.flatnonzero(np.max(abs(a[k]-bg),1)<45)
        if len(end) and end[-1]<w-3 and end[-1]>w*.5:mask[k,end[-1]+1:]=0
    return mask,result,bg

def neon(tile,text,family,draw):
    h,w=tile.shape[:2]
    if h<43 or not (1.45*h<w<3.8*h or .3*h<w<.7*h):return
    a=tile.astype('float32')
    # An almost-white core and a yellow base inside a different coloured halo.
    hot=(a[:,:,0]>238)&(a[:,:,1]>218)
    white=hot&(a[:,:,2]>235)
    gold=hot&(a[:,:,2]<180)
    if w<h:
        if len(text.strip())>3:return
        aura=(a[:,:,0]>174)&(a[:,:,1]<180)&(a[:,:,2]>195)
        if white.mean()<.088 or aura.mean()<.14:return
        c=np.median(a[aura],0)
        run=draw(text,(w,round(.79*h)),[255]*3,c,None,family,False,weight=650,outline=False,fit=True,axis=True)
        if run is None:return
        result=Image.new('RGBA',(w,h))
        place(result,run,(0,0,w,h))
        return expand(white,2),rim(result,2,c,1.6),None
    if min(white.mean(),gold.mean())<.052 or hot.mean()>.56:return
    if np.where(white)[0].mean()+.23*h>np.where(gold)[0].mean():return
    border=(expand(hot,round(.085*h))>0)&~hot
    vivid=border&(np.ptp(a,2)>71)
    if vivid.sum()<border.sum()*.26:return
    edge=np.median(a[vivid],0)
    if edge[1]>183 or min(edge[0],edge[2])<190:return
    run=draw(text,(round(.93*w),round(.90*h)),np.full(3,255.),edge,None,family,False,weight=550,outline=False,axis=False,fit=True)
    if run is None:return
    arr=np.array(run)
    ramp=np.clip((np.linspace(0,1,len(arr))-.35)*2.2,0,1)
    arr[:,:,:3]=255+(np.median(a[gold],0)-255)*ramp[:,None,None]
    result=Image.new('RGBA',(w,h))
    place(result,Image.fromarray(arr),(0,0,w,h))
    return expand(hot,2),rim(result,round(.06*h),edge,.056*h),None

def mixed_line(tile,source,text,family,draw):
    """Contrast and type size can change within a single baseline."""
    h,w=tile.shape[:2]
    a=tile.astype('float32')
    if source.startswith("©") and h<30 and w>5*h:
        white=a.min(2)>207
        dark=a.max(2)<96
        if .22<white.mean()<.63 and .036<dark.mean()<.32 and (expand(white,2)[dark]>0).mean()>.83:
            # A dark credit with a white keyline needs both strokes replaced.
            ink=np.median(a[dark],0)
            run=draw(text,(w-2,h-3),ink,[255]*3,None,family,False,weight=720,outline=False,axis=False,fit=True)
            if not run:return
            layer=Image.new('RGBA',(w,h))
            place(layer,run,(0,0,w,h))
            return expand(dark,3),rim(layer,2,[255]*3),None
    if source.startswith("©") and h<19 and w>7*h and (a.min(2)>216).mean()>.10 and np.median(a)>167:
        white=a.min(2)>197
        if white.mean()>.55:return
        run=draw(text,(w,h),[255]*3,[100]*3,None,family,False,weight=540,outline=False,axis=False,fit=True)
        if not run:return
        layer=Image.new('RGBA',(w,h))
        place(layer,run,(0,0,w,h))
        return expand(white,1),rim(layer,1,[134,122,116],.65),None
    if not (h>=34 and w>6*h and len(text.split())>=2):return
    white=a.min(2)>230
    dark=a.max(2)<49
    if not .07<white.mean()<.24 or dark.mean()>.08:return
    if not ((a[:,:,0]>170)&(a[:,:,2]>195)&(a[:,:,1]<186)).mean()>.037:return
    if (a[:,:w//3].min(2)>230).mean()<.06:return
    # Estimate ink height in overlapping cells, extending dark portions
    # only where a dark glyph stands out against a pale edge.
    black=dark&(expand((a.min(2)>185),3)>0)
    if black.sum()<.012*h*w:black[:]=False
    active=(white|black)
    words=text.split()
    length=sum(map(len,words))
    layer=Image.new('RGBA',(w,h))
    gap=max(1,round(.12*h))
    cuts=np.rint(np.cumsum([0]+list(map(len,words)))*w/length).astype(int)
    for word,l,r in zip(words,cuts,cuts[1:]):
        if r-l<8:return
        v=black[:,l:r].mean()>.023
        ys=np.flatnonzero((black if v else white)[:,l:r].mean(1)>.028)
        if not len(ys):return
        tall=np.ptp(ys)>.7*h and not v
        ht=round(h*(.94 if tall else .51))
        fg,bg=([0]*3,[255]*3) if v else ([255]*3,[99,131,148])
        run=draw(word,(max(4,r-l-gap),ht),fg,bg,None,family or 'Noto Serif KR',False,weight=530,outline=False,fit=True,axis=False)
        if not run:return
        if v:
            bordered=Image.new('RGBA',(r-l,h))
            place(bordered,run,(0,0,r-l,h))
            layer.alpha_composite(rim(bordered,1,bg,.64),(l,0))
        else:place(layer,run,(l,0,r,h))
    return expand(active,2),layer,None

def clipped_columns(src,rect,text,family,draw):
    x,y,r,b=rect
    w,h=r-x,b-y
    chars=''.join(text.split())
    if b==len(src) and len(src[0])-r>1.1*w and 32<w<110 and 1.25*w<h<2.2*w and 2<=len(chars)<=10:
        a=src[y:b,x:r].astype(float)
        ink=a.max(2)<164
        light=a.min(2)>216
        if not .08<ink.mean()<.4 or not .22<light.mean()<.82:return
        color=np.percentile(a[ink],22,axis=0)
        paper=np.median(a[light],axis=0)
        result=Image.new('RGBA',(w,h))
        middle=(len(chars)+1)//2
        # Avoid an ambiguous 2 x 2 grid read in column order by a
        # horizontal reader. Centre words on their own baselines.
        parts=text.split()
        if len(parts)!=2 or any(len(s)>middle+1 for s in parts):
            parts=[chars[:middle],chars[middle:]]
        for j,word in enumerate(parts):
            part=draw(word,(w,round(.37*h)),color,paper,None,family,False,weight=660,outline=False,axis=False,fit=True)
            if not part:return
            place(result,part,(0,round((.12+.44*j)*h),w,round((.56+.44*j)*h)))
        return expand(a.min(2)<218,2),result,paper
    if b!=len(src) or len(src[0])-r>.36*w or not (.78*w<h<1.55*w and 26<w<80 and 3<=len(chars)<=6):return
    a=src[y:b,x:r].astype('float32')
    patch=a[h//4:]
    dark=patch.max(2)<104
    bright=patch.min(2)>95
    if not .09<dark.mean()<.48 or bright.mean()<.45:return
    ink=np.percentile(patch[dark],18,axis=0)
    bg=np.median(patch[bright],0)
    result=Image.new('RGBA',(w,h))
    mid=(len(chars)+1)//2
    for left,s in [(w//2,chars[:mid]),(0,chars[mid:])]:
        run=draw(s,(w//2,round(.76*h)),ink,bg,None,family,False,weight=760,outline=False,axis=True,fit=True)
        if not run:return
        place(result,run,(left,h//4,left+w//2,h))
    mask=expand(a.max(2)<125,1)
    mask[:h//5]=0
    return mask,rim(result,1,bg,.64),None

def parallel(tile,q,text,family,draw):
    """Render tall, independently detected columns using each local ink."""
    h,w=tile.shape[:2]
    if h<2.2*w or not hasattr(q,'parts'):return
    boxes=[(x-q[0],y-q[1],r-q[0],b-q[1]) for x,y,r,b in q.parts
           if b-y>max(.48*h,3.15*(r-x)) and .16*w<r-x<.57*w]
    if len(boxes)<2 or len(boxes)>5 or len(text)<len(boxes)*3:return
    boxes.sort(reverse=True)
    if any(abs(x-u)<.18*w for (x,*_),(u,*_) in zip(boxes,boxes[1:])):return
    centers=[(r+x)//2 for x,y,r,b in boxes]
    bounds=[w]+[(x+y)//2 for x,y in zip(centers,centers[1:])]+[0]
    widths=-np.diff(bounds)
    if min(widths)<.44*max(widths):return
    words=''.join(text.split())
    counts=[(b-y)/width for (_,y,_,b),width in zip(boxes,widths)]
    stops=np.rint(np.cumsum(counts)/sum(counts)*len(words)).astype(int)
    result=Image.new('RGBA',(w,h))
    erase=np.zeros((h,w),'uint8')
    start=0
    for i,((_,t,_,d),end) in enumerate(zip(boxes,stops)):
        l,r=bounds[i+1],bounds[i]
        if end<=start or not 0<=t<d<=h:return
        a=tile[t:d,l:r].astype(float)
        vibrant=(np.ptp(a,2)>114)&(a.max(2)>142)
        white=a.min(2)>229
        if vibrant.mean()<.061 or white.mean()<.12:return
        color=np.median(a[vibrant],axis=0)
        heights=np.flatnonzero(vibrant.mean(1)>.14)
        if not len(heights):return
        outline=color[0]>210 and color[2]>200 and color[1]<157
        active=vibrant if not outline else white&(expand(vibrant,round(.13*(r-l)))>0)
        if active.mean()<.025:return
        # Avoid the highlight on the adjoining artwork. Each track owns
        # only strokes with its own hue or the reversed text inside them.
        if outline:
            foreground=np.full(3,255)
            background=color
            use=active|(vibrant&(a[:,:,0]>190)&(a[:,:,2]>180))
        else:
            foreground=color
            background=np.full(3,255)
            use=vibrant
        ink=draw(words[start:end],(round(.90*(r-l)),d-t),foreground,background,None,family,
                 False,axis=True,fit=True,weight=870,outline=False)
        if not ink:return
        if not outline:
            ramp=np.array(ink)
            colors=[np.median(a0[m],0) if m.any() else color
                    for a0,m in zip(np.array_split(a,10),np.array_split(vibrant,10))]
            ramp[:,:,:3]=cv.resize(np.array(colors)[:,None,:],(1,len(ramp)))
            ink=Image.fromarray(ramp)
        part=Image.new('RGBA',(r-l,d-t))
        place(part,ink,(0,0,r-l,d-t))
        result.alpha_composite(rim(part,round(.09*(r-l)),background,round(.06*(r-l))),(l,t))
        erase[t:d,l:r]=expand(use,2)
        start=end
    return erase,result,None

def deadline(tile,source,text,family,draw):
    # Keep a high-contrast date/time intact including the original separators.
    if not re.fullmatch(r'[0-9 ./:-]+まで',source) or ':' not in source:return
    if re.findall(r'\d+',source)!=re.findall(r'\d+',text):return
    tail=re.search('[가-힣]+$',text)
    if not tail or len(tail[0])>3 or re.search('[가-힣]',text.split(':')[-1][:1]):return
    h,w=tile.shape[:2]
    if w<6*h or h<17:return
    a=tile.astype(float)
    on_dark=np.median(a.mean(2))<115
    ink=a.min(2)>178 if on_dark else a.max(2)<92
    if not .06<ink.mean()<.43:return
    lo=w-round((2.75 if on_dark else 1.67)*h)
    hi=w-round((1.88 if on_dark else 1.13)*h)
    gaps=np.flatnonzero(~ink[:,lo:hi].any(0))+lo
    if not gaps.size:return
    blocks=np.split(gaps,np.flatnonzero(np.diff(gaps)>1)+1)
    mid=int(np.mean(max(blocks,key=len)))
    ys=np.flatnonzero(ink[:,mid:].any(1))
    if len(ys)<h*.43:return
    t,b=int(ys[0]),int(ys[-1]+1)
    fg=np.percentile(a[ink],86 if on_dark else 12,axis=0)
    bg=np.median(a[~ink],axis=0)
    layer=Image.new('RGBA',(w,h))
    run=draw(tail[0],(w-mid,b-t),fg,bg,None,family or 'Noto Serif KR',False,weight=720,outline=False,axis=False,fit=True)
    if not run:return
    place(layer,run,(mid,t,w,b))
    if on_dark:layer=rim(layer,1,[30,10,12],.55)
    mask=expand(ink,2)
    mask[:,:mid]=0
    return mask,layer,None if on_dark else bg

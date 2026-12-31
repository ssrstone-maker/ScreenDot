"""Local transfers of printed ink. Confidence gates are based on visible strokes."""
import re
import numpy as np
import cv2 as cv
from PIL import Image
import lettering
from print_accents import expand, nearby, spaces, accents
from print_geometry import place

def lean(mask):
    """Estimate obliqueness from aligned vertical stems, independent of the baseline."""
    h,w=mask.shape
    def score(k):
        a=cv.warpAffine(mask.astype('float32'),np.float32([[1,k,.5*h*(1-k)],[0,1,0]]),(w+h,h))
        return float(a.sum(0).std())
    scores=[(score(k),k) for k in np.arange(-.40,.46,.05)]
    peak,k=max(scores)
    return k if peak>1.038*score(0) and abs(k)>.085 else 0

def slope(run,k):
    if not k:return run
    w,h=run.size
    margin=round(abs(k)*h)
    return run.transform((w+margin,h),Image.Transform.AFFINE,
        (1,k,-margin if k>0 else 0,0,1,0),resample=Image.Resampling.BICUBIC).resize((w,h),Image.Resampling.LANCZOS)

def rim(run,rad,color,blur=0):
    alpha=np.asarray(run.getchannel('A'))
    a=expand(alpha,max(1,rad))
    if blur:a=cv.GaussianBlur(a,(0,0),blur)
    layer=Image.new('RGBA',run.size,tuple(int(v) for v in color)+(0,))
    layer.putalpha(Image.fromarray(a))
    layer.alpha_composite(run)
    return layer

def keyed(tile,s,text,family,draw):
    """Recover heavy black keylines from the gaps around luminous display letters."""
    h,w=tile.shape[:2]
    if h<23 or w<4*h:return
    a=tile.astype('float32')
    black=a.max(2)<44
    if not .22<black.mean()<.715 or black[[0,-1]].mean()<.08:return
    if black.mean()>.57 and not (np.ptp(a,2)>120).any():return
    if black.mean()>.56 and re.search(r'\d+[/:]',s):return
    hot=(a.max(2)>202)&((np.ptp(a,axis=2)>130)|(a.min(2)>197))
    light=hot&(expand(black,max(3,round(.17*h)))>0)
    if not .13<light.mean()<.65 or min(z.mean() for z in np.array_split(light,6,axis=1))<.045:return
    if np.median(a[black])>21:return
    # Do not turn the white page or the illustration beyond the outline
    # into a solid black panel. A keyed glyph has a black ring around it.
    vivid=light&(np.ptp(a,2)>132)
    if vivid.sum()>.49*light.sum() and all(m.mean()>.065 for m in np.array_split(vivid,6,axis=1)):
        light=vivid
    else:
        n,ids,stats,_=cv.connectedComponentsWithStats(hot.astype('uint8'))
        keep=np.ones(n,bool)
        for j,(x,y,u,v,area) in enumerate(stats):
            if not j or area<2 or min(x,y,w-x-u,h-y-v)>0:continue
            part=ids[y:y+v,x:x+u]==j
            if np.ptp(a[y:y+v,x:x+u][part],axis=1).mean()<55:keep[j]=False
        light&=keep[ids]
    if light.mean()<.078:return
    # Never recolour a code, a logo prefix or a section set on a second baseline.
    if re.match(r'^[「『"]?[A-Za-z]+[-\d]+',s) or len(text.replace(' ',''))>1.68*w/h and h>48:return
    fg=np.median(a[light],axis=0)
    if fg.max()<183 or (fg.min()<175 and np.ptp(fg)<98):
        fg=np.median(a[light & (a.min(2)>197)],axis=0) if (light & (a.min(2)>197)).any() else [255]*3
    # The source contrast determines stroke density. Register inside the source baseline.
    rows=np.flatnonzero(light.mean(1)>.064)
    if not len(rows) or np.ptp(rows)<.49*h:return
    top,base=rows[0],rows[-1]+1
    k=lean(light)
    dense=light.mean()>.265
    if abs(k)>.1 and black.mean()>.45:dense=False
    font=family or ('Black Han Sans' if dense else lettering.SANS)
    layer=Image.new('RGBA',(w,h))
    run=draw(text,(w,base-top),fg,[0]*3,None,font,False,weight=550 if abs(k)>.1 and not dense else 950,outline=False,axis=False,fit=True)
    if not run:return
    if np.std(a[light],axis=0).max()>42:
        run=accents(tile,light,run,np.array(fg))
    place(layer,slope(run,k),(0,top,w,base))
    # A second outline follows the *new* letter contour. No fill between distant letters.
    layer=rim(layer,round(.13*h),[0]*3)
    mask=expand(light,max(1,round(.05*h)))
    return mask,layer,np.median(a[black],axis=0)

def crest(tile,text,family,draw):
    """Saturated, sloped brand lettering outlined in white on a picture."""
    h,w=tile.shape[:2]
    if not (15<=h<=76 and w>3.3*h):return
    f=tile.astype('float32')
    bright=f.min(2)>214
    vivid=(np.ptp(f,axis=2)>164)&(f.max(2)>214)
    if not .18<vivid.mean()<.55 or bright.mean()<.14:return
    if min(z.mean() for z in np.array_split(vivid,6,axis=1))<.07:return
    if (expand(bright,max(2,round(.14*h)))[vivid]>0).mean()<.6:return
    ink=np.median(f[vivid],axis=0)
    if np.ptp(ink)<148:return
    k=lean(vivid)
    if not k:
        if np.std(f[vivid],axis=0).max()>39 or lettering.features(vivid.astype('uint8'))[0]<.1:return
        # Compare signed edge displacements at several vertical lags.
        m=np.diff(vivid.astype('float32'),axis=1)
        offsets=[]
        for lag in (3,4,5,6,8):
            limit=round(.55*lag)
            score,offset=max(((m[:-lag,limit:-limit]*m[lag:,limit-s:m.shape[1]-limit-s]).mean(),s)
                              for s in range(-limit,limit+1))
            if score>.004:offsets.append(offset/lag)
        if len(offsets)<3:return
        k=float(np.median(offsets))
        if abs(k)<.12 or np.median(abs(np.array(offsets)-k))>.14:return
    run=draw(text,(w,round(.85*h)),ink,[255]*3,None,family or 'Black Han Sans',False,
             weight=900,outline=False,fit=True)
    if not run:return
    run=slope(run,k)
    run=accents(tile,vivid,run,ink)
    layer=Image.new('RGBA',(w,h))
    place(layer,run,(0,0,w,h))
    mask=expand(vivid,round(.12*h))
    return mask,rim(layer,round(.11*h),[255]*3),None

def classify(tile,s):
    h,w=tile.shape[:2]
    if w<1.55*h or min(h,w)<11:return
    a=tile.astype('float32')
    white=a.min(2)>214
    dark=a.max(2)<66
    if white.mean()>.525 and .058<dark.mean()<.285:
        core=dark
        ink=np.percentile(a[core],12,axis=0)
        if np.ptp(a,2).mean()>42 and (np.ptp(a,2)>120).mean()>.075:return
    elif white.mean()>.485 and h>24:
        vivid=(np.ptp(a,axis=2)>99)&(a.max(2)>124)
        if not .08<vivid.mean()<.39:return
        ink=np.median(a[vivid],axis=0)
        if np.std(a[vivid],axis=0).max()>31:return
        core=nearby(a,ink,49)
    elif .055<white.mean()<.39 and ((dark.mean()>.4 and h<22) or np.median(np.ptp(a,2))>105):
        if h>25 and np.std(a[~white],axis=0).max()>48 and np.median(np.ptp(a,2))<143 and w>3*h:return
        if (np.ptp(a,2)[~white]>140).mean()>.26 and h>=24:
            # Pale gradient text can have a chromatic base, detect separately.
            if ((a[:,:,0]>222)&(a[:,:,1]>195)&(a[:,:,2]<160)).mean()>.025:return
        core=white
        ink=np.percentile(a[core],86,axis=0)
    else:return
    if min(v.mean() for v in np.array_split(core,5,axis=1))<.023:return
    if any(c.isdigit() for c in s) and h>=21:return
    return core,ink

def trailing(src,box,source):
    """Recover punctuation that the line detector cut off after a vertical run."""
    x,y,r,b=box
    h=b-y
    w=r-x
    if 2.4*h<w<5.2*h and h>85 and y>.2*h:
        # Ruby may be a few pixels higher than the display title.
        tile=src[y:b,x:r].astype(float)
        high=(np.ptp(tile,axis=2)>143)&(tile.max(2)>198)
        if .078<high.mean()<.235 and (tile.min(2)>191).mean()>.44:
            color=np.median(tile[high],0)
            if (np.max(abs(tile-color),2)<55).sum()>.69*high.sum():
                above=src[y-round(.17*h):y,x:r]
                matching=np.max(abs(above-color),2)<55
                if .001<matching.mean()<.073:
                    return x,y-round(.17*h),r,b
    if w>2*h and h>65 and r+round(.17*h)<src.shape[1]:
        area=src[y:b,r-4:r+round(.17*h)]
        if (area.min(2)>199).mean()>.78:
            for u,v,c,d,n in cv.connectedComponentsWithStats((area.max(2)<143).astype('uint8'))[2][1:]:
                if u<3 and u+c>=5 and .07*h<d<.61*h and u+c<area.shape[1]-1:
                    return x,y,r+int(u+c)-2,b
    if 4*w<h<10*w and w>26 and b+w//3<len(src):
        area=src[b-4:b+w//3,x:r]
        for u,v,c,d,n in cv.connectedComponentsWithStats((area.min(2)>176).astype('uint8'))[2][1:]:
            if v<4 and .08*w<c<.6*w and 5<v+d<len(area)-1:
                return x,y,r,b+int(v+d)-2
    if r-x>5*h and h>=30 and r+round(h*.28)<src.shape[1]:
        # The detector may stop just before a small outlined full stop.
        band=src[y:b,r-h//7:r+round(.31*h)]
        core=(band.max(2)<100).astype('uint8')
        for u,v,c,d,n in cv.connectedComponentsWithStats(core)[2][1:]:
            if not (.08*h<c<.26*h and .8*c<=d<=1.24*c and .22*c*d<n<.72*c*d):continue
            if v<.45*h or v>.86*h or u>h*.23 or u+c<=h//7:continue
            ring=band[v-2:v+d+2,max(0,u-2):u+c+2]
            if (ring.min(2)>152).mean()>.22:return x,y,r-h//7+int(u+c)+4,b
    if b-y<2.9*(r-x) or not source.endswith(('、','。',',','.')):return box
    w=r-x
    area=src[b:min(len(src),b+round(w*.51)),x:r]
    if not area.size or np.median(np.ptp(area,2))<45:return box
    light=(area.min(2)>186).astype('uint8')
    for u,v,c,h,count in cv.connectedComponentsWithStats(light)[2][1:]:
        if .06*w<c<.4*w and .06*w<h<.4*w and v<.24*w and count>=3:
            return x,y,r,min(len(src),b+int(v+h)+2)
    return box

def plain(tile,s,text,family,draw):
    res=classify(tile,s)
    if res is None:return
    core,ink=res
    h,w=core.shape
    a=tile.astype('float32')
    thick,straight,contrast,variation=lettering.features(core.astype('uint8'))
    serif=contrast>1.32 or (h>=24 and thick<.07 and straight<.79)
    if h>=32 and np.ptp(ink)>110 and not serif:return
    if h>=26 and len(text)<2:return
    # Exclude unrelated border art. A reliable foreground must repeatedly
    # touch the same paper colour along the entire run.
    edge=(expand(core,2)>0)&~core
    if not edge.any():return
    paper=np.median(a[edge],axis=0)
    if np.max(abs(paper-ink))<116:return
    if np.min(ink)>200 and h>25 and not serif and np.std(a[~core],axis=0).max()>42:return
    font=family or ('Noto Serif KR' if serif and h>20 else lettering.SANS)
    weight=round(np.interp(core.mean(),[.08,.14,.20,.34],[450,580,700,900]))
    if serif:weight=max(400,weight-115)
    if h<=20:weight=min(weight,500)
    cy=np.flatnonzero(core.mean(1)>.035)
    if not len(cy) or np.ptp(cy)<.51*h:return
    t,b=cy[0],cy[-1]+1
    run=draw(text,(w,b-t),ink,paper,None,font,False,weight=weight,outline=False,axis=False,fit=True)
    if not run:return
    layer=Image.new('RGBA',(w,h))
    place(layer,slope(run,lean(core) if thick>.1 and h>22 else 0),(0,t,w,b))
    if h<=23 and np.min(ink)>215 and np.max(paper)<76:
        layer=rim(layer,1,[0]*3,.44)
    # Thin print with a glow often has no plain margin. Restrict restoration
    # to a single antialias fringe; don't paint a new panel over the glow.
    if np.median(a.min(2))>213:
        return expand(core,2),layer,np.median(a[a.min(2)>225],axis=0) if (a.min(2)>225).any() else np.full(3,255)
    if ink.min()>200 and h<=22 and dark_background(a):
        return expand(core,1),layer,'dark'
    return expand(core,1 if h<44 else 2),layer,'repair'

def dark_background(a):
    return (a.max(2)<57).mean()>.46

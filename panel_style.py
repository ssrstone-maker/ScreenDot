"""Measure panel ink on the untouched image; paint Korean at optical glyph bounds."""
from dataclasses import dataclass
import re
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import lettering

@dataclass
class Run:
    mask: Image.Image
    xy: tuple
    color: tuple

@dataclass
class Plan:
    runs: list
    edge: tuple
    width: float
    light: bool=False
    field: tuple=None

def rgb(value):
    return tuple(int(v) for v in np.clip(np.round(value),0,255))

def core(pixels,p):
    # Select a real sample near the target luminance to avoid mixing hues.
    data=pixels.reshape(-1,3).astype('float32')
    if len(data)==0:return (0,0,0)
    lum=data @ np.array([.3,.59,.11],dtype='float32')
    lo,hi=np.percentile(lum,[max(0,p-6),min(100,p+6)])
    chosen=data[(lum>=lo)&(lum<=hi)]
    return rgb(np.median(chosen,axis=0) if len(chosen) else data[np.argmin(abs(lum-lo))])

def signal(roi,kind):
    h,w=roi.shape[:2]
    img=roi.astype('float32')
    gray=cv.cvtColor(roi,cv.COLOR_RGB2GRAY)
    # Find repeated light centres bordered by darker outlines, independently of hue.
    radius=max(2,round(h*.16))
    low=cv.erode(gray,cv.getStructuringElement(cv.MORPH_ELLIPSE,(radius*2+1,)*2))
    contrast=gray.astype('float32')-low
    possible=(gray>56)&(contrast>43)
    # Suppress long straight decoration at the label boundaries.
    if kind=='label':
        possible[possible.mean(axis=1)>.64]=False
    if kind in ('name','heading') and h>12:
        possible[:round(.18*h)]=False
    if kind=='rule' and np.count_nonzero(gray>176)>.025*gray.size:
        possible &= gray>max(124,np.percentile(gray,97)*.60)
    if kind=='badge':
        possible=gray>max(130,float(np.percentile(gray,92))*.77)
    if not possible.any():
        possible=gray>=np.percentile(gray,95)
    hsv=cv.cvtColor(roi,cv.COLOR_RGB2HSV)
    color=possible&(hsv[:,:,1]>42)&(np.ptp(img,axis=2)>21)
    # Cluster the strongest coloured strokes. In particular do not count pale
    # decorations or small pronunciation marks as the main title lettering.
    colored=False
    if kind!='badge' and color.sum()>possible.sum()*.22:
        hue=hsv[:,:,0].astype('int16')
        hist=np.bincount(hue[color],minlength=180)
        peak=int(np.argmax(sum(np.roll(hist,d) for d in range(-6,7))))
        delta=np.abs(hue-peak)
        coherent=color&(np.minimum(delta,180-delta)<13)
        if coherent.sum()>.19*possible.sum():
            possible=coherent;colored=True
    if not colored and kind!='badge' and possible.any():
        possible &= gray>=np.percentile(gray[possible],85)*.62
    if not possible.any():possible=gray>=np.percentile(gray,97)
    ink=core(img[possible],95 if colored else 92)
    if kind in ('heading','name','label') and colored:
        # Compensate slightly for the coverage lost to Korean stroke antialiasing.
        ink=rgb(np.asarray(ink)*1.045)
    edge=core(img,5)
    if kind=='badge':
        field=(np.ptp(img,axis=2)>58)&(img.max(2)>80)&~possible
        fill=core(img[field],46) if field.any() else None
    else:fill=None
    mask=possible.astype('uint8')
    # Trim isolated single-pixel highlights from the height estimate.
    y=np.flatnonzero(mask.sum(1)>=max(1,mask.sum(1).max()*.12))
    if len(y)<2:y=np.arange(h)
    mask[:y[0]]=0;mask[y[-1]+1:]=0
    thick,straight,contrast_ratio,variation=lettering.features(mask)
    serif=kind in ('heading','name','label') and (straight<.8 or contrast_ratio>1.24 or variation>.45)
    if kind in ('heading','name','label') and colored and thick<.13:serif=True
    face='Noto Serif KR' if serif else lettering.SANS
    if serif:weight=int(np.interp(thick,[.04,.08,.14],[550,700,820]))
    else:weight=int(np.interp(thick,[.04,.105,.15],[510,715,860]))
    return ink,edge,fill,face,weight,float(y[-1]+y[0]+1)/2,int(y[-1]-y[0]+1)

def glyph(text,family,weight):
    if not text.strip() or len(text)>220:return
    face=lettering.face(98,lettering.choose(family,weight,text))
    l,t,z,d=face.getbbox(text)
    if z<=l or d<=t or z-l>24000:return
    im=Image.new('L',(z-l+6,d-t+6))
    ImageDraw.Draw(im).text((3-l,3-t),text,font=face,fill=255)
    bounds=im.getbbox()
    if bounds:return im.crop(bounds)

def resize(mask,w,h):
    return mask.resize((max(1,round(w)),max(1,round(h))),Image.Resampling.LANCZOS)

def plan(box,roi,text,scale,family):
    hh,ww=roi.shape[:2]
    w,h=ww*scale,hh*scale
    kind=box.kind
    if box.caption:
        styled=wordmark(roi,kind,text,scale,family)
        if styled:return styled
    ink,edge,fill,style,weight,cy,observed=signal(roi,kind)
    m=glyph(text,family or style,weight)
    if m is None:return
    aspect=m.width/m.height
    # Keep the source writing line and reserve the space an outline needs.
    frac={'heading':.48,'name':.48,'label':.60,'title':.53,'subtitle':.71,'badge':.66}.get(kind,.69)
    height=round(np.clip(observed*scale*1.04,.91*h*frac,1.08*h*frac))
    margin=max(2,round(h*(.12 if kind!='badge' else .16)))
    limit=w-2*margin
    height=min(height,round(limit/(aspect*.76)))
    if height<max(5.5*scale,(.29 if kind in ('title','name') else .38)*h):return
    width=min(limit,max(1,round(height*aspect*(1.13 if kind=='badge' else 1.04 if kind=='rule' else 1))))
    left=margin if kind=='rule' else (w-width)//2
    top=round(np.clip(cy*scale-height/2,1,h-height-1))
    if kind=='badge':top=(h-height)//2
    rim=0 if kind=='badge' else min(height*.115,scale*max(1.2,hh*.092))
    return Plan([Run(resize(m,width,height),(left,top),ink)],edge,rim,False,fill)

def wordmark(roi,kind,text,scale,family):
    """Find dark and tinted lettering printed within a pale halo on darker art."""
    h,w=roi.shape[:2]
    if h<6 or w<10:return
    g=cv.cvtColor(roi,cv.COLOR_RGB2GRAY)
    hi=g>max(145,np.percentile(g,87)*.78)
    cols=np.flatnonzero(hi.sum(0)>.12*h)
    if len(cols)<.32*w or hi.mean()<.22:return
    x,r=int(cols[0]),int(cols[-1]+1)
    center=roi[:,x:r]
    # A dark centre flanked by luminous neighbours is a stroke, not the backdrop.
    kernel=max(3,round(h*.34)|1)
    diff=cv.morphologyEx(g,cv.MORPH_BLACKHAT,np.ones((kernel,kernel),np.uint8))
    stroke=(diff>27)&(cv.dilate(g,np.ones((kernel,kernel),np.uint8))>165)
    stroke[:max(1,h//9)]=False;stroke[-max(1,h//10):]=False
    stroke[:,:x]=False;stroke[:,r:]=False
    if stroke.sum()<h*w*.026:return
    white=core(roi[hi],89)
    dark=core(roi[stroke],8)
    if max(dark)-min(white)>-48:return
    font=family or ('Noto Serif KR' if kind=='title' else lettering.SANS)
    runs=[]
    def add(s,left,right,top,bottom,color,weight,spread=False):
        mask=glyph(s,font,weight)
        if mask is None:return False
        width=round((right-left)*scale)
        height=round((bottom-top)*scale)
        if min(width,height)<3 or width*mask.height<height*mask.width*.41:return False
        if spread and len(s)>1:
            parts=[glyph(c,font,weight) for c in s]
            if all(parts):
                size=min(height,round(width/len(parts)))
                for j,m in enumerate(parts):
                    dx=round(left*scale+(j+.5)*width/len(parts)-size*.5)
                    runs.append(Run(resize(m,size,size),(dx,round(bottom*scale)-size),color))
                return True
        runs.append(Run(resize(mask,width,height),(round(left*scale),round(top*scale)),color))
        return True
    if kind=='title':
        chroma=np.ptp(roi,axis=2)
        tone=stroke&(chroma>21)&(g>90)
        tone[:round(.19*h)]=False;tone[round(.87*h):]=False
        mass=tone.sum(0)
        # Only separate colour spans if they form distinct, contiguous runs.
        if tone.sum()>.026*h*w:
            active=np.flatnonzero(cv.blur(mass[None,:].astype('float32'),(max(3,round(.14*h)),1))[0]>max(1,h*.085))
            if active.size:
                l,z=int(active.min()),int(active.max()+1)
                right=(r-z)<(l-x)
                cut=l if right else z
                ratio=(cut-x)/max(1,r-x)
                if .17<ratio<.83:
                    import logo_type
                    words=text.split()
                    accent=core(roi[tone],9)
                    # A small, spaced upper imprint over the first part of the title.
                    high=stroke[round(.12*h):round(.38*h),x:cut]
                    has_top=len(words)>=3 and len(words[0])<=5 and high.size and high.mean()>.025
                    split=logo_type._split(' '.join(words[1:]) if has_top else text,ratio)
                    if split:
                        a,b=split
                        neutral=stroke&~tone
                        if neutral.any():dark=core(roi[neutral],6)
                        first,second=(dark,accent) if right else (accent,dark)
                        gap=max(1,h*.045)
                        valid=not has_top or add(words[0],x,cut-gap,h*.16,h*.36,first,720,True)
                        valid=valid and add(a,x,cut-gap,h*(.41 if has_top else .20),h*.872,first,680)
                        valid=valid and add(b,cut+gap*.4,r,h*.2,h*.872,second,560)
                        if valid:return Plan(runs,white,h*scale*.105,True)
                        runs.clear()
    top,bottom=(.18,.85) if kind=='title' else (.1,.79)
    if not add(text,x,r,top*h,bottom*h,dark,650):return
    return Plan(runs,white,h*scale*(.115 if kind=='title' else .18),True)

def letter(tile,plan):
    # Supersample the silhouette for a smooth black keyline at small sizes.
    w,h=tile.size
    if plan.width>0:
        alpha=Image.new('L',(w,h))
        for run in plan.runs:alpha.paste(run.mask,run.xy)
        if plan.light:
            r=max(1,round(plan.width*.54))
            spread=cv.dilate(np.asarray(alpha),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2))
            glow=Image.fromarray(spread).filter(ImageFilter.GaussianBlur(plan.width*.79))
            # Fade the halo before its clipping rectangle, keeping it full beneath the text.
            yy,xx=np.ogrid[:h,:w]
            dist=np.minimum(np.minimum(yy,h-1-yy),np.minimum(xx,w-1-xx))
            taper=np.clip((dist+.25)/max(1,plan.width*1.4),0,1)
            amount=np.minimum(255,np.asarray(glow,dtype='float32')*1.64)*taper
            glow=Image.fromarray(np.maximum(np.asarray(alpha),amount).astype('uint8'))
            tile.paste(plan.edge,(0,0,w,h),glow)
        else:
            k=3 if w*h<400000 else 1
            r=max(1,round(plan.width*k))
            mask=cv.resize(np.asarray(alpha),(w*k,h*k),interpolation=cv.INTER_LINEAR)
            shape=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2)
            outer=cv.dilate(mask,shape)
            outer=cv.resize(outer,(w,h),interpolation=cv.INTER_AREA)
            tile.paste(plan.edge,(0,0,w,h),Image.fromarray(outer))
    for run in plan.runs:
        x,y=run.xy
        tile.paste(run.color,(x,y,x+run.mask.width,y+run.mask.height),run.mask)


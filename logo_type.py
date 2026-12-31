"""Localized type for flat, multicolour wordmarks with independently optional lines."""
import re
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw

import lettering
from text_regions import backdrop,distance


def _parts(logo):
    """Disjoint regions. Keep an unrecognized kicker or subtitle intact."""
    x,y,r,b=logo.parts[0]
    sub=logo.parts[-1]
    t=min(b,sub[1])
    cut=x+round((r-x)*(logo.split or .5))
    head=logo.prefix_box
    if head:
        # The top caption belongs to the first colour column only.
        sep=min(t,head[3]+max(1,round((head[3]-head[1])*.16)))
    else:sep=y
    return {'prefix':[(x,y,cut,sep)],'title':[(x,sep,cut,t),(cut,y,r,t)],'subtitle':[sub]}


def _inspect(src,rect,bg):
    x,y,r,b=rect
    if r-x<4 or b-y<4:return
    tile=src[y:b,x:r]
    diff=distance(tile,bg)
    ink=diff>36
    if ink.sum()<8 or (diff<17).mean()<.31:return
    # Select high-contrast stroke cores rather than antialiased edges.
    core=ink & (diff>=np.percentile(diff[ink],67))
    color=tuple(map(int,np.median(tile[core],axis=0)))
    l,t,w,h=cv.boundingRect(ink.astype('uint8'))
    if w<3 or h<4:return
    # Don't overwrite another picture, a frame, or a textured backdrop.
    if max(ink.mean(0).max(),ink.mean(1).max())>.97 and ink.mean()>.48:return
    return (x+l,y+t,w,h),color


def _split(text,portion):
    """Prefer spaces near the observed change of colour."""
    n=len(text)
    options=[i for i in range(1,n) if text[:i].strip() and text[i:].strip()]
    if not options:return
    def cost(i):
        return abs(i/n-portion)+(0 if text[i-1].isspace() or text[i].isspace() else .21)
    i=min(options,key=cost)
    return text[:i].strip(),text[i:].strip()


def _shape(text,area,color,part,family,scale):
    x,y,w,h=area
    if not text or len(text)>100:return
    label=part!='title'
    kind=family or (lettering.SANS if label else 'Noto Serif KR')
    weight=650 if label else (700 if max(color)-min(color)<45 else 600)
    text=' '.join(text.split())
    if part=='prefix' and len(text)<7 and w>h*len(text)*1.5 and ' ' not in text:
        text='  '.join(text)
    spec=lettering.choose(kind,weight,text)
    f=lettering.face(max(48,min(144,h*4)),spec)
    l,t,r,b=f.getbbox(text)
    if r<=l or b<=t or r-l>12000:return
    layer=Image.new('L',(r-l+6,b-t+6))
    ImageDraw.Draw(layer).text((3-l,3-t),text,font=f,fill=255)
    real=layer.getbbox()
    if not real:return
    glyph=layer.crop(real)
    ratio=glyph.width/glyph.height
    height=min(h,round(w/ratio*(1.16 if label else 1.37)))
    width=min(w,round(height*ratio*(1.12 if label else 1.06)))
    if height<max(6,h*.38) or width<5:return
    # Anchor title colour runs on a shared baseline.
    top=y+(h-height if not label else (h-height)/2)
    pos=(round((x+(w-width)/2)*scale),round(top*scale))
    return glyph.resize((width*scale,height*scale),Image.Resampling.LANCZOS),color,pos


def _stroke(src,rect,bg):
    """Measure the ink inside a halo without assuming a solid outer border."""
    x,y,r,b=rect
    tile=src[y:b,x:r]
    h,w=tile.shape[:2]
    if min(w,h)<6:return
    diff=distance(tile,bg)
    inner=diff[:,w//12:w-w//12]
    peak=np.percentile(inner,96)
    if peak<48 or (inner<30).mean()<.36:return
    # Estimate the colour from the interior stroke cores, not from the frame.
    sample=tile[:,w//12:w-w//12][inner>=peak*.9]
    fg=np.median(sample,axis=0)
    vec=fg-bg
    delta=tile.astype('float32')-bg
    alpha=delta@vec/max(1,vec@vec)
    noise=np.max(np.abs(delta-alpha[:,:,None]*vec),2)
    mask=((alpha>.38)&(noise<max(35,peak*.27))).astype('uint8')
    n,labels,stats,_=cv.connectedComponentsWithStats(mask)
    keep=np.zeros(n,'uint8')
    for i,(l,t,u,v,mass) in enumerate(stats[1:].tolist(),1):
        if mass<max(2,h*h*.0006):continue
        if (t==0 or t+v==h) and v<h*.20:continue
        if (l==0 or l+u==w) and u<.24*h and v<.65*h:continue
        if u>.94*w and v<.15*h:continue
        keep[i]=1
    core=keep[labels]
    l,t,u,v=cv.boundingRect(core)
    if v<h*.23 or u<w*.43 or not .018<core.mean()<.53:return
    spread=cv.dilate(core,np.ones((5,5),'uint8'))
    fringe=(spread>0)&(alpha>.065)&(noise<max(40,peak*.28))
    clear=cv.dilate((fringe|(core>0)).astype('uint8'),np.ones((3,3),'uint8'))
    if clear.mean()>.84:return
    clean=cv.inpaint(tile,clear,3,cv.INPAINT_TELEA)
    return ((x+l,y+t,u,v),tuple(map(int,fg))),clean,clear


def _plan(src,logo,kind,text,family,scale):
    if not hasattr(logo,'parts') or len(logo.parts)<2:return
    x,y,r,b=logo
    tile=src[y:b,x:r]
    if tile.size==0:return
    bg=backdrop(tile)
    diff=distance(tile,bg)
    border=np.concatenate([diff[0],diff[-1],diff[:,0],diff[:,-1]])
    rects=_parts(logo)[kind]
    patches=None
    if (border<22).mean()<.83 or (diff<18).mean()<.43:
        patches=[_stroke(src,rect,bg) for rect in rects]
        if not all(patches):return
        readings=[item[0] for item in patches]
    else:
        readings=[_inspect(src,rect,bg) for rect in rects]
    if any(not v for v in readings):return
    if kind=='title':
        left,right=(row[0] for row in readings)
        segments=_split(text,left[2]/(left[2]+right[2]))
        if not segments:return
        # Reserve a small optical gap even where the two ink colours touch.
        gap=max(1,round(min(left[3],right[3])*.18))
        extra=max(0,gap-(right[0]-left[0]-left[2]))
        for i,n in enumerate((extra//2,extra-extra//2)):
            (x,y,w,h),color=readings[i]
            readings[i]=((x+n*i,y,w-n,h),color)
    else:segments=[text]
    plans=[]
    for rect,(area,ink),s in zip(rects,readings,segments):
        plan=_shape(s,area,ink,kind,family,scale)
        if not plan:return
        patch=patches[len(plans)][1:] if patches else None
        plans.append((rect,plan,patch))
    return tuple(map(int,bg)),plans


def apply(canvas,src,rows,translations,scale,family,unplaced):
    """Only clear a particular line after all its translated runs fit."""
    for i,((box,source,_),text) in enumerate(zip(rows,translations)):
        if getattr(box,'isolated_type',False) or getattr(box,'panel',False) or getattr(box,'display',False) or getattr(box,'multicolor',False) or not getattr(box,'caption',False) or not text or text==source:continue
        plan=None
        if (re.search('[가-힣]',text) and not re.search('[ぁ-ヿ一-鿿�⁇]',text)
                and not re.search(r'(.{3,})\1\1',text)
                and not re.fullmatch(r'(.{3,})[,，]\s*\1',text)):
            plan=_plan(src,box.logo,box.kind,text,family,scale)
        if not plan:
            if unplaced is not None:unplaced.append(i)
            continue
        bg,pieces=plan
        for (x,y,r,b),(alpha,color,(l,t)),patch in pieces:
            if patch is not None:
                clean,mask=map(Image.fromarray,(patch[0],patch[1]*255))
                if scale>1:
                    size=((r-x)*scale,(b-y)*scale)
                    clean=clean.resize(size,Image.Resampling.LANCZOS)
                    mask=mask.resize(size,Image.Resampling.NEAREST)
                canvas.paste(clean,(x*scale,y*scale),mask)
                canvas.paste(color,(l,t,l+alpha.width,t+alpha.height),alpha)
                continue
            # Clip cleanup to ink and its compression fringe within this line.
            delta=distance(src[y:b,x:r],bg)
            mask=cv.dilate((delta>15).astype(np.uint8),np.ones((5,5),np.uint8))
            # Follow faint ringing only on confirmed flat paper. Keep the
            # disjoint per-line clip even for tightly stacked wordmarks.
            if (delta<10).mean()>.45:
                near=cv.dilate(mask,np.ones((7,7),np.uint8))>0
                mask[near & (delta<=15)]=1
            clear=Image.fromarray(mask*255)
            if scale>1:clear=clear.resize(((r-x)*scale,(b-y)*scale),Image.Resampling.NEAREST)
            canvas.paste(bg,(x*scale,y*scale,r*scale,b*scale),clear)
            canvas.paste(color,(l,t,l+alpha.width,t+alpha.height),alpha)


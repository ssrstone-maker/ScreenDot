"""Render colour runs in dialogue without treating a full balloon as one ink."""
import cv2 as cv
import numpy as np
from PIL import Image
import lettering
import print_layout
from text_regions import distance

def palette(crop,mask,bg):
    # Quantize only stroke interiors. Changes must be sustained along the
    # reading axis, not distributed around every glyph as in a coloured rim.
    delta=distance(crop,bg)
    peak=np.percentile(delta[mask>0],93)
    ink=(mask>0)&(delta>.63*peak)
    if ink.sum()<40 or peak<40:return
    ys,xs=np.where(ink)
    colors=crop[ys,xs].astype(float)
    axis=ys if mask.shape[0]>mask.shape[1] else xs
    cut=np.percentile(axis,[25,75])
    a=np.median(colors[axis<=cut[0]],axis=0)
    b=np.median(colors[axis>=cut[1]],axis=0)
    if np.max(abs(a-b))<45:return
    d1=np.max(abs(colors-a),1)
    d2=np.max(abs(colors-b),1)
    belongs=np.minimum(d1,d2)<30
    if belongs.mean()<.58:return
    first=axis[(d1<d2)&belongs]
    last=axis[(d1>d2)&belongs]
    if min(len(first),len(last))<.13*len(axis):return
    if np.percentile(first,96)>np.percentile(last,4):return
    return tuple(a.round().astype(int).tolist()),tuple(b.round().astype(int).tolist()),len(first)/(len(first)+len(last))

def pen_plan(box,lines,fg,spec,drawbox,scale):
    if len(lines)>12:return
    l,t,r,b=drawbox
    font=lettering.face(110,spec)
    if any(lettering.mixed_face(spec,line) for line in lines):return
    shapes=[print_layout.glyph(line,font) for line in lines]
    if not all(shapes):return
    # Fit by visible glyph height. Pen fonts have very different ascenders.
    factor=min((b-t-2)/(1.3*sum(g.height for g in shapes)),
               (r-l-3)/(.76*max(g.width for g in shapes)),
               .93*box.pitch/max(g.height for g in shapes))
    height=sum(g.height for g in shapes)*factor*1.3
    if factor*max(g.height for g in shapes)<7:return
    y=(t+b-height)/2
    result=[]
    for glyph in shapes:
        w,h=round(min(r-l-3,glyph.width*factor)*scale),round(glyph.height*factor*scale)
        if min(w,h)<1:return
        alpha=glyph.resize((w,h),Image.Resampling.LANCZOS)
        pos=round((l+r)*scale/2-w/2),round(y*scale+.15*h)
        result.append(((alpha,pos),fg,None))
        y+=1.3*h/scale
    return result

def colour_plan(crop,box,mask,bg,text,spec,drawbox,scale):
    swatches=palette(crop,mask,bg)
    if not swatches:return
    a,b,frac=swatches
    parts=text.split()
    if len(parts)<2:return
    # Prefer word boundaries near the colour break. Never cut a glyph.
    total=sum(map(len,parts))
    split=min(range(1,len(parts)),key=lambda n:abs(sum(map(len,parts[:n]))/total-frac))
    left,top,right,bottom=drawbox
    w=right-left-2
    h=bottom-top-2
    runs=[]
    for group,fg in ((parts[:split],a),(parts[split:],b)):
        line=' '.join(group)
        font=lettering.face(120,spec)
        if lettering.mixed_face(spec,line):font=lettering.face(120,lettering.choose(lettering.SANS,700,line))
        glyph=print_layout.glyph(line,font)
        if not glyph:return
        # Break at a space if a single narrow line would be illegible.
        if glyph.width/glyph.height>3.5 and len(group)>1:
            lines=group
        else:lines=[line]
        for s in lines:
            glyph=print_layout.glyph(s,font)
            if not glyph:return
            aspect=glyph.width/glyph.height
            height=min(box.pitch*.85,w/(aspect*.72))
            runs.append((glyph,min(w,aspect*height),height,fg))
    k=min(1,h/(sum(t for _,_,t,_ in runs)*1.24))
    if min(t*k for _,_,t,_ in runs)<6:return
    y=(bottom+top-sum(t for _,_,t,_ in runs)*k*1.24)*.5
    result=[]
    for glyph,width,height,fg in runs:
        width,height=round(width*k*scale),round(height*k*scale)
        alpha=glyph.resize((width,height),Image.Resampling.LANCZOS)
        pos=round((left+right)*scale/2-width/2),round(y*scale+.12*height)
        result.append(((alpha,pos),fg,None))
        y+=1.24*height/scale
    return result

def backdrop(src,box,mask,bg):
    # Estimate a smooth colour boundary behind lettering from unoccluded
    # neighbours. Do not repaint a textured or multicoloured illustration.
    x,y,r,b=box
    pad=max(3,round(.25*box.pitch))
    l=max(0,x-pad);z=min(src.shape[1],r+pad)
    rgb=src[y:b,l:z]
    valid=np.ones(rgb.shape[:2],bool)
    valid[:,x-l:r-l]=mask==0
    d=distance(rgb,bg)
    pts=rgb[valid&(d>28)]
    if len(pts)<.025*valid.sum():return
    quant=(pts.astype(int)//16)@np.array([256,16,1])
    other=np.median(pts[quant==np.bincount(quant).argmax()],0)
    if np.max(abs(other-bg))<32:return
    alt=distance(rgb,other)
    ok=(alt<20)&valid
    main=(d<20)&valid
    if (main|ok).sum()<valid.sum()*.90 or ok.sum()<valid.sum()*.035:return
    # The second area should extend to one side, not be an enclosed drawing.
    flip=ok[:,-2:].sum()>ok[:,:2].sum()
    if flip:main,ok=main[:,::-1],ok[:,::-1]
    h,w=ok.shape
    if ok[:,:2].sum()<.12*h:return
    err=np.cumsum(main.astype('int32')-ok,axis=1)
    costs=np.pad(err,((0,0),(1,0)))+ok.sum(1)[:,None]
    costs=cv.GaussianBlur(costs.astype('float32'),(1,0),sigmaX=0,sigmaY=max(1,box.pitch*.12))
    if costs.min(1).sum()>.06*valid.sum():return
    left=costs.argmin(1)
    right=w-costs[:,::-1].argmin(1)
    edge=cv.GaussianBlur(((left+right)*.5)[:,None],(1,0),sigmaX=0,sigmaY=max(1,box.pitch*.21))
    frac=np.clip(edge-np.arange(w)+.5,0,1)
    if flip:frac=frac[:,::-1]
    return np.uint8((bg+(other-bg)*frac[:,x-l:r-l,None]).round())
